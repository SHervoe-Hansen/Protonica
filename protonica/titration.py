"""
titration.py: Provides the constant-pH Monte Carlo driver (TitrationManager) for constant-pH
molecular dynamics (CpHMD) simulations in OpenMM.

The driver assigns a macrostate to every microstate and sweeps the titratable sites once per NCMC
stage. Every site takes part in one proposal, and each proposal is run as an independent NCMC move.
The driver then evaluates the semi-grand-canonical Metropolis-Hastings acceptance of the proposal.
The criterion contains the NCMC work and, for each proton, a bias from the pKa and the reference
energy.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: The University of Osaka

Copyright (c) 2025 Stefan Hervø-Hansen, Nobuyuki Matubayasi.
All rights reserved.

License: MIT License
See the LICENSE file for details.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

For citation details, see the `CITATION` file in the root directory.
"""
__author__ = "Stefan Hervø-Hansen"

import math
import warnings
import weakref
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional
from openmm import unit as u
from .referenceenergies import ReferenceEnergies, findReferenceEnergies
from .titration_data import TitrationSite, _toggling_names, _toggling_protons, modelPKas
from .ncmc import cacheState, NCMCMove
from .prescreen import InherentPKaPrescreen
from ._quantities import checkedPH
from .hybrid import GBSoluteModel, HybridGBMove, HybridGBEngine, defaultGBPlatform
from .moves import MoveSet, Proposal, _macrostate_groups


def assignMacrostates(sites: List[TitrationSite], pKaMap: Dict[str, Any]) -> None:
    """
    Assign a macrostate to every protonation state of the given sites.

    The macrostate of a state is the sorted tuple of the channels of the titratable protons that it
    carries. A state carries a proton if the partial charge of the proton is not zero in this state.
    The channel of a proton is the entry from which its reference pKa is read. If the residue has an
    entry for the proton, this is the name of the proton. Otherwise it is ``"default"``, the entry
    for every titratable proton without its own entry.

    States with the same tuple are different representations of one form, and
    :class:`~protonica.moves.SingleSiteMove` treats them as one macrostate. States with different
    tuples are sampled as separate macrostates. The pKa entries of a residue therefore determine
    which of its states are the same form:

    * A carboxylate has one entry, ``default``. All four protonated microstates (syn and anti) have
      the same tuple ``("default",)`` and form one macrostate. The deprotonated state has the tuple
      ``()``.
    * Histidine has two entries, which are named after the proton that each channel removes. ``HE2``
      is the entry for the step from HIP to HID, and ``HD1`` is the entry for the step from HIP to
      HIE. HID has the tuple ``("HD1",)`` and HIE has ``("HE2",)``, so the two are different. HIP
      has ``("HD1", "HE2")``. The tuple of a tautomer therefore names the proton that it keeps. The
      entry of this proton is the pKa of the channel that leads to the other tautomer.

    The channel is looked up by the name of the titratable atom, and ``default`` is used if there is
    no entry for it. :func:`protonationBias` uses the same lookup, so the grouping and the bias in
    the acceptance are consistent.

    The values of the entries do not affect the grouping. Two channels with the same pKa are still
    two channels. The moves do not correct for the degeneracy inside a macrostate, so HID and HIE
    would each lose a factor of two against HIP if they were combined. Changing a value later does
    not change the grouping either.

    The states of each site are replaced by new ones, which have their tuple as
    :attr:`~protonica.titration_data.ProtonationState.macrostate`.

    Parameters
    ----------
    sites : list of TitrationSite
        The titratable sites. Their states are replaced.
    pKaMap : dict
        The content of ``pKa.json``, i.e. ``{"residues": {resname: {atom|default: pKa}}}``.

    Notes
    -----
    All states of a site keep ``macrostate = None`` if its residue is not in ``pKaMap``, or if its
    titratable protons cannot be identified as dummies whose charge changes between the states. An
    individual state also keeps ``None`` if it carries a proton without a pKa, which means that
    there is neither an entry for this proton nor a ``default``. The moves group such states by
    their proton count instead.
    """
    residues = pKaMap.get("residues", {})
    for site in sites:
        res = residues.get(site.referenceKey)
        titratable = set(site.getTitratableHydrogens())
        if res is None or not titratable:
            continue  # no pKa data or no dummy protons, so the moves use the proton count

        labeled = []
        for state in site.protonationStates:
            signature = []
            resolved = True
            for atom in state.atoms:
                if atom.name in titratable and atom.nonbondedParams.charge != 0:
                    channel = atom.name if atom.name in res else "default"
                    if res.get(channel) is None:
                        resolved = False
                        break
                    signature.append(channel)
            labeled.append(replace(state, macrostate=tuple(sorted(signature)) if resolved else None))
        site.protonationStates = labeled


def protonationBias(proposal: Proposal, titrationSites: List[TitrationSite],
                     pKaMap: Dict[str, Any], grefMap: Dict[str, Any],
                     pH: float, rtEnergy: Any) -> Any:
    """
    Return the free-energy bias of a protonation move from the pH and the reference energies.

    This is the semi-grand-canonical term of the acceptance criterion in constant-pH Monte Carlo,

        sum_i nu_i [ kT ln10 (pH - pKa_ref_i) + Delta G_ref(A-,i) ],

    summed over every titratable proton ``i`` whose charge toggles between deprotonated (``n_i =
    0``) and protonated (``n_i = 1``), with ``nu_i = n'_i - n_i``. The pKa term contains the
    standard chemical potential of the proton, which comes from experiment. ``Delta G_ref(A-,i)`` is
    the reference deprotonation free energy of the model compound, relative to the protonated form,
    in kJ/mol.

    The terms belong to single protons. A histidine that changes between its tautomers HID and HIE
    has a net ``Delta n = 0``, but the difference between the pKa values and reference energies of
    its two channels remains. If the proton of a carboxylate moves between a syn and an anti
    position, the pKa is the same and the terms cancel to zero. Both results are correct.

    This is only the semi-grand contribution. The caller adds the NCMC work and the log-densities of
    the proposal.

    Parameters
    ----------
    proposal : Proposal
        The proposed protonation change.
    titrationSites : list of TitrationSite
        The sites to which the indices in ``proposal.sites`` refer.
    pKaMap, grefMap : dict
        The pKa values and the reference energies, in the form in which their JSON files contain
        them, ``{"residues": {resname: {atom_name | "default": value}}}``. The pKa values are
        dimensionless, and the reference energies are in kJ/mol.
    pH : float
        Solution pH.
    rtEnergy : openmm.unit.Quantity
        Thermal energy RT in OpenMM energy units.

    Returns
    -------
    openmm.unit.Quantity
        The bias free energy, as an energy Quantity.

    Raises
    ------
    ValueError
        If no proton toggles at a site that changes, or if a toggling proton has no pKa or no
        reference energy for its residue.
    """
    pka_residues = pKaMap["residues"]
    gref_residues = grefMap["residues"]
    ln10 = math.log(10.0)

    bias = 0.0 * rtEnergy
    for site_idx, old_idx, new_idx in zip(proposal.sites, proposal.oldStates, proposal.newStates):
        if old_idx == new_idx:
            continue  # this site does not change, so it contributes nothing

        site = titrationSites[site_idx]
        toggling = _toggling_protons(site.protonationStates[old_idx],
                                     site.protonationStates[new_idx])
        if not toggling:
            raise ValueError(
                f"No titratable proton toggles at site {site_idx} (residue "
                f"{site.residueName}) for state change {old_idx} -> {new_idx}."
            )

        key = site.referenceKey
        pka_res = pka_residues.get(key, {})
        gref_res = gref_residues.get(key, {})
        for name, nu in toggling:
            pka = pka_res.get(name, pka_res.get("default"))
            if pka is None:
                raise ValueError(
                    f"There is no pKa for {key}:{name}. simulation.setReferencePKa({key!r}, pKa) sets the pKa of "
                    "the residue, which applies to every titratable proton without its own value. With "
                    f"proton={name!r}, the value applies to this proton only, and the states that contain it "
                    "become a separate form. This is correct for protons that leave at different pKa values, "
                    "such as the two of histidine. It is wrong for the different positions of one proton, as in "
                    "a carboxylic acid.")
            dg_ref = gref_res.get(name, gref_res.get("default"))
            if dg_ref is None:
                raise ValueError(
                    f"There is no reference energy for {key}:{name}. Pass a table that contains it as "
                    f"referenceEnergies=, or set the value with simulation.setReferenceEnergy({key!r}, energy). "
                    "The value applies to every titratable proton without its own value, or only to this one "
                    f"with proton={name!r}.")

            bias += nu * (ln10 * rtEnergy * (pH - pka) + dg_ref * u.kilojoule_per_mole)

    return bias


@dataclass(frozen=True)
class TitrationStatistics:
    """
    The numbers of attempted, switched and accepted titration moves of a simulation.

    They are returned by :meth:`CpHSimulation.getTitrationStatistics
    <protonica.cphsimulation.CpHSimulation.getTitrationStatistics>`. A proposal that leaves a site
    as it is runs no switch and is not counted. Printing the object gives a summary in one line, for
    example ``412 of 2000 titration moves accepted (20.6 %)``.

    Attributes
    ----------
    numAttempts : int
        The number of moves that would have changed a protonation state.
    numSwitches : int
        The number of attempted moves whose switch was run. These are all of them, except for those
        that a pre-screen stopped (:class:`~protonica.prescreen.InherentPKaPrescreen`).
    numAccepted : int
        The number of attempted moves that were accepted.
    numPairAttempts, numPairAccepted : int
        The number of attempted and of accepted moves that changed two sites at once. These are the
        proton transfers of a :class:`~protonica.moves.MoveSet` with a ``pairProbability``.
    """

    numAttempts: int = 0
    numSwitches: int = 0
    numAccepted: int = 0
    numPairAttempts: int = 0
    numPairAccepted: int = 0

    @property
    def acceptanceRate(self) -> float:
        """The fraction of the attempted moves that were accepted. It is ``nan`` before the first
        move."""
        return self.numAccepted / self.numAttempts if self.numAttempts else math.nan

    @property
    def switchAcceptanceRate(self) -> float:
        """The fraction of the switches that were accepted. It is ``nan`` before the first switch.

        With a pre-screen, this number shows how well the switching protocol works, because the
        moves that the pre-screen stops never run a switch. Without a pre-screen it is equal to
        :attr:`acceptanceRate`."""
        return self.numAccepted / self.numSwitches if self.numSwitches else math.nan

    @property
    def prescreenRate(self) -> float:
        """The fraction of the attempted moves that a pre-screen stopped before their switch.

        It is ``nan`` before the first move, and zero without a pre-screen."""
        return 1.0 - self.numSwitches / self.numAttempts if self.numAttempts else math.nan

    def __str__(self) -> str:
        if not self.numAttempts:
            return "no titration move attempted"
        text = f"{self.numAccepted} of {self.numAttempts} titration moves accepted ({100 * self.acceptanceRate:.1f} %)"
        if self.numPairAttempts:
            text += f", {self.numPairAccepted} of {self.numPairAttempts} proton transfers"
        if self.numSwitches < self.numAttempts:
            text += f", {self.numSwitches} switches run"
            if self.numSwitches:
                text += f", {100 * self.switchAcceptanceRate:.1f} % of them accepted"
        return text


class TitrationManager:
    """
    Propose the titration moves of a simulation and accept or reject them.

    This class is the constant-pH Monte Carlo driver of a CpHMD simulation. For each NCMC stage, the
    MoveSet provides proposals that cover every site once. The manager runs each proposal as an NCMC
    move and evaluates the thermodynamic acceptance criterion for it.

    Attributes
    ----------
    numAttempts : int
        The number of titration moves that were attempted since the manager was created or since the
        last :meth:`resetTitrationStatistics`. Null moves, which change nothing, are not counted.
    numSwitches : int
        The number of attempted moves whose switch was run. Without a pre-screen this is every
        attempt. With a pre-screen it is every attempt that passed stage 1.
    numAccepted : int
        The number of attempted moves that were accepted.
    numPairAttempts, numPairAccepted : int
        The number of attempted and of accepted moves that changed two sites.
    prescreen : InherentPKaPrescreen or None
        The inherent-pKa pre-screen, if there is one.
    """

    @property
    def simulation(self) -> Any:
        """The simulation to which this manager belongs.

        The manager stores only a weak reference to it. Otherwise ``del simulation`` would not free
        the Context and the memory of the GPU until Python's garbage collector runs."""
        simulation = self._simulation()
        if simulation is None:
            raise ReferenceError("The simulation of this TitrationManager no longer exists. Keep a reference to "
                                 "the simulation for as long as you use its .titration.")
        return simulation

    def __init__(self, simulation: Any, moveSet: Optional[MoveSet] = None,
                 referenceEnergies: Optional[ReferenceEnergies] = None,
                 prescreen: Optional[InherentPKaPrescreen] = None) -> None:
        """
        Create the titration manager of a simulation.

        Parameters
        ----------
        simulation : CpHSimulation
            The simulation, with the OpenMM context, the integrators and the topology that are
            needed for the NCMC propagation. The simulation also determines how the moves are
            carried out. The manager uses its engine (:attr:`CpHSimulation.engine
            <protonica.cphsimulation.CpHSimulation.engine>`) and the driver that the simulation
            created from this engine for its own moves. An NCMC engine includes the velocity
            protocol for a rejection. The hybrid engine needs the topology of the simulation.
        moveSet : MoveSet, optional
            The move set that builds the sweep of each NCMC stage. The default is ``MoveSet()``,
            which contains only single-site moves. To include proton transfers between neighboring
            sites, pass a ``MoveSet`` with a pair probability, for example
            ``MoveSet(pairProbability=0.25)``. The engine must then hold the titrating residues
            fixed. ``runNCMCStage`` passes the positions from the context to the move set.
        referenceEnergies : ReferenceEnergies, optional
            The table of reference energies. It is used as it is, and the manager keeps a copy
            (:attr:`referenceEnergies`). ``None`` (the default) selects the bundled table that
            belongs to the simulation, from the force field of its sites, its water and its engine
            (:func:`~protonica.referenceenergies.findReferenceEnergies`). If there is no such table,
            this function raises a :class:`ValueError`.

            The manager accepts only a table and not the path of a file. A path is read by
            :class:`~protonica.cphsimulation.CpHSimulation`, which also compares a given table with
            the run.
        prescreen : InherentPKaPrescreen, optional
            Pre-screen every non-null proposal with its inherent pKa before the switch is run. This
            is the two-step scheme of Chen and Roux (see :mod:`protonica.prescreen`). The switch is
            run with the probability ``min{1, exp(c - b_i/kT)}``, where ``b_i`` is the chemical term
            of the change and ``c`` is the leniency. The acceptance of a switch that was run
            contains the stage-1 probability of the reverse move.

            A move that is stopped before its switch is rejected in the same way as any other move
            of the engine. For the NCMC engine this is defined by ``rejectionVelocities``. With the
            hybrid engine a rejection changes nothing.

            The scheme is exact for any inherent pKa and leniency. It changes how many switches are
            run, which :meth:`getTitrationStatistics` reports, but it does not change the ensemble.
            ``None`` (the default) runs every switch.
        """
        self._simulation = weakref.ref(simulation)
        self.prescreen = prescreen
        engine = simulation.engine
        hybrid = engine if isinstance(engine, HybridGBEngine) else None
        self.moveSet = moveSet or MoveSet()

        self.protonation = simulation.protonation
        # TitrationManager belongs to CpHSimulation and decides on its moves. It therefore reads the
        # titration data of the simulation directly, and this close coupling is intended.
        # noinspection PyProtectedMember
        self.titrationData = simulation._titration_data

        #: The current pKa values. They are those of the model compounds, with the changes that were
        #: made with setReferencePKa.
        self.pKaMap = modelPKas()

        # The reference deprotonation free energies (Delta G_ref). Each of them belongs to one value
        # of the pKa map, with the same residue and the same titratable proton. A given table is
        # used as it is. Without one, the bundled table for the force field of the sites, the water
        # and the model of the engine is used. A simulation has already found this table before it
        # changed its System, and it passes the table to the manager.
        if referenceEnergies is None:
            referenceEnergies = findReferenceEnergies(
                self.titrationData.titrationSites, simulation.topology, simulation.system, engine)
        elif not isinstance(referenceEnergies, ReferenceEnergies):
            raise TypeError(f"referenceEnergies must be a ReferenceEnergies or None, got "
                            f"{type(referenceEnergies).__name__}.")
        #: The current table of reference energies, which is the manager's own copy.
        self.referenceEnergies = referenceEnergies.copy()
        # The unit of the energies (kJ/mol) is not checked here, because ReferenceEnergies refuses
        # any other unit.

        # Every microstate gets its macrostate here. SingleSiteMove then treats the microstates that
        # represent the same form as one, but it keeps different tautomers, such as HID and HIE of
        # histidine, as separate macrostates.
        assignMacrostates(self.titrationData.titrationSites, self.pKaMap)

        # The values given to the pre-screen must belong to sites and protons of this simulation.
        # This is checked once, here. For a wrong site or proton name, the reference pKa would be
        # used without any warning. Nothing else would show the mistake, because the sampling is
        # exact for any value.
        if prescreen is not None:
            if not isinstance(prescreen, InherentPKaPrescreen):
                raise TypeError(
                    f"prescreen must be an InherentPKaPrescreen or None, got "
                    f"{type(prescreen).__name__}.")
            prescreen.validate(self.titrationData.titrationSites)

        # The NCMC move runs the switch that changes the charges and measures the work. It also sets
        # the velocities after a rejected move, which are either reversed or drawn again from the
        # Maxwell-Boltzmann distribution. With the hybrid engine it has another task. It applies an
        # accepted move to the explicit system, with one instantaneous segment and a relaxation of
        # the solvent around the frozen solute. The driver is that of the simulation, because the
        # program of its propagator was written for this driver.
        self.ncmcMove = NCMCMove(
            context=simulation.context,
            compoundIntegrator=simulation.compoundIntegrator,
            lambdas=simulation._lambdas,
            driver=simulation._driver,
            rejectionVelocities="reverse" if hybrid is not None else engine.rejectionVelocities,
            temperature=simulation.temperature * u.kelvin,
            rng=simulation.random,
        )

        # This move runs every proposal. It is either the NCMC switch itself or the hybrid move. The
        # hybrid move decides on the GB energy of the solute without its solvent. It uses the NCMC
        # move above only to apply an accepted change.
        self.move = self.ncmcMove
        if hybrid is not None:
            if getattr(simulation, "topology", None) is None:
                raise ValueError(
                    "The hybrid engine needs the topology of the simulation to remove the solvent and to assign "
                    "the GB radii.")
            platform, properties = (hybrid.platform, hybrid.platformProperties)
            if platform is None:
                platform, default_properties = defaultGBPlatform(simulation.context)
                properties = properties if properties is not None else default_properties
            gbModel = GBSoluteModel(
                simulation.system, simulation.topology, self.titrationData.titrationSites,
                hybrid, temperature=simulation.temperature * u.kelvin,
                platform=platform, platformProperties=properties,
            )
            self.move = HybridGBMove(simulation.context, gbModel,
                                     self.titrationData.titrationSites, self.ncmcMove)

        # The statistics count the attempted and the accepted proposals that are not null (see
        # getTitrationStatistics). They are the most important check of a running simulation,
        # because a low acceptance rate is the sign of a poorly tuned NCMC protocol. The counters
        # increase until they are reset. numSwitches counts the moves whose switch was run. This is
        # every attempt if there is no pre-screen, so numAttempts - numSwitches is the number of
        # switches that the pre-screen saved.
        self.resetTitrationStatistics()

    # ------------------------------------------------------------------
    # Reference energies and model pKa values
    # ------------------------------------------------------------------

    def _channel(self, residue: Any, proton: Optional[str], entry: Any, what: str) -> str:
        """
        Return the key under which a new value is stored, which is ``"default"`` for
        ``proton=None``.

        The residue and the proton are first checked against the sites. ``entry`` contains the
        values that the residue already has for the quantity ``what``, by key.
        """
        sites = [site for site in self.titrationData.titrationSites if site.referenceKey == residue]
        if not sites:
            keys = sorted({site.referenceKey for site in self.titrationData.titrationSites})
            raise ValueError(
                f"No titration site of this simulation has the key {residue!r}. The keys of its sites are "
                f"{', '.join(keys) or 'none'}. Use the key of the site and not the name of the residue, for "
                "example 'AS4' and not 'ASP'.")
        # All names for which the acceptance test can need a value (see protonationBias).
        titratable = sorted({name for site in sites for name in _toggling_names(site)})
        if proton is None or proton == "default":
            if titratable and all(entry.get(name) is not None for name in titratable):
                raise ValueError(
                    f"Every titratable proton of {residue} ({', '.join(titratable)}) has its own {what}, so a "
                    "default value would have no effect. Give the name of the proton (proton=).")
            return "default"
        if proton not in titratable:
            raise ValueError(
                f"{proton!r} is not a titratable proton of {residue}. Its titratable protons are "
                f"{', '.join(titratable) or 'none'}.")
        return proton

    def setReferenceEnergy(self, residue: str, energy: Any, proton: Optional[str] = None) -> None:
        """Set a reference energy of the current table (see :meth:`CpHSimulation.setReferenceEnergy
        <protonica.cphsimulation.CpHSimulation.setReferenceEnergy>`)."""
        table = self.referenceEnergies
        entry = table._residueTable()["residues"].get(residue, {})
        key = self._channel(residue, proton, entry, "reference energy")
        table.setReferenceEnergy(residue, energy, proton=None if key == "default" else key)

    def getReferencePKas(self) -> Dict[str, Dict[str, float]]:
        """Return a copy of the current model pKa values (see :meth:`CpHSimulation.getReferencePKas
        <protonica.cphsimulation.CpHSimulation.getReferencePKas>`)."""
        return {residue: {key: float(value) for key, value in entry.items() if value is not None}
                for residue, entry in self.pKaMap.get("residues", {}).items()}

    def getReferencePKa(self, residue: str, proton: Optional[str] = None) -> float:
        """Return a current model pKa, as it is used in the acceptance test (see
        :meth:`CpHSimulation.getReferencePKa
        <protonica.cphsimulation.CpHSimulation.getReferencePKa>`)."""
        residues = self.getReferencePKas()
        entry = residues.get(residue)
        if entry is None:
            raise KeyError(f"there is no pKa for residue {residue!r} (the residues with a pKa are "
                           f"{', '.join(residues) or 'none'})")
        if proton is not None and proton in entry:
            return entry[proton]
        if "default" in entry:
            return entry["default"]
        if proton is None:
            raise KeyError(f"residue {residue!r} has no default pKa (it has values for "
                           f"{', '.join(entry) or 'no proton'}), so the name of the proton is needed")
        raise KeyError(f"residue {residue!r} has no pKa for proton {proton!r} and no default (it "
                       f"has {', '.join(entry) or 'none'})")

    def setReferencePKa(self, residue: str, pKa: float, proton: Optional[str] = None) -> None:
        """Set a model pKa (see :meth:`CpHSimulation.setReferencePKa
        <protonica.cphsimulation.CpHSimulation.setReferencePKa>`)."""
        if pKa is None:
            raise TypeError("The pKa must be a number, not None.")
        value = checkedPH(pKa, "The pKa")
        residues = self.pKaMap.setdefault("residues", {})
        key = self._channel(residue, proton, residues.get(residue, {}), "pKa")
        entry = residues.setdefault(residue, {})
        makes = entry.get(key) is None                      # this call creates a new channel
        leaves = makes and key != "default" and entry.get("default") is not None
        entry[key] = value
        if makes:
            # The entries determine which states form one macrostate, so the grouping is repeated.
            sites = [site for site in self.titrationData.titrationSites if site.referenceKey == residue]
            before = [list(_macrostate_groups(site).values()) for site in sites]
            assignMacrostates(self.titrationData.titrationSites, self.pKaMap)
            if leaves and before != [list(_macrostate_groups(site).values()) for site in sites]:
                warnings.warn(
                    f"The proton {key} of {residue} used the default pKa of the residue and now has its own "
                    "value. The states that contain this proton become a separate form with its own weight in "
                    "the moves. The forms of a residue are defined by the entries in its pKa, and not by the "
                    f"values. The titration curve of {residue} therefore changes, even if the new value is equal "
                    "to the default. For example, if one of the four proton positions of a carboxylic acid gets "
                    "its own pKa, the acid is protonated 2/3 of the time at pH = pKa, and not 1/2.",
                    UserWarning, stacklevel=3)

    # ------------------------------------------------------------------
    # Move statistics
    # ------------------------------------------------------------------

    def getTitrationStatistics(self) -> TitrationStatistics:
        """Return the current counts (see :meth:`CpHSimulation.getTitrationStatistics
        <protonica.cphsimulation.CpHSimulation.getTitrationStatistics>`)."""
        return TitrationStatistics(self.numAttempts, self.numSwitches, self.numAccepted, self.numPairAttempts,
                                   self.numPairAccepted)

    def resetTitrationStatistics(self) -> None:
        """Set the counters to zero (see :meth:`CpHSimulation.resetTitrationStatistics
        <protonica.cphsimulation.CpHSimulation.resetTitrationStatistics>`)."""
        self.numAttempts = self.numSwitches = self.numAccepted = 0
        self.numPairAttempts = self.numPairAccepted = 0

    # ------------------------------------------------------------------
    # The NCMC stage, one sweep over all sites
    # ------------------------------------------------------------------

    def runNCMCStage(self) -> List[int]:
        """
        Run one NCMC stage, in which every titratable site is swept once, and return the new states.

        The method :meth:`CpHSimulation.titrate <protonica.cphsimulation.CpHSimulation.titrate>`
        makes this sweep after it has checked the pH and the Context.

        The MoveSet divides the sites into single sites, which are given to SingleSiteMove, and
        pairs, which are given to PairTransferMove. The order of these groups is random. Like every
        decision of the sweep, it is drawn from the generator of the simulation
        (:attr:`CpHSimulation.random <protonica.cphsimulation.CpHSimulation.random>`). The proposal
        of each group is run as an independent NCMC move and is accepted or rejected separately.
        Every site therefore attempts exactly one change per stage.

        The positions are read once, at the start of the stage, and passed to the MoveSet. It uses
        them to pair neighboring sites for proton transfers, if it includes such moves.

        This method writes no output. The protonation states are recorded by a reporter during the
        dynamics (:class:`~protonica.reporters.ProtonationReporter`).

        Notes
        -----
        The atoms that ``freeze`` of the engine selects are held fixed during each NCMC switch, and
        only the other atoms relax. The NCMC integrator does this with a mask for each degree of
        freedom. By default no atoms are held fixed (:class:`~protonica.ncmc.NCMCEngine`).

        All moves of the sweep are proposed at its start, from one reading of the positions. This is
        valid because neither kind of proposal is changed by the switches. The ``log_q`` of
        SingleSiteMove does not depend on the positions. The pairing of neighbors depends only on
        the geometry and never on the protonation state. If the titratable residues are frozen, the
        neighbor graph is therefore the same in the forward and in the reverse direction. So is the
        probability of forming each pair, which then cancels in the acceptance. The ``log_q`` of
        PairTransferMove has no term for it.

        With ``freeze=None`` no atoms are held fixed, and this argument for the pairs is no longer
        valid. A transfer must then not be proposed, which ``_checkProposalsAgainstFreeze`` checks
        in every sweep. Single-site moves are still valid, because their proposal does not use the
        geometry at all.

        Returns
        -------
        list of int
            The protonation-state index of every site after the sweep.
        """
        # noinspection PyUnresolvedReferences
        #   openmm.unit creates 'nanometer' at run time, so static analyzers cannot find it. The
        #   reference is valid when the program runs.
        positions = (
            self.simulation.context.getState(getPositions=True)
            .getPositions(asNumpy=True)
            .value_in_unit(u.nanometer)
        )
        proposals = self.moveSet.proposeSweep(self.titrationData, positions=positions,
                                              rng=self.simulation.random)
        self._checkProposalsAgainstFreeze(proposals)
        for proposal in proposals:
            self._run_proposal(proposal)

        return self.protonation.getStateVector()

    def _checkProposalsAgainstFreeze(self, proposals) -> None:
        """Refuse a proposal for more than one site if nothing is frozen during the switch.

        The pairing probability of a proton transfer has to cancel between the forward and the
        reverse move. It does so only if the neighbor graph of the MoveSet is the same at both ends
        of the switch. This graph is built from the positions of the titrating hydrogens. With
        ``freeze=None`` these hydrogens move while the charges change. The probability then does not
        cancel, and the sweep would no longer satisfy detailed balance.

        A :class:`~protonica.cphsimulation.CpHSimulation` already refuses this combination when it
        is created, but it can only check the move set that it was given. This method checks the
        proposals themselves. It therefore also finds a ``pairProbability`` that was increased
        later, and a move set from the user that pairs sites by another rule. Proposals for a single
        site do not use the geometry and are always allowed.

        Raises
        ------
        ValueError
            If a proposal names more than one site while ``freeze`` is ``None``.
        """
        if self.simulation.engine.freeze is not None:
            return
        for proposal in proposals:
            if len(proposal.sites) > 1:
                raise ValueError(
                    f"The move set proposed a transfer between {len(proposal.sites)} sites "
                    f"({list(proposal.sites)}), but the engine of this simulation keeps nothing fixed "
                    "(freeze=None). The titrating hydrogens then move during the switch, and the probability of "
                    "choosing this pair no longer cancels between the forward and the reverse move. Set "
                    "pairProbability=0.0 on the move set to use only moves of single sites. For transfers, use "
                    "an engine with freeze='titratable', which keeps only the residues of the sites fixed, so "
                    "that the pairs do not change."
                )

    def _run_proposal(self, proposal: Proposal) -> bool:
        """
        Run one proposal as an NCMC move and accept or reject it.

        The method has these steps:

        1. If there is a pre-screen, decide from the protonation states and the pH whether the
           switch is run at all (stage 1 of :mod:`protonica.prescreen`). A move that is stopped here
           runs no switch. It is a rejection, and its velocities are treated like those of any other
           rejected move.
        2. Save the current protonation states, so that they can be restored.
        3. Run the move. With the NCMC engine, the integrator changes the charges and accumulates
           the work. The hybrid move evaluates the change in the GB energy of the solute without its
           solvent.
        4. Evaluate the acceptance criterion, including the correction for the pre-screen if there
           is one.
        5. If the move is accepted, complete it. The hybrid move then switches the explicit charges
           and relaxes the solvent. If the move is rejected, restore the parameters and the
           coordinates.

        A null proposal, in which every site keeps its state (:attr:`Proposal.isNull`), needs
        neither a switch nor an acceptance test, so it is skipped here. Otherwise it would run a
        useless switch between identical end points, with zero work. It would also be counted as
        accepted, because ``protonationBias`` skips the unchanged site, which gives ``bias = 0`` and
        ``log_accept = 0``.

        Parameters
        ----------
        proposal : Proposal
            The proposal to run.

        Returns
        -------
        bool
            True if the move was accepted. False if it was rejected or if the proposal was null.

        Notes
        -----
        A proposal is counted when it has been decided (see :meth:`getTitrationStatistics`). Every
        decided proposal is counted in :attr:`numAttempts`. If its switch was run, it is also
        counted in :attr:`numSwitches`, and if it was accepted, in :attr:`numAccepted`. Null
        proposals are not counted, because they are skipped before the acceptance test. A move that
        is undone after an error or an interrupt is not counted either.
        """
        if proposal.isNull:
            return False

        # Stage 1 of the two-step scheme, if there is a pre-screen. The protonation states and the
        # pH alone decide whether the switch is run. A move that is stopped here is a rejection, and
        # its velocities are treated like those of a move that is rejected after the switch. The
        # scheme would also be exact if the velocities were left alone, because the probability of
        # stopping is the same at the phase-space point z and at z with reversed momenta. With the
        # same treatment, a stopped move cannot be distinguished from a rejected one.
        log_correction = 0.0
        if self.prescreen is not None:
            inherent = self.prescreen.inherentBiasKT(
                proposal, self.titrationData.titrationSites, self.pKaMap,
                float(self.simulation.pH))
            log_g, log_g_rev = self.prescreen.logStage1(inherent)
            if log_g < 0.0:
                # The switch is run with probability g. The move is stopped if u >= g, i.e. ln u >=
                # ln g. For u = 0 the switch is run, because the logarithm is minus infinity.
                u = self.simulation.random.random()
                if u > 0.0 and math.log(u) >= log_g:
                    self._count(proposal, switched=False)
                    # After a rejection, the NCMC move works with the cached velocities. The hybrid
                    # move does nothing after a rejection, so the current state is not read for it.
                    self.move.reject(cacheState(self.simulation.context)
                                     if self.move is self.ncmcMove else None)
                    return False
            log_correction = log_g_rev - log_g

        # Save the protonation states, so that they can be restored after a rejection.
        state_vector_snapshot = self.protonation.getStateVector()

        cached_context = None
        carried_out = False
        try:
            # Run the move. The NCMC switch changes the parameters and the coordinates in OpenMM.
            # The hybrid move evaluates the GB energy and changes neither of them.
            work, cached_context = self.move.run(proposal)

            accepted = self._acceptMove(proposal, work, log_correction)

            if accepted:
                # After an NCMC switch, the Context already contains the new state, and accept()
                # only has to treat the velocities. The hybrid move switches the explicit charges
                # and relaxes the solvent now.
                self.move.accept(proposal, cached_context)
                carried_out = True
                self._applyProposal(proposal)
            else:
                # The move was rejected. Restore the original parameters and coordinates.
                self.protonation.setStateVector(state_vector_snapshot)
                self.move.reject(cached_context)

        except BaseException:
            # An error, such as a missing reference energy, or an interrupt occurred between the
            # switch and the bookkeeping, and the sampling stops here. The Context must not keep a
            # switch that was neither accepted nor rejected. A state or a checkpoint that is saved
            # before the program ends would otherwise contain it as the protonation state.
            if carried_out:
                # The move was accepted, and the Context already contains the new states. After a
                # hybrid move it also contains the solvent that was relaxed around them. Only the
                # bookkeeping is missing.
                self._applyProposal(proposal)
                self._count(proposal, accepted=True)
            else:
                # The move was not decided, or it was rejected but not undone yet. Restore the
                # states and the coordinates that the simulation had before the move.
                self.protonation.setStateVector(state_vector_snapshot)
                self.move.abandon(cached_context)
            raise
        self._count(proposal, accepted=accepted)
        return accepted

    def _count(self, proposal: Proposal, switched: bool = True, accepted: bool = False) -> None:
        """Count a move that was decided. ``switched`` is False if it was decided before its switch."""
        pair = len(proposal.sites) > 1
        self.numAttempts += 1
        self.numSwitches += int(switched)
        self.numAccepted += int(accepted)
        self.numPairAttempts += int(pair)
        self.numPairAccepted += int(pair and accepted)

    def _acceptMove(self, proposal: Proposal, work: Any, log_correction: float = 0.0) -> bool:
        """
        Evaluate the constant-pH Monte Carlo acceptance criterion for a proposal.

        The semi-grand-canonical acceptance probability is

            P_acc = min{ 1, exp[ -beta ( Delta U
                        + sum_i nu_i ( kT ln10 (pH - pKa_ref_i) + Delta G_ref(A-,i) ) )
                        + ln q_rev - ln q_fwd + ln g_rev - ln g ] },

        where ``Delta U`` is the accumulated NCMC work. The sum is calculated by
        :func:`protonationBias`. It runs over every titratable proton whose charge toggles, with
        ``nu_i = n'_i - n_i``. Its pKa term contains the experimental protonation reaction, and its
        reference term ``Delta G_ref(A-,i)`` is the deprotonation free energy of the model compound.

        The values of ``ln q`` are the log-densities of the proposal. They are equal for a
        SingleSiteMove. For a PairTransferMove they are different if a site has a different number
        of tautomers after the transfer than before it, which can happen for histidine.

        Parameters
        ----------
        proposal : Proposal
            The proposal, with the changes of the states and the log-densities.
        work : openmm.unit.Quantity
            The accumulated nonequilibrium work of the NCMC protocol, as an energy with a unit.
        log_correction : float, default=0.0
            The term ``ln g_rev - ln g`` of a pre-screened move (see :mod:`protonica.prescreen`).
            This is the stage-1 log-probability of the reverse move minus that of the move itself.
            With this term, the two stages together satisfy detailed balance. It is zero without a
            pre-screen.

        Returns
        -------
        bool
            True if the move is accepted, either directly or by the random number, and False
            otherwise.
        """
        # The thermal energy RT comes from an internal method of the simulation. This access is
        # intended.
        # noinspection PyProtectedMember
        rtEnergy = self.simulation._RT()
        pH = float(self.simulation.pH)

        bias = protonationBias(
            proposal,
            self.titrationData.titrationSites,
            self.pKaMap,
            self.referenceEnergies._residueTable(),
            pH,
            rtEnergy,
        )

        # The exponent of the acceptance probability is -beta*Delta U - beta*bias + (logQRev -
        # logQFwd), plus the correction for the pre-screen.
        log_accept = float(
            -(work / rtEnergy)
            - (bias / rtEnergy)
            + (proposal.logQRev - proposal.logQFwd)
            + log_correction
        )

        if log_accept >= 0.0:
            return True

        # A random number decides if log_accept is negative. The function random() can return
        # exactly 0.0, with a probability of about 2^-53. The call math.log(0.0) would raise an
        # error, but -log(u) goes to +inf for u = 0, so the move is always accepted in this case.
        u = self.simulation.random.random()
        return u == 0.0 or math.log(u) < log_accept

    def _applyProposal(self, proposal: Proposal) -> None:
        """
        Update the states of the sites in Python after an accepted move.

        The switch has already set the global parameters of the site to the new state, so the
        Context contains the new state. This method sets ``currentState`` through the controller.
        The controller writes the same global parameters once more, which does no harm.

        Parameters
        ----------
        proposal : Proposal
            The accepted move, with the indices of the changed sites and states.
        """
        for site_idx, new_state_idx in zip(proposal.sites, proposal.newStates):
            self.protonation.setState(site_idx, new_state_idx)
