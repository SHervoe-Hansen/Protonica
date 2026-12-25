"""
titration.py: Provides the constant-pH Monte Carlo driver (TitrationManager) for constant-pH
molecular dynamics (CpHMD) simulations in OpenMM. It labels each microstate's macrostate,
sweeps the titratable sites once per NCMC stage (one proposal per site, run as an independent
NCMC move), and evaluates the semi-grand-canonical Metropolis-Hastings acceptance -- the NCMC
work plus the per-proton pKa and reference-energy bias -- for every proposal.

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

import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from openmm import unit as u
from .referenceenergies import ReferenceEnergies
from .titration_data import TitrationSite, _toggling_names, _toggling_protons
from .ncmc import cacheState, NCMCMove
from .prescreen import InherentPKaPrescreen
from ._quantities import checkedPH
from .hybrid import GBSoluteModel, HybridGBMove, HybridGBEngine, defaultGBPlatform
from .moves import MoveSet, Proposal


def assignMacrostates(sites: List[TitrationSite], pKaMap: Dict[str, Any]) -> None:
    """
    Annotate every protonation state with its macrostate identity (channel signature).

    A state's macrostate is the sorted tuple of the channels of the titratable protons it
    carries (a proton is "carried" when its partial charge is non-zero in that state). A
    proton's channel is the entry its reference pKa is read from: the proton's own name where
    the residue has an entry for it, and ``"default"``, the entry that serves every titratable
    proton without one of its own, otherwise. States sharing a signature are representationally
    degenerate and are collapsed into one macrostate by
    :class:`~protonica.moves.SingleSiteMove`; states with distinct signatures are sampled as
    separate macrostates. The entries of a residue's pKa therefore say which of its states are
    one form:

    * a carboxylate has one entry, ``default``, so all four syn/anti protonated microstates map
      to the single signature ``("default",)`` and collapse (the deprotonated state maps to
      ``()``);
    * histidine has two, keyed by the proton each channel removes (``HE2`` for HIP->HID,
      ``HD1`` for HIP->HIE), so HID -> ``("HD1",)`` and HIE -> ``("HE2",)`` are distinct, while
      HIP -> ``("HD1", "HE2")``. A tautomer's label is thus the proton it KEEPS, whose entry is
      the pKa of the channel leading to the OTHER tautomer.

    The channel is resolved by titratable-atom name (falling back to the residue ``default``),
    the same lookup :func:`protonationBias` uses, so the grouping and the acceptance bias stay
    consistent. The values do not enter: two channels that hold the same pKa are still two
    (HID and HIE would each lose a factor of two against HIP if they were collapsed, since
    the moves leave the degeneracy inside a macrostate uncorrected), and a value that is changed
    afterwards leaves the grouping as it is. The signature is written to
    :attr:`~protonica.titration_data.ProtonationState.macrostate` in place.

    Parameters
    ----------
    sites : list of TitrationSite
        The titratable sites to annotate; modified in place.
    pKaMap : dict
        The parsed ``pKa.json`` mapping, i.e. ``{"residues": {resname: {atom|default: pKa}}}``.

    Notes
    -----
    A site whose titratable protons are not identifiable as charge-toggling dummies, or a
    residue absent from ``pKaMap``, is left unannotated (``macrostate = None``); the move
    base then falls back to grouping that site by proton count. So is a state that carries a
    proton without a pKa (neither an entry of its own nor a ``default``).
    """
    residues = pKaMap.get("residues", {})
    for site in sites:
        res = residues.get(site.referenceKey)
        titratable = set(site.getTitratableHydrogens())
        if res is None or not titratable:
            continue  # no pKa data or no dummy protons: leave the proton-count fallback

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
            state.macrostate = tuple(sorted(signature)) if resolved else None


def protonationBias(proposal: Proposal, titrationSites: List[TitrationSite],
                     pKaMap: Dict[str, Any], grefMap: Dict[str, Any],
                     pH: float, rtEnergy: Any) -> Any:
    """
    Reference + pH free-energy bias of a protonation move (semi-grand-canonical term).

    Implements the sum in the constant-pH Monte Carlo acceptance criterion,

        sum_i nu_i [ kT ln10 (pH - pKa_ref_i) + Delta G_ref(A-,i) ],

    over every titratable proton ``i`` whose charge toggles between deprotonated (``n_i = 0``)
    and protonated (``n_i = 1``), with ``nu_i = n'_i - n_i``. The pKa term carries the proton's
    standard chemical potential (experimental input); ``Delta G_ref(A-,i)`` is the model-compound
    reference deprotonation free energy (relative to the protonated form, in kJ/mol).

    Because the sum is per proton, a histidine HID<->HIE tautomerization (net ``Delta n = 0``)
    keeps the pKa / reference DIFFERENCE between its two channels, while a carboxylate
    syn<->anti swap (same pKa) cancels to zero -- both correct. This is the semi-grand
    contribution only; the NCMC work and the proposal log-densities are added by the caller.

    Parameters
    ----------
    proposal : Proposal
        The proposed protonation change.
    titrationSites : list of TitrationSite
        Sites indexed by ``proposal.sites``.
    pKaMap, grefMap : dict
        Parsed pKa.json / reference-energy JSON, each shaped
        ``{"residues": {resname: {atom_name | "default": value}}}``. pKa values are
        dimensionless; reference energies are in kJ/mol.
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
        If a changed site has no toggling proton, or a toggling proton lacks a pKa or
        reference energy for its residue.
    """
    pka_residues = pKaMap["residues"]
    gref_residues = grefMap["residues"]
    ln10 = math.log(10.0)

    bias = 0.0 * rtEnergy
    for site_idx, old_idx, new_idx in zip(proposal.sites, proposal.oldStates, proposal.newStates):
        if old_idx == new_idx:
            continue  # this site does not change -> no contribution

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
                    f"No pKa defined for {key}:{name}. "
                    f"simulation.setReferencePKa({key!r}, pKa, proton={name!r}) gives it one.")
            dg_ref = gref_res.get(name, gref_res.get("default"))
            if dg_ref is None:
                raise ValueError(
                    f"No reference energy defined for {key}:{name}. A table that holds one is "
                    f"passed as referenceEnergies=, or the value is set with "
                    f"simulation.setReferenceEnergy({key!r}, energy, proton={name!r}).")

            bias += nu * (ln10 * rtEnergy * (pH - pka) + dg_ref * u.kilojoule_per_mole)

    return bias


# Reference-energy schemes that are known but not yet calibrated, so no reference-energy file is
# shipped for them. Selecting one raises NotImplementedError with a clear "under construction"
# message rather than a bare missing-file error; ship its file and drop it from this set once
# calibrated (the dev calibration driver writes that file, see dev/README.md).
_UNCALIBRATED_REFERENCE_MODELS = frozenset({"charge_neutralization_K+"})


def referenceEnergyPath(referenceModel: Optional[str], forcefieldWater: str,
                          hybrid: Optional[Any] = None) -> Path:
    """
    The reference-energy file that :class:`TitrationManager` reads for these settings when no
    ``referenceEnergies`` map is passed, ``data/reference_energies/{forcefieldWater}/
    {referenceModel}.json`` next to this module: ``referenceModel`` defaults to the hybrid
    engine's model with ``hybrid``, else to ``"charge_accumulation"``.
    """
    if referenceModel is None:
        referenceModel = hybrid.referenceModel if hybrid is not None else "charge_accumulation"
    data_dir = Path(__file__).resolve().parent / "data"          # read at call time, like pKa.json
    return data_dir / "reference_energies" / forcefieldWater / f"{referenceModel}.json"


def referenceEnergyForceField(path: Path) -> Optional[str]:
    """The force field a reference-energy file declares it is calibrated for (its metadata), if any."""
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file).get("metadata", {}).get("forcefield")
    except (OSError, ValueError, AttributeError):
        return None


class TitrationManager:
    """
    Constant-pH Monte Carlo driver.

    Coordinates protonation-state sampling during CpHMD simulations: it asks the
    MoveSet for one NCMC stage's worth of proposals (every site, once), runs each as
    an NCMC move, and evaluates the thermodynamic acceptance for each.

    Attributes
    ----------
    numAttempts : int
        Non-null titration moves attempted since construction or the last :meth:`resetCounts`.
    numSwitches : int
        Those whose switch was run: every attempt without a pre-screen, the ones stage 1 let
        through with one.
    numAccepted : int
        Those accepted.
    prescreen : InherentPKaPrescreen or None
        The inherent-pKa pre-screen in force, if any.
    """

    def __init__(self, simulation: Any, moveSet: Optional[MoveSet] = None,
                 referenceModel: Optional[str] = None,
                 forcefieldWater: str = "amber10_tip3p",
                 referenceEnergies: Optional[ReferenceEnergies] = None,
                 prescreen: Optional[InherentPKaPrescreen] = None) -> None:
        """
        Initializes the TitrationManager with a given simulation context.

        Parameters
        ----------
        simulation : CpHSimulation
            The parent simulation object containing the OpenMM context, integrators,
            and topology necessary for NCMC propagation. How its moves are carried out is read
            from it: its engine (:attr:`CpHSimulation.engine
            <protonica.cphsimulation.CpHSimulation.engine>`, the NCMC engine with its velocity
            protocol for a rejection, or the hybrid engine, which needs the simulation's topology)
            and the driver the simulation made from it for its own moves.
        moveSet : MoveSet, optional
            The move set that builds each NCMC stage's sweep. Defaults to
            ``MoveSet()`` -- the two-move base: single-site moves plus proton transfers
            between neighboring sites at a 25% pair probability (``runNCMCStage`` feeds it
            the context positions). Pass a configured ``MoveSet`` to change the move base
            or its probability, e.g. ``MoveSet(pairProbability=0.0)`` for single-site
            only, or ``MoveSet(pairProbability=0.4, cutoff=0.25)``.
        referenceModel : str, optional
            Scheme selecting the reference-energy file
            ``protonica/data/reference_energies/{forcefieldWater}/{referenceModel}.json``.
            Defaults to ``"charge_accumulation"`` for the NCMC engine, which uses the uniform
            Ewald neutralizing background (the calibrated default), and to
            the hybrid engine's own ``referenceModel`` (e.g. ``"hybrid_obc1"``) for that engine, whose
            reference energies are GB charging free energies. ``"charge_neutralization_K+"``
            (explicit K+ co-ion) is under construction: it is not yet calibrated (no
            reference-energy file is shipped) and currently raises :class:`NotImplementedError`
            at construction, as does a hybrid scheme with no calibrated file.
        forcefieldWater : str, default="amber10_tip3p"
            Force-field + water-model combination naming the reference-energy folder.
        referenceEnergies : ReferenceEnergies, optional
            The table of reference energies, used instead of the file named by
            ``forcefieldWater`` / ``referenceModel``. The manager keeps a copy
            (:attr:`referenceEnergies`). For a calibration of your own, or to build a simulation
            whose reference energies are about to be fitted. (A path or a mapping is what
            :class:`~protonica.cphsimulation.CpHSimulation` makes a table of; the manager takes
            the table.)
        prescreen : InherentPKaPrescreen, optional
            Pre-screen every non-null proposal on its inherent pKa before the switch is run (the
            two-step scheme of Chen and Roux, see :mod:`protonica.prescreen`): the switch runs with
            probability ``min{1, exp(c - b_i/kT)}`` from the chemical term ``b_i`` of the change,
            a move stopped there is rejected as the engine rejects any move (the NCMC engine's
            ``rejectionVelocities``; under the hybrid engine a rejection changes nothing), and the
            acceptance of a switch that was run carries the stage-1 probability of the reverse move.
            Exact for any inherent pKa and leniency; it changes how many switches are run, which
            :attr:`numSwitches` and :attr:`prescreenRate` report, and nothing about the ensemble.
            ``None`` (the default) runs every switch.
        """
        self.simulation = simulation
        self.prescreen = prescreen
        engine = simulation.engine
        hybrid = engine if isinstance(engine, HybridGBEngine) else None
        self.moveSet = moveSet or MoveSet()

        self.protonation = simulation.protonation
        # TitrationManager is CpHSimulation's own acceptance driver, so it reads the
        # simulation's titration data directly (intentional tight coupling).
        # noinspection PyProtectedMember
        self.titrationData = simulation._titration_data

        # Build pKa map for future reference
        data_dir = Path(__file__).resolve().parent / "data"
        with open(data_dir / "pKa.json", 'r', encoding='utf-8') as file:
            self.pKaMap = json.load(file)

        # Reference deprotonation free energies (Delta G_ref), selected by force field +
        # water model (folder) and charge-neutrality scheme (file); paired 1:1 with the pKa
        # map by residue + titratable-proton name. The hybrid engine's reference energies are GB
        # charging free energies, a different quantity, so its default file is its own.
        if referenceModel is None:
            referenceModel = (hybrid.referenceModel if hybrid is not None
                               else "charge_accumulation")
        self.referenceModel = referenceModel
        self.forcefieldWater = forcefieldWater
        gref_path = referenceEnergyPath(referenceModel, forcefieldWater, hybrid)
        try:
            if referenceEnergies is not None:
                if not isinstance(referenceEnergies, ReferenceEnergies):
                    raise TypeError(f"referenceEnergies must be a ReferenceEnergies or None, got "
                                    f"{type(referenceEnergies).__name__}.")
                #: The table of reference energies in force: the manager's own copy.
                self.referenceEnergies = referenceEnergies.copy()
            else:
                self.referenceEnergies = ReferenceEnergies.load(gref_path)
        except FileNotFoundError as exc:
            if referenceModel.startswith("hybrid_"):
                raise NotImplementedError(
                    f"No reference energies are calibrated for the hybrid scheme "
                    f"{referenceModel!r} with forcefieldWater={forcefieldWater!r} (looked for "
                    f"{gref_path}). Hybrid reference energies are GB charging free energies and "
                    f"cannot be borrowed from the explicit NCMC calibration; calibrate them with "
                    f"protonica.calibration.calibrateSite on a hybrid model-compound simulation "
                    f"(see the hybrid-solvent guide), and pass the result as referenceEnergies "
                    f"or ship it as that file."
                ) from exc
            if referenceModel in _UNCALIBRATED_REFERENCE_MODELS:
                raise NotImplementedError(
                    f"The {referenceModel!r} reference-energy scheme (explicit K+ co-ion) is under "
                    f"construction and not yet calibrated, so no reference-energy file is shipped for "
                    f"it; a run would otherwise drop the reference-energy term from the acceptance "
                    f"criterion. Use the default 'charge_accumulation' scheme (see the net-charge "
                    f"treatment in the docs)."
                ) from exc
            raise FileNotFoundError(
                f"No reference-energy file for forcefieldWater={forcefieldWater!r}, "
                f"referenceModel={referenceModel!r} (looked for {gref_path})."
            ) from exc
        if hybrid is not None and referenceEnergies is None:
            # The GB salt is part of what a hybrid reference energy is, and the file name does not
            # carry it, so a file calibrated at another salt would be silently wrong.
            calibrated = self.referenceEnergies.ionicStrength
            if calibrated is not None and not math.isclose(
                    float(calibrated), hybrid.saltConcentration, abs_tol=1e-9):
                raise ValueError(
                    f"The hybrid reference energies in {gref_path} were calibrated at a GB salt of "
                    f"{calibrated} M, but this run screens at {hybrid.saltConcentration} M "
                    f"(HybridGBEngine.saltConcentration). Match the calibration, or calibrate "
                    f"for this salt and pass the result as referenceEnergies.")
        if hybrid is not None and referenceEnergies is None:
            # The carboxylate oxygens' GB radius is part of what an AS4/GL4 hybrid reference energy
            # is, and nothing else depends on it. A file without the record predates the option and
            # was calibrated at the model's standard radius.
            from .hybrid import CARBOXYLATE_RESIDUES
            titrates_carboxylates = any(site.residueName in CARBOXYLATE_RESIDUES
                                        for site in self.titrationData.titrationSites)
            calibrated = self.referenceEnergies.asDict()["metadata"].get("gb", {}).get(
                "carboxylate_radius_nm")
            wanted = hybrid.carboxylateRadius
            same = (calibrated is None and wanted is None) or (
                calibrated is not None and wanted is not None
                and math.isclose(float(calibrated), wanted, abs_tol=1e-9))
            if titrates_carboxylates and not same:
                raise ValueError(
                    f"The hybrid reference energies in {gref_path} were calibrated with the "
                    f"carboxylate-oxygen GB radius at "
                    f"{'the standard value' if calibrated is None else f'{calibrated} nm'}, but this "
                    f"run uses {'the standard value' if wanted is None else f'{wanted} nm'} "
                    f"(HybridGBEngine.carboxylateRadius), and it titrates AS4/GL4, whose "
                    f"reference energies depend on it. Match the calibration, or calibrate for "
                    f"this radius and pass the result as referenceEnergies.")
        # (The unit of the energies, kJ/mol, is the table's to refuse: ReferenceEnergies does.)

        # Label every microstate with its macrostate (channel signature) so SingleSiteMove
        # collapses representationally degenerate microstates but keeps distinct tautomers
        # (e.g. histidine HID vs HIE) as separate macrostates.
        assignMacrostates(self.titrationData.titrationSites, self.pKaMap)

        # The pre-screen's overrides must name sites and protons of this simulation. Checked once,
        # here, because a misnamed site or proton would otherwise fall back to the reference pKa
        # in silence: the chain is exact for any value, so nothing else would notice.
        if prescreen is not None:
            if not isinstance(prescreen, InherentPKaPrescreen):
                raise TypeError(
                    f"prescreen must be an InherentPKaPrescreen or None, got "
                    f"{type(prescreen).__name__}.")
            prescreen.validate(self.titrationData.titrationSites)

        # NCMC engine responsible for the physical charge-changing work protocol; it also
        # applies the rejected-move velocity protocol (momentum flip or MB reinitialization).
        # Under the hybrid engine the same machinery carries an ACCEPTED move into the explicit
        # system instead: one instantaneous segment plus the frozen-solute solvent relaxation.
        # The driver is the simulation's, the one its propagator's program was written for.
        self.ncmcMove = NCMCMove(
            context=simulation.context,
            compoundIntegrator=simulation.compoundIntegrator,
            lambdas=simulation._lambdas,
            driver=simulation._driver,
            rejectionVelocities="reverse" if hybrid is not None else engine.rejectionVelocities,
            temperature=simulation.temperature,
            rng=simulation.random,
        )

        # The move every proposal runs through: the NCMC switch itself, or the hybrid move, which
        # decides on the GB energy of the stripped solute and uses the NCMC move above only to
        # apply what it accepts.
        self.move = self.ncmcMove
        if hybrid is not None:
            if getattr(simulation, "topology", None) is None:
                raise ValueError(
                    "The hybrid engine needs the simulation's topology, to strip the solvent and "
                    "assign the GB radii.")
            platform, properties = (hybrid.platform, hybrid.platformProperties)
            if platform is None:
                platform, default_properties = defaultGBPlatform(simulation.context)
                properties = properties if properties is not None else default_properties
            gbModel = GBSoluteModel(
                simulation.system, simulation.topology, self.titrationData.titrationSites,
                hybrid, temperature=simulation.temperature,
                platform=platform, platformProperties=properties,
            )
            self.move = HybridGBMove(simulation.context, gbModel,
                                     self.titrationData.titrationSites, self.ncmcMove)

        # Move statistics: non-null proposals attempted and accepted (see acceptanceRate).
        # A low acceptance rate signals a poorly tuned NCMC protocol, so this is the primary
        # health diagnostic of a running simulation. Counters accumulate until resetCounts.
        # numSwitches counts the moves that ran their switch (every attempt without a pre-screen),
        # so numAttempts - numSwitches is the number of switches the pre-screen saved.
        self.numAttempts = 0
        self.numAccepted = 0
        self.numSwitches = 0

    # ------------------------------------------------------------------
    # Reference energies and model pKa values
    # ------------------------------------------------------------------

    def _channel(self, residue: Any, proton: Optional[str], entry: Any, what: str) -> str:
        """
        The key a setter's value goes under, after its residue and its proton were checked
        against the sites: ``"default"`` for ``proton=None``. ``entry`` is what the residue has
        of the quantity ``what`` so far, by key.
        """
        sites = [site for site in self.titrationData.titrationSites if site.referenceKey == residue]
        if not sites:
            keys = sorted({site.referenceKey for site in self.titrationData.titrationSites})
            raise ValueError(
                f"No titration site of this simulation goes by {residue!r}; its sites go by "
                f"{', '.join(keys) or 'none'}. (A residue is named by the key of its site: 'AS4', "
                f"not 'ASP'.)")
        # Every name the acceptance can ask a value for (see protonationBias).
        titratable = sorted({name for site in sites for name in _toggling_names(site)})
        if proton is None or proton == "default":
            if titratable and all(entry.get(name) is not None for name in titratable):
                raise ValueError(
                    f"Every titratable proton of {residue} ({', '.join(titratable)}) has a {what} "
                    f"of its own, so a default would serve none of them: name the proton "
                    f"(proton=).")
            return "default"
        if proton not in titratable:
            raise ValueError(
                f"{proton!r} is no titratable proton of {residue}; its titratable protons are "
                f"{', '.join(titratable) or 'none'}.")
        return proton

    def setReferenceEnergy(self, residue: str, energy: Any, proton: Optional[str] = None) -> None:
        """Set a reference energy of the table in force; see
        :meth:`CpHSimulation.setReferenceEnergy
        <protonica.cphsimulation.CpHSimulation.setReferenceEnergy>`."""
        table = self.referenceEnergies
        entry = table._residueTable()["residues"].get(residue, {})
        key = self._channel(residue, proton, entry, "reference energy")
        table.setReferenceEnergy(residue, energy, proton=None if key == "default" else key)

    def getReferencePKas(self) -> Dict[str, Dict[str, float]]:
        """The model pKa values in force, as a copy; see :meth:`CpHSimulation.getReferencePKas
        <protonica.cphsimulation.CpHSimulation.getReferencePKas>`."""
        return {residue: {key: float(value) for key, value in entry.items() if value is not None}
                for residue, entry in self.pKaMap.get("residues", {}).items()}

    def getReferencePKa(self, residue: str, proton: Optional[str] = None) -> float:
        """A model pKa in force, as the acceptance looks it up; see
        :meth:`CpHSimulation.getReferencePKa
        <protonica.cphsimulation.CpHSimulation.getReferencePKa>`."""
        residues = self.getReferencePKas()
        entry = residues.get(residue)
        if entry is None:
            raise KeyError(f"there is no pKa for residue {residue!r} (there is one for "
                           f"{', '.join(residues) or 'none'})")
        if proton is not None and proton in entry:
            return entry[proton]
        if "default" in entry:
            return entry["default"]
        if proton is None:
            raise KeyError(f"residue {residue!r} has no default pKa, only one for each of "
                           f"{', '.join(entry) or 'no proton'}: name the proton")
        raise KeyError(f"residue {residue!r} has no pKa for proton {proton!r} and no default (it "
                       f"has {', '.join(entry) or 'none'})")

    def setReferencePKa(self, residue: str, pKa: float, proton: Optional[str] = None) -> None:
        """Set a model pKa; see :meth:`CpHSimulation.setReferencePKa
        <protonica.cphsimulation.CpHSimulation.setReferencePKa>`."""
        if pKa is None:
            raise TypeError("The pKa has to be a number, not None.")
        value = checkedPH(pKa, "The pKa")
        residues = self.pKaMap.setdefault("residues", {})
        key = self._channel(residue, proton, residues.get(residue, {}), "pKa")
        entry = residues.setdefault(residue, {})
        makes = entry.get(key) is None                      # the call makes a channel
        leaves = makes and key != "default" and entry.get("default") is not None
        entry[key] = value
        if makes:
            # Which states are one macrostate follows the entries, so it is worked out again.
            assignMacrostates(self.titrationData.titrationSites, self.pKaMap)
        if leaves:
            warnings.warn(
                f"The proton {key} of {residue} had the pKa of the residue's default and has one of "
                f"its own now. The states that carry it are a macrostate of their own from here "
                f"on: which states are one form follows the entries of a residue's pKa, not the "
                f"values they hold.", UserWarning, stacklevel=3)

    # ------------------------------------------------------------------
    # Move statistics
    # ------------------------------------------------------------------

    @property
    def acceptanceRate(self) -> float:
        """
        Fraction of non-null titration moves accepted so far.

        Returns
        -------
        float
            ``numAccepted / numAttempts`` over the moves run since construction or the last
            :meth:`resetCounts`, or ``nan`` before any non-null move has been attempted. Null
            "stay" proposals are not counted -- they run no NCMC switch and no acceptance
            test -- so this is the acceptance rate of the moves that actually attempted a
            state change. With a pre-screen, :attr:`switchAcceptanceRate` gives the acceptance
            per switch actually run.
        """
        if self.numAttempts == 0:
            return float("nan")
        return self.numAccepted / self.numAttempts

    @property
    def switchAcceptanceRate(self) -> float:
        """
        Fraction of the switches actually run that were accepted.

        Returns
        -------
        float
            ``numAccepted / numSwitches`` since construction or the last :meth:`resetCounts`, or
            ``nan`` before any switch has been run. Without a pre-screen this equals
            :attr:`acceptanceRate`; with one it is the number that diagnoses the switch
            protocol, since the moves the pre-screen stops never reach the switch.
        """
        if self.numSwitches == 0:
            return float("nan")
        return self.numAccepted / self.numSwitches

    @property
    def prescreenRate(self) -> float:
        """
        Fraction of non-null titration moves stopped by the pre-screen (switch not run).

        Returns
        -------
        float
            ``1 - numSwitches / numAttempts`` since construction or the last :meth:`resetCounts`,
            ``nan`` before any non-null move; zero without a pre-screen.
        """
        if self.numAttempts == 0:
            return float("nan")
        return 1.0 - self.numSwitches / self.numAttempts

    def resetCounts(self) -> None:
        """
        Reset the accepted/attempted move counters to zero.

        Call between phases whose acceptance you want to measure separately -- e.g. after
        equilibration, before production -- since the counters otherwise accumulate across
        every :meth:`runNCMCStage` (every sweep of
        :meth:`~protonica.cphsimulation.CpHSimulation.titrate` and
        :meth:`~protonica.cphsimulation.CpHSimulation.run`).
        """
        self.numAttempts = 0
        self.numAccepted = 0
        self.numSwitches = 0

    # ------------------------------------------------------------------
    # NCMC stage: sweep every site once
    # ------------------------------------------------------------------

    def runNCMCStage(self) -> List[int]:
        """
        Run one NCMC stage: sweep every titratable site once and return the resulting
        protonation-state vector (one state index per site). It is the sweep
        :meth:`CpHSimulation.titrate <protonica.cphsimulation.CpHSimulation.titrate>` makes,
        after its checks of the pH and of the Context.

        The MoveSet produces a partition of the sites (singletons dispatched to
        SingleSiteMove, pairs to PairTransferMove) in random order, drawn like every decision of
        the sweep from the simulation's generator (:attr:`CpHSimulation.random
        <protonica.cphsimulation.CpHSimulation.random>`); each group's proposal
        is run as an independent NCMC move with its own accept/reject, so every site
        attempts a change exactly once per stage. Positions are taken once, here at the
        start of the stage, and passed to the MoveSet so it can pair spatially adjacent
        sites into proton transfers (when the move base includes them).

        Nothing is written here: a record of the protonation states is a reporter's to write,
        during the dynamics (:class:`~protonica.reporters.ProtonationReporter`).

        Notes
        -----
        During each NCMC switch the chosen selection (by default the non-water solute) is held
        FROZEN by the NCMC integrator's per-DOF mask, so only the complement relaxes; the
        selection is the engine's ``freeze`` (:class:`~protonica.ncmc.NCMCEngine`). The whole
        sweep is proposed up front, from one reading of the positions, which is sound because
        neither proposal changes underneath itself: SingleSiteMove's ``log_q`` is
        position-independent, and the neighbor pairing reads only geometry (never the protonation
        state), so with the titratable residues frozen the neighbor graph -- and thus each pair's
        formation probability -- is identical forward and reverse and cancels in the acceptance
        (PairTransferMove keeps ``log_q = 0``).

        With ``freeze=None`` nothing is pinned and that last argument lapses, so a transfer may
        no longer be proposed; :meth:`_checkProposalsAgainstFreeze` enforces it on every sweep.
        Single-site moves remain valid, because their proposal reads no geometry at all.

        Returns
        -------
        list of int
            The protonation-state index of every site after the sweep.
        """
        # noinspection PyUnresolvedReferences
        #   openmm.unit builds 'nanometer' dynamically, so static analyzers cannot resolve it;
        #   the reference is valid at runtime.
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
        """Reject a multi-site proposal when nothing is frozen during the switch.

        A proton transfer's pairing probability cancels between the forward and reverse moves
        only if the MoveSet's neighbor graph is the same at both ends of the switch, and that
        graph is built from the titrating hydrogens' positions. With ``freeze=None`` those
        hydrogens move as the charges change, so the cancellation fails and the sweep would no
        longer satisfy detailed balance.

        :class:`~protonica.cphsimulation.CpHSimulation` already refuses that combination at build
        time, but only from the move set it was handed. This check reads the proposals actually
        produced, so it also covers a ``pairProbability`` raised after construction and a
        move set of the caller's own that pairs by some other rule. Single-site proposals read no
        geometry at all and are always allowed.

        Raises
        ------
        ValueError
            If any proposal names more than one site while ``freeze`` is ``None``.
        """
        if self.simulation.engine.freeze is not None:
            return
        for proposal in proposals:
            if len(proposal.sites) > 1:
                raise ValueError(
                    f"The move set proposed a {len(proposal.sites)}-site transfer for sites "
                    f"{list(proposal.sites)}, but this simulation's engine holds nothing fixed (freeze=None), so "
                    f"the titrating hydrogens move during the switch and a transfer's pairing "
                    f"probability no longer cancels between the forward and reverse moves. Set "
                    f"pairProbability=0.0 on the move set for a pure single-site titration, or "
                    f"rebuild with an engine that has freeze='titratable', which pins only the residues "
                    f"hosting a site and so keeps the neighbor graph fixed."
                )

    def _run_proposal(self, proposal: Proposal) -> bool:
        """
        Run one group proposal as an NCMC move with its own accept/reject.

        Workflow:
        1. With a pre-screen, decide from the protonation states and the pH whether the switch
           is run at all (stage 1 of :mod:`protonica.prescreen`); a move stopped here is a
           rejection, with the rejected-move velocity protocol, and runs no switch.
        2. Snapshot the current programmatic state (for reversion).
        3. Run the move: the NCMC integrator physically alters the charges while accumulating
           work, or the hybrid move evaluates the GB energy change of the stripped solute.
        4. Evaluate the acceptance criterion, with the pre-screen's correction if there is one.
        5. On acceptance, let the move finish (the hybrid move switches the explicit charges and
           relaxes the solvent); on rejection, revert the parameters and coordinates.

        A null proposal (every site stays; :attr:`Proposal.isNull`) is a no-op stay: it
        needs no NCMC switch or acceptance test, and is skipped here. Without this guard the
        proposal would still run a pointless NCMC switch (identical endpoints, zero work) and
        then be spuriously "accepted". (``protonationBias`` skips the unchanged site, so
        ``bias = 0`` and ``log_accept = 0`` -> accept).

        Parameters
        ----------
        proposal : Proposal
            The proposal to run.

        Returns
        -------
        bool
            True if the move was accepted, False if rejected or a null stay.

        Notes
        -----
        Every non-null proposal increments :attr:`numAttempts`, every one whose switch is run
        increments :attr:`numSwitches`, and an accepted one also increments :attr:`numAccepted`,
        feeding :attr:`acceptanceRate`, :attr:`prescreenRate` and
        :attr:`switchAcceptanceRate`. Null stays are not counted (they short-circuit before
        the acceptance test).
        """
        if proposal.isNull:
            return False

        self.numAttempts += 1

        # Stage 1 of the two-step scheme, if a pre-screen is set: decide from the protonation states
        # and the pH alone whether the switch is run. A move stopped here is a rejection and gets
        # the same rejected-move velocity protocol as a move rejected after the switch. Exactness
        # does not hinge on it (the stop probability is the same at z and at its momentum reversal,
        # so leaving the velocities alone would be exact too); it keeps a stopped move
        # indistinguishable from a rejected one.
        log_correction = 0.0
        if self.prescreen is not None:
            inherent = self.prescreen.inherentBiasKT(
                proposal, self.titrationData.titrationSites, self.pKaMap,
                float(self.simulation.pH))
            log_g, log_g_rev = self.prescreen.logStage1(inherent)
            if log_g < 0.0:
                # Run the switch with probability g: stop when u >= g, i.e. ln u >= ln g (u = 0
                # passes, its logarithm being minus infinity).
                u = self.simulation.random.random()
                if u > 0.0 and math.log(u) >= log_g:
                    # The NCMC move's rejected-move protocol acts on the cached velocities; the
                    # hybrid move's rejection is a no-op and needs no state read back.
                    self.move.reject(cacheState(self.simulation.context)
                                     if self.move is self.ncmcMove else None)
                    return False
            log_correction = log_g_rev - log_g

        # Snapshot programmatic state vector to allow easy reversion
        state_vector_snapshot = self.protonation.getStateVector()

        cached_context = None
        carried_out = False
        try:
            # Execute the move: the NCMC switch (which modifies the OpenMM parameters and
            # coordinates as it goes), or the hybrid move's GB evaluation (which touches neither).
            work, cached_context = self.move.run(proposal)
            self.numSwitches += 1

            accepted = self._acceptMove(proposal, work, log_correction)

            if accepted:
                # Nothing for the NCMC switch to do, the Context is already there; the hybrid move
                # switches the explicit charges and relaxes the solvent now.
                self.move.accept(proposal, cached_context)
                carried_out = True
                self._applyProposal(proposal)
                self.numAccepted += 1
                return True

            # Move rejected: restore the original particle parameters and coordinate states
            self.protonation.setStateVector(state_vector_snapshot)
            self.move.reject(cached_context)

            return False

        except BaseException:
            # An error (a reference energy that is missing, say) or an interrupt arrived somewhere
            # between the switch and the bookkeeping, and the chain stops here. The Context must not
            # keep a switch nobody decided on: a state or a checkpoint saved on the way out would
            # restore it as the protonation state.
            if carried_out:
                # The move was accepted and the Context holds the acceptance already (the new states
                # and, for the hybrid move, the solvent relaxed around them): finish the bookkeeping.
                self._applyProposal(proposal)
            else:
                # Undecided, or rejected and not yet reverted: leave the simulation as the move
                # found it, states and coordinates.
                self.protonation.setStateVector(state_vector_snapshot)
                self.move.abandon(cached_context)
            raise

    def _acceptMove(self, proposal: Proposal, work: Any, log_correction: float = 0.0) -> bool:
        """
        Evaluate the constant-pH Monte Carlo acceptance criterion for a proposal.

        Implements the semi-grand-canonical acceptance

            P_acc = min{ 1, exp[ -beta ( Delta U
                        + sum_i nu_i ( kT ln10 (pH - pKa_ref_i) + Delta G_ref(A-,i) ) )
                        + ln q_rev - ln q_fwd + ln g_rev - ln g ] },

        where ``Delta U`` is the accumulated NCMC work, the sum (via :func:`protonationBias`)
        runs over every titratable proton whose charge toggles (``nu_i = n'_i - n_i``), and the
        proposal log-densities cancel (``log_q = 0``) for the balanced SingleSiteMove /
        PairTransferMove. The pKa term carries the experimental protonation reaction; the
        reference term ``Delta G_ref(A-,i)`` is the model-compound deprotonation free energy.

        Parameters
        ----------
        proposal : Proposal
            The proposal containing the state changes and proposal log-densities.
        work : openmm.unit.Quantity
            The accumulated dimensional nonequilibrium work from the NCMC protocol.
        log_correction : float, default=0.0
            ``ln g_rev - ln g`` of a pre-screened move (see :mod:`protonica.prescreen`): the
            stage-1 log-probability of the reverse move minus that of the move itself, which makes
            the two stages together satisfy detailed balance. Zero without a pre-screen.

        Returns
        -------
        bool
            True if accepted (deterministically or stochastically), False otherwise.
        """
        # Thermal energy RT from the simulation's internal helper (intentional collaborator access).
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

        # Log-space acceptance probability: -beta*Delta U - beta*bias + (logQRev - logQFwd).
        log_accept = float(
            -(work / rtEnergy)
            - (bias / rtEnergy)
            + (proposal.logQRev - proposal.logQFwd)
            + log_correction
        )

        if log_accept >= 0.0:
            return True

        # Stochastic evaluation for log_accept < 0. random() can return exactly 0.0 (~2^-53);
        # math.log(0.0) would raise, but u=0 is the -log(u)=+inf limit -- unconditional acceptance.
        u = self.simulation.random.random()
        return u == 0.0 or math.log(u) < log_accept

    def _applyProposal(self, proposal: Proposal) -> None:
        """
        Updates the Python-side tracking arrays following an accepted move.

        The switch already left the site's globals at the new vertex, so the Context holds the
        new state; this advances ``currentState`` through the controller, whose idempotent
        rewrite of the same globals is harmless.

        Parameters
        ----------
        proposal : Proposal
            The accepted move containing the indices of the altered sites and states.
        """
        for site_idx, new_state_idx in zip(proposal.sites, proposal.newStates):
            self.protonation.setState(site_idx, new_state_idx, strict=False)
