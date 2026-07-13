"""
cphsimulation.py: Provides the CpHSimulation class to run constant-pH molecular
dynamics (CpHMD) simulations in OpenMM.

This software is part of the [project name] project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: Osaka University
Funding: [Include funding source here]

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

from typing import Optional
from openmm.app import Simulation
import openmm as mm
from openmm import unit as u
from .titration_data import TitrationData
from .protonation import ProtonationController
from .titration import TitrationManager
from .integrator import selectFrozenAtoms, setFrozenAtoms, NCMC_INTEGRATOR_INDEX
from .protonationbuilder import (
    bindNonbondedExceptions, seedExceptionPartition, applyStateExceptions,
)
from .io import CpHMDLogWriter


class CpHSimulation(Simulation):
    """
    Constant-pH molecular dynamics simulation class extending `openmm.app.Simulation`.

    This class wraps:
        • a standard MD simulation (via Simulation)
        • titration metadata and protonation-state bookkeeping
        • an NCMC driver for nonequilibrium protonation switching

    The `titration` attribute stores all residue-specific information
    (charges, LJ parameters, atom indices, names, …) via `TitrationData`.
    """

    def __init__(self, topology, system, compound_integrator, titration_sites, platform=None,
                 platform_properties=None, scheduler=None, freeze: Optional[str] = "solute",
                 reference_model: str = "charge_accumulation",
                 forcefield_water: str = "amber10_tip3p",
                 rejection_velocities: str = "reverse") -> None:
        """
        Construct a CpH simulation object.

        Parameters
        ----------
        topology : app.Topology
            System topology.
        system : openmm.System
            System containing forces, parameters, and constraints.
        compound_integrator : openmm.CompoundIntegrator
            Must contain **exactly two integrators**:
                index 0 → structural sampling MD
                index 1 → propagation integrator for NCMC segments
        titration_sites : list of TitrationSite
            Metadata for each titratable residue.
        platform : openmm.Platform, optional
            Compute platform (CUDA, OpenCL, CPU).
        platform_properties : dict, optional
            Platform-specific configuration.
        freeze : {"solute", "titratable", None}, default="solute"
            Which atoms are held fixed during each NCMC switch (only the complement relaxes).
            ``"solute"`` freezes every non-water atom so only the solvent water responds to
            the charge change (the strict "only water relaxes" protocol). ``"titratable"``
            freezes only the residues that host a titratable site -- the minimum that keeps
            the proposal detailed balance valid (the neighbor graph depends only on the
            titrating hydrogens being fixed) -- letting bulk protein, ions, and water relax.
            ``None`` (whole system relaxes) raises ``NotImplementedError``; see
            :func:`OpenCpH.integrator.selectFrozenAtoms`. The mask is applied to the NCMC
            integrator (index 1) only, so regular MD moves everything. Requires ``topology``;
            a topology-less context leaves nothing frozen.
        reference_model : str, default="charge_accumulation"
            Charge-neutrality scheme selecting the reference-energy (Delta G_ref) file, e.g.
            ``"charge_accumulation"`` (Ewald background) or ``"charge_neutralization_K+"``
            (explicit K+ counter-ions). Forwarded to :class:`TitrationManager`.
        forcefield_water : str, default="amber10_tip3p"
            Force-field + water-model combination naming the reference-energy folder.
        rejection_velocities : {"reverse", "reinitialize"}, default="reverse"
            Velocity protocol for a REJECTED NCMC move: ``"reverse"`` flips the momenta (the
            standard NCMC momentum flip) and ``"reinitialize"`` redraws them from the
            Maxwell-Boltzmann distribution. Forwarded to :class:`TitrationManager`.
        """
        # Locate the NonbondedForce up front: the per-state scaled 1-4 exceptions must be
        # reconstructed, and the exception partition seeded, BEFORE the Context freezes it.
        nonbonded_force = None
        for i in range(system.getNumForces()):
            f = system.getForce(i)
            if isinstance(f, mm.NonbondedForce):
                nonbonded_force = f
                break
        if nonbonded_force is None:
            raise ValueError("No NonbondedForce found in system!")

        # Reconstruct the per-state scaled 1-4 exceptions from the force's build state so the
        # 1-4 electrostatics/LJ track each residue's charge as it (de)protonates, then seed
        # the force so every switchable exception is non-excluded when the Context freezes the
        # partition (OpenMM forbids moving an exception across that partition afterwards -- a
        # carboxylate's uncharged syn/anti dummy protons would otherwise be locked off).
        # Needs the topology's bond graph to tell 1-4 pairs from 1-2/1-3 exclusions; a
        # topology-less context (synthetic test systems) or a force without such exceptions
        # leaves the states' exception lists empty and the writers untouched.
        if topology is not None:
            bindNonbondedExceptions(nonbonded_force, topology, titration_sites)
            seedExceptionPartition(nonbonded_force, titration_sites)

        super().__init__(topology, system, compound_integrator, platform, platform_properties)
        self.nonbonded_force = nonbonded_force

        # With the partition frozen (every switchable exception non-excluded), replace the
        # seeds with the actual current-state exceptions; changing values within the
        # non-excluded set is permitted.
        if topology is not None:
            applyStateExceptions(nonbonded_force, titration_sites)
            nonbonded_force.updateParametersInContext(self.context)

        # store integrator
        self.compoundIntegrator = compound_integrator

        # Search for temperature
        try:
            self.temperature = self.compoundIntegrator.getIntegrator(0).getTemperature()
        except AttributeError:
            raise RuntimeError('Molecular dynamics integrator for structural sampling must expose getTemperature().')

        # Check if propagation integrator expose temperature and if so it must be equal to the structural sampling one
        try:
            propagation_integrator_temperature = self.compoundIntegrator.getIntegrator(1).getTemperature()
        except AttributeError:  # We are expecting the integrator to be NVE when getTemperature() is missing.
            pass
        else:
            if propagation_integrator_temperature != self.temperature:
                raise ValueError(
                    "The temperature for the propagation integrator does not match the temperature for the structural sampling integrator.")

        # Freeze the chosen selection during each NCMC switch so only the complement (the
        # solvent water) relaxes. The mask lives on the NCMC integrator (index 1) alone, so
        # regular MD at index 0 still moves every atom. freeze=None raises NotImplementedError
        # (handled in selectFrozenAtoms); a topology-less context can't resolve the selection
        # so nothing is frozen there (only meaningful for synthetic test systems).
        self.freeze = freeze
        self.frozen_atoms = None
        if topology is None:
            if freeze is None:
                selectFrozenAtoms(topology, freeze)   # validate: raises NotImplementedError
        else:
            self.frozen_atoms = selectFrozenAtoms(topology, freeze, titration_sites=titration_sites)
            setFrozenAtoms(
                self.compoundIntegrator.getIntegrator(NCMC_INTEGRATOR_INDEX),
                self.frozen_atoms,
                system.getNumParticles(),
            )

        # store protonation control in a dedicated object
        self.protonation  = ProtonationController(self, titration_sites)

        # store titration metadata in a dedicated object
        self._titration_data = TitrationData(titration_sites)

        # store titration control (scheduler builds each NCMC stage's proposal sweep;
        # defaults to the two-move base -- single-site + 25% neighbor pair transfers;
        # reference_model/forcefield_water select the Delta G_ref reference-energy file)
        self.titration = TitrationManager(self, scheduler=scheduler,
                                          reference_model=reference_model,
                                          forcefield_water=forcefield_water,
                                          rejection_velocities=rejection_velocities)

        # Crash-safe protonation-state log (opt-in). None until openProtonationLog is
        # called; once open, each completed titration sweep appends one record (see
        # recordProtonationState, driven from TitrationManager.run_ncmc_stage).
        self.protonation_log: Optional[CpHMDLogWriter] = None

    @property
    def titrationSites(self):
        return self.titration.titration_data.titration_sites

    # ----------------------------------------------------------------------
    # pH handling
    # ----------------------------------------------------------------------
    def setpH(self, pH: float) -> None:
        """Set the solution pH used for acceptance bias evaluation."""
        self.pH = float(pH)

    def getpH(self) -> float:
        """Return the solution pH."""
        try:
            return self.pH
        except AttributeError:
            raise AttributeError("pH has not been set. Call setpH().")

    def _kT(self) -> u.Quantity:
        """Return the thermal energy of the system in kT units."""
        return u.BOLTZMANN_CONSTANT_kB * self.temperature

    def _RT(self) -> u.Quantity:
        """Return the thermal energy of the system in RT units."""
        return u.MOLAR_GAS_CONSTANT_R * self.temperature

    # ----------------------------------------------------------------------
    # Protonation-state logging
    # ----------------------------------------------------------------------
    def _buildLogHeader(self, system_name: str, ionic_strength_M: float) -> dict:
        """
        Assemble the :class:`~OpenCpH.io.CpHMDLogWriter` header from the titratable sites.

        One header residue is emitted per titration site, keyed by the site's topology
        residue index (as a string) and stored in site order, so the dense state vector
        returned by :meth:`ProtonationController.getStateVector` lines up with the header's
        residue order. ``chain`` and ``resSeq`` come from the OpenMM topology; a
        topology-less context (synthetic test systems) falls back to an empty chain and the
        residue index as ``resSeq``. ``possible_states`` is the full range of a site's state
        indices (e.g. ``[0, 1]`` for a carboxylate, ``[0, 1, 2]`` for histidine).

        Parameters
        ----------
        system_name : str
            Free-form label for the system, stored verbatim in the header.
        ionic_strength_M : float
            Ionic strength in molar, stored verbatim in the header (metadata only).

        Returns
        -------
        dict
            The header payload expected by :meth:`CpHMDLogWriter.create`.
        """
        topo_residues = {}
        if self.topology is not None:
            topo_residues = {res.index: res for res in self.topology.residues()}

        residues = {}
        for site in self.titrationSites:
            res = topo_residues.get(site.residue_index)
            if res is not None:
                chain = res.chain.id or str(res.chain.index)
                try:
                    res_seq = int(res.id)
                except (TypeError, ValueError):
                    res_seq = int(site.residue_index)
            else:
                chain = ""
                res_seq = int(site.residue_index)

            residues[str(site.residue_index)] = {
                "name": site.residue_name,
                "chain": str(chain),
                "resSeq": res_seq,
                "possible_states": list(range(site.getNumStates())),
            }

        return {
            "format": "CpHMD_protonation_states_v1",
            "system_name": str(system_name),
            "temperature_K": float(self.temperature.value_in_unit(u.kelvin)),
            "ionic_strength_M": float(ionic_strength_M),
            "residues": residues,
        }

    def openProtonationLog(self, path: str, *, system_name: str = "OpenCpH",
                           ionic_strength_M: float = 0.0, overwrite: bool = False,
                           sync: bool = True) -> CpHMDLogWriter:
        """
        Open a crash-safe protonation-state log and attach it to this simulation.

        Once open, every completed titration sweep appends one record (via
        :meth:`recordProtonationState`, called from
        :meth:`~OpenCpH.titration.TitrationManager.run_ncmc_stage`): a record therefore
        captures the protonation state at the end of a sweep in which every site attempted
        to titrate exactly once. Open the log only when you want that sampling recorded --
        e.g. after equilibration -- so equilibration sweeps do not pollute the log.

        Parameters
        ----------
        path : str
            Destination file path.
        system_name : str, default="OpenCpH"
            Free-form system label stored in the header.
        ionic_strength_M : float, default=0.0
            Ionic strength in molar, stored in the header as metadata.
        overwrite : bool, default=False
            Overwrite an existing file at ``path`` when ``True``; otherwise creation fails
            if the file exists (append to an existing run with
            :meth:`CpHMDLogWriter.open_existing` directly).
        sync : bool, default=True
            ``fsync`` after every appended record. Durable (survives a hard crash) but
            slower; set ``False`` for throughput when durability of the very last records is
            not critical.

        Returns
        -------
        CpHMDLogWriter
            The attached writer (also stored as :attr:`protonation_log`).
        """
        header = self._buildLogHeader(system_name, ionic_strength_M)
        self.protonation_log = CpHMDLogWriter.create(
            path, header, overwrite=overwrite, sync=sync
        )
        return self.protonation_log

    def recordProtonationState(self, states=None, *, step=None, time=None) -> None:
        """
        Append one record of the current protonation state to the attached log.

        A no-op when no log is open (:attr:`protonation_log` is ``None``), so it is always
        safe to call. The record stores the current MD step and simulation time, the current
        solution ``pH``, and the per-site protonation-state indices.

        Parameters
        ----------
        states : dict or sequence, optional
            The protonation-state indices to record. Defaults to the current state of every
            site, keyed by topology residue index (matching the header), which is robust to
            site ordering. Pass an explicit mapping/sequence only to record a state other
            than the live one.
        step : int, optional
            Value for the record's ``step`` field. Defaults to ``self.currentStep``
            (``context.getStepCount()``). This tracks structural-sampling progress only: the
            NCMC switch snapshots and restores the context step count, so its propagation --
            including that of rejected switches -- does not advance it (see
            :meth:`OpenCpH.ncmc.NCMCDriver.run`). Pass a value to override.
        time : float, optional
            Value for the record's ``time`` field, in picoseconds. Defaults to the context
            simulation time, which the NCMC switch likewise leaves untouched, so it reflects
            production-MD time only. Pass a value to override.

        Raises
        ------
        AttributeError
            If ``pH`` has not been set (via :meth:`setpH`); a protonation state is not
            meaningful in constant-pH sampling without the pH it was sampled at.
        """
        log = self.protonation_log
        if log is None:
            return

        if states is None:
            states = {
                str(site.residue_index): int(site.current_state)
                for site in self.titrationSites
            }
        if step is None:
            step = self.currentStep
        if time is None:
            time = self.context.getState().getTime().value_in_unit(u.picosecond)

        log.append(
            step=int(step),
            time=float(time),
            pH=float(self.getpH()),
            states=states,
        )

    def closeProtonationLog(self) -> None:
        """
        Flush and close the attached protonation-state log, if any.

        Idempotent: a no-op when no log is open. After closing, :attr:`protonation_log` is
        reset to ``None`` so the simulation can outlive the log (or open a fresh one).
        """
        if self.protonation_log is not None:
            self.protonation_log.close()
            self.protonation_log = None