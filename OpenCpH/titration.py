"""
titration.py

Monte Carlo driver for constant-pH molecular dynamics (CpHMD).

This module acts as the central orchestrator for protonation-state sampling. Each
NCMC stage is a sweep produced by the Scheduler -- one proposal per titratable site,
covering every site once -- and each proposal is run as an independent NCMC move
(NCMCMove) with a rigorous nonequilibrium Metropolis-Hastings accept/reject.
"""
import json
import math
import random
from pathlib import Path
from typing import Any, List
from openmm import unit as u
from .titration_data import TitrationSite
from .ncmc import NCMCMove
from .moves import Scheduler, Proposal


class TitrationManager:
    """
    Constant-pH Monte Carlo driver.

    Coordinates protonation-state sampling during CpHMD simulations: it asks the
    Scheduler for one NCMC stage's worth of proposals (every site, once), runs each as
    an NCMC move, and evaluates the thermodynamic acceptance for each.
    """

    def __init__(self, simulation: Any, scheduler: Scheduler = None) -> None:
        """
        Initializes the TitrationManager with a given simulation context.

        Parameters
        ----------
        simulation : CpHSimulation
            The parent simulation object containing the OpenMM context, integrators,
            and topology necessary for NCMC propagation.
        scheduler : Scheduler, optional
            The move scheduler that builds each NCMC stage's sweep. Defaults to
            ``Scheduler()`` -- the two-move base: single-site moves plus proton transfers
            between neighboring sites at a 25% pair probability (``run_ncmc_stage`` feeds it
            the context positions). Pass a configured ``Scheduler`` to change the move base
            or its probability, e.g. ``Scheduler(pair_probability=0.0)`` for single-site
            only, or ``Scheduler(pair_probability=0.4, cutoff_nm=0.25)``.
        """
        self.simulation = simulation
        self.scheduler = scheduler or Scheduler()

        self.protonation = simulation.protonation
        self.titration_data = simulation._titration_data

        # Build pKa map for future reference   TODO: Make this BETTER later
        pka_json_path = Path(__file__).resolve().parent.parent / "data" / "pKa.json"
        with open(pka_json_path, 'r', encoding='utf-8') as file:
            self.pka_map = json.load(file)

        # NCMC engine responsible for the physical charge-changing work protocol
        self.ncmc_move = NCMCMove(
            context=simulation.context,
            compound_integrator=simulation.compoundIntegrator,
            nonbonded_force=simulation.nonbonded_force,
        )

    # ------------------------------------------------------------------
    # NCMC stage: sweep every site once
    # ------------------------------------------------------------------

    def run_ncmc_stage(self) -> List[int]:
        """
        Run one NCMC stage: sweep every titratable site once and return the resulting
        protonation-state vector (one state index per site), which the IO layer records.

        The Scheduler produces a partition of the sites (singletons dispatched to
        SingleSiteMove, pairs to PairTransferMove) in random order; each group's proposal
        is run as an independent NCMC move with its own accept/reject, so every site
        attempts a change exactly once per stage. Positions are taken once, here at the
        start of the stage, and passed to the Scheduler so it can pair spatially adjacent
        sites into proton transfers (when the move base includes them).

        Notes
        -----
        In the intended physical protocol the non-water solute is FROZEN for the whole
        stage (only water relaxes during each NCMC switch); implementing that freeze is
        the remaining NCMC-physics step. It does not affect the proposal detailed balance:
        SingleSiteMove's ``log_q`` is position-independent, and the neighbor pairing reads
        only geometry (not the protonation state), so with the solute frozen the neighbor
        graph -- and thus each pair's formation probability -- is identical forward and
        reverse and cancels in the acceptance (PairTransferMove keeps ``log_q = 0``).

        Returns
        -------
        list of int
            The protonation-state index of every site after the sweep.
        """
        positions = (
            self.simulation.context.getState(getPositions=True)
            .getPositions(asNumpy=True)
            .value_in_unit(u.nanometer)
        )
        proposals = self.scheduler.propose_sweep(self.titration_data, positions=positions)
        for proposal in proposals:
            self._run_proposal(proposal)
        return self.protonation.getStateVector()

    def _run_proposal(self, proposal: Proposal) -> bool:
        """
        Run one group proposal as an NCMC move with its own accept/reject.

        Workflow:
        1. Snapshot the current programmatic state (for reversion).
        2. Run the NCMC integrator to physically alter charges while accumulating work.
        3. Evaluate the acceptance criterion.
        4. Revert the parameters and coordinates if rejected.

        A null proposal (every site stays; :attr:`Proposal.is_null`) is a no-op stay: it
        needs no NCMC switch or acceptance test, and is skipped here -- without this
        guard ``_acceptMove`` raises, finding no charge-toggling proton.

        Parameters
        ----------
        proposal : Proposal
            The proposal to run.

        Returns
        -------
        bool
            True if the move was accepted, False if rejected or a null stay.
        """
        if proposal.is_null:
            return False

        # Snapshot programmatic state vector to allow easy reversion
        state_vector_snapshot = self.protonation.getStateVector()

        # Execute NCMC protocol (modifies OpenMM parameters internally)
        work, cached_context = self.ncmc_move.run(proposal, self.titration_data)

        accepted = self._acceptMove(proposal, work)

        if accepted:
            self._applyProposal(proposal)
            return True

        # Move rejected: restore the original particle parameters and coordinate states
        self.protonation.setStateVector(state_vector_snapshot)
        self.ncmc_move.reject(cached_context)

        return False

    def _acceptMove(self, proposal: Proposal, work: float) -> bool:
        """
        Evaluates the Metropolis-Hastings criterion for the proposed move.

        The acceptance probability P_acc is calculated as:
        P_acc = min(1, exp( -W_NCMC/RT - ΔG_pH/RT + ln(q_rev) - ln(q_fwd) ))

        Where:
        - W_NCMC is the accumulated nonequilibrium work from the integrator.
        - ΔG_pH is the thermodynamic bias applied by the solution pH.
        - q_rev / q_fwd are the reverse/forward proposal densities (equal, hence
          cancelling, for the balanced SingleSiteMove).

        Parameters
        ----------
        proposal : Proposal
            The proposal containing state changes and proposal probabilities.
        work : float
            The accumulated dimensional nonequilibrium work from the NCMC protocol.

        Returns
        -------
        bool
            True if accepted (either deterministically or stochastically), False otherwise.
        """
        # Thermal energy RT (in compatible OpenMM units)
        rt_energy = self.simulation._RT()
        current_ph = float(self.simulation.getpH())

        delta_g_ph = 0.0 * rt_energy

        # Calculate the chemical work (ΔG_pH) for all participating sites
        for site_idx, old_idx, new_idx in zip(
                proposal.sites,
                proposal.old_states,
                proposal.new_states
        ):
            site: TitrationSite = self.titration_data.titration_sites[site_idx]

            old_state = site.protonation_states[old_idx]
            new_state = site.protonation_states[new_idx]

            delta_n = float((new_state.proton_count or 0) - (old_state.proton_count or 0))

            # Fetch target atom from old_state and new_state: the atom whose
            # charge switches between zero and nonzero identifies the proton
            # that was added/removed by this move.
            old_charges = {atom.name: atom.nonbonded_params.charge for atom in old_state.atoms}
            new_charges = {atom.name: atom.nonbonded_params.charge for atom in new_state.atoms}
            target_atom = next(
                (name for name in old_charges.keys() & new_charges.keys()
                 if (old_charges[name] == 0) != (new_charges[name] == 0)),
                None
            )
            if target_atom is None:
                raise ValueError("Unable to determine titratable proton")
            # Fetch reference pKa from pKa_map
            res = self.pka_map["residues"].get(site.residue_name, {})  # Empty dict here to make the next .get call valid

            pka = res.get(target_atom, res.get("default"))

            if pka is None:
                raise ValueError("No pKa value found. Check definition")

            # ΔG_pH = ln(10) * RT * (pH - pKa) * Δn
            delta_g_ph += math.log(10.0) * rt_energy * (current_ph - pka) * delta_n

        # Convert accumulated energies to unitless values for exponentiation
        work_dimless = float(work / rt_energy)
        delta_g_dimless = float(delta_g_ph / rt_energy)

        # Log-space acceptance probability computation
        log_accept = (
            -work_dimless
            - delta_g_dimless
            + (proposal.log_q_rev - proposal.log_q_fwd)
        )

        if log_accept >= 0.0:
            return True

        # Stochastic evaluation for values < 0.0
        return math.log(random.random()) < log_accept

    def _applyProposal(self, proposal: Proposal) -> None:
        """
        Updates the Python-side tracking arrays following an accepted move.

        Note: The NCMC execution already pushes the updated nonbonded parameters
        (charges, sigma, epsilon) to the GPU Context. This method strictly synchronizes
        the Python bookkeeping variables.

        Parameters
        ----------
        proposal : Proposal
            The accepted move containing the indices of the altered sites and states.
        """
        for site_idx, new_state_idx in zip(proposal.sites, proposal.new_states):
            # strict=False avoids a redundant updateParametersInContext call
            self.protonation.setState(site_idx, new_state_idx, strict=False)
