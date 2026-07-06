"""
titration.py

Monte Carlo driver for constant-pH molecular dynamics (CpHMD).

This module acts as the central orchestrator for protonation state sampling.
It couples the proposal generation (MoveKernel) with the physical state
transitions (NCMCMove), evaluating the rigorous nonequilibrium Metropolis-Hastings
acceptance criterion to maintain detailed balance.
"""
import json
import math
import random
from pathlib import Path
from typing import Any
from .titration_data import TitrationSite
from .ncmc import NCMCMove
from .moves import (
    MoveKernel,
    SingleSiteMove,
    TransferMove,
    SwendsenWangFlipMove,
    ClusterWireMove,
    ProposalDict
)


class TitrationManager:
    """
    Constant-pH Monte Carlo driver.

    Coordinates protonation-state sampling during CpHMD simulations by managing
    the proposal pipeline, triggering NCMC integration, and evaluating the
    subsequent thermodynamic acceptance probabilities.
    """

    def __init__(self, simulation: Any) -> None:
        """
        Initializes the TitrationManager with a given simulation context.

        Parameters
        ----------
        simulation : CpHSimulation
            The parent simulation object containing the OpenMM context, integrators,
            and topology necessary for NCMC propagation.
        """
        self.simulation = simulation

        # Initialize standard moves.
        # SwendsenWangFlipMove or ClusterWireMove can be added to this list for
        # highly correlated networks.
        self.move = MoveKernel(
            moves=[SingleSiteMove()],
            weights=[1.0]
        )
        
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
    # Main MC move
    # ------------------------------------------------------------------

    def attemptMove(self) -> bool:
        """
        Attempts a single nonequilibrium candidate Monte Carlo (NCMC) move.

        Workflow:
        1. Propose a graph/state change via the MoveKernel.
        2. Snapshot the current thermodynamic and programmatic state.
        3. Run the NCMC integrator to physically alter charges while accumulating work.
        4. Evaluate the acceptance criterion.
        5. Revert the coordinates and parameters if rejected.

        Returns
        -------
        bool
            True if the proposed move was accepted, False if rejected, if the
            proposal was a null "stay" move, or if no valid proposal could be
            generated.
        """
        proposal: ProposalDict | None = self.move.propose(self.titration_data, self.simulation)

        if proposal is None:
            return False

        # A null proposal (every site stays put) is a deliberate "stay" -- e.g.
        # SingleSiteMove landing on the current microstate. It needs no NCMC switch
        # and no acceptance test; count it as a step that leaves the state unchanged.
        # (Without this guard _acceptMove raises, finding no charge-toggling proton.)
        if all(old == new for old, new in zip(proposal["old_states"], proposal["new_states"])):
            return False

        # Snapshot programmatic state vector to allow easy reversion
        state_vector_snapshot = self.protonation.getStateVector()

        # Execute NCMC protocol (modifies OpenMM parameters internally)
        work, cached_context = self.ncmc_move.run(
            proposal,
            self.titration_data
        )

        accepted = self._acceptMove(proposal, work)

        if accepted:
            self._applyProposal(proposal)
            return True

        # Move rejected: Restore the original particle parameters and coordinate states
        self.protonation.setStateVector(state_vector_snapshot)
        self.ncmc_move.reject(cached_context)

        return False

    def _acceptMove(self, proposal: ProposalDict, work: float) -> bool:
        """
        Evaluates the Metropolis-Hastings criterion for the proposed move.

        The acceptance probability P_acc is calculated as:
        P_acc = min(1, exp( -W_NCMC/RT - ΔG_pH/RT + ln(q_rev) - ln(q_fwd) ))

        Where:
        - W_NCMC is the accumulated nonequilibrium work from the integrator.
        - ΔG_pH is the thermodynamic bias applied by the solution pH.
        - q_rev / q_fwd represent the asymmetric graph formation and state-selection
          probabilities from complex proposals (e.g., Swendsen-Wang).

        Parameters
        ----------
        proposal : ProposalDict
            The dictionary containing state changes and proposal probabilities.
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
                proposal["sites"],
                proposal["old_states"],
                proposal["new_states"]
        ):
            site : TitrationSite = self.titration_data.titration_sites[site_idx]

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
            res = self.pka_map["residues"].get(site.residue_name, {}) # Empty dict here to make the next .get call valid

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
            + (proposal["log_q_rev"] - proposal["log_q_fwd"])
        )

        if log_accept >= 0.0:
            return True

        # Stochastic evaluation for values < 0.0
        return math.log(random.random()) < log_accept

    def _applyProposal(self, proposal: ProposalDict) -> None:
        """
        Updates the Python-side tracking arrays following an accepted move.

        Note: The NCMC execution already pushes the updated nonbonded parameters
        (charges, sigma, epsilon) to the GPU Context. This method strictly synchronizes
        the Python bookkeeping variables.

        Parameters
        ----------
        proposal : ProposalDict
            The accepted move containing the indices of the altered sites and states.
        """
        for site_idx, new_state_idx in zip(proposal["sites"], proposal["new_states"]):
            # strict=False avoids a redundant updateParametersInContext call
            self.protonation.setState(site_idx, new_state_idx, strict=False)