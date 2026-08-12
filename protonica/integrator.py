"""
integrator.py: Provides the CompoundIntegrator used to propagate structural sampling and
non-equilibrium candidate Monte Carlo (NCMC) dynamics for constant-pH molecular dynamics
(CpHMD) simulations in OpenMM, together with the utilities to freeze a selection of atoms
during each NCMC switch.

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

from typing import Any, Iterable, Optional, Set
from openmm import unit as u
from openmm import CompoundIntegrator, LangevinMiddleIntegrator, CustomIntegrator, Vec3


# Indices of the two integrators within a CpHMD CompoundIntegrator. They are the contract every
# such compound follows, not merely a property of the one built below: CpHSimulation accepts a
# caller's own CompoundIntegrator, so the ordering is an agreement between it, the NCMC driver,
# and the caller. Import these rather than writing the literals.

#: Index of the structural-sampling MD integrator within a CpHMD ``CompoundIntegrator``.
MD_INTEGRATOR_INDEX = 0

#: Index of the NCMC switching propagator within a CpHMD ``CompoundIntegrator``.
NCMC_INTEGRATOR_INDEX = 1

# Residue names treated as solvent water. Everything else is "solute" for the purposes of
# selectFrozenAtoms(topology, "solute"); extend if a force field uses another water name.
WATER_RESIDUE_NAMES = frozenset({
    "HOH", "WAT", "H2O", "SOL", "TIP", "TIP3", "TIP4", "TIP5",
    "SPC", "SPCE", "T3P", "T4P", "T5P", "TIP3P", "TIP4P", "TIP5P",
})


# noinspection PyUnresolvedReferences
#   openmm.unit builds its unit attributes (picoseconds, femtoseconds, ...) dynamically, so
#   static analyzers cannot resolve them; the references are valid at runtime.
def createCpHMDIntegrator(
        langevin_temperature: u.Quantity = 298.15 * u.kelvin,
        langevin_friction_coefficient: u.Quantity = 1.0 / u.picoseconds,
        langevin_stepsize: u.Quantity = 2.0 * u.femtoseconds,
        langevin_constraint_tolerance: float = 1e-5,
        vv_stepsize: u.Quantity = 2.0 * u.femtoseconds,
        vv_constraint_tolerance: float = 1e-5,
) -> CompoundIntegrator:
    """
    Construct the CompoundIntegrator used for constant-pH MD (CpHMD).

    This helper creates a two-integrator `CompoundIntegrator` that standardizes the
    simulation setup and prevents user-side indexing errors. The two integrators are:

    **Index 0 – `LangevinMiddleIntegrator`**
        - Used for equilibrium molecular dynamics between CpHMD protonation attempts.
        - Implements the LFMiddle discretization
          (J. Phys. Chem. A 2019, 123, 6056–6079).
        - Constraint tolerance can be configured.

    **Index 1 – Custom Velocity-Verlet (VV + RATTLE) Integrator**
        - Used exclusively for propagating the non-equilibrium candidate Monte Carlo
          (NCMC) switching protocol.
        - Implements symplectic velocity Verlet with RATTLE position and velocity
          constraints.
        - Carries a per-DOF ``mobile`` freeze mask (default: all mobile). Pinning atoms
          via :func:`setFrozenAtoms` holds them fixed for the whole switch so only the
          chosen complement (the solvent) relaxes; the mask lives on this integrator only,
          so regular MD at index 0 is unaffected.
        - Deliberately omits ``addUpdateContextState``, so neither a barostat nor an
          Andersen thermostat can act during a switch (see the note under
          :func:`_createNCMCPropagator`).
        - Constraint tolerance can be configured.

    Parameters
    ----------
    langevin_temperature : openmm.unit.Quantity, optional
        Target temperature of the Langevin thermostat. Default is 298.15 K.
    langevin_friction_coefficient : openmm.unit.Quantity, optional
        Friction coefficient :math:`γ` for the Langevin integrator. Default is 1/ps.
    langevin_stepsize : openmm.unit.Quantity, optional
        Time step for the Langevin integrator. Default is 2 fs.
    langevin_constraint_tolerance : float, optional
        Constraint tolerance applied to the Langevin integrator. Default is 1e-5.
    vv_stepsize : openmm.unit.Quantity, optional
        Time step for the NCMC velocity-Verlet integrator. Default is 2 fs.
    vv_constraint_tolerance : float, optional
        Constraint tolerance applied to the NCMC velocity-Verlet integrator. Default is 1e-5.

    Returns
    -------
    CompoundIntegrator
        A fully configured `CompoundIntegrator` with:
        - index 0: LFMiddle Langevin integrator
        - index 1: Velocity-Verlet (RATTLE) NCMC integrator
        Switch the active integrator using:
        ``compound.setCurrentIntegrator(0 or 1)``.

    Notes
    -----
    This function centralizes CpHMD integrator construction to ensure that:

    - the integrator ordering is always correct,
    - constraint tolerances are consistent,
    - users cannot accidentally misconfigure integrator indices,
    - NCMC propagation uses a clean, minimal, reproducible VV+RATTLE kernel,
    - the switch runs at fixed volume, with momenta of its own, even when the system
      carries a barostat or an Andersen thermostat.

    Both are perfectly welcome on a CpHMD system: they act during the structural sampling
    at index 0, and the propagator here, together with
    :func:`protonica.ncmc.suspend_barostats` and
    :func:`protonica.ncmc.suspend_thermostats`, keeps them out of every switch.

    Examples
    --------
    >>> integrator = createCpHMDIntegrator()
    >>> integrator.setCurrentIntegrator(0)   # structural-sampling MD
    >>> integrator.setCurrentIntegrator(1)   # NCMC switching propagation
    """

    # ============================================================
    # Langevin dynamics with LFMiddle discretization (index 0 -- structural MD)
    # ============================================================
    md_integrator = LangevinMiddleIntegrator(langevin_temperature, langevin_friction_coefficient, langevin_stepsize)
    md_integrator.setConstraintTolerance(langevin_constraint_tolerance)

    # ============================================================
    # NCMC switching propagator (freeze-capable Velocity Verlet + RATTLE)
    # ============================================================
    ncmc_integrator = _createNCMCPropagator(vv_stepsize, vv_constraint_tolerance)

    cphmd_compound = CompoundIntegrator()
    # addIntegrator appends, so the call order is what fixes the two indices.
    cphmd_compound.addIntegrator(md_integrator)    # index MD_INTEGRATOR_INDEX (0)
    cphmd_compound.addIntegrator(ncmc_integrator)  # index NCMC_INTEGRATOR_INDEX (1)
    return cphmd_compound


def _createNCMCPropagator(
        stepsize: u.Quantity,
        constraint_tolerance: float,
) -> CustomIntegrator:
    """
    Build the NCMC switching propagator: Velocity Verlet + RATTLE with a per-DOF freeze mask.

    A per-DOF variable ``mobile`` (default 1.0 for every DOF) multiplies both the velocity
    kicks and the position drift, so setting a particle's ``mobile`` to 0 pins it: it neither
    drifts nor accumulates velocity from the forces, while its charges may still be perturbed
    by the NCMC protocol. With the mask left at its default the integrator is a plain VV+RATTLE
    kernel, identical to the unmasked propagator. Set the mask with :func:`setFrozenAtoms`.

    Parameters
    ----------
    stepsize : openmm.unit.Quantity
        Integration time step.
    constraint_tolerance : float
        Constraint tolerance for the SHAKE/RATTLE projections.

    Returns
    -------
    CustomIntegrator
        The switching propagator, ready to be added to a ``CompoundIntegrator`` at
        :data:`NCMC_INTEGRATOR_INDEX`.

    Notes
    -----
    The program below deliberately contains no ``addUpdateContextState`` step. That step is what
    lets a Force update the Context between time steps, and it is where a Monte Carlo barostat
    attempts its volume moves and an Andersen thermostat its velocity collisions, so leaving it
    out means neither can act while this propagator runs (unlike a stock OpenMM integrator, which
    updates the context state at every step). The switch has to run at fixed volume with momenta of
    its own: a volume move would displace the atoms the ``mobile`` mask pins and add box work that
    :class:`~protonica.ncmc.NCMCDriver` does not measure, and a velocity collision would overwrite
    the momenta the mask is there to preserve and break the time-reversal that the rejected-move
    protocol undoes. Do not add the step. :func:`protonica.ncmc.suspend_barostats` and
    :func:`protonica.ncmc.suspend_thermostats` enforce the same invariants from the driver side,
    for propagators this module did not build.
    """
    integrator = CustomIntegrator(stepsize)
    integrator.setConstraintTolerance(constraint_tolerance)

    # Per-DOF freeze mask: 1 = relaxes during the switch, 0 = frozen. Default all-mobile.
    integrator.addPerDofVariable('mobile', 1.0)
    # Scratch: the unconstrained drifted positions, for the SHAKE velocity correction below.
    integrator.addPerDofVariable('x1', 0.0)

    # first half-step velocity update (mobile DOFs only)
    integrator.addComputePerDof('v', 'v + mobile*0.5*dt*f/m')

    # full-step position update (mobile DOFs only)
    integrator.addComputePerDof('x', 'x + mobile*dt*v')

    # save the pre-constraint positions, then enforce SHAKE position constraints
    integrator.addComputePerDof('x1', 'x')
    integrator.addConstrainPositions()

    # RATTLE: reconcile the velocities with the SHAKE displacement ((x - x1)/dt), then apply
    # the second half-step kick -- both for mobile DOFs only. Omitting the (x - x1)/dt term
    # (as an earlier version did) leaves constrained atoms' velocities inconsistent with the
    # position constraint, which matters here because rigid solvent water is exactly what
    # relaxes during each switch.
    integrator.addComputePerDof('v', 'v + mobile*((x - x1)/dt + 0.5*dt*f/m)')
    integrator.addConstrainVelocities()

    return integrator


# ============================================================
# Freezing: selection resolution + per-DOF mask application
# ============================================================

def selectFrozenAtoms(topology: Any, freeze: Optional[str],
                      titration_sites: Optional[Iterable[Any]] = None) -> Set[int]:
    """
    Resolve a freeze selection to the set of atom indices held fixed during the NCMC switch.

    Parameters
    ----------
    topology : openmm.app.Topology
        The system topology, used to tell solvent water from solute and to expand a
        titratable residue to its atoms.
    freeze : {"solute", "titratable", None}
        Which atoms to pin during each switch:

        * ``"solute"`` -- every non-water atom (the protein, any ligands, and ions), so
          only the solvent water responds to the charge change (the strict "only water
          relaxes" protocol).
        * ``"titratable"`` -- only the residues that host a titratable site; everything
          else, including bulk protein, ions, and water, relaxes. This is the *minimum*
          freeze that keeps the proposal detailed balance valid, since the neighbor graph
          depends only on the titrating hydrogens' positions being fixed.
        * ``None`` -- not implemented (see Raises).
    titration_sites : list of TitrationSite, optional
        Required when ``freeze == "titratable"``: their ``residue_index`` values select
        which residues to freeze. Ignored otherwise.

    Returns
    -------
    set of int
        Zero-based indices of the atoms to freeze.

    Raises
    ------
    NotImplementedError
        If ``freeze`` is ``None``. Letting the whole system relax during the switch changes
        the inter-site geometry mid-switch, which breaks the proposal detailed balance the
        frozen-solute protocol relies on: PairTransferMove's ``log_q = 0`` assumes the
        neighbor graph is identical forward and reverse. Use ``freeze="solute"`` or
        ``freeze="titratable"``.
    ValueError
        If ``freeze`` is an unknown string, ``"titratable"`` is requested without
        ``titration_sites``, or a titration site references a residue index absent from
        ``topology``.
    """
    if freeze is None:
        raise NotImplementedError(
            "freeze=None (the whole system relaxes during the NCMC switch) is not "
            "implemented. The frozen-solute protocol needs the titratable species fixed "
            "during the switch so that inter-site geometry -- and thus the proposal detailed "
            "balance -- is unchanged. Use freeze='solute' or freeze='titratable'."
        )

    if freeze == "solute":
        frozen: Set[int] = set()
        for residue in topology.residues():
            if residue.name not in WATER_RESIDUE_NAMES:
                frozen.update(atom.index for atom in residue.atoms())
        return frozen

    if freeze == "titratable":
        if titration_sites is None:
            raise ValueError("freeze='titratable' requires titration_sites to identify them.")
        residues_by_index = {residue.index: residue for residue in topology.residues()}
        frozen = set()
        for site in titration_sites:
            if site.residue_index not in residues_by_index:
                raise ValueError(
                    f"Titration site references residue index {site.residue_index}, which is not in "
                    f"the topology ({len(residues_by_index)} residues); the titration sites and the "
                    f"topology passed to selectFrozenAtoms must come from the same system."
                )
            residue = residues_by_index[site.residue_index]
            frozen.update(atom.index for atom in residue.atoms())
        return frozen

    raise ValueError(
        f"Unknown freeze selection {freeze!r}; expected 'solute', 'titratable', or None."
    )


def setFrozenAtoms(
        ncmc_integrator: CustomIntegrator,
        frozen_indices: Iterable[int],
        num_particles: int,
) -> None:
    """
    Write the per-DOF freeze mask onto an NCMC propagator from :func:`createCpHMDIntegrator`.

    Parameters
    ----------
    ncmc_integrator : openmm.CustomIntegrator
        The switching propagator, e.g.
        ``compound_integrator.getIntegrator(NCMC_INTEGRATOR_INDEX)``. It must expose the
        ``mobile`` per-DOF variable and its Context must already exist.
    frozen_indices : iterable of int
        Atom indices to pin (``mobile = 0``); every other atom relaxes (``mobile = 1``).
    num_particles : int
        Total particle count in the system (the mask has one entry per particle).
    """
    frozen = set(frozen_indices)
    mobile = [
        Vec3(0.0, 0.0, 0.0) if i in frozen else Vec3(1.0, 1.0, 1.0)
        for i in range(num_particles)
    ]
    ncmc_integrator.setPerDofVariableByName('mobile', mobile)
