"""
calibration.py: Estimate the model-compound reference deprotonation free energies
(``Delta G_ref``) that constant-pH MD needs, and validate them by titration.

Every titratable-proton term in the semi-grand acceptance carries a reference free energy
``Delta G_ref(A-,i) = G_ref(A-) - G_ref(AH)`` -- the force field's free energy of the
DEPROTONATED model compound relative to the PROTONATED one, in explicit solvent (see
``protonica/data/reference_energies``). With the correct value, the model compound titrates at its
experimental pKa (Henderson-Hasselbalch): ``Delta G_ref`` exactly cancels the force field's
intrinsic protonation free energy, so the macrostate populations are governed by pKa and pH
alone. Until calibrated these are placeholder ``0.0``.

This module implements the two halves of that calibration:

* **Estimator (B)** -- :func:`calibrateSite`, built on :func:`chargingFreeEnergyMBAR` and
  :func:`macrostateChargingFreeEnergy` (with :func:`chargingFreeEnergy` / :func:`bar` as a
  lower-level cross-check). The dummy-proton model keeps every atom in every state, so the
  transformation is a change of parameters along the SAME linear path the NCMC switch uses (the
  site's globals, :meth:`protonica.offsets.ProtonationLambdas.interpolated`, scaled 1-4 exceptions
  included): of the charges alone in amber10, and in ff19SB of the Lennard-Jones parameters and the
  bonded terms of the few atoms whose type changes as well. There is no softcore and no endpoint
  singularity. The free energy is estimated by equilibrium sampling at a ladder of lambda
  windows and the multistate Bennett acceptance ratio (:func:`mbar`); a channel represented by
  several protonated microstates (a carboxylate's four syn/anti x OD1/OD2 rotamers) is
  Boltzmann-combined into one macrostate reference energy. ``Delta G_ref`` is that charging free
  energy from the protonated to the deprotonated charge set, referenced -- for multi-proton sites
  -- to the fully protonated form (e.g. HIP->HIE gives HD1, HIP->HID gives HE2).

* **Validator + fine-tune (A)** -- :func:`titrationFraction` / :func:`refineReferenceEnergy`.
  Run constant-pH MD on the model compound at ``pH = pKa`` and confirm that it spends as long in the
  protonated as in the deprotonated form of the channel; any residual bias is removed by a single
  self-consistent update.

Scope note: the net charge changes by +-1 in every transformation, so the estimate depends on the
box that it was made in: on the size of the box, and on the number of water molecules per volume of
the whole box, which sets the potential of the water under a lattice sum. A table records the second
(:attr:`~protonica.referenceenergies.ReferenceEnergies.waterDensity`), and :func:`boxOffset` tells
from it by how many pH units a run in another box comes out too high, which
:class:`~protonica.analysis.TitrationCurves` corrects. The first is not corrected for ("Net-charge
treatment" in the documentation gives the sizes). :func:`buildSolvatedModelCompound` prepares the solvated model-compound
:class:`~protonica.cphsimulation.CpHSimulation` end-to-end (build sites -> solvate -> PME ->
minimize) on any platform, so the whole workflow is runnable on a GPU.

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

import glob
import math
import os
import time
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit as u

from ._quantities import inUnit
from .cphforcefield import CpHForceField
from .integrator import WATER_RESIDUE_NAMES, createCpHMDIntegrator
from .modeller import TITRATABLE_NAME_MAP, CpHModeller
from .moves import _macrostate_groups
from .referenceenergies import (WATER_DENSITIES, WATER_POTENTIALS, ReferenceEnergies, _methodWithoutLatticeSum, _watersOf,
                                forceFieldOf, waterModelOf)
from .titration_data import ProtonationState, TitrationSite, _toggling_protons

if TYPE_CHECKING:  # avoid a runtime import cycle; only for type hints
    from .cphsimulation import CpHSimulation


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------

@dataclass
class CalibrationProtocol:
    """
    Sampling protocol for a charging free-energy estimate and its titration validation.

    The defaults are modest starting points sized for quick smoke runs, NOT converged
    production values -- reference energies need well-equilibrated explicit-solvent sampling,
    so scale ``equilibrationSteps`` / ``productionSteps`` up (and check the reported
    uncertainty) for real calibration.

    Attributes
    ----------
    numWindows : int, default=12
        Number of lambda windows spanning the protonated (lambda=0) to deprotonated
        (lambda=1) state, evenly spaced. The path is smooth, so a dozen windows is usually
        plenty; raise if the overlap of neighboring windows is poor.
    equilibrationSteps : int, default=5000
        MD steps discarded at each window before sampling.
    productionSteps : int, default=20000
        MD steps sampled at each window; ``productionSteps // sampleInterval`` samples are
        collected, and one where that is zero.
    sampleInterval : int, default=500
        MD steps between collected samples, i.e. the decorrelation gap. 500 steps is 1 ps at the
        2 fs timestep, comfortably above the 0.2 to 0.4 ps correlation time measured for a capped
        residue in TIP3P, which is what lets ``mbarStride`` keep every sample.
    numBootstrap : int, default=200
        Bootstrap resamples for the BAR uncertainty (0 disables, returning ``nan``).
    seed : int, optional
        Seed for the bootstrap RNG, for reproducible uncertainties.
    mbarStride : int, default=1
        Samples to skip between the frames handed to MBAR. The default keeps every one, which is
        right whenever ``sampleInterval`` is set above the correlation time, since then the
        samples are already independent and striding would discard information the MD paid for.

        Independence is assumed here rather than measured, and ``sampleInterval`` is the knob that
        earns the assumption. For a capped residue in TIP3P the correlation time of the
        window-to-window energy difference is 0.2 to 0.4 ps, rising along the lambda path, so the
        default 1 ps interval sits a comfortable factor above it. The assumption is not load-bearing
        either way: if it fails, the block bootstrap sees the correlation and widens the error bar,
        as long as a window is several correlation times long (a warning says where one is not).
    validationIterations : int, default=2000
        Number of titration sweeps sampled by :func:`titrationFraction`.
    validationMDSteps : int, default=250
        MD steps between titration sweeps during validation.
    """

    numWindows: int = 12
    equilibrationSteps: int = 5000
    productionSteps: int = 20000
    sampleInterval: int = 500
    numBootstrap: int = 200
    seed: Optional[int] = None
    mbarStride: int = 1
    validationIterations: int = 2000
    validationMDSteps: int = 250

    def lambdas(self) -> List[float]:
        """
        Return the evenly spaced lambda schedule from 0 (protonated) to 1 (deprotonated).

        Returns
        -------
        list of float
            ``numWindows`` values, ``0.0`` and ``1.0`` inclusive.
        """
        if self.numWindows < 2:
            raise ValueError("numWindows must be at least 2.")
        return [float(x) for x in np.linspace(0.0, 1.0, self.numWindows)]


# ---------------------------------------------------------------------------
# Model-compound preparation
# ---------------------------------------------------------------------------

def buildSolvatedModelCompound(
    source, forcefield: CpHForceField, *,
    extraForcefieldFiles: Sequence[str] = (),
    residues=None,
    termini=False,
    waterModel: str = "tip3p",
    padding: u.Quantity = 1.2 * u.nanometers,
    ionicStrength: u.Quantity = 0.0 * u.molar,
    neutralize: bool = False,
    positiveIon: str = "Na+",
    negativeIon: str = "Cl-",
    nonbondedCutoff: u.Quantity = 1.0 * u.nanometers,
    constraints=app.HBonds,
    rigidWater: bool = True,
    temperature: u.Quantity = 298.15 * u.kelvin,
    friction: u.Quantity = 1.0 / u.picoseconds,
    timestep: u.Quantity = 2.0 * u.femtoseconds,
    minimize: bool = True,
    minimizeIterations: int = 0,
    pressure: Optional[u.Quantity] = None,
    barostatInterval: int = 25,
    equilibrationSteps: int = 0,
    pinBoxAfterEquilibration: bool = False,
    moveSet=None,
    referenceEnergies: Any = None,
    platform=None,
    platformProperties=None,
    seed: Optional[int] = None,
    engine=None,
) -> "CpHSimulation":
    """
    Prepare a solvated model-compound simulation ready for :func:`calibrateSite`.

    Makes the titratable site(s) of ``source`` (e.g. a capped ACE-X-NME structure) with a
    :class:`~protonica.modeller.CpHModeller`, solvates it in an explicit-water PME box, minimizes,
    and wraps everything as a :class:`~protonica.cphsimulation.CpHSimulation` on the chosen
    platform. The sites are in the order of their residues.

    Parameters
    ----------
    source : object
        The model-compound structure; anything with ``.topology`` and ``.positions``
        (an ``openmm.app.PDBFile`` or ``Modeller``), typically a capped single residue.
    forcefield : CpHForceField
        The constant-pH force field. It must be able to parameterize the water model -- pass
        the water/ion XML(s) via ``extraForcefieldFiles`` (e.g. ``["tip3p.xml"]``) if the
        force field does not already include them (they are loaded in place).
    extraForcefieldFiles : sequence of str, optional
        Additional force-field XML files (water, ions) to load into ``forcefield`` before
        solvation.
    residues : list, optional
        The side chains to titrate, as
        :meth:`~protonica.modeller.CpHModeller.addTitratableHydrogens` takes them: ``None`` (the
        default) for every residue that titrates, or a list of residue names (``"ASP"``) and
        ``Residue`` objects of ``source.topology``; an empty list for none.
    termini : bool or list, default=False
        The chain termini to titrate, as the same method takes them: ``False`` for none, ``True``
        for every terminus the force field titrates, or a list of ``(residue, "N" or "C")`` with
        ``Residue`` objects of ``source.topology``.
    waterModel : str, default="tip3p"
        Water model passed to :meth:`~protonica.modeller.CpHModeller.addSolvent` (``"opc"`` for
        OPC, with the water's own XML among ``extraForcefieldFiles``).
    padding : openmm.unit.Quantity or float, default=1.2 nm
        Solvent padding; a bare number is in nm. Must keep the box edge above
        ``2 * nonbondedCutoff``.
    ionicStrength : openmm.unit.Quantity or float, default=0
        Added-salt ionic strength; a bare number is in mol/L.
    neutralize : bool, default=False
        Whether ``addSolvent`` adds ions for the net charge that the compound has in the first
        state of its sites; one that starts neutral, as a protonated aspartic acid does, gets none.
        The ions keep their charge when a site is titrated, so the charge of the box still changes
        by one, and the uniform background of the lattice sum takes it up with either setting. (An
        ion that takes the opposite step, the co-ion scheme, is not implemented.)
    positiveIon, negativeIon : str, default="Na+", "Cl-"
        Ion names for salt/neutralization.
    nonbondedCutoff : openmm.unit.Quantity or float, default=1.0 nm
        PME real-space cutoff; a bare number is in nm.
    constraints : object, default=openmm.app.HBonds
        Constraint specification for ``createSystem``.
    rigidWater : bool, default=True
        Whether water is rigid.
    temperature, friction, timestep : openmm.unit.Quantity
        Thermostat temperature, Langevin friction, and MD time step for the integrator. The time
        step is that of the dynamics and of the switches.
    minimize : bool, default=True
        Whether to energy-minimize after building.
    minimizeIterations : int, default=0
        ``maxIterations`` for the minimizer (``0`` = until convergence).
    pressure : openmm.unit.Quantity or float, optional
        Pressure (a bare number is in bar) for a ``MonteCarloBarostat`` added to the System before
        the Context is built. ``None`` (the default) leaves the box at the density that ``addSolvent``
        packs, which is 6 to 8 % too low in the box of a compound. For a run at 1 bar the reference
        energy of cysteine is then 4.6 kJ/mol (0.8 pKa units) too high, and that of lysine is not
        changed. Set it (1.0) to sample the lambda windows at constant pressure; the density relaxes
        in the first few picoseconds. **A reference energy calibrated at constant pressure is for
        runs at constant pressure**, and one from a box as it was packed for runs in such a box.
    barostatInterval : int, default=25
        Steps between the barostat's volume-move attempts. Ignored without ``pressure``.
    equilibrationSteps : int, default=0
        MD steps run once after minimization, before the simulation is returned, so the density
        is relaxed and every lambda window starts from the same equilibrated box. With
        ``pressure`` set this is the constant-pressure relaxation; without it, plain NVT.
    pinBoxAfterEquilibration : bool, default=False
        Sample at constant volume: once ``equilibrationSteps`` is done, the box is set to its mean
        volume over the second half of those steps and the barostat is switched off. What must match
        between a calibration and the run that uses it is the density, not the ensemble (at 1 bar
        the two free energies differ by ``p dV``, about 0.0015 kJ/mol). Give the mean some time: the
        volume of a compound's box fluctuates by 1.3 %, worth 0.9 kJ/mol for cysteine, and its mean
        over 50 ps is still off by 0.3 %, over 250 ps by 0.14 %. Ignored without ``pressure``.
    moveSet : MoveSet, optional
        The move set forwarded to :class:`~protonica.cphsimulation.CpHSimulation`. The default moves
        single sites, which is all that a compound with one site can do.
    referenceEnergies : ReferenceEnergies, str or os.PathLike, optional
        The table of reference energies, or the path of its file. Forwarded to
        :class:`~protonica.cphsimulation.CpHSimulation`, which without one finds the bundled
        table of the compound's force field, the water it was solvated in and the engine, and is
        not made where there is none. For a calibration it is a blank table,
        ``ReferenceEnergies()``, as :func:`calibrateReferenceEnergies` passes.
    platform : openmm.Platform, optional
        Compute platform (e.g. the CUDA platform) for hydrogen addition and the simulation.
    platformProperties : dict, optional
        Properties of the platform that is named. On a GPU the simulation computes in mixed precision
        unless they name another (see :class:`~protonica.cphsimulation.CpHSimulation`).
    engine : NCMCEngine or HybridGBEngine, optional
        How a titration move is carried out (see :class:`~protonica.cphsimulation.CpHSimulation`,
        to which it is forwarded): an :class:`~protonica.ncmc.NCMCEngine` with the length of the
        switch and what is held fixed during it, which only affect the validation switch and not
        the estimator's dynamics, or a :class:`~protonica.hybrid.HybridGBEngine`, with which
        :func:`calibrateSite` estimates the hybrid (GB) reference energies. ``None`` is
        ``NCMCEngine()``. Anything that is not an engine is refused before anything is built.
    seed : int, optional
        The simulation's seed (see :class:`~protonica.cphsimulation.CpHSimulation`); the starting
        velocities are drawn from it too. ``None`` draws one, kept as ``simulation.seed``. It does
        not reach the hydrogens and ions placed while the structure is built, which OpenMM's
        ``Modeller`` draws from Python's ``random`` module (``random.seed`` fixes those).

    Returns
    -------
    CpHSimulation
        A minimized, solvated model-compound simulation with velocities set, ready for
        :func:`calibrateSite` and :func:`titrationFraction`.

    Raises
    ------
    ValueError
        If the structure gets no titration site: ``residues`` and ``termini`` select nothing in it
        that titrates under the force field (a side chain the structure does not have, a terminus of
        a force field without states for termini, or a terminus that was not asked for), which is
        refused before anything is solvated. If ``pinBoxAfterEquilibration`` is set with a
        ``pressure`` and without ``equilibrationSteps``.
    TypeError
        If ``engine`` is not an engine, or ``residues`` or ``termini`` are not what
        :meth:`~protonica.modeller.CpHModeller.addTitratableHydrogens` takes.
    """
    from .cphsimulation import CpHSimulation, _checkedEngine  # local: no top-level cphsimulation cycle

    # Something that is not an engine is refused here as CpHSimulation refuses it, before the force
    # field is loaded into and the structure built.
    engine = _checkedEngine(engine)

    # Quantities or bare numbers at the door, plain numbers in the units below from here on.
    padding = inUnit(padding, "nanometer", "padding")
    nonbondedCutoff = inUnit(nonbondedCutoff, "nanometer", "nonbondedCutoff")
    ionicStrength = inUnit(ionicStrength, "molar", "ionicStrength")
    pressure = inUnit(pressure, "bar", "pressure", optional=True)
    pinned = pinBoxAfterEquilibration and pressure is not None
    if pinned and equilibrationSteps < 1:
        raise ValueError("pinBoxAfterEquilibration keeps the box at its mean volume over the equilibration, so it "
                         "needs equilibrationSteps; without them it would keep the density that addSolvent packs.")

    for xml in extraForcefieldFiles:
        forcefield.loadFile(xml)

    modeller = CpHModeller(source.topology, source.positions)
    # (in the first state of each site, for a force field whose sites have no model pKa yet as well)
    modeller.addTitratableHydrogens(forcefield, residues=residues, termini=termini, pH=None, platform=platform)
    # A model compound is built to be titrated. Without a site, calibrateReferenceEnergies would go
    # through the structure and give back nothing for it, without a word.
    if not modeller.getTitrationSites():
        raise ValueError(
            f"The model compound has no titration site: with residues={residues!r} and "
            f"termini={termini!r} nothing in the structure titrates under this force field. A side "
            f"chain titrates when its residue is one of {sorted(TITRATABLE_NAME_MAP)} and the force "
            f"field has protonation states for it, and a chain terminus only when termini= asks for it.")
    modeller.addSolvent(
        forcefield, model=waterModel, padding=padding * u.nanometers,
        ionicStrength=ionicStrength * u.molar, neutralize=neutralize,
        positiveIon=positiveIon, negativeIon=negativeIon,
    )

    system = forcefield.createSystem(
        modeller.topology, nonbondedMethod=app.PME,
        nonbondedCutoff=nonbondedCutoff * u.nanometers,
        constraints=constraints, rigidWater=rigidWater,
    )

    # The barostat has to be on the System BEFORE the Context is built, and it is added here
    # rather than left to the caller because the density it fixes is not a detail: Modeller's
    # addSolvent under-packs the box by several percent, which is worth 4.6 kJ/mol (0.8 pKa
    # units) in the Delta G_ref of cysteine. It stays out
    # of every NCMC switch -- the switching propagator omits addUpdateContextState and
    # protonica.ncmc.suspendBarostats pins the frequency to zero for the duration -- so the
    # switch remains the fixed-volume, volume-preserving map the work accounting assumes.
    #
    # Sampling the lambda windows at constant pressure rather than pinning the box afterwards is
    # deliberate. For a volume-preserving switch drawn from the isothermal-isobaric ensemble the
    # fluctuation theorem still holds exactly: conditioning on V gives
    # P_f(W|V)/P_r(-W|V) = exp[beta(W - dF(V))], the volume distributions of the two end states
    # satisfy P_A(V)/P_B(V) = exp[beta dF(V)] exp[-beta dG], and the dF(V) cancel to leave
    # P_f(W)/P_r(-W) = exp[beta(W - dG)]. What comes out is the constant-pressure free energy.
    barostat = None
    if pressure is not None:
        barostat = mm.MonteCarloBarostat(pressure * u.bar, temperature, barostatInterval)
        system.addForce(barostat)

    integrator = createCpHMDIntegrator(
        langevinTemperature=temperature,
        langevinFrictionCoefficient=friction,
        langevinStepSize=timestep,
        vvStepSize=timestep,
    )
    simulation = CpHSimulation(
        modeller.topology, system, integrator, modeller.getTitrationSites(),
        platform=platform, platformProperties=platformProperties, moveSet=moveSet,
        referenceEnergies=referenceEnergies, seed=seed, engine=engine,
    )
    simulation.context.setPositions(modeller.positions)
    if minimize:
        simulation.minimizeEnergy(maxIterations=minimizeIterations)
    simulation.context.setVelocitiesToTemperature(temperature, simulation.random.randrange(1, 2**31))
    # Relax the density ONCE here, so every lambda window starts from the same equilibrated box
    # rather than each one paying its own transient.
    if pinned:
        _equilibrateAndPin(simulation, barostat, equilibrationSteps)
    elif equilibrationSteps:
        simulation.step(equilibrationSteps)
    return simulation


def _equilibrateAndPin(simulation: "CpHSimulation", barostat: mm.MonteCarloBarostat, steps: int) -> None:
    """
    Run ``steps`` of dynamics at constant pressure, set the box to its mean volume over the second
    half of them, and switch the ``barostat`` off.

    The volume at the last step would not do: it is one draw from a distribution that is 1.3 % wide
    in the box of a compound. The box is scaled as the barostat scales it, with every molecule moved
    as a whole.
    """
    context = simulation.context
    simulation.step(steps - steps // 2)
    left, volumes = steps // 2, []
    while left > 0 or not volumes:
        chunk = min(left, max(1, barostat.getFrequency()))
        simulation.step(chunk)
        left -= chunk
        volumes.append(context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3))
    state = context.getState(getPositions=True)
    scale = (float(np.mean(volumes)) / volumes[-1]) ** (1.0 / 3.0)
    positions = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    for molecule in map(list, context.getMolecules()):
        positions[molecule] += (scale - 1.0) * positions[molecule].mean(axis=0)
    vectors = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    context.setPeriodicBoxVectors(*(scale * vectors * u.nanometer))
    context.setPositions(positions * u.nanometer)
    # Frequency zero takes effect on the live Context, exactly as protonica.ncmc.suspendBarostats
    # relies on.
    barostat.setFrequency(0)


# ---------------------------------------------------------------------------
# Bennett acceptance ratio (BAR)
# ---------------------------------------------------------------------------

def _fermi(x: np.ndarray) -> np.ndarray:
    """
    Numerically safe Fermi function ``1 / (1 + exp(x))`` for an array of reduced arguments.

    Parameters
    ----------
    x : numpy.ndarray
        Reduced arguments.

    Returns
    -------
    numpy.ndarray
        ``1 / (1 + exp(x))`` with the exponent clipped to avoid overflow.
    """
    return 1.0 / (1.0 + np.exp(np.clip(x, -700.0, 700.0)))


def _bar_point(workForward: np.ndarray, workReverse: np.ndarray,
               tol: float = 1e-10, maxIterations: int = 500) -> float:
    """
    Solve the Bennett acceptance-ratio equation for the reduced free-energy difference.

    Parameters
    ----------
    workForward : numpy.ndarray
        Reduced forward work ``beta (U_B - U_A)`` evaluated on samples from state A.
    workReverse : numpy.ndarray
        Reduced reverse work ``beta (U_A - U_B)`` evaluated on samples from state B.
    tol : float, default=1e-10
        Convergence tolerance on the bracketed root.
    maxIterations : int, default=500
        Maximum bisection iterations.

    Returns
    -------
    float
        The reduced free-energy difference ``beta (F_B - F_A)``. Falls back to the
        exponential-average estimate when one side has no samples; ``nan`` if neither has any, or
        if a work value is ``nan``.
    """
    n_f, n_r = len(workForward), len(workReverse)
    if n_f + n_r == 0 or np.isnan(workForward).any() or np.isnan(workReverse).any():
        return float("nan")
    if n_f == 0:
        # Only reverse work: Zwanzig from B, Delta F = ln <exp(-w_r)>.
        return _logmeanexp(-workReverse)
    if n_r == 0:
        # Only forward work: Zwanzig from A, Delta F = -ln <exp(-w_f)>.
        return -_logmeanexp(-workForward)

    m = math.log(n_f / n_r)

    def g(df: float) -> float:
        # Monotonically increasing in df: -n_r as df->-inf, +n_f as df->+inf.
        left = np.sum(_fermi(workForward - df + m))
        right = np.sum(_fermi(workReverse + df - m))
        return float(left - right)

    lo, hi = -1000.0, 1000.0
    for _ in range(maxIterations):
        mid = 0.5 * (lo + hi)
        gm = g(mid)
        if abs(gm) < tol or (hi - lo) < tol:
            break
        if gm < 0.0:
            lo = mid
        else:
            hi = mid
    mid = 0.5 * (lo + hi)
    # A legitimate adjacent-window BAR difference is a few reduced units, so a root pinned at the
    # bracket edge means the true root lies outside [-1000, 1000] and the estimate is unreliable.
    if abs(mid) > 999.0:
        warnings.warn(
            "_bar_point: BAR root pinned at the edge of the [-1000, 1000] reduced-unit bracket; the "
            "per-window free-energy difference is unexpectedly large and the estimate may be unreliable.",
            RuntimeWarning,
            stacklevel=2,
        )
    return mid


def _logmeanexp(values: np.ndarray) -> float:
    """
    Stable ``log(mean(exp(values)))`` for a 1-D array.

    Parameters
    ----------
    values : numpy.ndarray
        Reduced values.

    Returns
    -------
    float
        ``log(mean(exp(values)))``; ``-inf`` for an empty array.
    """
    if len(values) == 0:
        return float("-inf")
    vmax = float(np.max(values))
    return vmax + math.log(float(np.mean(np.exp(values - vmax))))


def bar(workForward: Sequence[float], workReverse: Sequence[float], *,
        numBootstrap: int = 0, rng: Optional[np.random.Generator] = None) -> Tuple[float, float]:
    """
    Bennett acceptance-ratio free-energy difference from bidirectional reduced work.

    Parameters
    ----------
    workForward : sequence of float
        Reduced forward work ``beta (U_B - U_A)`` on samples from state A.
    workReverse : sequence of float
        Reduced reverse work ``beta (U_A - U_B)`` on samples from state B.
    numBootstrap : int, default=0
        Bootstrap resamples for the uncertainty; ``0`` returns ``nan`` for the standard error.
    rng : numpy.random.Generator, optional
        Random generator for the bootstrap (a default is created if omitted).

    Returns
    -------
    delta_f : float
        Reduced free-energy difference ``beta (F_B - F_A)``; ``nan`` if a work value is.
    std : float
        Bootstrap standard error (in reduced units), or ``nan`` when ``numBootstrap == 0`` or no
        side has two samples. It takes the samples for independent.

    Warns
    -----
    RuntimeWarning
        If the two states hardly overlap: the samples then do not tell the free energy, and neither
        value is to be trusted.
    """
    w_f = np.asarray(workForward, dtype=float)
    w_r = np.asarray(workReverse, dtype=float)
    delta_f = _bar_point(w_f, w_r)
    if math.isnan(delta_f):
        return delta_f, float("nan")
    overlap = _workOverlap(w_f, w_r, delta_f)
    if overlap < _LOW_OVERLAP:
        # Without any overlap every value between the two sets of work solves the equation, for the
        # samples as for each of their resamples.
        warnings.warn(
            f"The two states hardly overlap ({overlap:.2g}, on a scale from 0 to 1): the work does not tell "
            f"the free energy between them, and the standard error does not show it.",
            RuntimeWarning, stacklevel=2)

    if numBootstrap <= 0 or max(len(w_f), len(w_r)) < 2:
        return delta_f, float("nan")

    if rng is None:
        rng = np.random.default_rng()
    estimates = np.empty(numBootstrap)
    for b in range(numBootstrap):
        bf = rng.choice(w_f, size=len(w_f), replace=True) if len(w_f) else w_f
        br = rng.choice(w_r, size=len(w_r), replace=True) if len(w_r) else w_r
        estimates[b] = _bar_point(bf, br)
    return delta_f, float(np.std(estimates))


def _workOverlap(workForward: np.ndarray, workReverse: np.ndarray, deltaF: float) -> float:
    """
    How far two states overlap, on the scale of :func:`mbarOverlaps`, from the reduced work between
    them and their free-energy difference.
    """
    potentials = np.array([np.concatenate([np.zeros(len(workForward)), workReverse]),
                           np.concatenate([workForward, np.zeros(len(workReverse))])])
    weights = mbarWeights(potentials, [len(workForward), len(workReverse)], np.array([0.0, deltaF]))
    return float(mbarOverlaps(weights)[0])


# ---------------------------------------------------------------------------
# Transformations: which state pair defines each proton's Delta G_ref
# ---------------------------------------------------------------------------

@dataclass
class Transformation:
    """
    One (protonated -> deprotonated) charge transformation defining a proton's ``Delta G_ref``.

    Attributes
    ----------
    key : str
        The reference-energy key this transformation calibrates: a titratable-proton name
        (e.g. ``"HD1"``) or ``"default"`` for single-pKa sites (the carboxylates, LYS, ...).
    protonatedState : int
        Index of the protonated state (lambda=0). For a named proton this is the fully
        protonated form; for ``"default"`` it is a representative protonated microstate.
    deprotonatedState : int
        Index of the deprotonated state (lambda=1) -- the protonated state with exactly this
        proton removed.
    toggling : tuple of str
        Names of the proton(s) whose charge switches between the two states.
    """

    key: str
    protonatedState: int
    deprotonatedState: int
    toggling: Tuple[str, ...]


def _proton_on(state: ProtonationState, name: str) -> bool:
    """
    Whether a named atom carries a non-zero charge (is "on") in a state.

    Parameters
    ----------
    state : ProtonationState
        The state to inspect.
    name : str
        Atom name.

    Returns
    -------
    bool
        ``True`` if the atom is present with non-zero charge.
    """
    for atom in state.atoms:
        if atom.name == name:
            return atom.nonbondedParams.charge != 0.0
    return False


def _checkKeys(site: TitrationSite, keys: Sequence[str]) -> None:
    """Refuse a ``"default"`` that does not stand for one proton of the site, whose value could be
    neither estimated nor validated: beside values by name, or for a site that loses several."""
    if "default" not in keys:
        return
    counts = [state.protonCount for state in site.protonationStates]
    named = [key for key in keys if key != "default"]
    if named or max(counts) - min(counts) > 1:
        raise ValueError(
            f"One value for all the protons of a residue ('default') is calibrated for a residue that loses "
            f"one proton; {site.residueName} "
            + (f"has values by name beside it ({', '.join(map(repr, named))})" if named else
               f"loses {max(counts) - min(counts)}")
            + ". Give each of its protons a pKa of its own (setReferencePKa(residue, value, proton=...)).")


def identifyTransformations(site: TitrationSite, keys: Sequence[str]) -> List[Transformation]:
    """
    Map each reference-energy key to the state pair whose charging free energy defines it.

    Every channel is referenced to the fully protonated form (the maximum proton-count state),
    matching the reference-energy schema. A named proton's transformation removes only that
    proton from the fully protonated state; the ``"default"`` key (single-pKa sites) uses a
    representative protonated microstate down to the fully deprotonated state.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue (of the model compound).
    keys : sequence of str
        Reference-energy keys to calibrate, from the residue's ``pKa`` / reference maps
        (e.g. ``["default"]`` or ``["HD1", "HE2"]``).

    Returns
    -------
    list of Transformation
        One transformation per key.

    Raises
    ------
    ValueError
        If a key cannot be resolved to a single-proton state pair.

    Notes
    -----
    The ``"default"`` transformation keeps only a single representative protonated microstate and
    is used for the titration validator (:func:`titrationFraction`), which counts every microstate
    of the form that each of the two states belongs to. The estimator does **not** use it for
    multi-microstate channels: :func:`calibrateSite` combines the full microstate set via
    :func:`channelEdges` and :func:`channelChargingFreeEnergy` to avoid a single-rotamer bias.
    """
    _checkKeys(site, keys)
    states = site.protonationStates
    proton_counts = [s.protonCount for s in states]
    max_pc, min_pc = max(proton_counts), min(proton_counts)
    fully_protonated = proton_counts.index(max_pc)

    transforms: List[Transformation] = []
    for key in keys:
        if key == "default":
            protonated = fully_protonated
            deprotonated = proton_counts.index(min_pc)
            toggling = tuple(name for name, _ in _toggling_protons(states[protonated], states[deprotonated]))
            if not toggling:
                raise ValueError(
                    f"No proton toggles between states {protonated} and {deprotonated} "
                    f"of residue {site.residueName}."
                )
        else:
            protonated = fully_protonated
            deprotonated = _state_with_proton_removed(site, fully_protonated, key)
            toggling = (key,)
        transforms.append(Transformation(key, protonated, deprotonated, toggling))
    return transforms


def _state_with_proton_removed(site: TitrationSite, protonatedState: int,
                               proton: str) -> int:
    """
    Find the state equal to ``protonatedState`` but with only ``proton`` switched off.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue.
    protonatedState : int
        Index of the (fully protonated) reference state.
    proton : str
        Name of the titratable proton to remove.

    Returns
    -------
    int
        Index of the state with ``proton`` off and every other titratable proton unchanged.

    Raises
    ------
    ValueError
        If no such state exists, or ``protonatedState`` does not hold the proton.
    """
    states = site.protonationStates
    titratable = set(site.getTitratableHydrogens())
    if proton not in titratable:
        raise ValueError(
            f"{proton!r} is not a titratable proton of residue {site.residueName} "
            f"(titratable: {sorted(titratable)}); cannot calibrate this channel."
        )
    if not _proton_on(states[protonatedState], proton):
        raise ValueError(
            f"The fully protonated state of residue {site.residueName} (state {protonatedState}) does not hold "
            f"{proton!r}, so there is nothing to remove: its protons are placements of one, a carboxylic "
            f"acid's say, which are one channel ('default')."
        )
    others = titratable - {proton}
    reference_on = {name: _proton_on(states[protonatedState], name) for name in others}

    for idx, state in enumerate(states):
        if _proton_on(state, proton):
            continue
        if all(_proton_on(state, name) == reference_on[name] for name in others):
            return idx
    raise ValueError(
        f"Residue {site.residueName} has no state with {proton!r} removed and the other "
        f"titratable protons unchanged; cannot reference this channel to the protonated form."
    )


def channelMicrostates(site: TitrationSite, key: str) -> Tuple[List[int], int]:
    """
    Protonated microstate indices and the shared deprotonated index for one reference channel.

    The ``"default"`` channel (carboxylates, CYS, LYS, TYR, ...) spans ALL maximum-proton-count
    microstates -- e.g. a carboxylate's four syn/anti x OD1/OD2 rotamers -- against the
    minimum-proton-count (fully deprotonated) state, so they can be Boltzmann-combined into one
    macrostate reference energy (see :func:`macrostateChargingFreeEnergy`). A site with several
    minimum-proton-count microstates (the neutral N-terminal proline's two invertomers) is refused
    here: :func:`channelEdges` and :func:`combineChannel` describe and combine such a channel. A named channel
    (e.g. histidine ``"HD1"`` / ``"HE2"``) resolves to its single ``(protonated, deprotonated)``
    pair via :func:`identifyTransformations`.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue.
    key : str
        Reference-energy key: ``"default"`` or a titratable-proton name.

    Returns
    -------
    protonatedStates : list of int
        Indices of the protonated microstates for this channel.
    deprotonatedState : int
        The shared deprotonated state index (lambda = 1 endpoint).
    """
    proton_counts = [s.protonCount for s in site.protonationStates]
    if key == "default":
        protonated = [i for i, pc in enumerate(proton_counts) if pc == max(proton_counts)]
        deprotonated = [i for i, pc in enumerate(proton_counts) if pc == min(proton_counts)]
        if len(deprotonated) > 1:
            raise NotImplementedError(
                f"{site.residueName}: the default channel's deprotonated form has {len(deprotonated)} "
                f"microstates (states {deprotonated}; the N-terminal proline's two nitrogen invertomers, "
                f"say), which this function's (protonated states, deprotonated state) form cannot hold; "
                f"use channelEdges and combineChannel. (Naming one proton's channel would calibrate a "
                f"single microstate, which is not the macrostate's reference energy.)")
        return protonated, deprotonated[0]
    transform = identifyTransformations(site, [key])[0]
    return [transform.protonatedState], transform.deprotonatedState


def channelEdges(site: TitrationSite, key: str) -> Tuple[List[Tuple[int, int]], str]:
    """
    The charging edges of one reference channel and the side its microstates sit on.

    Each edge is a ``(protonated state, deprotonated state)`` pair, one charging free energy
    (:func:`chargingFreeEnergyMBAR`). A channel whose protonated form has several microstates
    against one deprotonated state (a carboxylic acid's four placements) sits on the
    ``"protonated"`` side, as :func:`channelMicrostates` describes it; one whose deprotonated form
    has several microstates against one protonated state -- the neutral N-terminal proline's two
    nitrogen invertomers -- on the ``"deprotonated"`` side. A single edge is ``"protonated"``.
    :func:`combineChannel` turns the edges' free energies into the channel's reference energy.

    Parameters
    ----------
    site : TitrationSite
        The titratable residue.
    key : str
        Reference-energy key: ``"default"`` or a titratable-proton name.

    Returns
    -------
    edges : list of (int, int)
        The channel's ``(protonated, deprotonated)`` state pairs.
    side : str
        ``"protonated"`` or ``"deprotonated"``: which form's microstates the edges run over.

    Raises
    ------
    NotImplementedError
        If both forms of the default channel have several microstates.
    """
    proton_counts = [s.protonCount for s in site.protonationStates]
    if key != "default":
        transform = identifyTransformations(site, [key])[0]
        return [(transform.protonatedState, transform.deprotonatedState)], "protonated"
    protonated = [i for i, pc in enumerate(proton_counts) if pc == max(proton_counts)]
    deprotonated = [i for i, pc in enumerate(proton_counts) if pc == min(proton_counts)]
    if len(protonated) > 1 and len(deprotonated) > 1:
        raise NotImplementedError(
            f"{site.residueName}: both forms of the default channel have several microstates "
            f"({protonated} and {deprotonated}); a reference energy over both is not implemented.")
    if len(deprotonated) > 1:
        return [(protonated[0], d) for d in deprotonated], "deprotonated"
    return [(p, deprotonated[0]) for p in protonated], "protonated"


def combineChannel(deltas: Sequence[float], stds: Sequence[float], temperature: float,
                    side: str = "protonated") -> Tuple[float, float, np.ndarray]:
    r"""
    A channel's reference energy from the charging free energies of its edges (:func:`channelEdges`).

    On the ``"protonated"`` side this is :func:`boltzmannCombineReferenceEnergies`. On the
    ``"deprotonated"`` side, with :math:`\Delta G_j = G(\text{deprotonated microstate } j) -
    G(\text{protonated})`, the degeneracy-free macrostate reference energy -- the same convention,
    the deprotonated form's free energy the mean over its microstates rather than the sum -- is

    .. math::  \Delta G_{\mathrm{ref}}^{\mathrm{macro}}
               = -k_BT \, \ln \Big( \tfrac{1}{N} \sum_j e^{-\Delta G_j/k_BT} \Big),

    dominated by the most stable microstate (smallest :math:`\Delta G_j`); the weights are those
    microstates' Boltzmann weights and the errors combine as there.

    Parameters
    ----------
    deltas, stds : sequence of float
        The edges' charging free energies and their standard errors (kJ/mol).
    temperature : openmm.unit.Quantity or float
        Temperature; a bare number is in K.
    side : str, default="protonated"
        The side :func:`channelEdges` reported.

    Returns
    -------
    (float, float, numpy.ndarray)
        The reference energy, its propagated error and the edges' weights.
    """
    if side == "protonated":
        return boltzmannCombineReferenceEnergies(deltas, stds, temperature)
    if side != "deprotonated":
        raise ValueError(f"side must be 'protonated' or 'deprotonated', got {side!r}")
    dg, std, weights = boltzmannCombineReferenceEnergies([-float(d) for d in deltas], stds, temperature)
    return -dg, std, weights


# ---------------------------------------------------------------------------
# Estimator (B): charging free energy along the linear-charge path
# ---------------------------------------------------------------------------

def _lambda_driver(simulation, siteIndex: int, fromState: int, toState: int):
    """
    A callable that puts one site a fraction ``lam`` along ``fromState -> toState``, plus its undo.

    Returns ``(set_lambda, restore)``. Under parameter offsets the Context evaluates
    ``base + sum(global * offset)``, so the charging path is driven by writing the site's globals
    with ``Context.setParameter``, never touching the base parameters. That is both the cheap route
    and the honest one: ``setParameter`` pushes a handful of scalars, where writing the base
    rewrote every particle of the site and pushed the whole nonbonded parameter array through
    ``updateParametersInContext`` -- once per window, per retained frame.

    :meth:`~protonica.offsets.ProtonationLambdas.interpolated` blends the two states' globals
    linearly and the parameters are affine in the globals, so the path is exactly the linear charge
    interpolation a direct base-parameter write would produce: bit-identical in double precision,
    and on a GPU differing only by that platform's own precision, to which a base write is equally
    subject.

    Every one of the site's globals is written on each call, so the site's incoming state cannot
    leak into the windows; it is saved here and handed back by ``restore``.

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation whose Context holds the globals.
    siteIndex : int
        Index of the titration site being charged.
    fromState, toState : int
        State indices at ``lam = 0`` and ``lam = 1`` respectively.

    Returns
    -------
    tuple of (callable, callable)
        ``set_lambda(lam)``, and ``restore()`` to put the site back as it was found.
    """
    lambdas = simulation._lambdas
    context = simulation.context
    saved = {name: context.getParameter(name) for name in lambdas.siteNames(siteIndex)}

    def set_lambda(lam_value: float) -> None:
        for name, value in lambdas.interpolated(siteIndex, fromState, toState, lam_value).items():
            context.setParameter(name, value)

    def restore() -> None:
        for name, value in saved.items():
            context.setParameter(name, value)

    return set_lambda, restore


def chargingFreeEnergy(simulation: "CpHSimulation", protonatedState: int,
                         deprotonatedState: int, protocol: CalibrationProtocol, *,
                         siteIndex: int = 0) -> Tuple[float, float]:
    """
    Charging free energy ``G(deprotonated) - G(protonated)`` of the model compound.

    Samples equilibrium MD at each lambda window along the linear-charge path between the two
    states (the exact path the NCMC switch drives through the site's globals, scaled 1-4
    exceptions included), evaluates the reduced energy at the neighboring windows, and
    combines adjacent-window BAR estimates. The context's charge state is snapshotted and
    restored, so the caller's protonation bookkeeping is left untouched.

    Parameters
    ----------
    simulation : CpHSimulation
        A prepared, solvated model-compound simulation with positions and velocities set. Its
        structural-MD integrator (index 0) samples each window; nothing is frozen (an
        equilibrium free energy, not an NCMC switch).
    protonatedState, deprotonatedState : int
        State indices of the site defining lambda=0 and lambda=1.
    protocol : CalibrationProtocol
        Sampling schedule.
    siteIndex : int, default=0
        Index of the titratable site (a model compound has one).

    Returns
    -------
    deltaG : float
        ``G(deprotonated) - G(protonated)`` in kJ/mol -- i.e. ``Delta G_ref`` before any
        finite-size correction.
    std : float
        BAR standard error in kJ/mol (``nan`` if the protocol disables bootstrapping).
    """
    context = simulation.context
    # noinspection PyProtectedMember
    #   TitrationManager/CpHSimulation are tightly coupled collaborators here; _RT is the
    #   thermal-energy helper (there is no public accessor).
    rt = simulation._RT().value_in_unit(u.kilojoule_per_mole)
    lambdas = protocol.lambdas()
    # The charging path is driven through the site's offset globals, so the base parameters are
    # never written and nothing has to be snapshotted or put back but the globals themselves.
    set_lambda, restore_lambdas = _lambda_driver(
        simulation, siteIndex, protonatedState, deprotonatedState)

    def reduced_potential(lam_value: float) -> float:
        set_lambda(lam_value)
        energy = context.getState(getEnergy=True).getPotentialEnergy()
        return energy.value_in_unit(u.kilojoule_per_mole) / rt

    # forward[k]: reduced (U_{k+1} - U_k) on window-k samples; backward[k]: (U_{k-1} - U_k).
    forward: List[List[float]] = [[] for _ in lambdas]
    backward: List[List[float]] = [[] for _ in lambdas]
    numSamples = max(1, protocol.productionSteps // max(1, protocol.sampleInterval))

    try:
        for k, lam in enumerate(lambdas):
            set_lambda(lam)
            if protocol.equilibrationSteps:
                simulation.step(protocol.equilibrationSteps)
            for _ in range(numSamples):
                if protocol.sampleInterval:
                    simulation.step(protocol.sampleInterval)
                u_here = reduced_potential(lam)
                if k + 1 < len(lambdas):
                    forward[k].append(reduced_potential(lambdas[k + 1]) - u_here)
                if k - 1 >= 0:
                    backward[k].append(reduced_potential(lambdas[k - 1]) - u_here)
                set_lambda(lam)  # restore this window's charges for continued sampling
    finally:
        restore_lambdas()

    rng = np.random.default_rng(protocol.seed)
    delta_f, variance = 0.0, 0.0
    for k in range(len(lambdas) - 1):
        df, std = bar(forward[k], backward[k + 1],
                      numBootstrap=protocol.numBootstrap, rng=rng)
        delta_f += df
        if not math.isnan(std):
            variance += std * std
    total_std = math.sqrt(variance) * rt if variance > 0 else float("nan")
    return delta_f * rt, total_std


# ---------------------------------------------------------------------------
# MBAR: multistate estimator + overlap diagnostic + block bootstrap
# ---------------------------------------------------------------------------

def _logsumexp_axis(a: np.ndarray, axis: int) -> np.ndarray:
    """Stable ``log(sum(exp(a)))`` along ``axis`` (an all -inf slice maps to -inf, not NaN)."""
    a_max = np.max(a, axis=axis, keepdims=True)
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True)) + a_max
    return np.squeeze(out, axis=axis)


def mbar(u_kn: np.ndarray, N_k: Sequence[int], *, fGuess: Optional[np.ndarray] = None,
         tol: float = 1e-7, maxIterations: int = 10000) -> np.ndarray:
    """
    Multistate Bennett acceptance ratio: dimensionless free energies of K states.

    Solves the MBAR self-consistent equations (Shirts & Chodera, J. Chem. Phys. 129, 124105)
    by fixed-point iteration in log space, using all samples from all states jointly -- the
    multistate generalization of :func:`bar`. For ``K == 2`` it reproduces BAR exactly.

    Parameters
    ----------
    u_kn : numpy.ndarray, shape (K, N)
        Reduced potential of each of the ``N`` pooled samples evaluated in each of the ``K``
        states (``u_kn[k, n] = beta U_k(x_n)``).
    N_k : sequence of int, length K
        Number of samples drawn from each state, ordered to match the columns of ``u_kn``
        (so ``sum(N_k) == N``). It may be 0: the free energy of such a state comes from the samples
        of the others.
    fGuess : numpy.ndarray, optional
        Initial dimensionless free energies; a good guess (e.g. a bootstrap warm start from the
        full-data solution) sharply cuts the iteration count. Defaults to zeros.
    tol : float, default=1e-7
        Convergence tolerance on the maximum free-energy change between iterations.
    maxIterations : int, default=10000
        Iteration cap.

    Returns
    -------
    numpy.ndarray, shape (K,)
        Dimensionless free energies ``f_k`` with the gauge ``f_0 = 0``.
    """
    u_kn = np.asarray(u_kn, dtype=float)
    n_states = u_kn.shape[0]
    N_k = np.asarray(N_k, dtype=float)
    # A per-sample shift cancels exactly in the MBAR ratio; subtract it for numerical range.
    u_kn = u_kn - u_kn.min(axis=0, keepdims=True)
    log_N = _logCounts(N_k)
    f = np.zeros(n_states) if fGuess is None else np.array(fGuess, dtype=float)
    f = f - f[0]
    delta = float("inf")
    for _ in range(maxIterations):
        log_denom = _logsumexp_axis(log_N + f[:, None] - u_kn, axis=0)      # (N,)
        f_new = -_logsumexp_axis(-u_kn - log_denom[None, :], axis=1)        # (K,)
        f_new -= f_new[0]
        delta = float(np.max(np.abs(f_new - f)))
        if delta < tol:
            return f_new
        f = f_new
    warnings.warn(
        f"mbar did not converge to tol={tol:g} within {maxIterations} iterations "
        f"(last max free-energy change {delta:g}); the returned estimate and any bootstrap "
        f"resamples built on it may be unreliable.",
        RuntimeWarning,
        stacklevel=2,
    )
    return f


def _logCounts(N_k: np.ndarray) -> np.ndarray:
    """``log N_k`` as a column: ``-inf`` for a state without samples, which is no part of the mixture."""
    return np.log(N_k, where=N_k > 0.0, out=np.full(len(N_k), -np.inf))[:, None]


def mbarWeights(u_kn: np.ndarray, N_k: Sequence[int], f: np.ndarray) -> np.ndarray:
    """
    MBAR sample weights ``W[k, n]`` (each state's row sums to 1 over the pooled samples).

    ``W[k, n]`` is the normalized probability that pooled sample ``n`` carries in state ``k``;
    it underlies both the overlap matrix and the effective sample size.
    """
    u_kn = np.asarray(u_kn, dtype=float)
    u_kn = u_kn - u_kn.min(axis=0, keepdims=True)
    log_N = _logCounts(np.asarray(N_k, dtype=float))
    log_denom = _logsumexp_axis(log_N + f[:, None] - u_kn, axis=0)          # (N,)
    return np.exp(f[:, None] - u_kn - log_denom[None, :])                   # (K, N)


def mbarOverlaps(weights: np.ndarray) -> np.ndarray:
    """
    Adjacent-window overlap as the cosine similarity of successive weight rows, in ``[0, 1]``.

    ``1`` means two neighboring states reweight the same configurations identically (excellent
    overlap); values near ``0`` mean their sampled ensembles are effectively disjoint -- the
    fingerprint of a lagging/hysteretic window that biases the free energy.
    """
    out = []
    for k in range(weights.shape[0] - 1):
        a, b = weights[k], weights[k + 1]
        denom = math.sqrt(float(a @ a) * float(b @ b))
        out.append(float(a @ b) / denom if denom > 0.0 else 0.0)
    return np.asarray(out)


# Below this overlap of two neighboring windows the samples do not tell the free energy between them.
_LOW_OVERLAP = 0.03
# A window of fewer blocks of correlated frames than this does not tell the error of its estimate.
_BLOCKS = 4


def _integrated_autocorr_time(series: np.ndarray) -> float:
    """Integrated autocorrelation time via the initial-positive-sequence estimator."""
    x = np.asarray(series, dtype=float)
    n = len(x)
    if n < 4:
        return 1.0
    x = x - x.mean()
    var = float(x @ x) / n
    if var <= 0.0:
        return 1.0
    tau = 1.0
    for lag in range(1, n // 2):
        c = float(x[:-lag] @ x[lag:]) / (n * var)
        if c <= 0.0:
            break
        tau += 2.0 * c
    return max(1.0, tau)


def _window_delta(samples: List[np.ndarray], k: int, n_states: int) -> np.ndarray:
    """Window ``k``'s frames as the energy DIFFERENCE to an adjacent window, ``u_j(x) - u_k(x)``.

    This, not the total reduced potential, is what the free energy depends on. ``u_k(x)`` is the
    potential of the whole solvated box, dominated by bulk water that cancels exactly in the
    difference, since the perturbation only moves charge on a handful of solute atoms. Timing the
    autocorrelation of the total therefore measures bulk solvent relaxation, which the estimate is
    independent of, and overstates the correlation time of the estimator by an order of magnitude
    (measured at ~1.7 ps against ~0.2 ps for a capped cysteine in TIP3P).

    The last window has no ``k+1``, so it looks backwards; the pair is adjacent either way.
    """
    j = k + 1 if k + 1 < n_states else k - 1
    return samples[k][:, j] - samples[k][:, k]


def _block_resample(rows: np.ndarray, blockLength: int, rng: np.random.Generator) -> np.ndarray:
    """Moving-block bootstrap of a time-ordered sample array (rows are frames)."""
    m = len(rows)
    if m == 0 or blockLength >= m:
        idx = rng.integers(0, m, size=m) if m else np.empty(0, dtype=int)
        return rows[idx]
    n_blocks = int(math.ceil(m / blockLength))
    starts = rng.integers(0, m - blockLength + 1, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + blockLength) for s in starts])[:m]
    return rows[idx]


@dataclass
class MbarChargingResult:
    """Result of :func:`chargingFreeEnergyMBAR` -- the value plus overlap/quality diagnostics."""
    deltaG: float          # kJ/mol, G(deprotonated) - G(protonated)
    std: float              # kJ/mol, block-bootstrap standard error (autocorrelation-aware); nan if not told
    overlapMin: float      # smallest adjacent-window weight overlap (0..1); low => hysteresis
    nEffMin: float        # smallest per-window effective sample size (Kish)
    framesPerWindow: int  # frames retained per window for the MBAR energy matrix
    blockLength: int          # bootstrap block length (~2x integrated autocorrelation time)
    barDeltaG: float      # sequential-BAR value on the same frames (cross-check), kJ/mol
    stride: int = 1         # samples skipped between retained frames (measured, unless overridden)
    reweightFraction: float = float("nan")   # share of run time spent cross-evaluating frames
    volumeMean: float = float("nan")     # mean box volume over retained frames, nm^3 (NPT receipt)
    volumeSD: float = float("nan")       # its standard deviation, nm^3; ~0 under NVT or a pinned box


def chargingFreeEnergyMBAR(simulation: "CpHSimulation", protonatedState: int,
                              deprotonatedState: int, protocol: CalibrationProtocol, *,
                              siteIndex: int = 0, mbarStride: Optional[int] = None,
                              uknPath: Optional[str] = None,
                              numBootstrap: Optional[int] = None,
                              progress: Optional[Callable[[int, int], None]] = None
                              ) -> MbarChargingResult:
    """
    Charging free energy ``G(deprotonated) - G(protonated)`` by MBAR over all lambda windows.

    Samples the same equilibrium-MD lambda schedule as :func:`chargingFreeEnergy`, but records
    each retained frame's reduced potential in *every* window (not just its neighbors) and
    combines them with :func:`mbar`. Reports an autocorrelation-aware **block-bootstrap** error
    and the adjacent-window **overlap** -- so a hysteretic/under-converged window (as for a
    buried net-charge change) shows up as low overlap and an honestly large uncertainty rather
    than a deceptively tight pairwise-BAR error. A sequential-BAR value on the same frames is
    returned as a cross-check.

    Parameters
    ----------
    simulation : CpHSimulation
        Prepared solvated model-compound simulation (see :func:`chargingFreeEnergy`).
    protonatedState, deprotonatedState : int
        State indices defining lambda=0 and lambda=1.
    protocol : CalibrationProtocol
        Sampling schedule (windows, equilibration/production steps, sample interval, seed).
    siteIndex : int, default=0
        Titratable-site index.
    mbarStride : int, optional
        Samples to skip between retained frames, overriding ``protocol.mbarStride``.
    uknPath : str, optional
        If given, the retained frames' reduced-potential matrix (with each frame shifted by its
        own first-column value -- MBAR, BAR, the bootstrap and any autocorrelation estimate are
        invariant to a per-frame constant, and the shift keeps the entries exactly representable
        in float32 at half the size), together with ``N_k``, the lambda schedule and the sampled
        box volumes, is written there as a compressed ``.npz``. This is what lets block lengths
        and error models be re-validated offline instead of re-running days of MD.
    numBootstrap : int, optional
        Block-bootstrap resamples for the uncertainty; defaults to ``protocol.numBootstrap``
        (``0`` disables, returning ``nan``, and so does one frame per window).
    progress : callable, optional
        Called ``progress(steps_done, total_steps)`` periodically as MD advances -- several times
        per lambda window, not just at window boundaries -- so a long window still streams a live
        heartbeat/ETA (e.g. an ``mdinfo``-style status file) during non-interactive runs.
        ``steps_done`` is cumulative integrated MD steps; ``total_steps`` the run total. Never
        affects the result.

    Returns
    -------
    MbarChargingResult
        ``deltaG`` (kJ/mol) and its diagnostics.

    Warns
    -----
    RuntimeWarning
        If two neighboring windows hardly overlap, or a window is too short for the standard error:
        fewer than four blocks of correlated frames.
    """
    context = simulation.context
    # noinspection PyProtectedMember
    rt = simulation._RT().value_in_unit(u.kilojoule_per_mole)
    lambdas = protocol.lambdas()
    n_states = len(lambdas)
    # The charging path is driven through the site's offset globals, so the base parameters are
    # never written and nothing has to be snapshotted or put back but the globals themselves.
    set_lambda, restore_lambdas = _lambda_driver(
        simulation, siteIndex, protonatedState, deprotonatedState)

    reweight_seconds = 0.0          # cost of cross-evaluating retained frames in every window
    md_seconds = 0.0                # cost of the dynamics itself

    volumes: List[float] = []               # box volume per retained frame (the NPT receipt)

    def reduced_row() -> np.ndarray:
        nonlocal reweight_seconds
        t0 = time.perf_counter()
        row = np.empty(n_states)
        for j, lam_j in enumerate(lambdas):
            set_lambda(lam_j)
            state = context.getState(getEnergy=True)
            if j == 0:                      # box vectors ride along on any State, so this is free
                a, b, c = state.getPeriodicBoxVectors().value_in_unit(u.nanometer)
                volumes.append(float(np.linalg.det(np.array([a, b, c], dtype=float))))
            row[j] = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / rt
        reweight_seconds += time.perf_counter() - t0
        return row

    numSamples = max(1, protocol.productionSteps // max(1, protocol.sampleInterval))
    stride = max(1, protocol.mbarStride if mbarStride is None else mbarStride)
    report_every = max(1, numSamples // 25)               # ~25 progress heartbeats per window
    steps_per_window = protocol.equilibrationSteps + numSamples * protocol.sampleInterval
    total_steps = n_states * steps_per_window
    steps_done = 0
    samples: List[np.ndarray] = []                       # per window: (frames, n_states)
    try:
        for lam in lambdas:
            set_lambda(lam)
            if protocol.equilibrationSteps:
                _t = time.perf_counter()
                simulation.step(protocol.equilibrationSteps)
                md_seconds += time.perf_counter() - _t
                steps_done += protocol.equilibrationSteps
                if progress is not None:
                    progress(steps_done, total_steps)    # heartbeat after this window's equilibration
            rows: List[np.ndarray] = []
            for s in range(numSamples):
                if protocol.sampleInterval:
                    _t = time.perf_counter()
                    simulation.step(protocol.sampleInterval)
                    md_seconds += time.perf_counter() - _t
                    steps_done += protocol.sampleInterval
                if s % stride == 0:
                    rows.append(reduced_row())
                    set_lambda(lam)                      # restore this window's charges
                if progress is not None and (s + 1) % report_every == 0:
                    progress(steps_done, total_steps)    # intra-window heartbeat (sub-window granularity)
            samples.append(np.asarray(rows))
            if progress is not None:
                progress(steps_done, total_steps)        # window complete
    finally:
        restore_lambdas()

    N_k = [len(r) for r in samples]
    u_kn = np.concatenate(samples, axis=0).T             # (n_states, N)
    f = mbar(u_kn, N_k)
    deltaG = float(f[-1] - f[0]) * rt

    weights = mbarWeights(u_kn, N_k, f)
    overlaps = mbarOverlaps(weights)
    overlapMin = float(np.min(overlaps)) if len(overlaps) else 1.0
    if overlapMin < _LOW_OVERLAP:
        # Without any overlap the equations are solved by zero for every window, and so is every
        # resample of the bootstrap: 0.00 +/- 0.00.
        k = int(np.argmin(overlaps))
        warnings.warn(
            f"The windows at lambda = {lambdas[k]:g} and {lambdas[k + 1]:g} hardly overlap (overlapMin "
            f"is {overlapMin:.2g}, on a scale from 0 to 1): the samples do not tell the free energy "
            f"between them, and the standard error does not show it. Take more windows "
            f"(CalibrationProtocol.numWindows).", RuntimeWarning, stacklevel=2)
    n_eff = 1.0 / np.sum(weights ** 2, axis=1)           # Kish effective size per state

    # Sequential-BAR cross-check on the retained frames.
    bar_df = 0.0
    for k in range(n_states - 1):
        fwd = samples[k][:, k + 1] - samples[k][:, k]
        rev = samples[k + 1][:, k] - samples[k + 1][:, k + 1]
        bar_df += _bar_point(np.asarray(fwd), np.asarray(rev))
    barDeltaG = bar_df * rt

    # Autocorrelation-aware block bootstrap: block length ~2x the worst IAT seen in each window's
    # perturbation energies. The adjacent-window difference alone proved blind to a slow
    # orthogonal mode of the carboxylate anti (second-numbered proton) microstates: across two
    # production calibrations, their exactly-degenerate OD1/OD2 pairs scattered ~2x wider than
    # the bootstrap error claimed while the syn pairs were calibrated (x0.87), so the end-to-end
    # difference -- the full charging perturbation, and the cheapest series with a chance of
    # projecting on such a mode -- is timed as well and the longer of the two wins per window.
    n_boot = protocol.numBootstrap if numBootstrap is None else numBootstrap
    taus = [max(_integrated_autocorr_time(_window_delta(samples, k, n_states)),
                _integrated_autocorr_time(samples[k][:, -1] - samples[k][:, 0]))
            for k in range(n_states) if len(samples[k])]
    per_window = [max(1, int(math.ceil(2.0 * t))) for t in taus]
    blockLength = max(per_window) if per_window else 1     # conservative: the worst window sets it

    if uknPath:
        # Offline re-analysis dump (see the uknPath parameter). u_kn minus its first row is the
        # same estimator input up to a per-frame constant; entries are then O(10^2), exact in
        # float32.
        np.savez_compressed(
            uknPath,
            u_kn=(u_kn - u_kn[0]).astype(np.float32),
            N_k=np.asarray(N_k, dtype=np.int64),
            lambdas=np.asarray(lambdas, dtype=np.float64),
            volumes_nm3=np.asarray(volumes, dtype=np.float32),
            rt_kJ_per_mol=np.float64(rt),
            stride=np.int64(stride), block_len=np.int64(blockLength))    # the keywords name the file's arrays
    std = float("nan")
    if n_boot and n_boot > 0 and _BLOCKS * blockLength > min(N_k):
        warnings.warn(
            f"The windows are too short for a standard error: {min(N_k)} frames in each, in blocks of "
            f"{blockLength} that may be correlated. "
            + ("The one reported is too small. " if max(N_k) > 1 else "")
            + "Take more samples (CalibrationProtocol.productionSteps).", RuntimeWarning, stacklevel=2)
    if n_boot and n_boot > 0 and max(N_k) > 1:
        rng = np.random.default_rng(protocol.seed)
        boot = np.empty(n_boot)
        for b in range(n_boot):
            resampled = [_block_resample(samples[k], blockLength, rng) for k in range(n_states)]
            u_b = np.concatenate(resampled, axis=0).T
            f_b = mbar(u_b, [len(r) for r in resampled], fGuess=f)   # warm start
            boot[b] = float(f_b[-1] - f_b[0]) * rt
        std = float(np.std(boot))

    return MbarChargingResult(
        deltaG=deltaG, std=std, overlapMin=overlapMin,
        nEffMin=float(np.min(n_eff)), framesPerWindow=int(min(N_k)) if N_k else 0,
        blockLength=blockLength, barDeltaG=barDeltaG,
        stride=int(stride),
        reweightFraction=(reweight_seconds / (reweight_seconds + md_seconds)
                           if reweight_seconds + md_seconds > 0 else float("nan")),
        volumeMean=float(np.mean(volumes)) if volumes else float("nan"),
        volumeSD=float(np.std(volumes)) if volumes else float("nan"))


# ---------------------------------------------------------------------------
# Macrostate reference energy: Boltzmann-combine degenerate microstates
# ---------------------------------------------------------------------------

def boltzmannCombineReferenceEnergies(
        deltas: Sequence[float], stds: Sequence[float], temperature: float,
) -> Tuple[float, float, np.ndarray]:
    r"""
    Combine per-microstate charging free energies into one **macrostate** reference energy.

    A titratable macrostate can be represented by several microstates that share the same
    deprotonated endpoint -- most importantly a protonated carboxylic acid (Asp/Glu), whose
    ``-COOH`` has four microstates (proton on either oxygen :math:`\times` syn/anti). The
    microstates need not be degenerate (syn and anti differ by several kJ/mol), so picking one
    representative would bias :math:`\Delta G_{\mathrm{ref}}`; they are combined as the
    **Boltzmann average** (log-mean-exp) instead.

    **Convention -- degeneracy-free reference (2026-09).** The average (``mean``), not the sum,
    is deliberate and is one half of a two-part contract with the titration move base: Protonica's
    :class:`~protonica.moves.SingleSiteMove` proposes a macrostate uniformly and then a microstate
    uniformly *within* it, reporting ``log_q = 0``. That kernel's within-target ``1/g`` factor
    divides the representational degeneracy out of the sampled macrostate populations, so the
    reference paired with it must be degeneracy-free too -- one ``dG_ref`` per experimental pKa,
    reducing to the common microstate value in the degenerate limit. Pairing that kernel with the
    Boltzmann *sum* (which carries the :math:`+k_BT\ln N` rotamer entropy) removes the entropy
    twice: every carboxylate then titrates :math:`k_BT\ln 4 = 3.44` kJ/mol (0.60 pKa) too acidic,
    which is exactly what the pH = pKa validation measured before this convention was fixed.
    The price is a bookkeeping offset for OUTSIDE comparisons: the *physical* macrostate
    deprotonation free energy (what a macrostate-resolved MBAR or Crooks measurement returns)
    equals this reference **plus** :math:`k_BT\ln N`. Per-microstate comparisons need no offset.

    With ``dG_i = G(deprotonated) - G(microstate i)`` (each from
    :func:`chargingFreeEnergyMBAR`, all referenced to the *same* deprotonated state) the
    macrostate reference energy is

    .. math::  \Delta G_{\mathrm{ref}}^{\mathrm{macro}}
               = k_BT \, \ln \Big( \tfrac{1}{N} \sum_i e^{+\Delta G_{\mathrm{ref},i}/k_BT} \Big).

    The **positive** exponent and prefactor are correct (not the textbook
    :math:`-k_BT\ln\,\mathrm{mean}\, e^{-G/k_BT}`): ``dG_i`` is defined in the *deprotonation*
    direction (:math:`G_\mathrm{deprot}-G_i`) and enters the macrostate quantity with a leading
    minus, so both signs flip. In the degenerate limit (all ``dG_i = d``) it gives exactly
    :math:`d` -- no spurious :math:`k_BT\ln N` from how many microstates represent the
    macrostate -- and in general it is dominated by the most stable microstate (largest
    ``dG_i``).

    **Error propagation.** The result is a weighted log-sum-exp with
    :math:`\partial \Delta G^{\mathrm{macro}}/\partial \Delta G_i = w_i`, the Boltzmann weight
    :math:`w_i = e^{\Delta G_i/k_BT}/\sum_j e^{\Delta G_j/k_BT}` (:math:`\sum_i w_i = 1`). The
    microstate estimates are independent MD runs, so their bootstrap errors are independent and
    combine as :math:`\sigma_{\mathrm{macro}}^2 = \sum_i (w_i\,\sigma_i)^2` (first-order/delta
    method -- accurate while :math:`\sigma_i \ll k_BT`, which holds here: ``sigma ~ 0.4`` vs.
    ``kT ~ 2.5`` kJ/mol; note combining equally-weighted equivalent rotamers *reduces* the error,
    e.g. two identical microstates give :math:`\sigma/\sqrt2`).

    Parameters
    ----------
    deltas : sequence of float
        Per-microstate charging free energies ``dG_i`` (kJ/mol), all referenced to the same
        deprotonated state.
    stds : sequence of float
        Their bootstrap standard errors (kJ/mol). ``nan`` in any entry propagates to a ``nan``
        macrostate error.
    temperature : openmm.unit.Quantity or float
        Temperature; a bare number is in K (uses the same ``MOLAR_GAS_CONSTANT_R`` as the sampling
        ``kT``).

    Returns
    -------
    dg_macro : float
        Macrostate reference energy (kJ/mol).
    std_macro : float
        Propagated standard error (kJ/mol), or ``nan`` if any input error is ``nan``.
    weights : numpy.ndarray
        Boltzmann weights ``w_i`` (sum to 1) -- the occupancy each microstate carries in the
        macrostate.
    """
    deltas = np.asarray(deltas, dtype=float)
    stds = np.asarray(stds, dtype=float)
    if deltas.size == 0:
        raise ValueError("boltzmannCombineReferenceEnergies needs at least one microstate.")
    kt = (u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin)
          * inUnit(temperature, "kelvin", "temperature"))
    x = deltas / kt
    shift = float(np.max(x))                                   # log-sum-exp stabilization
    log_z = shift + math.log(float(np.sum(np.exp(x - shift))))
    # log-MEAN-exp: the degeneracy-free convention (see the docstring). The physical macrostate
    # free energy is this value + kT ln N; the -ln N here is what pairs the reference with
    # SingleSiteMove's degeneracy-dividing uniform-macro/uniform-micro proposal (log_q = 0).
    dg_macro = kt * (log_z - math.log(deltas.size))
    weights = np.exp(x - log_z)                                # w_i = e^{x_i}/Z, sums to 1
    if np.any(~np.isfinite(stds)):
        std_macro = float("nan")
    else:
        std_macro = float(np.sqrt(np.sum((weights * stds) ** 2)))
    return dg_macro, std_macro, weights


@dataclass
class MacrostateReference:
    """
    A macrostate reference energy and the microstate breakdown it was combined from.

    Attributes
    ----------
    deltaG : float
        Macrostate ``Delta G_ref`` (kJ/mol) from :func:`boltzmannCombineReferenceEnergies`.
    std : float
        Propagated bootstrap standard error (kJ/mol).
    weights : list of float
        Boltzmann weight of each protonated microstate (parallel to ``microstates``).
    microstates : list of (int, MbarChargingResult)
        ``(stateIndex, per-microstate charging-FE result)`` for every combined microstate.
    """
    deltaG: float
    std: float
    weights: List[float]
    microstates: List[Tuple[int, "MbarChargingResult"]]
    #: The side the microstates are on (:func:`channelEdges`): ``"protonated"`` -- several protonated
    #: microstates against one deprotonated state -- or ``"deprotonated"``.
    side: str = "protonated"

    @property
    def overlapMin(self) -> float:
        """Worst adjacent-window overlap across the combined microstates."""
        return min((r.overlapMin for _s, r in self.microstates), default=float("nan"))

    @property
    def volumeMean(self) -> float:
        """Mean volume (nm^3) of the box over the sampling of all combined microstates."""
        return float(np.mean([r.volumeMean for _s, r in self.microstates])) if self.microstates else float("nan")

    @property
    def reweightFraction(self) -> float:
        """Largest share of run time any combined microstate spent cross-evaluating frames.

        High values mean the K-fold reweighting is competing with the dynamics; the lever is a
        larger ``sampleInterval``, which cuts frames and cost together while leaving them
        independent, rather than an ``mbarStride`` above 1, which cuts frames alone."""
        vals = [r.reweightFraction for _s, r in self.microstates
                if isinstance(r.reweightFraction, float) and math.isfinite(r.reweightFraction)]
        return max(vals) if vals else float("nan")

    @property
    def stride(self) -> int:
        """Largest stride any combined microstate settled on, i.e. the coarsest subsampling the
        measured correlation times called for."""
        return max((r.stride for _s, r in self.microstates), default=1)


def macrostateChargingFreeEnergy(
        simulation: "CpHSimulation", protonatedStates: Sequence[int], deprotonatedState: int,
        protocol: CalibrationProtocol, *, siteIndex: int = 0,
        commonEquilibrationSteps: int = 0) -> MacrostateReference:
    """
    Macrostate charging free energy: combine several protonated microstates sharing one
    deprotonated state (e.g. the four syn/anti carboxylic-acid rotamers).

    Runs :func:`chargingFreeEnergyMBAR` for each state in ``protonatedStates`` against the
    common ``deprotonatedState`` and combines them with
    :func:`boltzmannCombineReferenceEnergies` (errors propagated). With a single protonated
    state it reduces exactly to one :func:`chargingFreeEnergyMBAR` call, so callers can route
    every channel through it uniformly.

    To keep the comparison fair, all microstates start from a **common** configuration: the
    context is snapshotted once (after optional ``commonEquilibrationSteps`` of MD) and every
    microstate's sampling is reset to that snapshot -- otherwise the first microstate would
    cold-start from the built/minimized config while later ones inherit warm, relaxed ones,
    biasing the first low.

    Parameters
    ----------
    simulation : CpHSimulation
        Prepared solvated model-compound simulation.
    protonatedStates : sequence of int
        State indices of the protonated microstates to combine (all sharing
        ``deprotonatedState``).
    deprotonatedState : int
        The common deprotonated state index (lambda = 1 endpoint).
    protocol : CalibrationProtocol
        Sampling schedule handed to each microstate's :func:`chargingFreeEnergyMBAR`.
    siteIndex : int, default=0
        Titratable-site index.
    commonEquilibrationSteps : int, default=0
        MD steps run once before snapshotting the shared start (0 = snapshot the built config;
        each microstate still gets ``protocol.equilibrationSteps`` per window on top).

    Returns
    -------
    MacrostateReference
        The combined ``deltaG`` / ``std`` plus the per-microstate results and weights.
    """
    context = simulation.context
    if commonEquilibrationSteps:
        simulation.step(commonEquilibrationSteps)
    start = context.getState(getPositions=True, getVelocities=True)
    temperature = simulation.temperature

    micro: List[Tuple[int, MbarChargingResult]] = []
    for state in protonatedStates:
        context.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())   # the barostat moved it
        context.setPositions(start.getPositions())
        context.setVelocities(start.getVelocities())
        result = chargingFreeEnergyMBAR(
            simulation, state, deprotonatedState, protocol, siteIndex=siteIndex)
        micro.append((state, result))

    dg, std, weights = boltzmannCombineReferenceEnergies(
        [r.deltaG for _s, r in micro], [r.std for _s, r in micro], temperature)
    return MacrostateReference(dg, std, [float(w) for w in weights], micro)


def channelChargingFreeEnergy(
        simulation: "CpHSimulation", edges: Sequence[Tuple[int, int]], side: str,
        protocol: CalibrationProtocol, *, siteIndex: int = 0,
        commonEquilibrationSteps: int = 0) -> MacrostateReference:
    """
    A channel's reference energy over its edges (:func:`channelEdges`): each edge's charging free
    energy from one common start, as :func:`macrostateChargingFreeEnergy` runs the protonated
    microstates, combined by :func:`combineChannel` on the channel's side. On the protonated side it
    is :func:`macrostateChargingFreeEnergy`; ``microstates`` then lists each edge by the state on
    the channel's side (the protonated or the deprotonated microstate).
    """
    if side == "protonated":
        deprotonated = {d for _p, d in edges}
        if len(deprotonated) != 1:
            raise ValueError(f"protonated-side edges must share one deprotonated state: {edges}")
        return macrostateChargingFreeEnergy(
            simulation, [p for p, _d in edges], deprotonated.pop(), protocol, siteIndex=siteIndex,
            commonEquilibrationSteps=commonEquilibrationSteps)
    protonated = {p for p, _d in edges}
    if side != "deprotonated" or len(protonated) != 1:
        raise ValueError(f"deprotonated-side edges must share one protonated state: {edges}")
    context = simulation.context
    if commonEquilibrationSteps:
        simulation.step(commonEquilibrationSteps)
    start = context.getState(getPositions=True, getVelocities=True)
    temperature = simulation.temperature
    micro: List[Tuple[int, MbarChargingResult]] = []
    for prot, deprot in edges:
        context.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())   # the barostat moved it
        context.setPositions(start.getPositions())
        context.setVelocities(start.getVelocities())
        micro.append((deprot, chargingFreeEnergyMBAR(simulation, prot, deprot, protocol, siteIndex=siteIndex)))
    dg, std, weights = combineChannel([r.deltaG for _s, r in micro], [r.std for _s, r in micro],
                                       temperature, side)
    return MacrostateReference(dg, std, [float(w) for w in weights], micro, side)


def titratableProtonName(state: ProtonationState, atomNames: Sequence[str],
                           titratableNames: Set[str]) -> Optional[str]:
    """
    Name of the single 'real' (non-zero-charge) titratable proton carried by a protonated
    microstate, or ``None`` if it carries none.

    Used to label a carboxylate microstate by which oxygen/rotamer holds the proton (its
    syn/anti x OD1/OD2 identity) for :func:`carboxylateSymmetryReport`.

    Parameters
    ----------
    state : ProtonationState
        The microstate to inspect.
    atomNames : sequence of str
        Atom names indexed by topology atom index (``atomNames[atom.index]``).
    titratableNames : set of str
        The site's titratable-proton names (e.g. ``TitrationSite.getTitratableHydrogens()``).

    Returns
    -------
    str or None
    """
    for atom in state.atoms:
        name = atomNames[atom.index]
        if name in titratableNames:
            charge = atom.nonbondedParams.charge
            q = charge.value_in_unit(charge.unit) if hasattr(charge, "value_in_unit") else float(charge)
            if abs(q) > 1e-6:
                return name
    return None


def carboxylateSymmetryReport(
        namedMicrostates: Sequence[Tuple[int, MbarChargingResult, Optional[str]]],
        *, thresholdSigma: float = 2.5,
) -> Optional[Dict[str, Any]]:
    """
    OD1/OD2 symmetry convergence check for a four-microstate carboxylate macrostate.

    The two microstates that differ ONLY in which carboxyl oxygen carries the proton (same
    syn/anti rotamer) are related by the residue's local symmetry, so their charging free
    energies must agree within error; a difference beyond the threshold flags under-converged
    sampling rather than physics (the real syn-vs-anti split is carried by the Boltzmann
    weights, not this check). Returns ``None`` when the input is not a resolvable
    four-microstate carboxylate.

    **Rotamer naming.** ``syn``/``anti`` here are the chemists' labels, read off the
    ``H-O-C=O`` dihedral: syn (Z) is the proton eclipsing the carbonyl (~0 deg), anti (E)
    points away (~180 deg). Measured on the AMBER/tleap reference structures and reproduced by
    the modeller (see ``modeller.CARBOXYL_GEOMETRY`` and
    ``tests/test_hydrogen_placement.py``), the FIRST-numbered proton on each oxygen
    (HD11/HD21, HE11/HE21) is the syn one -- the rotamer ~2 kcal/mol more stable that carries
    ~95% of the macrostate weight -- and the second-numbered is anti. Beware the modeller's own
    ``cis``/``trans`` vocabulary: it classifies by the ``C-C-O-H`` dihedral, which for a planar
    carboxyl differs from ``H-O-C=O`` by exactly 180 deg, so the modeller's "trans" IS syn.
    Mixing the two conventions is how these labels were once swapped here.

    Parameters
    ----------
    namedMicrostates : sequence of (int, MbarChargingResult, str or None)
        ``(stateIndex, charging_result, real_proton_name)`` per protonated microstate; the
        proton name (e.g. ``"HD11"``; a C terminus's ``"HXT1"``, ``"HO1"``) supplies the syn/anti
        label -- its last character is ``"1"`` for the syn proton (H-O-C=O ~0 deg), ``"2"`` for anti
        (~180 deg).
    thresholdSigma : float, default=2.5
        Flagging threshold in combined-SEM units. A calibration runs four of these tests
        (2 carboxylates x 2 rotamers), so the Sidak-corrected 5% family-wise threshold is
        ``2.50`` -- a bare 2.0 would flag one healthy calibration in six.

    Returns
    -------
    dict or None
        ``{"consistent": bool, "threshold_sigma": float, "syn": {...}, "anti": {...}}`` -- per
        rotamer the OD1-OD2 free energy difference, its combined SEM, and whether it lies
        within the threshold.
    """
    if len(namedMicrostates) != 4:
        return None
    by_rotamer: Dict[str, List[Tuple[int, MbarChargingResult]]] = {}
    for stateIndex, result, name in namedMicrostates:
        if not name or name[-1] not in ("1", "2"):
            return None
        rotamer = "syn" if name[-1] == "1" else "anti"    # HD11/HD21, HXT1/HO1: H-O-C=O ~0 (syn, dominant)
        by_rotamer.setdefault(rotamer, []).append((stateIndex, result))
    if sorted(len(v) for v in by_rotamer.values()) != [2, 2]:
        return None

    report: Dict[str, Any] = {"consistent": True, "threshold_sigma": thresholdSigma}
    for rotamer, members in by_rotamer.items():
        (s1, r1), (s2, r2) = members
        diff = r1.deltaG - r2.deltaG
        sem = (math.sqrt(r1.std ** 2 + r2.std ** 2)
               if math.isfinite(r1.std) and math.isfinite(r2.std) else float("nan"))
        ok = bool(math.isfinite(sem) and abs(diff) <= thresholdSigma * sem)
        report[rotamer] = {"states": [s1, s2], "diff_kJ_per_mol": round(diff, 4),
                           "sem_kJ_per_mol": round(sem, 4), "within_tolerance": ok}
        if math.isfinite(sem) and not ok:
            report["consistent"] = False
    return report


# ---------------------------------------------------------------------------
# Estimator for the hybrid (explicit/GB) engine
# ---------------------------------------------------------------------------

def _isHybrid(simulation: "CpHSimulation") -> bool:
    """Whether the simulation titrates by the hybrid explicit/implicit-solvent engine."""
    from .hybrid import HybridGBMove  # local import: keeps this module importable standalone
    titration = getattr(simulation, "titration", None)
    return isinstance(getattr(titration, "move", None), HybridGBMove)


def hybridChargingFreeEnergy(simulation: "CpHSimulation", protonatedState: int,
                                deprotonatedState: int, protocol: CalibrationProtocol, *,
                                siteIndex: int = 0) -> Tuple[float, float]:
    r"""
    Reference deprotonation free energy of one microstate pair under the hybrid engine.

    The hybrid move accepts on the GB energy change of the stripped solute, evaluated at
    explicit-solvent configurations, so its reference energy is the free energy of that same
    perturbation over the same configurations. Both end states are sampled by explicit-solvent MD
    with the site held in them, the GB energy of switching to the other end state is recorded
    every ``sampleInterval`` steps, and the two work sets are combined by the Bennett acceptance
    ratio (:func:`bar`):

    .. math:: \Delta G_\mathrm{ref} = k_BT\,\mathrm{BAR}\big(
              \beta\Delta E_\mathrm{GB}^{\mathrm{AH}\to\mathrm{A^-}}\,|\,\mathrm{AH};\;
              \beta\Delta E_\mathrm{GB}^{\mathrm{A^-}\to\mathrm{AH}}\,|\,\mathrm{A^-}\big).

    No lambda windows are needed: the perturbation is a charge swap in a continuum solvent, whose
    energy change fluctuates by a few kT, not the hundreds of an explicit-solvent swap. The
    explicit Context is never switched part way -- it is held in one end state or the other --
    and the GB evaluations do not touch it.

    This is the estimate of the ensemble the hybrid chain would sample if its protonation moves
    were exact; they are not (the post-acceptance relaxation lies outside the acceptance test),
    so validate the result by titration at ``pH = pKa`` (:func:`titrationFraction`), which
    measures the chain actually run, and refine if needed.

    Parameters
    ----------
    simulation : CpHSimulation
        A model-compound simulation built with the hybrid engine (positions and velocities set).
    protonatedState, deprotonatedState : int
        The pair's state indices.
    protocol : CalibrationProtocol
        Uses ``equilibrationSteps`` (MD discarded in each end state before sampling),
        ``productionSteps`` and ``sampleInterval`` (``productionSteps // sampleInterval``
        samples per end state), ``numBootstrap`` and ``seed``. ``numWindows`` is not used.
    siteIndex : int, default=0
        Index of the titratable site.

    Returns
    -------
    deltaG : float
        ``G(A-) - G(AH)`` in kJ/mol, the reference-energy sign convention.
    std : float
        Bootstrap standard error in kJ/mol (``nan`` when ``protocol.numBootstrap == 0``).

    Raises
    ------
    ValueError
        If the simulation was not built with the hybrid engine, or the protocol samples nothing.
    """
    if not _isHybrid(simulation):
        raise ValueError(
            "hybridChargingFreeEnergy needs a simulation built with the hybrid engine "
            "(CpHSimulation(..., engine=HybridGBEngine())); for the NCMC engine use "
            "chargingFreeEnergyMBAR.")
    numSamples = protocol.productionSteps // protocol.sampleInterval
    if numSamples < 1:
        raise ValueError(
            f"productionSteps ({protocol.productionSteps}) must be at least sampleInterval "
            f"({protocol.sampleInterval}) to collect a sample.")

    gbModel = simulation.titration.move.gbModel
    context = simulation.context
    kt = (u.MOLAR_GAS_CONSTANT_R * simulation.temperature * u.kelvin).value_in_unit(u.kilojoule_per_mole)
    saved = simulation.protonation.getStateVector()

    works: Dict[int, np.ndarray] = {}
    try:
        for start, end in ((protonatedState, deprotonatedState),
                           (deprotonatedState, protonatedState)):
            vector = list(saved)
            vector[siteIndex] = int(start)
            simulation.protonation.setStateVector(vector)
            if protocol.equilibrationSteps:
                simulation.step(protocol.equilibrationSteps)
            samples = np.empty(numSamples)
            for n in range(numSamples):
                simulation.step(protocol.sampleInterval)
                state = context.getState(getPositions=True)
                samples[n] = gbModel.switchEnergy(
                    state.getPositions(asNumpy=True), state.getPeriodicBoxVectors(asNumpy=True),
                    vector, [(siteIndex, int(end))]) / kt
            works[start] = samples
    finally:
        simulation.protonation.setStateVector(saved)

    rng = np.random.default_rng(protocol.seed)
    delta_f, std = bar(works[protonatedState], works[deprotonatedState],
                       numBootstrap=protocol.numBootstrap, rng=rng)
    return kt * delta_f, kt * std


@dataclass
class HybridMacrostateReference:
    """
    A hybrid-engine macrostate reference energy and the microstate values it was combined from.

    Attributes
    ----------
    deltaG : float
        Macrostate ``Delta G_ref`` (kJ/mol) from :func:`boltzmannCombineReferenceEnergies`.
    std : float
        Propagated bootstrap standard error (kJ/mol).
    weights : list of float
        Boltzmann weight of each protonated microstate.
    micro : list of (int, float, float)
        ``(state, deltaG, std)`` per protonated microstate.
    """

    deltaG: float
    std: float
    weights: List[float]
    micro: List[Tuple[int, float, float]]


def hybridMacrostateFreeEnergy(
        simulation: "CpHSimulation", protonatedStates: Sequence[int], deprotonatedState: int,
        protocol: CalibrationProtocol, *, siteIndex: int = 0,
        commonEquilibrationSteps: int = 0) -> HybridMacrostateReference:
    """
    Hybrid-engine macrostate reference energy: :func:`hybridChargingFreeEnergy` per protonated
    microstate, combined by :func:`boltzmannCombineReferenceEnergies`.

    The counterpart of :func:`macrostateChargingFreeEnergy` for the hybrid engine, with the same
    degeneracy-free (log-mean-exp) convention -- the hybrid move proposes through the same
    :class:`~protonica.moves.SingleSiteMove` -- and the same shared starting configuration for
    every microstate.

    Parameters
    ----------
    simulation : CpHSimulation
        A model-compound simulation built with the hybrid engine.
    protonatedStates : sequence of int
        The protonated microstates, all sharing ``deprotonatedState``.
    deprotonatedState : int
        The common deprotonated state.
    protocol : CalibrationProtocol
        Sampling schedule, see :func:`hybridChargingFreeEnergy`.
    siteIndex : int, default=0
        Titratable-site index.
    commonEquilibrationSteps : int, default=0
        MD steps run once before the shared starting configuration is taken.

    Returns
    -------
    HybridMacrostateReference
    """
    context = simulation.context
    if commonEquilibrationSteps:
        simulation.step(commonEquilibrationSteps)
    start = context.getState(getPositions=True, getVelocities=True)
    temperature = simulation.temperature

    micro: List[Tuple[int, float, float]] = []
    for state in protonatedStates:
        context.setPeriodicBoxVectors(*start.getPeriodicBoxVectors())
        context.setPositions(start.getPositions())
        context.setVelocities(start.getVelocities())
        dg, std = hybridChargingFreeEnergy(simulation, state, deprotonatedState, protocol,
                                              siteIndex=siteIndex)
        micro.append((int(state), dg, std))

    dg, std, weights = boltzmannCombineReferenceEnergies(
        [m[1] for m in micro], [m[2] for m in micro], temperature)
    return HybridMacrostateReference(dg, std, [float(w) for w in weights], micro)


def _channelKeys(simulation: "CpHSimulation", site: TitrationSite) -> List[str]:
    """The keys a site's reference energies are calibrated under: the entries of its residue's pKa,
    and ``"default"`` for a residue without a pKa."""
    return list(simulation.getReferencePKas().get(site.referenceKey, {"default": None}))


class _Estimate(tuple):
    """What :func:`calibrateSite` gives for a channel, ``(deltaG, std)``, and the mean volume of the box behind it."""

    volumeMean: float = float("nan")


def calibrateSite(simulation: "CpHSimulation", protocol: CalibrationProtocol, *,
                   siteIndex: int = 0,
                   keys: Optional[Sequence[str]] = None) -> Dict[str, Tuple[float, float]]:
    """
    Estimate every reference deprotonation free energy of a model compound's site.

    Routes every channel through :func:`channelEdges` and :func:`channelChargingFreeEnergy`, so a
    channel represented by several protonated microstates (a carboxylate's four syn/anti x OD1/OD2
    rotamers) or deprotonated ones (the neutral N-terminal proline's two invertomers) is
    Boltzmann-combined into one **macrostate** reference energy rather than represented by a single
    microstate, which would bias ``Delta G_ref`` whenever they differ in energy (see
    :func:`boltzmannCombineReferenceEnergies` and :func:`combineChannel`). A single-microstate
    channel (histidine ``"HD1"`` / ``"HE2"``, CYS, LYS, TYR) reduces to one
    :func:`chargingFreeEnergyMBAR` call.

    A simulation built with the hybrid engine (``engine=HybridGBEngine(...)``) is calibrated for
    that engine instead: each microstate's value comes from :func:`hybridChargingFreeEnergy`
    and the combination is :func:`hybridMacrostateFreeEnergy`, so the result is a GB
    reference energy for the file the hybrid engine reads.

    Parameters
    ----------
    simulation : CpHSimulation
        The solvated model-compound simulation (see :func:`chargingFreeEnergyMBAR`).
    protocol : CalibrationProtocol
        Sampling schedule.
    siteIndex : int, default=0
        Index of the titratable site.
    keys : sequence of str, optional
        Reference-energy keys to calibrate. Defaults to the residue's keys in the
        simulation's pKa map (e.g. ``["default"]`` or ``["HD1", "HE2"]``).

    Returns
    -------
    dict of {str: (float, float)}
        ``{key: (Delta G_ref_kJ_per_mol, std_kJ_per_mol)}`` -- the macrostate charging free
        energies (Boltzmann-combined over each channel's protonated microstates).

    Raises
    ------
    ValueError
        If a key stands for no channel of the site, before anything is sampled.
    """
    site = simulation.titrationSites[siteIndex]
    if keys is None:
        keys = _channelKeys(simulation, site)

    hybrid = _isHybrid(simulation)
    _checkKeys(site, keys)
    channels = {key: channelEdges(site, key) for key in keys}     # a wrong key stops before any is sampled
    results: Dict[str, Tuple[float, float]] = {}
    for key, (edges, side) in channels.items():
        if hybrid:
            protonatedStates, deprotonatedState = channelMicrostates(site, key)
            macro = hybridMacrostateFreeEnergy(
                simulation, protonatedStates, deprotonatedState, protocol,
                siteIndex=siteIndex,
            )
        else:
            macro = channelChargingFreeEnergy(simulation, edges, side, protocol, siteIndex=siteIndex)
        results[key] = _Estimate((macro.deltaG, macro.std))
        results[key].volumeMean = getattr(macro, "volumeMean", float("nan"))
    return results


# ---------------------------------------------------------------------------
# Validator + fine-tune (A): titrate the model compound at pH = pKa
# ---------------------------------------------------------------------------

def titrationFraction(simulation: "CpHSimulation", transform: Transformation,
                       referenceEnergy: float, *, pH: float,
                       protocol: CalibrationProtocol, siteIndex: int = 0) -> float:
    """
    How often the model compound holds the transformation's proton, among the samples in which it is
    in one of the channel's two forms.

    Sets ``referenceEnergy`` for this channel on the simulation
    (:meth:`~protonica.cphsimulation.CpHSimulation.setReferenceEnergy`), sets the pH, and runs
    constant-pH MD, sampling the site's protonation state once per titration sweep. A right
    reference energy gives one half at ``pH = pKa``.

    The two forms are those of the transformation's two states, each with every microstate of it (a
    carboxylic acid with its four placements against the carboxylate; for ``"HD1"`` of a histidine
    the doubly protonated form against HIE). A sample in which the site is in neither (HID, for
    ``"HD1"``) says nothing of this channel and is not counted. So the fraction does not depend on
    the reference energies of the site's other channels, only the number of samples does.

    Parameters
    ----------
    simulation : CpHSimulation
        The solvated model-compound simulation (positions/velocities set).
    transform : Transformation
        The channel being validated: its key, and its two states, which name the two forms.
    referenceEnergy : float
        The ``Delta G_ref`` (kJ/mol) to test for this channel.
    pH : float
        Solution pH (use the experimental pKa to check the half-point).
    protocol : CalibrationProtocol
        Supplies ``validationIterations`` and ``validationMDSteps``.
    siteIndex : int, default=0
        Index of the titratable site.

    Returns
    -------
    float
        The fraction, in ``[0, 1]``, or ``nan`` if the site was in neither form at any sample.
    """
    site = simulation.titrationSites[siteIndex]
    simulation.setReferenceEnergy(site.referenceKey, float(referenceEnergy), proton=transform.key)

    simulation.pH = pH
    # the forms as the moves tell them apart, so that a right reference energy is right here too
    forms = list(_macrostate_groups(site).values())
    protonated, = (form for form in forms if transform.protonatedState in form)
    deprotonated, = (form for form in forms if transform.deprotonatedState in form)

    held = lost = 0
    # States set by hand since the last sweep reach the Context here, as at the start of any
    # run; step() below would run the first dynamics without them.
    simulation.run(0)
    for _ in range(protocol.validationIterations):
        # Its own cadence, whatever the simulation's titrationInterval is: dynamics, then a sweep.
        simulation.step(protocol.validationMDSteps)
        simulation.titrate()
        held += site.currentState in protonated
        lost += site.currentState in deprotonated
    return held / (held + lost) if held + lost else math.nan


def refineReferenceEnergy(referenceEnergy: float, fractionProtonated: float,
                            temperature: u.Quantity, *, target: float = 0.5) -> float:
    """
    One self-consistent update of ``Delta G_ref`` toward a target protonated fraction.

    The macrostate ratio obeys ``ln(P/D) = -(Delta G_ref - Delta G_ref_true) / RT`` at
    ``pH = pKa``, so a single Newton step removes the residual bias:

        Delta G_ref' = Delta G_ref + RT * ln( f / (1 - f) )    (target = 0.5),

    increasing the reference energy when the compound is over-protonated. The relation is
    monotonic, so repeating :func:`titrationFraction` + this update converges.

    Parameters
    ----------
    referenceEnergy : float
        Current ``Delta G_ref`` in kJ/mol.
    fractionProtonated : float
        Observed protonated fraction at ``pH = pKa`` (strictly between 0 and 1), of the samples in the
        channel's two forms: what :func:`titrationFraction` returns.
    temperature : openmm.unit.Quantity or float
        Simulation temperature (for ``RT``); a bare number is in K.
    target : float, default=0.5
        Desired protonated fraction.

    Returns
    -------
    float
        The updated ``Delta G_ref`` in kJ/mol.

    Raises
    ------
    ValueError
        If ``fractionProtonated`` or ``target`` is not strictly in ``(0, 1)``.
    """
    for value, label in ((fractionProtonated, "fractionProtonated"), (target, "target")):
        if not 0.0 < value < 1.0:
            raise ValueError(f"{label} must be strictly between 0 and 1, got {value}.")
    rt = (u.MOLAR_GAS_CONSTANT_R.value_in_unit(u.kilojoule_per_mole / u.kelvin)
          * inUnit(temperature, "kelvin", "temperature"))
    observed = math.log(fractionProtonated / (1.0 - fractionProtonated))
    wanted = math.log(target / (1.0 - target))
    return referenceEnergy + rt * (observed - wanted)


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

def discoverModelCompounds(directory: Optional[str] = None,
                             pattern: str = "ACE-*-NME.pdb") -> Dict[str, str]:
    """
    Find capped model-compound structures in a directory, keyed by residue name.

    Matches ``ACE-<NAME>-NME.pdb`` files and returns ``{NAME: path}`` (e.g. ``ACE-ASP-NME.pdb``
    -> ``"ASP"``). These carry standard residue names; the modeller maps them to the
    constant-pH names (ASP -> AS4, HIS -> HIP, ...) when it makes the site.

    Parameters
    ----------
    directory : str, optional
        Directory to search. Defaults to the capped model compounds bundled with Protonica
        (``protonica/data/pdbs``).
    pattern : str, optional
        Glob pattern for the capped model compounds (default ``"ACE-*-NME.pdb"``).

    Returns
    -------
    dict of {str: str}
        ``{residueName: structure_path}``, sorted by name.
    """
    if directory is None:
        directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pdbs")
    found: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(directory, pattern))):
        stem = os.path.basename(path)
        if stem.startswith("ACE-") and stem.endswith("-NME.pdb"):
            name = stem[len("ACE-"):-len("-NME.pdb")]
        else:
            name = os.path.splitext(stem)[0]
        found[name] = path
    return found


@dataclass
class ChannelCalibration:
    """
    The calibration of one titratable channel: the estimator result and, when run, the
    titration validation and refined value.

    Attributes
    ----------
    deltaG : float
        Estimator (B) macrostate charging free energy ``G(A-) - G(AH)``, in kJ/mol.
    std : float
        Propagated bootstrap standard error of ``deltaG`` in kJ/mol (``nan`` if not bootstrapped). It
        is the estimate's, not that of ``deltaGRefined``.
    fractionProtonated : float, optional
        Validator (A) result: the protonated fraction of the channel's two forms at ``pH = pKa`` in
        the last validation round (:func:`titrationFraction`; target 0.5, ``nan`` if the run was in
        neither form). ``None`` if not validated.
    deltaGRefined : float, optional
        ``deltaG`` after the self-consistent refine toward 50/50, in kJ/mol; ``None`` if it was not
        refined, or could not be because the titration found one form only. It has the noise of the
        titration it comes from.
    pKa : float, optional
        The experimental pKa the channel was validated against.
    """

    deltaG: float
    std: float
    fractionProtonated: Optional[float] = None
    deltaGRefined: Optional[float] = None
    pKa: Optional[float] = None

    @property
    def value(self) -> float:
        """
        The value that the table takes: the refined one if there is one, else the estimate.

        Returns
        -------
        float
            ``deltaGRefined`` when available, otherwise ``deltaG`` (kJ/mol).
        """
        return self.deltaGRefined if self.deltaGRefined is not None else self.deltaG


def _validate_and_refine(simulation: "CpHSimulation", transform: Transformation,
                         deltaG: float, std: float, pKa: float, temperature: u.Quantity,
                         protocol: CalibrationProtocol, siteIndex: int,
                         refineRounds: int) -> ChannelCalibration:
    """
    Validate one channel by titration at ``pH = pKa`` and self-consistently refine ``deltaG``.

    Runs :func:`titrationFraction` at the experimental pKa and, over ``refineRounds`` rounds,
    nudges the reference energy toward a 50/50 macrostate with :func:`refineReferenceEnergy`.
    ``refineRounds == 0`` validates the estimator without refining. A round whose fraction is
    exactly 0 or 1 (unconverged / far-off sampling), or ``nan``, cannot be refined and is left as
    is, with a warning. The simulation is left with the value that is returned in force, so that the
    site's other channels are titrated beside it.

    Parameters
    ----------
    simulation : CpHSimulation
        The solvated model-compound simulation.
    transform : Transformation
        The channel being validated.
    deltaG, std : float
        The estimator (B) charging free energy and its standard error (kJ/mol).
    pKa : float
        Experimental pKa to titrate at.
    temperature : openmm.unit.Quantity or float
        Simulation temperature (for the refine ``RT``); a bare number is in K.
    protocol : CalibrationProtocol
        Supplies the validation sweep counts.
    siteIndex : int
        Index of the titratable site.
    refineRounds : int
        Number of validate-then-refine rounds; ``0`` validates only.

    Returns
    -------
    ChannelCalibration
        The estimator value plus the last validation fraction and (when refining) the refined
        reference energy.
    """
    residue = simulation.titrationSites[siteIndex].referenceKey
    refined: Optional[float] = None
    fraction = 0.0  # always overwritten below: the loop runs at least once (range >= 1)
    for _ in range(refineRounds if refineRounds > 0 else 1):
        inForce = deltaG if refined is None else refined
        fraction = titrationFraction(simulation, transform, inForce, pH=pKa,
                                      protocol=protocol, siteIndex=siteIndex)
        if refineRounds > 0 and 0.0 < fraction < 1.0:
            refined = refineReferenceEnergy(inForce, fraction, temperature)
        elif refineRounds > 0:
            found = ("neither form of the channel" if math.isnan(fraction) else
                     f"the {'protonated' if fraction == 1.0 else 'deprotonated'} form alone")
            warnings.warn(
                f"{residue}:{transform.key} was not refined{'' if refined is None else ' any further'}: its titration "
                f"at pH = pKa found {found} in "
                f"{protocol.validationIterations} samples, which does not tell how far {inForce:.2f} kJ/mol is "
                f"off. Take more of them (CalibrationProtocol.validationIterations), or a better estimate.",
                RuntimeWarning, stacklevel=3)
    simulation.setReferenceEnergy(residue, deltaG if refined is None else refined, proton=transform.key)
    return ChannelCalibration(deltaG, std, fraction, refined, pKa)


def _tellLabel(keyword: str, given: Optional[str], earlier: Sequence[Optional[str]], name: str,
               answer: Optional[str], words: str) -> None:
    """
    Warn of what a compound that has been built, and is about to be sampled, does to a label of the
    table: a label that was ``given`` and its data contradicts, or one the table will lack, because
    the compound has no ``answer`` (``words`` say what was found) or another than the ``earlier``
    compounds. It is said once.
    """
    asked = {"forcefield": "the force field of its titration sites",
             "waterModel": "the water model of its box"}[keyword]
    if given is not None:
        if answer is not None and answer != given:
            warnings.warn(f"{name}: the table is labelled {keyword}={given!r}, as it was given, and "
                          f"{asked} is {answer!r}.", UserWarning, stacklevel=3)
    elif None in earlier or len(set(earlier)) > 1:
        return                                                # said, of a compound before this one
    elif answer is None:
        warnings.warn(f"{name}: {asked} has no name ({words}), so the table gets no label for it and "
                      f"no simulation can tell whether the table is for it. Name it with {keyword}=.",
                      UserWarning, stacklevel=3)
    elif earlier and answer != earlier[0]:
        warnings.warn(f"{name}: {asked} is {answer!r}, and that of the compounds before it is "
                      f"{earlier[0]!r}: one table is for one of them, so it gets no label for it. "
                      f"Name it with {keyword}=, or calibrate them apart.", UserWarning, stacklevel=3)


def _gbRecord(engine: Any, boxSalt: float) -> Dict[str, Any]:
    """
    The ``"gb"`` record of a hybrid table's metadata: the settings of the engine that its energies
    were calibrated with, under the names the bundled table has them under, and the salt that was
    added to the explicit box, in mol/L.
    """
    return {"model": engine.gbModel, "saltcon_M": engine.saltConcentration,
            "carboxylate_radius_nm": engine.carboxylateRadius,
            "relaxation_steps": engine.relaxationSteps,
            "relaxation_thermostat": engine.relaxationThermostat,
            "solute_dielectric": engine.soluteDielectric,
            "solvent_dielectric": engine.solventDielectric, "box_salt_M": boxSalt}


# ---------------------------------------------------------------------------
# The box: how much of it is water
# ---------------------------------------------------------------------------

_GAS_CONSTANT = 8.31446261815324e-3                      # kJ/mol/K

#: Up to this share of the mass of a box may be molecules whose own part in the potential is not known.
_OTHERS = 0.01

#: The volume that a gram takes up in water, in cm^3: of proteins (and, for want of a better number, of the few other
#: molecules there may be), of nucleic acids, and of single ions.
_PROTEIN, _NUCLEIC, _ION = 0.73, 0.55, 0.30

#: By what share the volume of water grows with each kelvin, and by how much the water models differ in that: OPC grows by
#: 3e-4, TIP3P by 9e-4.
_EXPANSION, _EXPANSIONS_DIFFER = 6e-4, 3e-4

#: The mean volume of a box at 1 bar is that of its contents, to better than 2 % at room temperature. (As addSolvent packs it, a box
#: of lysozyme with 1 nm of padding is 9 % larger, and a larger one less so. What passes unrelaxed is worth up to 0.3 pH units.)
_LIKE_1_BAR = 0.02

#: From moment to moment the volume fluctuates with a variance of kT times the compressibility times the volume: for water, this
#: many nm^3 times the volume.
_FLUCTUATION = 0.0024


class _Box(NamedTuple):
    """
    What the offset of a box comes from: its water molecules, how many for each nm^3 the boxes of the calibration held, and by how much
    each raises the potential (kJ/mol nm^3).
    """
    waters: int
    density: float
    potential: float

    def offset(self, volume: float, temperature: float) -> float:
        """By how many pH units a run comes out too high at this volume (nm^3) and temperature (K)."""
        return (self.potential * (self.density - self.waters / volume)
                / (_GAS_CONSTANT * temperature * math.log(10.0)))


class _Contents(NamedTuple):
    """
    What a box holds: the number of its waters, the volume (nm^3) that all else takes up in water, and the share of its mass that is
    neither water, single ions, protein nor nucleic acid.
    """
    waters: int
    volume: float
    others: float


#: The residues that end a chain without being amino acids.
_CAPS = frozenset({"ACE", "NME", "NMA", "NHE", "NH2"})


def _contentsOf(topology: Any) -> _Contents:
    """Read off a topology what its box holds."""
    waters, volume, others, total = 0, 0.0, 0.0, 0.0
    for residue in topology.residues():
        atoms = list(residue.atoms())
        mass = sum(atom.element.mass.value_in_unit(u.dalton) for atom in atoms if atom.element is not None)
        names = {atom.name for atom in atoms}
        total += mass
        if residue.name in WATER_RESIDUE_NAMES:
            waters += 1
        elif len(atoms) == 1:
            volume += _ION * mass / 602.214
        elif "C4'" in names:                                                         # (a nucleotide)
            volume += _NUCLEIC * mass / 602.214
        else:
            volume += _PROTEIN * mass / 602.214
            others += 0.0 if residue.name in _CAPS or names >= {"N", "CA", "C"} else mass
    return _Contents(waters, volume, others / total if total else 0.0)


def _boxOfRun(simulation: "CpHSimulation") -> Tuple[Optional[_Box], str]:
    """:func:`_boxOf` for a run that begins now. A barostat lets the box relax, and one that has none is judged as it is."""
    from .ncmc import _BAROSTAT_TYPES
    if any(isinstance(force, _BAROSTAT_TYPES) and force.getFrequency() > 0 for force in simulation.system.getForces()):
        return _boxOf(simulation)
    volume = simulation.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3)
    return _boxOf(simulation, volume, ofOneMoment=True)


def _boxOf(simulation: "CpHSimulation", volume: Optional[float] = None, ofOneMoment: bool = False) -> Tuple[Optional[_Box], str]:
    """
    What the offset of a simulation's box comes from. Or ``None``, and why it is not known.

    A ``volume`` (nm^3) that is given has to be the one at 1 bar: the mean of a run, or ``ofOneMoment`` of it.
    """
    topology, system = simulation.topology, simulation.system
    if _isHybrid(simulation):
        return _Box(0, 0.0, 0.0), ""                                    # (its energies do not come from the box)
    if topology is None:
        return None, "it has no topology, so its water is not known"
    density = simulation.getReferenceEnergies().waterDensity
    if density is None:
        return None, ("its reference energies do not say how much water the boxes of their calibration held "
                      "(ReferenceEnergies(waterDensity=))")
    method = _methodWithoutLatticeSum(system)
    if method is not None:
        return None, f"its electrostatics are no lattice sum ({method}), and the reference energies are for one"
    water, found = waterModelOf(topology, system)
    if water is None:
        return None, f"its water model is not known ({found})"
    contents = _contentsOf(topology)
    if contents.others > _OTHERS:
        return None, (f"{100 * contents.others:.0f} % of its mass is neither water, ions, protein nor nucleic acid, and the part of "
                      f"such molecules in the potential is not known (a membrane, a cosolvent)")
    if volume is not None:
        warmer = simulation.temperature - 298.15
        expected = contents.waters / WATER_DENSITIES[water] * (1.0 + _EXPANSION * warmer) + contents.volume
        allowed = _LIKE_1_BAR + _EXPANSIONS_DIFFER * abs(warmer)
        if ofOneMoment:                                     # (three standard deviations of it, beside what the mean may be off)
            allowed = math.hypot(allowed, 3.0 * math.sqrt(_FLUCTUATION / expected))
        if not abs(volume / expected - 1.0) <= allowed:
            return None, (f"at 1 bar its contents take up about {expected:.4g} nm^3, and not {volume:.4g} nm^3. The offset is that of "
                          f"water that is missing, and not of water that is thin, as in a box that addSolvent has just packed: let the "
                          f"box relax at constant pressure"
                          + (", or give the mean volume of a run in which it did (volume=)" if ofOneMoment else ""))
    return _Box(contents.waters, density, WATER_POTENTIALS[water]), ""


def boxOffset(simulation: "CpHSimulation", volume: Any = None) -> float:
    """
    By how many pH units every pKa of a simulation comes out too high, for the water that its box lacks.

    Under a lattice sum the electrostatic potential depends on how much of the box is water. The reference energies come
    from small boxes that are almost all water. A protein takes the place of many water molecules, so in its box every
    proton costs more to remove, by the same amount for each site: the run that is given pH 7 shows the protein as it
    is at 7 less this offset. "Net-charge treatment" in the guide has the formula and its limits.

    :class:`~protonica.analysis.TitrationCurves` takes the offset off by itself: a
    :class:`~protonica.reporters.ProtonationReporter` records it with every record. This function is for choosing the pH of a
    run (add the offset to it), and for the logs of a run that recorded none (``TitrationCurves.fromLogs(..., boxOffset=)``).

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation, with its positions set, in a box that has relaxed at constant pressure.
    volume : openmm.unit.Quantity or float, optional
        The volume of the box: its mean over the run, at constant pressure (a bare number is in nm^3). Left out, it is the
        volume at this moment, which fluctuates by some tenths of a percent in the box of a protein.

    Returns
    -------
    float
        The offset in pH units. It is below zero where the box holds more water than those of the calibration, as a small
        compound with much water around it does, and 0 with the hybrid engine, whose energies do not come from the box.

    Raises
    ------
    ValueError
        If the offset is not known. The message says why: reference energies that do not record the water density of
        their calibration (:attr:`~protonica.referenceenergies.ReferenceEnergies.waterDensity`), electrostatics that are no
        lattice sum, a water model that is none of :data:`~protonica.referenceenergies.WATER_POTENTIALS`, a membrane or a
        cosolvent (more than 1 % of the mass of the box), or a volume that is not the one at 1 bar, as that of a box that
        ``addSolvent`` has just packed.
    """
    ofOneMoment = volume is None
    if volume is None:
        volume = simulation.context.getState().getPeriodicBoxVolume()
    volume = inUnit(volume, "nanometer**3", "volume")
    box, reason = _boxOf(simulation, volume, ofOneMoment)
    if box is None:
        raise ValueError(f"The offset of this simulation's box is not known: {reason}.")
    return box.offset(volume, simulation.temperature)


def calibrateReferenceEnergies(
    structures: Dict[str, str],
    forcefieldFiles: Sequence[str],
    *,
    protocol: Optional[CalibrationProtocol] = None,
    validate: bool = False,
    refineRounds: int = 0,
    neutralize: bool = False,
    temperature: u.Quantity = 298.15 * u.kelvin,
    pressure: Optional[u.Quantity] = 1.0 * u.bar,
    ionicStrength: u.Quantity = 0.0 * u.molar,
    platform=None,
    platformProperties=None,
    solvation: Optional[Dict] = None,
    forcefield: Optional[str] = None,
    waterModel: Optional[str] = None,
    model: Optional[str] = None,
    verbose: bool = True,
) -> ReferenceEnergies:
    """
    Calibrate the reference deprotonation free energies of several model compounds.

    For each structure it builds a fresh solvated model-compound simulation
    (:func:`buildSolvatedModelCompound`), runs the estimator (:func:`calibrateSite`, step
    B) on every titratable site and -- when ``validate`` is set -- the validator (titration at
    ``pH = pKa``, step A, which refines the value too if ``refineRounds`` is set). What comes back is
    the table of reference energies that :class:`~protonica.cphsimulation.CpHSimulation` takes as
    ``referenceEnergies=``, by the key of each site (``AS4``, ``HIP``, ``NTERM``): the refined
    value of a channel if it has one, else the estimate. ``table.save("my.json")`` writes
    it, and ``table.getChannelCalibration("AS4")`` is what was measured for a channel.

    The table is labelled with what it was calibrated for, which is what a simulation finds a
    bundled table by and compares a passed one with. The labels are read from the compounds as
    they were built: their force field from the titration sites, their water from the ``System``,
    and the model from the engine. ``forcefield=``, ``waterModel=`` and ``model=`` give a label
    where the data has none, for a constant-pH force field of your own above all.

    The interface is deliberately a plain ``{name: structure}`` mapping and a per-site loop, so
    it generalizes beyond amino acids: a small molecule / ligand with one or more titratable
    groups slots in as another entry once the modeller can make its site(s). The free-energy
    machinery is already species-agnostic; only the model-compound build is residue-specific
    today.

    Parameters
    ----------
    structures : dict of {str: str}
        ``{name: structure_path}`` of capped model compounds (e.g. from
        :func:`discoverModelCompounds`). Names are for messages only; the table goes by the key
        of the built site.
    forcefieldFiles : sequence of str
        Force-field XML files. The first must be the constant-pH XML (with ``<Protons>``
        blocks); the rest (water, ions) are loaded into a fresh force field per structure.
    protocol : CalibrationProtocol, optional
        Sampling schedule (defaults to :class:`CalibrationProtocol`).
    validate : bool, default=False
        Also run the validator (A): titrate each channel at ``pH = pKa``, where a right reference
        energy gives ``fractionProtonated`` 0.5. Adds a full constant-pH run per channel, or one for
        each round of ``refineRounds``, so it is much more expensive than the estimator alone.
    refineRounds : int, default=0
        With ``validate``, the number of rounds in which a channel is titrated and its value moved by
        what the titration finds. ``0`` titrates it once and keeps the estimate, so the titration only
        says whether it is right. A refined value takes the place of the estimate, and its noise is the
        titration's: a few tenths of a kJ/mol for 2000 sweeps, which is more than the standard error of
        a converged estimate. A channel that was found in one form only keeps its estimate, with a
        warning.
    neutralize : bool, default=False
        Whether each box gets ions for the charge that its compound starts with (see
        :func:`buildSolvatedModelCompound`).
    temperature : openmm.unit.Quantity, default=298.15 K
        Simulation temperature; also recorded in the table's metadata.
    pressure : openmm.unit.Quantity or float, default=1.0 bar
        The pressure at which the compounds are sampled (a bare number is in bar), which should be that
        of the runs the table is for. ``None`` keeps each box at the density that ``addSolvent`` packs,
        6 to 8 % too low, for runs in boxes that are kept so as well (see
        :func:`buildSolvatedModelCompound`).
    ionicStrength : openmm.unit.Quantity or float, default=0
        Ionic strength of the salt added to the box (a bare number is in mol/L); also recorded in
        the metadata. A table of the hybrid engine records the salt of its GB energies there
        instead (``engine.saltConcentration``), which is what its energies depend on, and this
        one in its ``"gb"`` record.
    platform : openmm.Platform, optional
        Compute platform (e.g. the CUDA platform).
    platformProperties : dict, optional
        Properties of the platform that is named. On a GPU every simulation computes in mixed
        precision unless they name another.
    solvation : dict, optional
        Extra keyword arguments for :func:`buildSolvatedModelCompound` (``equilibrationSteps``,
        ``padding``, ``nonbondedCutoff``, ``minimize``, ``engine``, ...), but none of those that are
        arguments of this function. Passing ``"engine": HybridGBEngine(...)`` here calibrates the hybrid
        engine's GB reference energies instead. A ``referenceEnergies`` here is what the
        simulations start from in place of a blank table: a value it holds for a channel is in
        force while the other channels are validated. It may not hold a value for a single proton
        of a residue whose protons are calibrated as one channel (``"default"``).
    forcefield : str, optional
        The label of the force field. ``None`` (the default) takes the one of the bundled file
        that the states of every compound were read from (``"amber10"``, ``"ff19sb"``). The states
        of another file have no label until they are given one here.
    waterModel : str, optional
        The label of the water model. ``None`` takes the model that the water of every compound's
        ``System`` is. (The water the boxes are built with is ``solvation={"waterModel": ...}``
        and the water file among ``forcefieldFiles``.)
    model : str, optional
        The label of the neutralization scheme. ``None`` takes the engine's, its
        ``referenceModel``. Boxes with the ions of ``neutralize=True`` are another scheme than
        the NCMC engine's, which has no name until it is given one here.
    verbose : bool, default=True
        Print per-structure progress and results.

    Returns
    -------
    ReferenceEnergies
        The table, with what was measured for each channel behind
        :meth:`~protonica.referenceenergies.ReferenceEnergies.getChannelCalibration` (a
        :class:`ChannelCalibration`: the estimate, its standard error and, when validated, the
        titrated fraction and the refined value).

    Raises
    ------
    ValueError
        If ``refineRounds`` is negative, or set without ``validate``; if a channel that is to be
        validated has no pKa, or a ``referenceEnergies`` of ``solvation``
        holds a value for a single proton of a residue that is calibrated as a whole (either stops
        the calibration when the compound has been built, before it is sampled); if the estimate of
        a channel is not a finite number (it stops there, before anything is validated with it).
    TypeError
        If the ``"engine"`` of ``solvation`` is not an engine, or ``solvation`` holds an argument of
        this function.

    Warns
    -----
    UserWarning
        If the table will lack a label because the data has none for it, or the compounds give
        different ones; if a label that was given is not what the data says; or if two sites go by
        one key, of which the table holds the later. It comes when the compound has been built and
        before it is sampled, so that a long calibration can be stopped for it.
    RuntimeWarning
        If two neighboring lambda windows hardly overlap (:func:`chargingFreeEnergyMBAR`): the
        estimate is then not to be trusted, whatever its standard error. If a window is too short for
        a standard error, or a channel could not be refined.
    """
    from openmm.app import PDBFile
    from .cphsimulation import _checkedEngine                 # local: no top-level cphsimulation cycle
    from .hybrid import HybridGBEngine

    protocol = protocol or CalibrationProtocol()
    solvation = dict(solvation or {})
    twice = [name for name in ("neutralize", "temperature", "pressure", "ionicStrength", "platform",
                               "platformProperties") if name in solvation]
    if twice:
        raise TypeError(f"{', '.join(twice)}: not in solvation=, but as an argument of "
                        f"calibrateReferenceEnergies itself.")
    if refineRounds < 0 or (refineRounds and not validate):
        raise ValueError(f"refineRounds={refineRounds}: " + (
            "the number of rounds cannot be negative." if refineRounds < 0 else
            "a value is refined with what its titration finds, so it needs validate=True."))
    pressure = inUnit(pressure, "bar", "pressure", optional=True)
    engine = _checkedEngine(solvation.get("engine"))
    hybrid = isinstance(engine, HybridGBEngine)
    metadata = ({"gb": _gbRecord(engine, inUnit(ionicStrength, "molar", "ionicStrength"))}
                if hybrid else None)
    # What a table cannot be labelled with is refused here, not when the sampling is done.
    ReferenceEnergies(forcefield=forcefield, waterModel=waterModel, model=model,
                      temperature=temperature, ionicStrength=ionicStrength, metadata=metadata)
    # The scheme is the engine's, but for a box that is neutralized with ions, which the energies of
    # the NCMC engine depend on (those of the hybrid engine are the solute's alone).
    ownModel = None if neutralize and not hybrid else engine.referenceModel
    if model is None:
        model = ownModel
        if model is None:
            warnings.warn(
                f"The boxes are neutralized with ions (neutralize=True), which is another scheme "
                f"than {engine.referenceModel!r}, the engine's own: the table gets no label for its "
                f"model. Name the scheme with model=.", UserWarning, stacklevel=2)
    elif ownModel is not None and model != ownModel:
        warnings.warn(
            f"The table is labelled model={model!r}, as it was given, and the engine's model is "
            f"{ownModel!r} ({type(engine).__name__}.referenceModel).", UserWarning, stacklevel=2)
    labels = {"forcefield": forcefield, "waterModel": waterModel}
    answers: Dict[str, List[Optional[str]]] = {keyword: [] for keyword in labels}
    # Calibrate from a blank table, with either engine: the settings being calibrated may have no
    # bundled table yet (another force field, another water), or one that the simulation would
    # refuse (the hybrid engine's salt and radius). It names nothing, so there is nothing for the
    # simulation to compare. Each channel takes its fresh estimate; the validator injects the
    # value under test.
    solvation.setdefault("referenceEnergies", ReferenceEnergies())
    results: Dict[str, Dict[str, ChannelCalibration]] = {}
    densities: List[float] = []                               # waters over volume, for each channel
    compounds: Dict[str, str] = {}                            # the compound each key was calibrated on

    for name, path in structures.items():
        if verbose:
            print(f"[calibrate] {name}: building and solvating {path} ...")
        forcefield_obj = CpHForceField(forcefieldFiles[0])
        simulation = buildSolvatedModelCompound(
            PDBFile(path), forcefield_obj,
            extraForcefieldFiles=list(forcefieldFiles[1:]),
            neutralize=neutralize, temperature=temperature,
            pressure=pressure, ionicStrength=ionicStrength,
            platform=platform, platformProperties=platformProperties,
            **solvation,
        )
        # What the data says of the labels, before the hours of sampling.
        for keyword, (answer, words) in (
                ("forcefield", forceFieldOf(simulation.titrationSites)),
                ("waterModel", waterModelOf(simulation.topology, simulation.system))):
            _tellLabel(keyword, labels[keyword], answers[keyword], name, answer, words)
            answers[keyword].append(answer)
        given = simulation.getReferenceEnergies()              # what the caller supplied, if anything
        supplied = {residue: given.getChannels(residue) for residue in given.getResidues()}
        # And what would stop the calibration after them.
        for site in simulation.titrationSites:
            residue, keys = site.referenceKey, _channelKeys(simulation, site)
            single = [channel for channel in supplied.get(residue, []) if channel != "default"]
            if single and "default" in keys:
                raise ValueError(
                    f"{name}: the referenceEnergies in solvation= hold values for single protons of "
                    f"{residue} ({', '.join(single)}), which is calibrated as one channel for all of "
                    f"them. Give {residue} one value there, or none.")
            if validate:
                for key in keys:
                    try:
                        simulation.getReferencePKa(residue, proton=key)
                    except KeyError:
                        raise ValueError(f"{name}: no pKa for {residue}:{key}, so its reference energy "
                                         f"cannot be validated (validate=True).") from None
            if residue in compounds:
                warnings.warn(
                    f"{name}: its site goes by {residue}, as one of {compounds[residue]} does. The table "
                    f"holds one value for {residue}: that of the site which is calibrated last. "
                    f"Calibrate them apart to have both.", UserWarning, stacklevel=2)
            compounds[residue] = name
        # Step B for every site first: a validation run (step A) proposes moves on every site of
        # the structure, so each must have a value by then. The table starts blank; each channel
        # takes its fresh estimate, and only a value the caller supplied is left alone. The
        # validator then injects the channel under test.
        site_estimates = []
        for siteIndex, site in enumerate(simulation.titrationSites):
            estimates = calibrateSite(simulation, protocol, siteIndex=siteIndex)  # step B
            densities += [len(_watersOf(simulation.topology)) / estimate.volumeMean for estimate in estimates.values()
                          if math.isfinite(getattr(estimate, "volumeMean", float("nan")))]
            for key, (deltaG, _std) in estimates.items():
                if not math.isfinite(deltaG):
                    raise ValueError(
                        f"{name}: the estimator gave {deltaG} for {site.referenceKey}:{key}, which "
                        f"is no reference energy, so the table has nothing to hold for it.")
                if key not in supplied.get(site.referenceKey, []):
                    simulation.setReferenceEnergy(site.referenceKey, deltaG, proton=key)
            site_estimates.append(estimates)
        for siteIndex, (site, estimates) in enumerate(zip(simulation.titrationSites, site_estimates)):
            transforms = {t.key: t for t in
                          identifyTransformations(site, list(estimates.keys()))}

            channels: Dict[str, ChannelCalibration] = {}
            for key, (deltaG, std) in estimates.items():
                if validate:                                                          # step A
                    channels[key] = _validate_and_refine(
                        simulation, transforms[key], deltaG, std,
                        simulation.getReferencePKa(site.referenceKey, proton=key),
                        temperature, protocol, siteIndex, refineRounds,
                    )
                    if key in supplied.get(site.referenceKey, []):
                        simulation.setReferenceEnergy(                       # the caller's value again
                            site.referenceKey, given.getReferenceEnergy(site.referenceKey, proton=key),
                            proton=key)
                else:
                    channels[key] = ChannelCalibration(deltaG, std)
                if verbose:
                    cal = channels[key]
                    line = (f"[calibrate]   {site.referenceKey}:{key} = "
                            f"{cal.deltaG:.2f} +/- {cal.std:.2f} kJ/mol (B)")
                    if cal.fractionProtonated is not None:
                        line += f"; f={cal.fractionProtonated:.3f} @pH=pKa"
                    if cal.deltaGRefined is not None:
                        line += f" -> refined {cal.deltaGRefined:.2f} kJ/mol (A)"
                    print(line)
            results[site.referenceKey] = channels

    for keyword, said in answers.items():
        if labels[keyword] is None and len(set(said)) == 1:
            labels[keyword] = said[0]                         # (None, where no compound has an answer)
    table = ReferenceEnergies(
        {residue: {key: cal.value for key, cal in channels.items()}
         for residue, channels in results.items()},
        forcefield=labels["forcefield"], waterModel=labels["waterModel"], model=model,
        temperature=temperature,
        ionicStrength=engine.saltConcentration if hybrid else ionicStrength,
        # (In a box that is not relaxed the water is thin, and the formula of the offset is for water that is missing.)
        waterDensity=float(np.mean(densities)) if densities and not hybrid and pressure is not None else None,
        metadata=metadata)
    table._calibrations = results
    if verbose:
        print(f"[calibrate] {table!r}")
    return table
