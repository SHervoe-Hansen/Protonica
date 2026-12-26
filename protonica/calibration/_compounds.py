"""
The model compounds: the structures that the package has, and a compound in its box of water, ready to be sampled.
"""
import glob
import os
from typing import Any, Dict, Optional, Sequence

import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit as u

from .._quantities import inUnit
from ..cphforcefield import CpHForceField
from ..integrator import createCpHMDIntegrator
from ..modeller import TITRATABLE_NAME_MAP, CpHModeller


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
    from ..cphsimulation import CpHSimulation, _checkedEngine  # local: no top-level cphsimulation cycle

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
        directory = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "pdbs")
    found: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(directory, pattern))):
        stem = os.path.basename(path)
        if stem.startswith("ACE-") and stem.endswith("-NME.pdb"):
            name = stem[len("ACE-"):-len("-NME.pdb")]
        else:
            name = os.path.splitext(stem)[0]
        found[name] = path
    return found
