"""
The model compounds: the structures that the package has, and a compound in its box of water, ready to be sampled.
"""
import contextlib
import glob
import os
import re
import warnings
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit as u

from .._quantities import inUnit
from ..cphforcefield import CpHForceField
from ..integrator import createCpHMDIntegrator
from ..modeller import TITRATABLE_NAME_MAP, CpHModeller

if TYPE_CHECKING:  # avoid a runtime import cycle; only for type hints
    from ..cphsimulation import CpHSimulation


def buildSolvatedModelCompound(
    source, forcefield: CpHForceField, *,
    extraForcefieldFiles: Sequence[str] = (),
    residues=None,
    termini=False,
    waterModel: Optional[str] = None,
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
    waterModel : str, optional
        The box of water that :meth:`~protonica.modeller.CpHModeller.addSolvent` takes. Left out, it is the one with as
        many sites as the water of the force field: ``"tip3p"`` for three, ``"tip4pew"`` for four (OPC), ``"tip5p"`` for five.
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
    from ..cphsimulation import _checkedEngine                  # local: no top-level cphsimulation cycle

    # Something that is not an engine is refused here as CpHSimulation refuses it, before the force
    # field is loaded into and the structure built.
    engine = _checkedEngine(engine)

    # Quantities or bare numbers at the door, before a file is loaded, and plain numbers from here on.
    _checkNumbers(temperature=temperature, pressure=pressure, ionicStrength=ionicStrength, padding=padding, nonbondedCutoff=nonbondedCutoff,
                  timestep=timestep)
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
    modeller = _solvatedCompound(
        source, forcefield, residues=residues, termini=termini, waterModel=waterModel, padding=padding,
        ionicStrength=ionicStrength, neutralize=neutralize, positiveIon=positiveIon, negativeIon=negativeIon,
        platform=platform)
    return _simulationOf(
        modeller, forcefield, nonbondedCutoff=nonbondedCutoff, constraints=constraints, rigidWater=rigidWater,
        temperature=temperature, friction=friction, timestep=timestep, minimize=minimize,
        minimizeIterations=minimizeIterations, pressure=pressure, barostatInterval=barostatInterval,
        equilibrationSteps=equilibrationSteps, pinned=pinned, moveSet=moveSet, referenceEnergies=referenceEnergies,
        platform=platform, platformProperties=platformProperties, seed=seed, engine=engine)


#: For numbers without a unit: the one that they are taken in, the lowest and the highest that can be meant, and what else a number beyond is likely to be in.
_PLAUSIBLE = {
    "temperature": ("K", 200.0, 800.0, "degrees Celsius"),
    "pressure": ("bar", 0.0, 2.0e4, "Pa"),
    "ionicStrength": ("mol/L", 0.0, 10.0, "mmol/L"),
    "padding": ("nm", 0.0, 6.0, "angstrom"),
    "nonbondedCutoff": ("nm", 0.0, 4.0, "angstrom"),
    "timestep": ("ps", 0.0, 0.02, "fs"),
}


def _checkNumbers(**values: Any) -> None:
    """Refuse a number without a unit that can hardly be meant in the one that it is taken in. (One that comes with its unit is meant.)"""
    for name, value in values.items():
        if name in _PLAUSIBLE and isinstance(value, (int, float)):
            unit, lowest, highest, other = _PLAUSIBLE[name]
            if not lowest <= value <= highest:
                raise ValueError(f"{name} = {value:g}: a number without a unit is in {unit} here, and this can hardly be meant. Is it in {other}?")


def _waterBoxFor(forcefield: CpHForceField) -> str:
    """The box of water with as many sites as the water of a force field, which is its template for a HOH."""
    water = forcefield._templates.get("HOH")
    return "tip3p" if water is None else {4: "tip4pew", 5: "tip5p"}.get(len(water.atoms), "tip3p")


@contextlib.contextmanager
def _adviceOnWater(waterModel: str) -> Iterator[None]:
    """What to do about water that OpenMM finds no template for. (It speaks of extra particles, or of another water that is a little like it.)"""
    try:
        yield
    except ValueError as error:
        if re.search(r"No template found for residue \d+ \(HOH\)", str(error)) is None:
            raise
        raise ValueError(f"The force field has no template for the water that the box was filled with ({waterModel}). Give the file of a water model as well, "
                         f"\"tip3p.xml\" with amber10-constph.xml and \"amber19/opc.xml\" with ff19SB-constph.xml, and leave waterModel= out: the box is then "
                         f"filled with that water. (If its file has another name for it than HOH, name the box by the number of its sites: \"tip3p\" for three, "
                         f"\"tip4pew\" for four, \"tip5p\" for five.)") from error


def _structureIn(path: Any) -> Any:
    """The structure in a file, PDB or mmCIF by its ending."""
    path = os.fspath(path)
    return app.PDBxFile(path) if path.lower().endswith((".cif", ".mmcif", ".pdbx")) else app.PDBFile(path)


def _solvatedCompound(source: Any, forcefield: CpHForceField, *, residues: Any = None, termini: Any = False,
                     waterModel: Optional[str] = None, padding: Any = 1.2, ionicStrength: Any = 0.0, neutralize: bool = False,
                     positiveIon: str = "Na+", negativeIon: str = "Cl-", platform: Any = None) -> CpHModeller:
    """The structure of a compound with its titratable hydrogens, in water: the first half of :func:`buildSolvatedModelCompound`."""
    padding, ionicStrength = inUnit(padding, "nanometer", "padding"), inUnit(ionicStrength, "molar", "ionicStrength")
    waterModel = waterModel or _waterBoxFor(forcefield)
    modeller = CpHModeller(source.topology, source.positions)
    # (in the first state of each site, for a force field whose sites have no model pKa yet as well)
    modeller.addTitratableHydrogens(forcefield, residues=residues, termini=termini, pH=None, platform=platform)
    # A model compound is built to be titrated. Without a site, calibrateReferenceEnergies would go
    # through the structure and give back nothing for it, without a word.
    if not modeller.getTitrationSites():
        raise ValueError(
            f"The model compound has no titration site: with residues={residues!r} and "
            f"termini={termini!r} nothing in the structure titrates under this force field. A side "
            f"chain inside a chain titrates when the force field has protonation states for its residue, "
            f"and a chain terminus only when termini= asks for it.")
    with _adviceOnWater(waterModel):
        modeller.addSolvent(
            forcefield, model=waterModel, padding=padding * u.nanometers,
            ionicStrength=ionicStrength * u.molar, neutralize=neutralize,
            positiveIon=positiveIon, negativeIon=negativeIon,
        )
        # (Up to OpenMM 8.5 addSolvent finds this out. From 8.6 on it is only found when the System is built.)
        for residue in forcefield.getUnmatchedResidues(modeller.topology):
            if residue.name == "HOH":
                raise ValueError(f"No template found for residue {residue.index} (HOH)")
    return modeller


def _simulationOf(modeller: CpHModeller, forcefield: CpHForceField, *, nonbondedCutoff: Any = 1.0, constraints: Any = app.HBonds,
                 rigidWater: bool = True, temperature: Any = 298.15 * u.kelvin, friction: Any = 1.0 / u.picoseconds,
                 timestep: Any = 2.0 * u.femtoseconds, minimize: bool = True, minimizeIterations: int = 0,
                 pressure: Optional[float] = None, barostatInterval: int = 25, equilibrationSteps: int = 0, pinned: bool = False,
                 moveSet: Any = None, referenceEnergies: Any = None, platform: Any = None, platformProperties: Any = None,
                 seed: Optional[int] = None, engine: Any = None) -> "CpHSimulation":
    """A compound in its box as a simulation that is ready to be sampled: the second half of :func:`buildSolvatedModelCompound`."""
    from ..cphsimulation import CpHSimulation                   # local: no top-level cphsimulation cycle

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


_BUNDLED_COMPOUNDS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "pdbs")

#: The compounds of the terminal families of ff19SB: alanine pentapeptides with the residue at the end that titrates and the other end capped.
_TERMINAL_COMPOUNDS = {
    "NTERM": "H-AAAAA-NH2.pdb", "NTERM_GLY": "H-GAAAA-NH2.pdb", "NTERM_PRO": "H-PAAAA-NH2.pdb",
    "CTERM": "Ac-AAAAA-OH.pdb", "CTERM_GLY": "Ac-AAAAG-OH.pdb", "CTERM_PRO": "Ac-AAAAP-OH.pdb",
}


def discoverModelCompounds(directory: Optional[str] = None,
                             pattern: str = "ACE-*-NME.pdb", termini: bool = False) -> Dict[str, str]:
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
    termini : bool, default=False
        Add the six compounds that Protonica has for the ends of a chain, by the names of the
        families in ff19SB (``"NTERM"``, ``"CTERM_PRO"``). They titrate with ``termini=True``.

    Returns
    -------
    dict
        ``{residueName: structure_path}``, sorted by name.
    """
    if directory is None:
        directory = _BUNDLED_COMPOUNDS
    found: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(directory, pattern))):
        stem = os.path.basename(path)
        if stem.startswith("ACE-") and stem.endswith("-NME.pdb"):
            name = stem[len("ACE-"):-len("-NME.pdb")]
        else:
            name = os.path.splitext(stem)[0]
        found[name] = path
    if termini:
        found.update({name: os.path.join(_BUNDLED_COMPOUNDS, file) for name, file in _TERMINAL_COMPOUNDS.items()})
    return found


def _checkedPKas(pKas: Optional[Mapping[str, Any]], forcefieldFiles: Sequence[str] = ()) -> Dict[str, Any]:
    """
    ``pKas=`` as a dict. A name that a residue has in structures, and its site not, is refused, and so is one that no site of a force field goes by: nobody
    would look for it.
    """
    for residue in pKas or {}:
        key = TITRATABLE_NAME_MAP.get(residue, residue)
        if key != residue:
            raise ValueError(f"pKas= goes by the keys of the titration sites, and that of {residue} is {key}.")
    if pKas and forcefieldFiles:
        forcefield = CpHForceField(*forcefieldFiles)
        known = dict.fromkeys(forcefield.getResidueFamily(name) or name for name in forcefield.listTitratableResidues())
        strange = [residue for residue in pKas if residue not in known]
        if strange:
            raise ValueError(f"pKas= names {', '.join(strange)}, and the sites of this force field go by {', '.join(known)}.")
    return dict(pKas or {})


def _tellStrangePKas(pKas: Mapping[str, Any], keys: Iterable[str], stacklevel: int = 3) -> None:
    """Warn of a pKa that no site has taken."""
    strange = [residue for residue in pKas if residue not in keys]
    if strange:
        warnings.warn(f"pKas= names {', '.join(strange)}, and the sites of the structures go by {', '.join(keys)}.", UserWarning, stacklevel=stacklevel)


def _setPKas(simulation: "CpHSimulation", pKas: Mapping[str, Any]) -> None:
    """Give a simulation the model pKa of those residues that are among its sites: a number for each, or ``{proton: number}``."""
    keys = {site.referenceKey for site in simulation.titrationSites}
    for residue, own in pKas.items():
        if residue in keys:
            for proton, pKa in (own.items() if isinstance(own, dict) else [(None, own)]):
                simulation.setReferencePKa(residue, pKa, proton=proton)


def _structureToDict(topology: app.Topology, positions: Any) -> Dict[str, Any]:
    """A structure in terms that JSON has, with every name, number and bond as it is."""
    residues = {residue: index for index, residue in enumerate(topology.residues())}
    box = topology.getPeriodicBoxVectors()
    return {
        "chains": [chain.id for chain in topology.chains()],
        "residues": [[residue.chain.index, residue.name, residue.id, residue.insertionCode] for residue in residues],
        "atoms": [[residues[atom.residue], atom.name, None if atom.element is None else atom.element.symbol, atom.id]
                  for atom in topology.atoms()],
        "bonds": [[first.index, second.index] for first, second in topology.bonds()],
        "box": None if box is None else np.array(box.value_in_unit(u.nanometer), dtype=float).tolist(),
        "positions": np.array(u.Quantity(positions).value_in_unit(u.nanometer) if not hasattr(positions, "value_in_unit")
                              else positions.value_in_unit(u.nanometer), dtype=float).tolist(),
    }


def _structureFromDict(record: Dict[str, Any]) -> CpHModeller:
    """The structure of a :func:`_structureToDict`."""
    topology = app.Topology()
    chains = [topology.addChain(id) for id in record["chains"]]
    residues = [topology.addResidue(name, chains[chain], id, insertionCode) for chain, name, id, insertionCode in record["residues"]]
    atoms = [topology.addAtom(name, None if symbol is None else app.Element.getBySymbol(symbol), residues[residue], id)
             for residue, name, symbol, id in record["atoms"]]
    for first, second in record["bonds"]:
        topology.addBond(atoms[first], atoms[second])
    if record["box"] is not None:
        topology.setPeriodicBoxVectors([mm.Vec3(*vector) for vector in record["box"]] * u.nanometer)
    return CpHModeller(topology, [mm.Vec3(*position) for position in record["positions"]] * u.nanometer)
