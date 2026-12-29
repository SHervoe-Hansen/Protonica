"""
Find the model compounds and prepare them in a box of water for the sampling.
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

if TYPE_CHECKING:  # only for type hints, because a runtime import would be circular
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
    Prepare a solvated simulation of a model compound that is ready for :func:`calibrateSite`.

    The titratable sites of ``source`` (e.g. a capped ACE-X-NME structure) are created with a
    :class:`~protonica.modeller.CpHModeller`. The compound is then solvated in a box of explicit
    water with PME, and minimized. The result is a :class:`~protonica.cphsimulation.CpHSimulation`
    on the chosen platform. Its sites are in the order of their residues.

    Parameters
    ----------
    source : object
        The structure of the model compound, usually a capped single residue. It can be any object
        with ``.topology`` and ``.positions``, such as an ``openmm.app.PDBFile`` or a ``Modeller``.
    forcefield : CpHForceField
        The constant-pH force field. It must have the parameters of the water model. If it does not
        contain them yet, pass the XML files for the water and the ions with
        ``extraForcefieldFiles`` (e.g. ``["tip3p.xml"]``). They are loaded into this object.
    extraForcefieldFiles : sequence of str, optional
        Additional XML files (water, ions) that are loaded into ``forcefield`` before the solvation.
    residues : list, optional
        The side chains to titrate, as in
        :meth:`~protonica.modeller.CpHModeller.addTitratableHydrogens`. ``None`` (the default)
        selects every residue that titrates. A list can contain residue names (``"ASP"``) and
        ``Residue`` objects of ``source.topology``. An empty list selects none.
    termini : bool or list, default=False
        The chain termini to titrate, as in the same method. ``False`` selects none, and ``True``
        selects every terminus that the force field titrates. A list must contain pairs of the form
        ``(residue, "N" or "C")`` with ``Residue`` objects of ``source.topology``.
    waterModel : str, optional
        The water box for :meth:`~protonica.modeller.CpHModeller.addSolvent`. The default is the box
        with as many sites as the water of the force field. This is ``"tip3p"`` for three sites,
        ``"tip4pew"`` for four (OPC) and ``"tip5p"`` for five.
    padding : openmm.unit.Quantity or float, default=1.2 nm
        The solvent padding (a bare number is in nm). It must keep the edge of the box longer than
        ``2 * nonbondedCutoff``.
    ionicStrength : openmm.unit.Quantity or float, default=0
        The ionic strength of the added salt (a bare number is in mol/L).
    neutralize : bool, default=False
        Whether ``addSolvent`` adds ions that compensate the net charge of the compound in the first
        state of its sites. A compound that starts neutral, such as a protonated aspartic acid, gets
        none. The ions keep their charge when a site is titrated, so the charge of the box still
        changes by one. With both settings, this change is compensated by the uniform background of
        the lattice sum. The co-ion scheme, in which an ion takes the opposite step, is not
        implemented.
    positiveIon, negativeIon : str, default="Na+", "Cl-"
        Names of the ions for the salt and the neutralization.
    nonbondedCutoff : openmm.unit.Quantity or float, default=1.0 nm
        The real-space cutoff of PME (a bare number is in nm).
    constraints : object, default=openmm.app.HBonds
        The constraints for ``createSystem``.
    rigidWater : bool, default=True
        Whether water is rigid.
    temperature, friction, timestep : openmm.unit.Quantity
        The temperature of the thermostat, the Langevin friction and the MD time step of the
        integrator. The time step is used for the dynamics and for the switches.
    minimize : bool, default=True
        Whether to minimize the energy after the system has been built.
    minimizeIterations : int, default=0
        ``maxIterations`` for the minimizer. ``0`` minimizes until convergence. Do not set a small
        limit with OpenMM 8.4. Its minimizer can then stop without an error and leave the structure
        as it was.
    pressure : openmm.unit.Quantity or float, optional
        The pressure (a bare number is in bar) of a ``MonteCarloBarostat``, which is added to the
        System before the Context is built. With ``None`` (the default) the box keeps the density
        that ``addSolvent`` gives it. In the box of a compound, this density is 6 to 8 % too low.
        For a run at 1 bar, the reference energy of cysteine is then 4.6 kJ/mol (0.8 pKa units) too
        high, and that of lysine is not changed.

        Set the pressure (1.0) to sample the lambda windows at constant pressure. The density
        relaxes in the first few picoseconds. **A reference energy that was calibrated at constant
        pressure is for runs at constant pressure.** A reference energy from a box as ``addSolvent``
        packed it is for runs in such a box.
    barostatInterval : int, default=25
        The number of steps between two volume moves that the barostat attempts. It is ignored
        without ``pressure``.
    equilibrationSteps : int, default=0
        MD steps that are run once after the minimization, before the simulation is returned. They
        relax the density, and every lambda window then starts from the same equilibrated box. With
        ``pressure`` these steps are run at constant pressure, and without it at constant volume
        (NVT).
    pinBoxAfterEquilibration : bool, default=False
        Sample at constant volume. After the ``equilibrationSteps``, the box is set to its mean
        volume over the second half of these steps, and the barostat is switched off. A calibration
        and the run that uses it must have the same density, but they do not need the same ensemble.
        At 1 bar the two free energies differ by ``p dV``, which is about 0.0015 kJ/mol.

        The mean needs some time. The volume of the box of a compound fluctuates by 1.3 %, which
        corresponds to 0.9 kJ/mol for cysteine. A mean over 50 ps is still off by 0.3 %, and one
        over 250 ps by 0.14 %. The option is ignored without ``pressure``.
    moveSet : MoveSet, optional
        The move set for the :class:`~protonica.cphsimulation.CpHSimulation`. The default moves
        single sites, which is the only possible move for a compound with one site.
    referenceEnergies : ReferenceEnergies, str or os.PathLike, optional
        The table of reference energies, or the path of its file. It is passed on to
        :class:`~protonica.cphsimulation.CpHSimulation`. Without it, the simulation uses the bundled
        table for the force field of the compound, the water of the box and the engine. If there is
        no such table, the simulation is not created. For a calibration, pass a blank table
        (``ReferenceEnergies()``), as :func:`calibrateReferenceEnergies` does.
    platform : openmm.Platform, optional
        The compute platform (e.g. CUDA) for adding the hydrogens and for the simulation.
    platformProperties : dict, optional
        The properties of the given platform. On a GPU, the simulation computes in mixed precision,
        unless another precision is given here (see
        :class:`~protonica.cphsimulation.CpHSimulation`).
    engine : NCMCEngine or HybridGBEngine, optional
        The engine that carries out the titration moves. It is passed on to
        :class:`~protonica.cphsimulation.CpHSimulation`. An :class:`~protonica.ncmc.NCMCEngine`
        contains the length of the switch and the atoms that are held fixed during it. These
        settings only affect the switches of the validation, and not the dynamics of the estimator.
        With a :class:`~protonica.hybrid.HybridGBEngine`, :func:`calibrateSite` estimates the
        reference energies of the hybrid engine (GB). ``None`` means ``NCMCEngine()``. Anything that
        is not an engine is refused before anything is built.
    seed : int, optional
        The seed of the simulation (see :class:`~protonica.cphsimulation.CpHSimulation`). It also
        determines the starting velocities. ``None`` draws a new seed and stores it as
        ``simulation.seed``. The seed does not affect the positions of the hydrogens and ions that
        are placed while the structure is built. The ``Modeller`` of OpenMM draws them with the
        ``random`` module of Python, and ``random.seed`` makes them reproducible.

    Returns
    -------
    CpHSimulation
        A minimized, solvated simulation of the model compound with velocities. It is ready for
        :func:`calibrateSite` and :func:`titrationFraction`.

    Raises
    ------
    ValueError
        If the structure has no titration site, because ``residues`` and ``termini`` select nothing
        in it that titrates under the force field. Examples are a side chain that the structure does
        not have, a terminus with a force field that has no states for termini, and a terminus that
        was not selected. This error is raised before anything is solvated.

        The error is also raised if ``pinBoxAfterEquilibration`` is set with a ``pressure`` but
        without ``equilibrationSteps``.
    TypeError
        If ``engine`` is not an engine, or if
        :meth:`~protonica.modeller.CpHModeller.addTitratableHydrogens` does not accept ``residues``
        or ``termini``.
    """
    from ..cphsimulation import _checkedEngine                  # imported here to avoid a circular import

    # Anything that is not an engine is refused here, in the same way as in CpHSimulation. This
    # happens before files are loaded into the force field and before the structure is built.
    engine = _checkedEngine(engine)

    # The arguments can be Quantities or bare numbers. They are checked before a file is loaded. The
    # lengths, the ionic strength and the pressure are plain numbers from here on.
    _checkNumbers(temperature=temperature, pressure=pressure, ionicStrength=ionicStrength, padding=padding, nonbondedCutoff=nonbondedCutoff,
                  timestep=timestep)
    padding = inUnit(padding, "nanometer", "padding")
    nonbondedCutoff = inUnit(nonbondedCutoff, "nanometer", "nonbondedCutoff")
    ionicStrength = inUnit(ionicStrength, "molar", "ionicStrength")
    pressure = inUnit(pressure, "bar", "pressure", optional=True)
    pinned = pinBoxAfterEquilibration and pressure is not None
    if pinned and equilibrationSteps < 1:
        raise ValueError("pinBoxAfterEquilibration fixes the box at its mean volume during the equilibration, so "
                         "it needs equilibrationSteps. Without them, the box would keep the density that "
                         "addSolvent gives it.")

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


#: The plausible ranges for numbers without a unit. Each entry contains the assumed unit, the lowest
#: and the highest plausible value, and the unit that was probably meant if a number is outside of
#: this range.
_PLAUSIBLE = {
    "temperature": ("K", 200.0, 800.0, "degrees Celsius"),
    "pressure": ("bar", 0.0, 2.0e4, "Pa"),
    "ionicStrength": ("mol/L", 0.0, 10.0, "mmol/L"),
    "padding": ("nm", 0.0, 6.0, "angstrom"),
    "nonbondedCutoff": ("nm", 0.0, 4.0, "angstrom"),
    "timestep": ("ps", 0.0, 0.02, "fs"),
}


def _checkNumbers(**values: Any) -> None:
    """Refuse a number without a unit if it is not plausible in the assumed unit. A number with a
    unit is always accepted."""
    for name, value in values.items():
        if name in _PLAUSIBLE and isinstance(value, (int, float)):
            unit, lowest, highest, other = _PLAUSIBLE[name]
            if not lowest <= value <= highest:
                raise ValueError(f"{name} = {value:g}: a number without a unit is in {unit} here, so this value "
                                 f"is probably wrong. Is it in {other}?")


def _waterBoxFor(forcefield: CpHForceField) -> str:
    """Return the water box with as many sites as the water of a force field, which is its template
    for HOH."""
    water = forcefield._templates.get("HOH")
    return "tip3p" if water is None else {4: "tip4pew", 5: "tip5p"}.get(len(water.atoms), "tip3p")


@contextlib.contextmanager
def _adviceOnWater(waterModel: str) -> Iterator[None]:
    """Explain what to do if OpenMM finds no template for the water.

    The original message of OpenMM only mentions extra particles, or another water that is similar."""
    try:
        yield
    except ValueError as error:
        if re.search(r"No template found for residue \d+ \(HOH\)", str(error)) is None:
            raise
        raise ValueError(f"The force field has no template for the water in the box ({waterModel}). Add the file "
                         'of a water model, which is "tip3p.xml" for amber10-constph.xml and "amber19/opc.xml" '
                         "for ff19SB-constph.xml, and leave out waterModel=. The box is then filled with this "
                         "water. If the file does not use the name HOH for its water, set waterModel= by the "
                         'number of sites: "tip3p" for three, "tip4pew" for four and "tip5p" for five.') from error


def _structureIn(path: Any) -> Any:
    """Return the structure in a PDB or mmCIF file. The ending of the name determines the format."""
    path = os.fspath(path)
    return app.PDBxFile(path) if path.lower().endswith((".cif", ".mmcif", ".pdbx")) else app.PDBFile(path)


def _solvatedCompound(source: Any, forcefield: CpHForceField, *, residues: Any = None, termini: Any = False,
                     waterModel: Optional[str] = None, padding: Any = 1.2, ionicStrength: Any = 0.0, neutralize: bool = False,
                     positiveIon: str = "Na+", negativeIon: str = "Cl-", platform: Any = None) -> CpHModeller:
    """Return the structure of a compound with its titratable hydrogens and with water.

    This is the first half of :func:`buildSolvatedModelCompound`."""
    padding, ionicStrength = inUnit(padding, "nanometer", "padding"), inUnit(ionicStrength, "molar", "ionicStrength")
    waterModel = waterModel or _waterBoxFor(forcefield)
    modeller = CpHModeller(source.topology, source.positions)
    # With pH=None each site is in its first state. This also works for a force field whose sites
    # have no model pKa yet.
    modeller.addTitratableHydrogens(forcefield, residues=residues, termini=termini, pH=None, platform=platform)
    # A model compound is built to be titrated, so it must have a site. Otherwise
    # calibrateReferenceEnergies would process the structure and return no value for it, without any
    # message.
    if not modeller.getTitrationSites():
        raise ValueError(
            f"The model compound has no titration site. With residues={residues!r} and termini={termini!r}, "
            "nothing in the structure titrates with this force field. A side chain inside a chain titrates if "
            "the force field has protonation states for its residue. A chain terminus titrates only if it is "
            "selected with termini=.")
    with _adviceOnWater(waterModel):
        modeller.addSolvent(
            forcefield, model=waterModel, padding=padding * u.nanometers,
            ionicStrength=ionicStrength * u.molar, neutralize=neutralize,
            positiveIon=positiveIon, negativeIon=negativeIon,
        )
        # Up to OpenMM 8.5, addSolvent finds this error. From OpenMM 8.6 on, it is only found when
        # the System is built.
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
    """Return the simulation of a compound in its box, ready to be sampled.

    This is the second half of :func:`buildSolvatedModelCompound`."""
    from ..cphsimulation import CpHSimulation                   # imported here to avoid a circular import

    system = forcefield.createSystem(
        modeller.topology, nonbondedMethod=app.PME,
        nonbondedCutoff=nonbondedCutoff * u.nanometers,
        constraints=constraints, rigidWater=rigidWater,
    )

    # The barostat must be in the System before the Context is built. It is added here and not left
    # to the caller, because the density matters. The addSolvent method of Modeller packs the box
    # several percent too loosely, and this changes the Delta G_ref of cysteine by 4.6 kJ/mol (0.8
    # pKa units). The barostat does not act during an NCMC switch. The switching propagator has no
    # addUpdateContextState, and protonica.ncmc.suspendBarostats sets the frequency to zero for the
    # duration of the switch. The switch is therefore still a volume-preserving map at fixed volume,
    # as the calculation of the work assumes.
    #
    # The lambda windows are sampled at constant pressure on purpose, and the box is not pinned by
    # default. The fluctuation theorem is still exact for a volume-preserving switch that starts
    # from the isothermal-isobaric ensemble:
    # - At a given volume V, P_f(W|V)/P_r(-W|V) = exp[beta(W - dF(V))].
    # - For the volumes of the two end states, P_A(V)/P_B(V) = exp[beta dF(V)] exp[-beta dG].
    # - The terms with dF(V) cancel, which leaves P_f(W)/P_r(-W) = exp[beta(W - dG)].
    # The result is the free energy at constant pressure.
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
    # The density is relaxed once here. Every lambda window then starts from the same equilibrated
    # box and does not have to relax it again.
    if pinned:
        _equilibrateAndPin(simulation, barostat, equilibrationSteps)
    elif equilibrationSteps:
        simulation.step(equilibrationSteps)
    return simulation


def _equilibrateAndPin(simulation: "CpHSimulation", barostat: mm.MonteCarloBarostat, steps: int) -> None:
    """
    Run ``steps`` steps at constant pressure, set the box to its mean volume over the second half of
    them, and switch the ``barostat`` off.

    The volume at the last step is not suitable, because it is a single value from a distribution
    that is 1.3 % wide in the box of a compound. The box is scaled in the same way as by the
    barostat, with every molecule moved as a whole.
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
    # A frequency of zero takes effect in the existing Context. protonica.ncmc.suspendBarostats
    # relies on this as well.
    barostat.setFrequency(0)


_BUNDLED_COMPOUNDS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "pdbs")

#: The compounds for the terminal families of ff19SB. They are alanine pentapeptides that have the
#: residue of the family at the end that titrates. The other end is capped.
_TERMINAL_COMPOUNDS = {
    "NTERM": "H-AAAAA-NH2.pdb", "NTERM_GLY": "H-GAAAA-NH2.pdb", "NTERM_PRO": "H-PAAAA-NH2.pdb",
    "CTERM": "Ac-AAAAA-OH.pdb", "CTERM_GLY": "Ac-AAAAG-OH.pdb", "CTERM_PRO": "Ac-AAAAP-OH.pdb",
}


def discoverModelCompounds(directory: Optional[str] = None,
                             pattern: str = "ACE-*-NME.pdb", termini: bool = False) -> Dict[str, str]:
    """
    Find the structures of capped model compounds in a directory and return their paths by residue
    name.

    A file ``ACE-<NAME>-NME.pdb`` is returned as ``{NAME: path}``. For example, the name for
    ``ACE-ASP-NME.pdb`` is ``"ASP"``. The structures contain standard residue names. The modeller
    changes them to the constant-pH names (ASP to AS4, HIS to HIP, ...) when it creates the site.

    Parameters
    ----------
    directory : str, optional
        The directory to search. The default is the one with the capped model compounds that come
        with Protonica (``protonica/data/pdbs``).
    pattern : str, optional
        The glob pattern for the capped model compounds. The default is ``"ACE-*-NME.pdb"``.
    termini : bool, default=False
        Also return the six compounds that Protonica has for the ends of a chain. Their names are
        those of the families in ff19SB (e.g. ``"NTERM"``, ``"CTERM_PRO"``). They are titrated with
        ``termini=True``.

    Returns
    -------
    dict
        ``{residueName: structure_path}``, sorted by name. With ``termini=True`` the compounds for
        the ends of a chain come last.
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
    Return ``pKas=`` as a dict, and refuse the names that cannot be used.

    A name is refused if structures use it for a residue but its site has a different one. A name is
    also refused if no site of the force field has it, because its value would never be used.
    """
    for residue in pKas or {}:
        key = TITRATABLE_NAME_MAP.get(residue, residue)
        if key != residue:
            raise ValueError(f"The keys of pKas= must be the keys of the titration sites. The key of {residue} is "
                             f"{key}.")
    if pKas and forcefieldFiles:
        forcefield = CpHForceField(*forcefieldFiles)
        known = dict.fromkeys(forcefield.getResidueFamily(name) or name for name in forcefield.listTitratableResidues())
        strange = [residue for residue in pKas if residue not in known]
        if strange:
            raise ValueError(f"pKas= contains {', '.join(strange)}, but the sites of this force field have the "
                             f"keys {', '.join(known)}.")
    return dict(pKas or {})


def _tellStrangePKas(pKas: Mapping[str, Any], keys: Iterable[str], stacklevel: int = 3) -> None:
    """Warn about pKa values that no site has used."""
    strange = [residue for residue in pKas if residue not in keys]
    if strange:
        warnings.warn(f"pKas= contains {', '.join(strange)}, but the sites of the structures have the keys "
                      f"{', '.join(keys)}.", UserWarning, stacklevel=stacklevel)


def _setPKas(simulation: "CpHSimulation", pKas: Mapping[str, Any]) -> None:
    """Set the model pKa of the residues that are among the sites of a simulation. Each value is a
    number or ``{proton: number}``."""
    keys = {site.referenceKey for site in simulation.titrationSites}
    for residue, own in pKas.items():
        if residue in keys:
            for proton, pKa in (own.items() if isinstance(own, dict) else [(None, own)]):
                simulation.setReferencePKa(residue, pKa, proton=proton)


def _structureToDict(topology: app.Topology, positions: Any) -> Dict[str, Any]:
    """Convert a structure to types that JSON supports. All names, numbers and bonds are kept as
    they are."""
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
    """Return the structure from a dict that :func:`_structureToDict` has made."""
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
