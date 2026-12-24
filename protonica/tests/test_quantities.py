"""
Dimensional arguments take an ``openmm.unit`` quantity or a bare number in OpenMM's unit.

One rule for the arguments below, and no unit in their names: ``padding=1.2`` and
``padding=12*angstrom`` ask for the same thing. What comes back out (an attribute, a field of a
result, a number in a file) is a plain number in the unit its description gives.
"""
import json
import math
import os

import openmm as mm
import pytest
from openmm import app, unit

from protonica import DATA_DIR
from protonica._quantities import inUnit
from protonica.calibration import (boltzmannCombineReferenceEnergies, buildSolvatedModelCompound,
                                   combineChannel, discoverModelCompounds, refineReferenceEnergy,
                                   writeReferenceEnergies)
from protonica.cphforcefield import CpHForceField
from protonica.hybrid import HybridGBEngine, debyeKappa
from protonica.io import loadLog
from protonica.moves import MoveSet
from protonica.protonationbuilder import ProtonationBuilder, _thresholdInDegrees
from protonica.reporters import FrameLogReporter, ProtonationReporter
from protonica.ncmc import NCMCEngine

REFERENCE = mm.Platform.getPlatformByName("Reference")
_DATA = str(DATA_DIR)
_BLANK = {"metadata": {"units": "kJ/mol"}, "residues": {}}


# ---------------------------------------------------------------------------
# The one place where an argument becomes a number
# ---------------------------------------------------------------------------

def test_a_quantity_is_converted_and_a_bare_number_is_taken_as_it_is():
    assert inUnit(12.0 * unit.angstrom, "nanometer", "padding") == pytest.approx(1.2)
    assert inUnit(1.2, "nanometer", "padding") == 1.2
    assert inUnit(3, "nanometer", "padding") == 3.0 and isinstance(inUnit(3, "nanometer", "padding"), float)
    assert inUnit(1.0 * unit.atmosphere, "bar", "pressure") == pytest.approx(1.01325)
    assert inUnit(150.0 * unit.millimolar, "molar", "ionicStrength") == pytest.approx(0.15)
    # Whatever is one number is a number: numpy's scalars, what numpy.load returns for one, a Decimal.
    import decimal
    import numpy as np
    for number in (np.float32(1.5), np.int64(2), np.array(1.5), decimal.Decimal("1.5")):
        assert inUnit(number, "nanometer", "padding") == float(number)
    # An argument that may be left out says so; any other has to be given.
    assert inUnit(None, "bar", "pressure", optional=True) is None
    with pytest.raises(TypeError, match="padding has to be given"):
        inUnit(None, "nanometer", "padding")


def test_a_count_is_any_whole_number_and_nothing_else():
    # int() alone would cut 2.5 down to 2 and take True for 1. A whole number written as a float
    # (1e6 steps) is a count, as it is for OpenMM's step().
    import decimal
    import numpy as np
    from protonica._quantities import checkedCount
    import fractions
    for taken in (5, np.int64(5), np.uint8(5), 5.0, np.float64(5.0), np.float32(5.0), 1e6, -0.0,
                  np.longdouble(5), np.array(5), np.array(5.0)):
        count = checkedCount(taken, "steps")
        assert count == int(taken) and type(count) is int
    assert checkedCount(np.longdouble(2) ** 60, "steps") == 2 ** 60
    # A whole number that a wider float holds and a double does not is the number it is: by way of
    # float() it would come out as its neighbour.
    odd = np.longdouble(2) ** 63 + np.longdouble(1)
    if odd != np.longdouble(2) ** 63:                      # equal where a long double is a double
        assert checkedCount(odd, "steps") == 2 ** 63 + 1
    # A float wider than Python's is asked as it is: float() would round this fraction away.
    wide = np.longdouble(2) ** 60 + np.longdouble(0.5)
    fraction_kept = wide != np.floor(wide)                 # false where a long double is a double
    for refused in (2.5, np.float64(2.5), float("inf"), float("-inf"), float("nan"), np.float64("nan"),
                    np.float32("inf"), np.longdouble("nan"), np.array(2.5), np.array([5]), np.array([5.0]),
                    True, False, np.True_, np.array(True), "5", b"5", None, [5], 5 + 0j,
                    decimal.Decimal(5), fractions.Fraction(5, 1)) + ((wide,) if fraction_kept else ()):
        with pytest.raises(TypeError, match="steps has to be a whole number of MD steps, not"):
            checkedCount(refused, "steps", of=" of MD steps")
    for small in (0, 0.0, -3, -3.0):
        with pytest.raises(ValueError, match="steps has to be at least 1, not -?[03]; call another"):
            checkedCount(small, "steps", least=1, hint="; call another")


def test_the_wrong_dimension_and_what_is_no_number_are_refused_by_name():
    with pytest.raises(TypeError, match="padding must be a quantity compatible with nanometer"):
        inUnit(1.2 * unit.kelvin, "nanometer", "padding")
    import numpy as np
    for nonsense in ("1.2", True, [1.2], np.array([1.2]), object()):
        with pytest.raises(TypeError, match="padding must be an openmm.unit quantity or a number"):
            inUnit(nonsense, "nanometer", "padding")


# ---------------------------------------------------------------------------
# The arguments that carried a unit in their name
# ---------------------------------------------------------------------------

def _cysteine(**settings):
    pdbs = discoverModelCompounds(os.path.join(_DATA, "pdbs"))
    import random
    random.seed(7)                                                    # Modeller places hydrogens and ions
    return buildSolvatedModelCompound(
        app.PDBFile(pdbs["CYS"]), CpHForceField(os.path.join(_DATA, "amber10-constph.xml")),
        hydrodefXML=os.path.join(_DATA, "carboxylprotons.xml"), extraForcefieldFiles=["tip3p.xml"],
        minimize=False, platform=REFERENCE, referenceEnergies=dict(_BLANK),
        engine=NCMCEngine(perturbationSteps=4, propagationSteps=2),
        **{"seed": 7, **settings})                                        # the seed a barostat is given


def test_the_model_compound_builder_takes_quantities_and_numbers_alike():
    # In the unit a bare number is read in, the two are the same request, to the last bit.
    numbers = _cysteine(padding=0.8, nonbondedCutoff=0.7, ionicStrength=0.1, pressure=1.5)
    quantities = _cysteine(padding=0.8 * unit.nanometer, nonbondedCutoff=0.7 * unit.nanometer,
                           ionicStrength=0.1 * unit.molar, pressure=1.5 * unit.bar)
    assert mm.XmlSerializer.serialize(quantities.system) == mm.XmlSerializer.serialize(numbers.system)

    # In another unit the value is converted.
    converted = _cysteine(padding=8.0 * unit.angstrom, nonbondedCutoff=7.0 * unit.angstrom,
                          pressure=1.0 * unit.atmosphere)
    nonbonded = next(f for f in converted.system.getForces() if isinstance(f, mm.NonbondedForce))
    barostat = next(f for f in converted.system.getForces() if isinstance(f, mm.MonteCarloBarostat))
    assert nonbonded.getCutoffDistance().value_in_unit(unit.nanometer) == pytest.approx(0.7)
    assert barostat.getDefaultPressure().value_in_unit(unit.bar) == pytest.approx(1.01325)
    with pytest.raises(TypeError, match="padding"):
        _cysteine(padding=300.0 * unit.kelvin)


def test_the_model_compound_builder_repeats_from_its_seed():
    # The structure repeats from Python's random.seed (Modeller), and everything the simulation
    # draws afterwards, the starting velocities included, from seed=.
    def velocities(seed):
        simulation = _cysteine(padding=0.8, nonbondedCutoff=0.7, seed=seed)
        assert simulation.seed == seed
        return simulation.context.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
            unit.nanometer / unit.picosecond)

    first, again, other = velocities(7), velocities(7), velocities(8)
    assert first.any() and (first == again).all() and not (first == other).all()


def test_a_log_header_records_the_ionic_strength_in_mol_per_litre(tmp_path):
    simulation = _cysteine(padding=0.8, nonbondedCutoff=0.7)
    path = str(tmp_path / "states.pro")
    simulation.pH = 8.5
    states = ProtonationReporter(path, 1, ionicStrength=150.0 * unit.millimolar, sync=False)
    states.describeNextReport(simulation)       # opens the log, as the simulation's first step would
    states.close()
    assert loadLog(path)["ionic_strength_M"] == pytest.approx(0.15)   # the key is the file's own
    reporter = FrameLogReporter(app.StateDataReporter(os.devnull, 1, step=True), str(tmp_path / "frames.pro"),
                                ionicStrength=0.2 * unit.molar)
    assert reporter._ionic_strength_M == pytest.approx(0.2)
    assert FrameLogReporter(app.StateDataReporter(os.devnull, 1, step=True), str(tmp_path / "other.pro"),
                            ionicStrength=0.3)._ionic_strength_M == 0.3


def test_reference_energies_record_their_conditions_in_kelvin_and_mol_per_litre(tmp_path):
    for name, temperature, ionic in (("quantities", 300.0 * unit.kelvin, 100.0 * unit.millimolar),
                                     ("numbers", 300.0, 0.1)):
        path = str(tmp_path / f"{name}.json")
        writeReferenceEnergies(path, {"CYS": {"default": 1.5}}, forcefield="other", waterModel="tip3p",
                               model="charge_accumulation", temperature=temperature, ionicStrength=ionic)
        conditions = json.load(open(path))["metadata"]["conditions"]
        assert conditions["temperature"] == pytest.approx(300.0)
        assert conditions["ionic_strength"] == pytest.approx(0.1)
        assert conditions["units"] == {"temperature": "K", "ionic_strength": "mol/L"}


def test_the_move_set_keeps_its_cutoff_as_a_number_in_nm():
    assert MoveSet(cutoff=2.0 * unit.angstrom).cutoff == pytest.approx(0.2)
    assert MoveSet(cutoff=0.25).cutoff == 0.25
    assert MoveSet().cutoff == 0.2
    with pytest.raises(ValueError, match="cutoff must be non-negative"):
        MoveSet(cutoff=-0.1 * unit.nanometer)
    with pytest.raises(TypeError, match="cutoff"):
        MoveSet(cutoff=1.0 * unit.picosecond)
    with pytest.raises(TypeError, match="cutoff has to be given"):
        MoveSet(cutoff=None)


def test_the_hybrid_options_keep_plain_numbers():
    options = HybridGBEngine(saltConcentration=150.0 * unit.millimolar, carboxylateRadius=1.3 * unit.angstrom)
    assert options.saltConcentration == pytest.approx(0.15) and isinstance(options.saltConcentration, float)
    assert options.carboxylateRadius == pytest.approx(0.13)
    assert HybridGBEngine().saltConcentration == 0.1 and HybridGBEngine().carboxylateRadius == 0.13
    assert HybridGBEngine(carboxylateRadius=None).carboxylateRadius is None
    with pytest.raises(ValueError, match="carboxylateRadius"):
        HybridGBEngine(carboxylateRadius=1.3)                       # 1.3 nm: an angstrom value without its unit
    with pytest.raises(TypeError, match="saltConcentration has to be given"):
        HybridGBEngine(saltConcentration=None)
    kappa = debyeKappa(0.1, 78.5, 300.0 * unit.kelvin)
    assert debyeKappa(100.0 * unit.millimolar, 78.5, 300.0 * unit.kelvin) == pytest.approx(kappa)
    assert debyeKappa(0.1, 78.5, 300.0) == kappa                     # a bare temperature is in K
    assert kappa > 0.0 and debyeKappa(0.0 * unit.molar, 78.5, 300.0 * unit.kelvin) == 0.0


def test_a_temperature_is_a_quantity_or_a_number_in_kelvin_wherever_one_is_taken():
    # These took one form only: a number in the two combining functions, a quantity in the refinement.
    deltas, stds = [10.0, 12.0, 11.0], [0.2, 0.3, 0.1]
    for combine in (boltzmannCombineReferenceEnergies, combineChannel):
        number = combine(deltas, stds, 300.0)
        quantity = combine(deltas, stds, 300.0 * unit.kelvin)
        assert number[0] == quantity[0] and number[1] == quantity[1]
        assert combine(deltas, stds, 250.0)[0] != number[0]          # and it is used
    assert refineReferenceEnergy(-100.0, 0.6, 300.0) == refineReferenceEnergy(-100.0, 0.6, 300.0 * unit.kelvin)
    assert refineReferenceEnergy(-100.0, 0.6, 300.0) != refineReferenceEnergy(-100.0, 0.6, 250.0)
    with pytest.raises(TypeError, match="temperature"):
        refineReferenceEnergy(-100.0, 0.6, 1.0 * unit.nanometer)


def test_the_carboxyl_checks_threshold_is_an_angle_between_0_and_180_degrees():
    # The number the check works with, in degrees: a quantity is converted, a bare number is radians.
    assert _thresholdInDegrees(90.0 * unit.degrees) == pytest.approx(90.0)
    assert _thresholdInDegrees(1.0 * unit.radian) == pytest.approx(math.degrees(1.0))
    assert _thresholdInDegrees(math.pi / 2) == pytest.approx(90.0)
    assert _thresholdInDegrees(1.0) == pytest.approx(math.degrees(1.0))
    assert _thresholdInDegrees(0.0) == 0.0 and _thresholdInDegrees(180.0 * unit.degrees) == pytest.approx(180.0)
    # Degrees given without their unit, and anything else no dihedral can exceed or fall below.
    with pytest.raises(ValueError, match="read in radians"):
        _thresholdInDegrees(90.0)
    for outside in (200.0 * unit.degrees, 4.0 * unit.radian, -1.0, -10.0 * unit.degrees):
        with pytest.raises(ValueError, match="between 0 and 180 degrees"):
            _thresholdInDegrees(outside)
    with pytest.raises(TypeError, match="threshold"):
        _thresholdInDegrees(1.0 * unit.nanometer)


def test_the_carboxyl_check_takes_its_threshold_as_a_quantity():
    pdbs = discoverModelCompounds(os.path.join(_DATA, "pdbs"))
    forcefield = CpHForceField(os.path.join(_DATA, "amber10-constph.xml"))
    builder = ProtonationBuilder(app.PDBFile(pdbs["ASP"]), forcefield,
                                 hydrodefXML=os.path.join(_DATA, "carboxylprotons.xml"))
    titratable = [index for index, _name in builder.findTitratableResidues()]
    builder.initializeTitrationSites(titratable, addHydrogen=True, autoFixH=True, verbose=False,
                                     platform=REFERENCE)
    default = builder.checkAndFixCarboxylHydrogenOrientation(verbose=False)
    assert default                                                   # the aspartate was looked at
    assert builder.checkAndFixCarboxylHydrogenOrientation(threshold=90.0 * unit.degrees, verbose=False) == default
    with pytest.raises(ValueError, match="read in radians"):
        builder.checkAndFixCarboxylHydrogenOrientation(threshold=90.0, verbose=False)
