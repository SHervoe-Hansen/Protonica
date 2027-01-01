"""
Dimensional arguments take an ``openmm.unit`` quantity or a bare number in OpenMM's unit.

The same rule holds for the arguments below, and none has a unit in its name. ``padding=1.2`` and
``padding=12*angstrom`` mean the same. Outputs, such as an attribute, a field of a result or a
number in a file, are plain numbers in the unit that their description gives.
"""
import json
import os

import openmm as mm
import pytest
from openmm import app, unit

from protonica import DATA_DIR
from protonica._quantities import inUnit
from protonica.calibration import (boltzmannCombineReferenceEnergies, buildSolvatedModelCompound,
                                   combineChannel, discoverModelCompounds, refineReferenceEnergy)
from protonica.cphforcefield import CpHForceField
from protonica.hybrid import HybridGBEngine, debyeKappa
from protonica.io import loadLog
from protonica.moves import MoveSet
from protonica.reporters import FrameLogReporter, ProtonationReporter
from protonica.ncmc import NCMCEngine
from protonica.referenceenergies import ReferenceEnergies

REFERENCE = mm.Platform.getPlatformByName("Reference")
_DATA = str(DATA_DIR)
_BLANK = ReferenceEnergies()


# ---------------------------------------------------------------------------
# Conversion of an argument to a number
# ---------------------------------------------------------------------------

def test_quantity_is_converted_and_bare_number_kept():
    assert inUnit(12.0 * unit.angstrom, "nanometer", "padding") == pytest.approx(1.2)
    assert inUnit(1.2, "nanometer", "padding") == 1.2
    assert inUnit(3, "nanometer", "padding") == 3.0 and isinstance(inUnit(3, "nanometer", "padding"), float)
    assert inUnit(1.0 * unit.atmosphere, "bar", "pressure") == pytest.approx(1.01325)
    assert inUnit(150.0 * unit.millimolar, "molar", "ionicStrength") == pytest.approx(0.15)
    # Any single number counts as a number, such as numpy scalars, what numpy.load returns for one,
    # or a Decimal.
    import decimal
    import numpy as np
    for number in (np.float32(1.5), np.int64(2), np.array(1.5), decimal.Decimal("1.5")):
        assert inUnit(number, "nanometer", "padding") == float(number)
    # An optional argument can be declared so. All others must be given.
    assert inUnit(None, "bar", "pressure", optional=True) is None
    with pytest.raises(TypeError, match=r"padding is missing\. Give"):
        inUnit(None, "nanometer", "padding")


def test_count_accepts_only_whole_numbers():
    # int() alone would truncate 2.5 to 2 and take True for 1. A whole number written as a float
    # (1e6 steps) is a valid count, as for the step() of OpenMM.
    import decimal
    import numpy as np
    from protonica._quantities import checkedCount
    import fractions
    for taken in (5, np.int64(5), np.uint8(5), 5.0, np.float64(5.0), np.float32(5.0), 1e6, -0.0,
                  np.longdouble(5), np.array(5), np.array(5.0)):
        count = checkedCount(taken, "steps")
        assert count == int(taken) and type(count) is int
    assert checkedCount(np.longdouble(2) ** 60, "steps") == 2 ** 60
    # A whole number that a wider float can hold but a double cannot must stay exact. A conversion
    # through float() would give its neighbor.
    odd = np.longdouble(2) ** 63 + np.longdouble(1)
    if odd != np.longdouble(2) ** 63:                      # they are equal where a long double is a double
        assert checkedCount(odd, "steps") == 2 ** 63 + 1
    # A float wider than the Python float is checked directly, because float() would round the
    # fraction away.
    wide = np.longdouble(2) ** 60 + np.longdouble(0.5)
    fraction_kept = wide != np.floor(wide)                 # false where a long double is a double
    for refused in (2.5, np.float64(2.5), float("inf"), float("-inf"), float("nan"), np.float64("nan"),
                    np.float32("inf"), np.longdouble("nan"), np.array(2.5), np.array([5]), np.array([5.0]),
                    True, False, np.True_, np.array(True), "5", b"5", None, [5], 5 + 0j,
                    decimal.Decimal(5), fractions.Fraction(5, 1)) + ((wide,) if fraction_kept else ()):
        with pytest.raises(TypeError, match="steps must be a whole number of MD steps, not"):
            checkedCount(refused, "steps", of=" of MD steps")
    for small in (0, 0.0, -3, -3.0):
        with pytest.raises(ValueError, match=r"steps must be at least 1, not .*\. Call another\.$"):
            checkedCount(small, "steps", least=1, hint=". Call another")


def test_wrong_unit_or_non_number_is_refused_by_name():
    with pytest.raises(TypeError, match="padding must be a quantity compatible with nanometer"):
        inUnit(1.2 * unit.kelvin, "nanometer", "padding")
    import numpy as np
    for nonsense in ("1.2", True, [1.2], np.array([1.2]), object()):
        with pytest.raises(TypeError, match="padding must be an openmm.unit quantity or a number"):
            inUnit(nonsense, "nanometer", "padding")


# ---------------------------------------------------------------------------
# The arguments that had a unit in their name
# ---------------------------------------------------------------------------

def _cysteine(**settings):
    pdbs = discoverModelCompounds(os.path.join(_DATA, "pdbs"))
    import random
    random.seed(7)                                                    # Modeller places the hydrogens and ions
    return buildSolvatedModelCompound(
        app.PDBFile(pdbs["CYS"]), CpHForceField(os.path.join(_DATA, "amber10-constph.xml")),
        extraForcefieldFiles=["tip3p.xml"],
        minimize=False, platform=REFERENCE, referenceEnergies=_BLANK,
        engine=NCMCEngine(perturbationSteps=4, propagationSteps=2),
        **{"seed": 7, **settings})                                        # the seed passed to a barostat


def test_model_builder_accepts_quantities_and_numbers():
    # A bare number is read in its default unit, so both calls give the same result to the last bit.
    numbers = _cysteine(padding=0.8, nonbondedCutoff=0.7, ionicStrength=0.1, pressure=1.5)
    quantities = _cysteine(padding=0.8 * unit.nanometer, nonbondedCutoff=0.7 * unit.nanometer,
                           ionicStrength=0.1 * unit.molar, pressure=1.5 * unit.bar)
    assert mm.XmlSerializer.serialize(quantities.system) == mm.XmlSerializer.serialize(numbers.system)

    # A value in another unit is converted.
    converted = _cysteine(padding=8.0 * unit.angstrom, nonbondedCutoff=7.0 * unit.angstrom,
                          pressure=1.0 * unit.atmosphere)
    nonbonded = next(f for f in converted.system.getForces() if isinstance(f, mm.NonbondedForce))
    barostat = next(f for f in converted.system.getForces() if isinstance(f, mm.MonteCarloBarostat))
    assert nonbonded.getCutoffDistance().value_in_unit(unit.nanometer) == pytest.approx(0.7)
    assert barostat.getDefaultPressure().value_in_unit(unit.bar) == pytest.approx(1.01325)
    with pytest.raises(TypeError, match="padding"):
        _cysteine(padding=300.0 * unit.kelvin)


def test_model_builder_repeats_from_seed():
    # Python's random.seed makes the structure reproducible (Modeller). seed= makes everything
    # reproducible that the simulation draws later, including the starting velocities.
    def velocities(seed):
        simulation = _cysteine(padding=0.8, nonbondedCutoff=0.7, seed=seed)
        assert simulation.seed == seed
        return simulation.context.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
            unit.nanometer / unit.picosecond)

    first, again, other = velocities(7), velocities(7), velocities(8)
    assert first.any() and (first == again).all() and not (first == other).all()


def test_log_header_records_ionic_strength_in_mol_per_liter(tmp_path):
    simulation = _cysteine(padding=0.8, nonbondedCutoff=0.7)
    path = str(tmp_path / "states.pro")
    simulation.pH = 8.5
    states = ProtonationReporter(path, 1, ionicStrength=150.0 * unit.millimolar, sync=False)
    states.describeNextReport(simulation)       # opens the log, as the first step of the simulation would
    states.close()
    assert loadLog(path)["ionic_strength_M"] == pytest.approx(0.15)   # the file has its own key
    reporter = FrameLogReporter(app.StateDataReporter(os.devnull, 1, step=True), str(tmp_path / "frames.pro"),
                                ionicStrength=0.2 * unit.molar)
    assert reporter._ionic_strength_M == pytest.approx(0.2)
    assert FrameLogReporter(app.StateDataReporter(os.devnull, 1, step=True), str(tmp_path / "other.pro"),
                            ionicStrength=0.3)._ionic_strength_M == 0.3


def test_reference_energies_record_kelvin_and_molar_units(tmp_path):
    for name, temperature, ionic in (("quantities", 300.0 * unit.kelvin, 100.0 * unit.millimolar),
                                     ("numbers", 300.0, 0.1)):
        path = str(tmp_path / f"{name}.json")
        ReferenceEnergies({"CYS": 1.5}, temperature=temperature, ionicStrength=ionic).save(path)
        conditions = json.load(open(path))["metadata"]["conditions"]
        assert conditions["temperature"] == pytest.approx(300.0)
        assert conditions["ionic_strength"] == pytest.approx(0.1)
        assert conditions["units"] == {"temperature": "K", "ionic_strength": "mol/L", "water_density": "nm^-3"}


def test_move_set_cutoff_is_stored_in_nm():
    assert MoveSet(cutoff=2.0 * unit.angstrom).cutoff == pytest.approx(0.2)
    assert MoveSet(cutoff=0.25).cutoff == 0.25
    assert MoveSet().cutoff == 0.2
    with pytest.raises(ValueError, match="cutoff must not be negative"):
        MoveSet(cutoff=-0.1 * unit.nanometer)
    with pytest.raises(TypeError, match="cutoff"):
        MoveSet(cutoff=1.0 * unit.picosecond)
    with pytest.raises(TypeError, match=r"cutoff is missing\. Give"):
        MoveSet(cutoff=None)


def test_hybrid_options_are_stored_as_plain_numbers():
    options = HybridGBEngine(saltConcentration=150.0 * unit.millimolar, carboxylateRadius=1.3 * unit.angstrom)
    assert options.saltConcentration == pytest.approx(0.15) and isinstance(options.saltConcentration, float)
    assert options.carboxylateRadius == pytest.approx(0.13)
    assert HybridGBEngine().saltConcentration == 0.1 and HybridGBEngine().carboxylateRadius == 0.13
    assert HybridGBEngine(carboxylateRadius=None).carboxylateRadius is None
    with pytest.raises(ValueError, match="carboxylateRadius"):
        HybridGBEngine(carboxylateRadius=1.3)                       # 1.3 nm, which is an angstrom value given without its unit
    with pytest.raises(TypeError, match=r"saltConcentration is missing\. Give"):
        HybridGBEngine(saltConcentration=None)
    kappa = debyeKappa(0.1, 78.5, 300.0 * unit.kelvin)
    assert debyeKappa(100.0 * unit.millimolar, 78.5, 300.0 * unit.kelvin) == pytest.approx(kappa)
    assert debyeKappa(0.1, 78.5, 300.0) == kappa                     # a bare temperature is in K
    assert kappa > 0.0 and debyeKappa(0.0 * unit.molar, 78.5, 300.0 * unit.kelvin) == 0.0


def test_temperature_accepts_quantity_or_kelvin_number():
    # These functions accepted only one form: numbers in the two combining functions and quantities
    # in the refinement.
    deltas, stds = [10.0, 12.0, 11.0], [0.2, 0.3, 0.1]
    for combine in (boltzmannCombineReferenceEnergies, combineChannel):
        number = combine(deltas, stds, 300.0)
        quantity = combine(deltas, stds, 300.0 * unit.kelvin)
        assert number[0] == quantity[0] and number[1] == quantity[1]
        assert combine(deltas, stds, 250.0)[0] != number[0]          # and the value is used
    assert refineReferenceEnergy(-100.0, 0.6, 300.0) == refineReferenceEnergy(-100.0, 0.6, 300.0 * unit.kelvin)
    assert refineReferenceEnergy(-100.0, 0.6, 300.0) != refineReferenceEnergy(-100.0, 0.6, 250.0)
    with pytest.raises(TypeError, match="temperature"):
        refineReferenceEnergy(-100.0, 0.6, 1.0 * unit.nanometer)
