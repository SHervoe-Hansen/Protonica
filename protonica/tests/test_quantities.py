"""
Dimensional arguments take an ``openmm.unit`` quantity or a bare number in OpenMM's unit.

One rule for every public argument with a dimension, and no unit in its name: ``padding=1.2`` and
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
from protonica.calibration import buildSolvatedModelCompound, discoverModelCompounds, writeReferenceEnergies
from protonica.cphforcefield import CpHForceField
from protonica.hybrid import HybridGBOptions, debyeKappa
from protonica.io import loadLog
from protonica.moves import Scheduler
from protonica.protonationbuilder import ProtonationBuilder
from protonica.reporters import FrameLogReporter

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
    assert inUnit(None, "bar", "pressure") is None                  # an argument that may be left out


def test_the_wrong_dimension_and_what_is_no_number_are_refused_by_name():
    with pytest.raises(TypeError, match="padding must be a quantity compatible with nanometer"):
        inUnit(1.2 * unit.kelvin, "nanometer", "padding")
    for nonsense in ("1.2", True, [1.2]):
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
        perturbationSteps=4, propagationSteps=2, **settings)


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


def test_a_log_header_records_the_ionic_strength_in_mol_per_litre(tmp_path):
    simulation = _cysteine(padding=0.8, nonbondedCutoff=0.7)
    path = str(tmp_path / "states.pro")
    simulation.openProtonationLog(path, ionicStrength=150.0 * unit.millimolar, sync=False)
    simulation.closeProtonationLog()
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


def test_the_scheduler_keeps_its_cutoff_as_a_number_in_nm():
    assert Scheduler(cutoff=2.0 * unit.angstrom).cutoff == pytest.approx(0.2)
    assert Scheduler(cutoff=0.25).cutoff == 0.25
    assert Scheduler().cutoff == 0.2
    with pytest.raises(ValueError, match="cutoff must be non-negative"):
        Scheduler(cutoff=-0.1 * unit.nanometer)
    with pytest.raises(TypeError, match="cutoff"):
        Scheduler(cutoff=1.0 * unit.picosecond)


def test_the_hybrid_options_keep_plain_numbers():
    options = HybridGBOptions(saltConcentration=150.0 * unit.millimolar, carboxylateRadius=1.3 * unit.angstrom)
    assert options.saltConcentration == pytest.approx(0.15) and isinstance(options.saltConcentration, float)
    assert options.carboxylateRadius == pytest.approx(0.13)
    assert HybridGBOptions().saltConcentration == 0.1 and HybridGBOptions().carboxylateRadius == 0.13
    assert HybridGBOptions(carboxylateRadius=None).carboxylateRadius is None
    with pytest.raises(ValueError, match="carboxylateRadius"):
        HybridGBOptions(carboxylateRadius=1.3)                       # 1.3 nm: an angstrom value without its unit
    kappa = debyeKappa(0.1, 78.5, 300.0 * unit.kelvin)
    assert debyeKappa(100.0 * unit.millimolar, 78.5, 300.0 * unit.kelvin) == pytest.approx(kappa)
    assert kappa > 0.0 and debyeKappa(0.0 * unit.molar, 78.5, 300.0 * unit.kelvin) == 0.0


def test_the_carboxyl_check_reads_a_bare_angle_in_radians_and_refuses_degrees_without_a_unit():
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
    assert builder.checkAndFixCarboxylHydrogenOrientation(threshold=math.pi / 2, verbose=False) == default
    with pytest.raises(ValueError, match="read in radians"):
        builder.checkAndFixCarboxylHydrogenOrientation(threshold=90.0, verbose=False)
