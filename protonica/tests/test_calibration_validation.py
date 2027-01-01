"""
Tests of the validation of reference energies: a model compound is titrated at the pH where half of
it should be protonated.
"""
import math
import random
import re
import types
import warnings

import numpy as np
import pytest
from openmm import Platform
from openmm import unit as u

import protonica.calibration._validation as validation
from protonica.calibration import CalibrationProtocol, ChannelValidation, discoverModelCompounds, validateReferenceEnergies
from protonica.calibration._box import _contentsOf
from protonica.calibration._windows import KeptPieces
from protonica.cphsimulation import CpHSimulation
from protonica.referenceenergies import WATER_DENSITIES, WATER_POTENTIALS, ReferenceEnergies

_FILES = ["amber10-constph.xml", "tip3p.xml"]
_BOX = {"padding": 0.9, "nonbondedCutoff": 0.7, "minimize": False}
_CPU = {"platform": Platform.getPlatformByName("CPU"), "platformProperties": {"Threads": "1"}}
_RT_LN_10 = 8.31446261815324e-3 * 298.15 * math.log(10.0)
_COMPOUNDS = discoverModelCompounds()


@pytest.fixture
def titrated(monkeypatch):
    """
    Run ``validateReferenceEnergies`` with sweeps that draw the state of the compound from
    ``law[residue](pH)``.

    ``law`` gives the weights of the states, so the pKa that must be found is known. The dynamics
    only count steps, and the box has the volume of its contents at 1 bar.
    """
    here = types.SimpleNamespace(law={}, random=random.Random(3), steps=[], made=[], seen=[], volumes=[])
    build = validation.buildSolvatedModelCompound

    def built(*arguments, **settings):
        here.made.append(settings)
        simulation = build(*arguments, **settings)
        contents = _contentsOf(simulation.topology)
        edge = (contents.waters / WATER_DENSITIES["tip3p"] + contents.volume) ** (1.0 / 3.0)
        simulation.context.setPeriodicBoxVectors([edge, 0, 0], [0, edge, 0], [0, 0, edge])
        here.waters = contents.waters / edge ** 3
        return simulation

    def titrate(self):
        for site in self.titrationSites:
            weights = here.law[site.referenceKey](self.pH)
            site.currentState = here.random.choices(range(len(weights)), weights)[0]
        here.seen.append((self.pH, self.titrationSites[0].currentState))
    monkeypatch.setattr(validation, "buildSolvatedModelCompound", built)
    monkeypatch.setattr(CpHSimulation, "titrate", titrate)
    monkeypatch.setattr(CpHSimulation, "step", lambda self, steps: here.steps.append(steps))
    return here


def _found(names, table=None, sweeps=2000, files=_FILES, **settings):
    return validateReferenceEnergies({name: _COMPOUNDS[name] for name in names}, files, table,
                                     CalibrationProtocol(validationIterations=sweeps, validationMDSteps=7),
                                     **{"solvation": _BOX, "verbose": False, **_CPU, **settings})


def test_titration_recovers_compound_pka(titrated, capsys):
    # Histidine loses its two protons at 6.7 and 7.0 here, while the table is expected to give 6.5
    # and 7.1. State 1 has lost HE2, and state 2 has lost HD1.
    titrated.law = {"CYS": lambda pH: [1.0, 10.0 ** (pH - 8.3)], "HIP": lambda pH: [1.0, 10.0 ** (pH - 7.0), 10.0 ** (pH - 6.7)]}
    found = _found(("CYS", "HIS"), sweeps=6000, verbose=True)
    assert [(one.compound, one.residue, one.channel, one.referencePKa) for one in found] == [
        ("CYS", "CYS", "default", 8.5), ("HIS", "HIP", "HD1", 6.5), ("HIS", "HIP", "HE2", 7.1)]
    for one, pKa in zip(found, (8.3, 6.7, 7.0)):
        assert abs(one.pKa + one.boxOffset - pKa) < 4.0 * one.pKaSD and 0.005 < one.pKaSD < 0.04
        assert one.verdict == "equilibrated within error" and one.note == ""
    # Each compound is titrated once, where half of it should be protonated. For histidine this is
    # below both of its pKa values.
    assert [round(pH, 2) for pH in dict.fromkeys(pH for pH, _ in titrated.seen)] == [8.5, 6.4] and len(titrated.seen) == 12000
    assert set(titrated.steps) == {7} and len(titrated.steps) == 12000
    printed = capsys.readouterr().out
    assert re.search(r"^  HIP:HD1 +6\.50 +\d\.\d\d ± 0\.\d\d ", printed, re.M) and "Corrected for the box, by " in printed


def test_each_site_is_titrated_at_its_own_ph(titrated, tmp_path):
    # The peptide is read from an mmCIF file, given as a path object.
    from openmm import app
    from protonica.calibration import buildPeptide
    peptide = buildPeptide(["ACE", "CYS", "ALA", "LYS", "NME"])
    with open(tmp_path / "two.cif", "w") as file:
        app.PDBxFile.writeFile(peptide.topology, peptide.positions, file, keepIds=True)
    titrated.law = {"CYS": lambda pH: [1.0, 10.0 ** (pH - 8.8)], "LYS": lambda pH: [1.0, 10.0 ** (pH - 10.1)]}
    found = validateReferenceEnergies({"two": tmp_path / "two.cif"}, _FILES, None, CalibrationProtocol(validationIterations=3000, validationMDSteps=7),
                                      solvation=_BOX, verbose=False, **_CPU)
    assert [(one.residue, one.pH) for one in found] == [("CYS", 8.5), ("LYS", 10.4)]
    for one, pKa in zip(found, (8.8, 10.1)):
        assert abs(one.pKa + one.boxOffset - pKa) < 4.0 * one.pKaSD


def test_deviation_gives_implied_reference_energy(titrated):
    # A compound that keeps its proton too strongly has a reference energy that is too low.
    titrated.law = {"CYS": lambda pH: [1.0, 10.0 ** (pH - 9.0)]}
    one, = _found(("CYS",), sweeps=6000)
    assert one.deviation == pytest.approx(one.pKa - 8.5) and one.deviation + one.boxOffset > 0.4
    assert one.impliedReferenceEnergy - one.referenceEnergy == pytest.approx(_RT_LN_10 * one.deviation)
    assert one.impliedReferenceEnergySD == pytest.approx(_RT_LN_10 * one.pKaSD)
    # This is the value that the simulation would need. With it, both forms have the same free
    # energy at pH = pKa.
    f = one.fraction
    assert one.pKaSD == pytest.approx(one.sem / (math.log(10.0) * f * (1.0 - f)))


def test_burnin_samples_are_discarded(titrated):
    titrated.law = {"CYS": lambda pH: [1.0, 0.0] if len(titrated.seen) < 400 else [1.0, 10.0 ** (pH - 8.5)]}
    one, = _found(("CYS",), burnin=0.2)
    assert one.numSamples == 1600 and abs(one.fraction - 0.5) < 0.05
    with pytest.raises(ValueError, match="burnin is the fraction"):
        _found(("CYS",), burnin=1.0)


def test_compound_that_never_deprotonates_has_nan_pka(titrated, capsys):
    titrated.law = {"CYS": lambda pH: [1.0, 0.0]}
    one, = _found(("CYS",), sweeps=50, verbose=True)
    assert math.isnan(one.pKa) and math.isnan(one.pKaSD) and one.fraction == 1.0 and one.verdict.startswith("UNDER-SAMPLED")
    assert re.search(r"^  CYS +8\.50 +-- +-- +-- +0  UNDER-SAMPLED$", capsys.readouterr().out, re.M)


def test_the_pka_is_corrected_for_the_box_by_the_density_of_the_table(titrated):
    titrated.law = {"CYS": lambda pH: [1.0, 10.0 ** (pH - 8.5)]}
    tables = [ReferenceEnergies({"CYS": -380.0}, forcefield="amber10", waterModel="tip3p", model="charge_accumulation", temperature=298.15,
                                waterDensity=density) for density in (32.0, 33.0, None)]
    found = []
    for table in tables:
        titrated.random.seed(5)
        found += _found(("CYS",), table)
    for one, density in zip(found, (32.0, 33.0)):
        assert one.boxOffset == pytest.approx(WATER_POTENTIALS["tip3p"] * (density - titrated.waters) / _RT_LN_10, abs=2e-3)
    assert found[1].pKa - found[0].pKa == pytest.approx(-WATER_POTENTIALS["tip3p"] / _RT_LN_10, abs=1e-6)
    assert math.isnan(found[2].boxOffset) and "do not contain the water density" in found[2].note
    assert found[2].pKa == pytest.approx(found[1].pKa + found[1].boxOffset)


def test_box_of_custom_residue_is_corrected_for(titrated, monkeypatch):
    # For a protein with that much other content in its box, the offset would be unknown. Here the
    # calibration boxes contained it too.
    import protonica.calibration._box as box
    monkeypatch.setattr(box, "_OTHERS", -1.0)
    titrated.law = {"CYS": lambda pH: [1.0, 10.0 ** (pH - 8.5)]}
    one, = _found(("CYS",), sweeps=100)
    assert one.note == "" and math.isfinite(one.boxOffset)


def test_protocol_can_be_given_by_preset_name(titrated):
    titrated.law = {"CYS": lambda pH: [1.0, 1.0]}
    for protocol, sweeps in ((None, 500), ("quick", 100)):
        del titrated.seen[:], titrated.steps[:]
        validateReferenceEnergies({"CYS": _COMPOUNDS["CYS"]}, _FILES, None, protocol, solvation=_BOX, verbose=False, **_CPU)
        assert len(titrated.seen) == sweeps and set(titrated.steps) == {5000 if protocol is None else 2000}


def test_unrelaxed_box_is_reported_and_not_corrected(titrated, capsys):
    titrated.law = {"CYS": lambda pH: [1.0, 10.0 ** (pH - 8.5)]}
    build = validation.buildSolvatedModelCompound

    def loose(*arguments, **settings):
        simulation = build(*arguments, **settings)
        edge = 1.03 * simulation.context.getState().getPeriodicBoxVectors()[0][0].value_in_unit(u.nanometer)
        simulation.context.setPeriodicBoxVectors([edge, 0, 0], [0, edge, 0], [0, 0, edge])
        return simulation
    validation.buildSolvatedModelCompound, kept = loose, build
    try:
        one, = _found(("CYS",), sweeps=100, verbose=True)
    finally:
        validation.buildSolvatedModelCompound = kept
    assert math.isnan(one.boxOffset) and "Relax the box at constant pressure" in one.note
    assert "  CYS: not corrected for the box, because the contents of the box have a volume of about" in capsys.readouterr().out


def test_conditions_default_to_those_of_table(titrated):
    titrated.law = {"CYS": lambda pH: [1.0, 1.0]}
    table = ReferenceEnergies({"CYS": -380.0}, forcefield="amber10", waterModel="tip3p", model="charge_accumulation", temperature=310.0,
                              ionicStrength=0.2, waterDensity=32.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                              # a table for 310 K used at 300 K
        found = [one for settings in ({}, {"temperature": 300.0 * u.kelvin, "ionicStrength": 0.1})
                 for one in _found(("CYS",), table, sweeps=20, files=[*_FILES, "ions_jc_tip3p.xml"], **settings)] + _found(("CYS",), sweeps=20)
    assert [(settings["temperature"], settings["ionicStrength"]) for settings in titrated.made[:1]] == [(310.0, 0.2)]
    assert [one.temperature for one in found] == [310.0, 300.0, 298.15] and titrated.made[1]["ionicStrength"] == 0.1
    assert (titrated.made[2]["ionicStrength"], titrated.made[2]["pressure"]) == (0.0, 1.0 * u.bar)


def test_unused_pka_is_refused_or_warns(titrated):
    titrated.law = {"CYS": lambda pH: [1.0, 1.0]}
    with pytest.raises(ValueError, match=r"pKas= must be the keys of the titration sites\. The key of ASP is AS4"):
        _found(("CYS",), pKas={"ASP": 3.7})
    with pytest.raises(ValueError, match="pKas= contains CYZ, but the sites of this force field have the keys.*CYS, HIP"):
        _found(("CYS",), pKas={"CYS": 8.0, "CYZ": 3.7})
    assert titrated.made == []
    with pytest.warns(UserWarning, match="pKas= contains HIP, but the sites of the structures have the keys CYS") as caught:
        _found(("CYS",), sweeps=10, pKas={"HIP": 3.7})
    assert [one.filename for one in caught if "pKas=" in str(one.message)] == [__file__]


def test_hybrid_table_salt_is_not_added_to_box(titrated):
    # The salt that the table names is that of its Generalized Born energies. The salt of the box is
    # in its record.
    titrated.law = {"CYS": lambda pH: [1.0, 1.0]}
    for table, salt in (("amber10_tip3p/hybrid_obc1.json", 0.0), (ReferenceEnergies(
            {"CYS": -380.0}, forcefield="amber10", waterModel="tip3p", model="hybrid_obc1", ionicStrength=0.1, metadata={"gb": {"box_salt_M": 0.05}}), 0.05)):
        with pytest.raises(ZeroDivisionError), pytest.MonkeyPatch.context() as patched:
            patched.setattr(validation, "buildSolvatedModelCompound", lambda *_, **settings: titrated.made.append(settings) or 1 / 0)
            _found(("CYS",), table)
        assert titrated.made[-1]["ionicStrength"] == salt


def test_table_path_and_custom_pka_are_accepted(titrated, tmp_path):
    titrated.law = {"CYS": lambda pH: [1.0, 10.0 ** (pH - 9.5)]}
    ReferenceEnergies({"CYS": -380.0}, forcefield="amber10", waterModel="tip3p", model="charge_accumulation", temperature=298.15).save(tmp_path / "t.json")
    one, = _found(("CYS",), str(tmp_path / "t.json"), sweeps=100, pKas={"CYS": 9.5})
    assert (one.referenceEnergy, one.referencePKa, one.pH) == (-380.0, 9.5, 9.5)


def test_impossible_titration_is_refused_before_sampling(titrated, monkeypatch):
    table = ReferenceEnergies({"LYS": -80.0}, forcefield="amber10", waterModel="tip3p", model="charge_accumulation", temperature=298.15)
    with pytest.raises(ValueError, match="^CYS: there is no reference energy for CYS:default, so it cannot be titrated"):
        _found(("CYS",), table)
    both = ReferenceEnergies({"HIP": {"HD1": -80.0, "default": -90.0}}, forcefield="amber10", waterModel="tip3p", model="charge_accumulation")
    monkeypatch.setattr(validation, "_channelKeys", lambda simulation, site: ["HD1", "default"])
    with pytest.raises(ValueError, match="Give each of its protons its own"):
        _found(("HIS",), both)
    monkeypatch.undo()
    with pytest.raises(TypeError, match=r"referenceEnergies, pressure must not be in solvation=\. It is an argument of validateReferenceEnergies"):
        _found(("CYS",), solvation={**_BOX, "pressure": 1.0, "referenceEnergies": table})
    assert titrated.seen == []


def test_titration_resumes_after_last_stretch(titrated, tmp_path, monkeypatch):
    monkeypatch.setattr(validation, "_PIECE", 10)
    titrated.law = {"CYS": lambda pH: [1.0, 1.0]}
    from openmm import app
    from protonica.cphforcefield import CpHForceField

    def simulation():
        return validation.buildSolvatedModelCompound(app.PDBFile(_COMPOUNDS["CYS"]), CpHForceField(_FILES[0]), extraForcefieldFiles=_FILES[1:], **_BOX, **_CPU)
    protocol, first = CalibrationProtocol(validationIterations=45, validationMDSteps=7), simulation()

    class Stop(Exception):
        pass

    def stop(done, total):
        if done == 37:
            raise Stop
    with pytest.raises(Stop):
        validation._titrate(first, 8.5, protocol, KeptPieces(str(tmp_path / "1"), name="stretch"), stop)
    before = [state for _, state in titrated.seen[:30]]
    second, told = simulation(), []
    moved = second.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer) + 0.1
    ended = {**np.load(tmp_path / "1" / "stretch_002.npz")}
    np.savez(tmp_path / "1" / "stretch_002.npz", **{**ended, "positions": moved})
    states, volumes = validation._titrate(second, 8.5, protocol, KeptPieces(str(tmp_path / "2"), [str(tmp_path / "1")], "stretch"),
                                          lambda done, total: told.append((done, total)))
    assert list(states[:30, 0]) == before and len(states) == len(volumes) == 45 and told[0] == (31, 45) and told[-1] == (45, 45)
    assert np.allclose(second.context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer), moved)
    assert sorted(path.name for path in (tmp_path / "2").iterdir()) == ["stretch_003.npz", "stretch_004.npz"]
    # The state in which the titration ended is restored before anything moves.
    third = simulation()
    seen = []
    monkeypatch.setattr(CpHSimulation, "step", lambda self, steps: seen.append(self.titrationSites[0].currentState))
    validation._titrate(third, 8.5, CalibrationProtocol(validationIterations=45, validationMDSteps=7), KeptPieces(str(tmp_path / "3"), [str(tmp_path / "1")], "stretch"))
    assert seen[0] == before[-1]
    with pytest.raises(ValueError, match=r"contains stretch files of another calculation \(pH is 8\.5 there and 8\.0 here"):
        validation._titrate(simulation(), 8.0, protocol, KeptPieces(str(tmp_path / "1"), name="stretch"))


def test_channel_validation_exposes_deviation_and_note():
    one = ChannelValidation("CYS", "CYS", "default", 8.5, 8.6, 0.1, 8.5, 0.55, 0.05, 100, 30, "equilibrated within error", 0.0, -380.0, 300.0)
    assert one.deviation == pytest.approx(0.1) and one.note == ""


@pytest.mark.slow
def test_a_compound_is_titrated_in_explicit_water():
    # This run is too short for a pKa. It checks that everything works together, with the engine and
    # the moves of a real run. The energy is minimized until it converges, as in a real run. With only
    # a few iterations, the minimizer of OpenMM 8.4 can give up without an error and put the atoms back
    # where they were. Two hydrogens of the histidine are then too close, and the run fails.
    from protonica.ncmc import NCMCEngine
    found = validateReferenceEnergies({"HIS": _COMPOUNDS["HIS"]}, _FILES, None, CalibrationProtocol(validationIterations=6, validationMDSteps=4),
                                      solvation={**_BOX, "minimize": True, "minimizeIterations": 0,
                                                 "engine": NCMCEngine(perturbationSteps=5, propagationSteps=2)}, verbose=False, **_CPU)
    assert [one.channel for one in found] == ["HD1", "HE2"] and all(one.numSamples <= 6 for one in found)
