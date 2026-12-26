"""
The switch put to the proof: Crooks' theorem, and switches of different length compared.
"""
import math
import re
import sys

import numpy as np
import openmm as mm
import pytest
from openmm import Platform
from openmm import unit as u

from protonica.calibration import CalibrationProtocol, CrooksTest, chargingFreeEnergyMBAR, crooksTest, scanSwitch
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.ncmc import NCMCEngine, NCMCMove
from protonica.referenceenergies import ReferenceEnergies

_RT = 8.31446261815324e-3 * 298.15


def _works(seed, dissipation, deltaG=-380.0, chains=8, each=25, wider=1.0):
    """Works that obey the theorem: of two normal distributions whose widths follow from what is dissipated. (With another width of one they do not.)"""
    generator, width = np.random.default_rng(seed), math.sqrt(2.0 * dissipation * _RT)
    return ([generator.normal(deltaG + dissipation, width, each) for _ in range(chains)],
            [generator.normal(-deltaG + dissipation, wider * width, each) for _ in range(chains)])


@pytest.mark.parametrize("dissipation", [2.5, 7.5, 15.0])
def test_works_that_obey_the_theorem_have_a_slope_of_one(dissipation):
    # A fit on a histogram gives 0.72 to 0.87 for such works, and would condemn a switch that is right.
    found = [CrooksTest(*_works(seed, dissipation), 298.15) for seed in range(40)]
    slopes, energies = np.array([[one.slope, one.slopeSD] for one in found]), np.array([[one.deltaG, one.deltaGSD] for one in found])
    assert abs(slopes[:, 0].mean() - 1.0) < 0.08 and abs(energies[:, 0].mean() + 380.0) < 0.35
    # The errors are those of the scatter.
    assert slopes[:, 1].mean() == pytest.approx(slopes[:, 0].std(), rel=0.35) and energies[:, 1].mean() == pytest.approx(energies[:, 0].std(), rel=0.35)
    assert sum(one.obeyed for one in found) >= 38
    # Of the moves that dissipate normally so many are accepted where both states are equally likely.
    assert np.mean([one.acceptance for one in found]) == pytest.approx(math.erfc(math.sqrt(dissipation / _RT) / 2.0), abs=0.015)
    assert np.mean([one.dissipation for one in found], axis=0) == pytest.approx([dissipation] * 2, abs=0.5)


def test_a_switch_that_breaks_the_theorem_is_found_out(capsys):
    found = CrooksTest(*_works(1, 7.5, wider=0.5, each=100), 298.15)
    assert not found.obeyed and abs(found.slope - 1.0) > 0.3
    found.printReport()
    assert "NOT 1: the switch does not start from equilibrium" in capsys.readouterr().out


def test_what_the_works_say_is_printed(capsys):
    found = CrooksTest(*_works(2, 7.5, each=50), 298.15 * u.kelvin, 40.0 * u.picosecond)
    found.printReport()
    printed = capsys.readouterr().out
    assert "400 switches forward and 400 back" in printed and "1, as it has to be" in printed and "one chain" not in printed
    assert f"{found.deltaG:.2f} ± {found.deltaGSD:.2f} kJ/mol" in printed
    CrooksTest(*_works(2, 7.5, each=4), 298.15).printReport()
    assert "an error that says little" in capsys.readouterr().out


def test_works_that_do_not_overlap_have_no_slope(capsys):
    found = CrooksTest([[10.0, 11.0, 12.0]] * 4, [[-5.0, -6.0, -7.0]] * 4, 300.0)
    assert math.isnan(found.slope) and found.obeyed is None and found.acceptance < 1.0
    found.printReport()
    printed = capsys.readouterr().out
    assert "hardly overlap: take a longer switch" in printed and "nan" not in printed.splitlines()[2]
    with pytest.raises(ValueError, match="both directions"):
        CrooksTest([[1.0]], [], 300.0)


def test_a_switch_that_is_too_short_for_the_test_is_not_condemned(capsys):
    # The works of 25 to 40 kJ/mol that are dissipated overlap in a few, and without one of the chains in none.
    found = [CrooksTest(*_works(seed, 32.0), 298.15) for seed in range(40)]
    assert sum(one.obeyed is None for one in found) > 5 and sum(one.obeyed is False for one in found) <= 1
    next(one for one in found if one.obeyed is None).printReport()
    assert "NOT 1" not in capsys.readouterr().out


def test_the_length_of_a_switch_is_that_of_its_own_steps():
    # The dynamics and the switch can have steps of their own, and a step that was changed since is the one of both.
    from protonica.tests.test_hybrid import _vacuum_compound
    system, topology, positions, sites = _vacuum_compound("CYS")
    own = CpHSimulation(topology, system, createCpHMDIntegrator(langevinStepSize=2.0 * u.femtosecond, vvStepSize=0.5 * u.femtosecond), sites,
                        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies(),
                        engine=NCMCEngine(perturbationSteps=10, propagationSteps=2))
    own.context.setPositions(positions)
    assert crooksTest(own, 0, 1, **_SHORT).switchTime == pytest.approx(0.010)
    system, topology, positions, sites = _vacuum_compound("CYS")
    changed = CpHSimulation(topology, system, mm.LangevinMiddleIntegrator(298.15 * u.kelvin, 1.0 / u.picosecond, 0.5 * u.femtosecond), sites,
                            platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies(),
                            engine=NCMCEngine(perturbationSteps=10, propagationSteps=2))
    changed.context.setPositions(positions)
    changed.integrator.setStepSize(1.0 * u.femtosecond)
    assert crooksTest(changed, 0, 1, **_SHORT).switchTime == pytest.approx(0.020)
    assert changed.compoundIntegrator.getIntegrator(1).getStepSize() / u.femtosecond == pytest.approx(1.0)


def test_the_error_of_one_chain_is_said_to_be_that(capsys):
    # A chain whose works drift is cut into pieces, so that at least that is in the error.
    generator = np.random.default_rng(4)
    drift = np.repeat(np.linspace(-8.0, 8.0, 10), 20)
    there, back = generator.normal(-372.5, 6.1, 200) + drift, generator.normal(387.5, 6.1, 200) - drift
    one = CrooksTest([there], [back], 298.15)
    shuffled = CrooksTest([generator.permutation(there)], [generator.permutation(back)], 298.15)
    assert one.deltaG == pytest.approx(shuffled.deltaG) and one.deltaGSD > 2.0 * shuffled.deltaGSD
    one.printReport()
    assert "The error is that of 1 chain and can be too small" in capsys.readouterr().out
    assert math.isnan(CrooksTest([[1.0]], [[0.0]], 298.15).deltaGSD)


def test_the_error_of_two_or_three_chains_is_not_that_of_their_pieces(capsys):
    # Chains that differ by 3 kJ/mol, as if a side chain had turned in some of them.
    generator, found = np.random.default_rng(8), []
    for _ in range(60):
        there, back = _works(int(generator.integers(2**31)), 7.5, chains=3, each=40)
        found.append(CrooksTest([works + generator.normal(0.0, 3.0) for works in there], [works - generator.normal(0.0, 3.0) for works in back], 298.15))
    assert np.mean([one.deltaGSD for one in found]) > 0.6 * np.std([one.deltaG for one in found])
    found[0].printReport()
    assert "The error is that of 3 chains and can be too small" in capsys.readouterr().out


def test_a_slope_between_two_and_three_errors_is_not_called_right(capsys):
    found = CrooksTest(*_works(2, 7.5, each=50), 298.15)
    for off, said in ((0.5, "1, as it has to be"), (2.5, "off 1 by more than its error: take more switches"), (3.5, "NOT 1")):
        found.slope = 1.0 - off * found.slopeSD
        found.printReport()
        assert f"± {found.slopeSD:.2f}   {said}" in capsys.readouterr().out


def test_a_switch_is_worth_what_it_accepts_in_the_time_that_it_takes():
    found = CrooksTest(*_works(5, 7.5), 298.15, 40.0)
    # Half of the moves of a site with two forms run no switch: two intervals of 10 ps go with one of 40 ps, or a fifth of that for ten sites.
    assert found.acceptedPerNanosecond(5000) == pytest.approx(found.acceptance / 0.060)
    assert found.acceptedPerNanosecond(2500, 4.0 * u.femtosecond) == pytest.approx(found.acceptance / 0.060)
    assert found.acceptedPerNanosecond(10000, numSites=10) == pytest.approx(found.acceptance / 0.044)
    # Without them it is that of the run that the works are from, which a simulation without settings has every ps.
    assert found.acceptedPerNanosecond() == pytest.approx(found.acceptance / 0.042)
    own = CrooksTest(*_works(5, 7.5), 298.15, 40.0, titrationInterval=2500, timestep=4.0 * u.femtosecond, numSites=5)
    assert own.acceptedPerNanosecond() == pytest.approx(found.acceptance / 0.044) and own.acceptedPerNanosecond(5000) == pytest.approx(found.acceptance / 0.048)


@pytest.mark.parametrize("perturbationSteps", [10, 160])
def test_what_a_switch_is_worth_is_what_a_run_gets_from_it(monkeypatch, perturbationSteps):
    # At the pH where both states are equally likely. (The charge in the well is no proton, so the acceptance is given its free energy here.)
    import protonica.titration as titration
    exact = _exact()
    monkeypatch.setattr(titration, "protonationBias", lambda proposal, *_: (-exact if proposal.newStates[0] == 1 else exact) * u.kilojoule_per_mole)
    tested = _chargeInAWell(perturbationSteps)
    tested.titrationInterval = 50
    works = crooksTest(tested, 0, 1, chains=8, numSamples=50, sampleInterval=100, equilibrationSteps=500)
    simulation, sweeps = _chargeInAWell(perturbationSteps, seed=5), 1500
    simulation.pH, simulation.titrationInterval = 4.0, 50
    simulation.run(sweeps * 50)
    counts = simulation.getTitrationStatistics()
    computed = 2e-6 * (sweeps * 50 + counts.numSwitches * 2 * perturbationSteps)
    assert works.acceptedPerNanosecond() == pytest.approx(counts.numAccepted / computed, rel=0.25)
    both = _chargeInAWell(charges=(_CHARGES, _CHARGES))
    both.titrationInterval = 50
    two = crooksTest(both, 0, 1, **_SHORT)
    assert (two.titrationInterval, two.timestep, two.numSites) == (50, pytest.approx(0.002), 2)


def test_switches_that_came_apart_count_as_refused(capsys, tmp_path):
    there, back = _works(7, 7.5)
    whole = CrooksTest(there, back, 298.15)
    there[2] = np.append(there[2], [math.nan, math.inf] * 25)
    found = CrooksTest(there, back, 298.15, titrationInterval=700, numSites=3)
    assert (found.numFailed, found.slope, found.deltaG, found.dissipation) == (50, whole.slope, whole.deltaG, whole.dissipation) and whole.numFailed == 0
    # Of the 250 switches forward 200 are whole. (Both directions are accepted alike, up to noise.)
    assert found.acceptance == pytest.approx(whole.acceptance * 0.9, rel=0.02) and found.acceptance < whole.acceptance
    found.printReport()
    assert "  50 of 450 switches came apart and count as refused: the step is too long" in capsys.readouterr().out
    found.save(tmp_path / "failed.npz")
    again = CrooksTest.load(tmp_path / "failed.npz")
    assert (again.numFailed, again.acceptance, again.titrationInterval, again.numSites) == (50, found.acceptance, 700, 3)
    if pytest.importorskip("matplotlib"):
        assert found.plot(str(tmp_path / "failed.png"))
    # All of them: nothing is accepted, and nothing else is known.
    none = CrooksTest([[math.nan, math.nan]], back, 298.15)
    assert none.acceptance == none.acceptanceSD == 0.0 and math.isnan(none.deltaG) and none.obeyed is None
    none.printReport()
    said = capsys.readouterr().out
    assert "2 of 202 switches came apart" in said and "0.0 ± " in said and "nan ±" not in said and "slope" not in said
    with pytest.warns(UserWarning, match="there are no works to draw"):
        assert not none.plot(str(tmp_path / "none.png"))
    with pytest.raises(ValueError, match="the works of both directions"):
        CrooksTest([], back, 298.15)
    # One chain can be given as it is.
    assert CrooksTest(there[0], back[0], 298.15).deltaG == CrooksTest([there[0]], [back[0]], 298.15).deltaG


def test_the_works_of_several_jobs_are_chains_of_one_test(tmp_path):
    # (Each has made its simulation anew, with a seed of its own.)
    for seed in (1, 2):
        crooksTest(_compound(seed=seed), 0, 1, **_SHORT).save(tmp_path / f"own_{seed}.npz")
    assert len(CrooksTest.load(str(tmp_path / "own_*.npz")).forward) == 2
    # Jobs that began in another shape of the molecule each differ by more than their own chains tell.
    generator = np.random.default_rng(3)
    for k in range(6):
        there, back = _works(k, 7.5)
        shift = 4.0 * generator.normal()
        CrooksTest([works + shift for works in there], [works - shift for works in back], 298.15).save(tmp_path / f"shape_{k}.npz")
    assert CrooksTest.load(str(tmp_path / "shape_*.npz")).deltaGSD > 2.0 * CrooksTest.load(tmp_path / "shape_0.npz").deltaGSD
    parts = [CrooksTest(*_works(seed, 7.5, chains=2), 298.15, 40.0) for seed in (1, 2, 3)]
    for k, part in enumerate(parts):
        part.save(tmp_path / f"job_{k}.npz")
    again = CrooksTest.load(tmp_path / "job_1.npz")
    assert (again.slope, again.deltaG, again.switchTime) == (parts[1].slope, parts[1].deltaG, 40.0)
    whole = CrooksTest.load(str(tmp_path / "job_*.npz"))
    assert len(whole.forward) == len(whole.reverse) == 3 and np.array_equal(whole.forward[2], np.concatenate(parts[2].forward))
    assert whole.deltaG == CrooksTest.load([tmp_path / f"job_{k}.npz" for k in range(3)]).deltaG
    CrooksTest(*_works(1, 7.5), 298.15, 80.0).save(tmp_path / "job_9.npz")
    with pytest.raises(ValueError, match="job_9.npz is about something else"):
        CrooksTest.load(str(tmp_path / "job_*.npz"))
    # Those of two residues are not one test, though every other number is the same.
    for residue in ("CYS", "LYS"):
        crooksTest(_compound(residue=residue), 0, 1, **_SHORT).save(tmp_path / f"of_{residue}.npz")
    assert re.match(r"LYS \(residue 1\), state 0 to 1, NCMCEngine\(.*\), in no water, molecules [0-9a-f]{12}$", CrooksTest.load(tmp_path / "of_LYS.npz").about)
    with pytest.raises(ValueError, match="of_LYS.npz is about something else"):
        CrooksTest.load(str(tmp_path / "of_*.npz"))
    with pytest.raises(FileNotFoundError, match="none"):
        CrooksTest.load(str(tmp_path / "none*.npz"))


def test_jobs_that_begin_from_different_structures_are_one_test(tmp_path):
    # Each is solvated for itself, and has a number of water molecules of its own. What they have in common are the molecule, the site, its states, the engine and
    # the water. (By how the structure was made, its chain has a name or not.)
    from openmm import app
    from protonica.calibration import buildPeptide, buildSolvatedModelCompound, discoverModelCompounds
    from protonica.cphforcefield import CpHForceField
    compound, longer = app.PDBFile(discoverModelCompounds()["CYS"]), buildPeptide(["ACE", "ALA", "CYS", "NME"])

    def job(name, source=compound, padding=0.8, perturbationSteps=2, water="tip3p.xml", **more):
        simulation = buildSolvatedModelCompound(source, CpHForceField("amber10-constph.xml", water), padding=padding, nonbondedCutoff=0.7, minimizeIterations=5,
                                                referenceEnergies=ReferenceEnergies(),
                                                engine=NCMCEngine(perturbationSteps=perturbationSteps, propagationSteps=2), platform=Platform.getPlatformByName("CPU"),
                                                platformProperties={"Threads": "1"}, **more)
        crooksTest(simulation, 0, 1, chains=1, numSamples=1, sampleInterval=2, equilibrationSteps=2).save(tmp_path / f"{name}.npz")
        return sum(residue.name == "HOH" for residue in simulation.topology.residues())
    assert job("job_0") < job("job_1", padding=0.9) and job("job_2", source=buildPeptide(["ACE", "CYS", "NME"]))
    assert len(CrooksTest.load(str(tmp_path / "job_*.npz")).forward) == 3
    salt = {"extraForcefieldFiles": ["ions_jc_tip3p.xml"], "ionicStrength": 0.3}
    assert job("salt_0", **salt) < job("salt_1", padding=1.0, **salt) and len(CrooksTest.load(str(tmp_path / "salt_*.npz")).forward) == 2
    job("other", source=longer)
    job("engine", perturbationSteps=3)
    job("water", water="spce.xml")
    for name, what in (("other", r"about is CYS \(residue 2\)"), ("engine", r"about is .*; switchTime is 0\.012, and 0\.008 in these"),
                       ("water", "about is .* in spce, .* in tip3p, "), ("salt_0", "about is .* in tip3p with ions, .* in tip3p, ")):
        with pytest.raises(ValueError, match=f"{name}.npz is about something else than the files before it: {what}"):
            CrooksTest.load([tmp_path / "job_0.npz", tmp_path / f"{name}.npz"])


def test_a_site_beside_another_that_has_lost_its_proton_is_another_test(tmp_path):
    simulation = _chargeInAWell(charges=(_CHARGES, (0.05, 0.25)))
    for k, state in enumerate((0, 1)):
        simulation.setProtonationStates([0, state])
        crooksTest(simulation, 0, 1, **_SHORT).save(tmp_path / f"{k}.npz")
    with pytest.raises(ValueError, match="1.npz is about something else .* beside sites in state 1, .* beside sites in state 0, "):
        CrooksTest.load(str(tmp_path / "?.npz"))


def test_a_membrane_is_no_box_that_has_not_relaxed(monkeypatch):
    # (Its volume is not known to better than a tenth. The packed box of a compound is told of.)
    import protonica.calibration._box as box
    from openmm import app
    from protonica.calibration import buildSolvatedModelCompound, discoverModelCompounds
    from protonica.cphforcefield import CpHForceField
    packed = buildSolvatedModelCompound(app.PDBFile(discoverModelCompounds()["CYS"]), CpHForceField("amber10-constph.xml", "tip3p.xml"), padding=0.8,
                                        nonbondedCutoff=0.7, minimize=False, platform=Platform.getPlatformByName("Reference"))
    assert "at 1 bar its contents take up about" in box._packedLoosely(packed)
    contents = box._contentsOf(packed.topology)
    monkeypatch.setattr(box, "_contentsOf", lambda topology: contents._replace(others=0.5))
    assert box._packedLoosely(packed) == ""


def test_the_works_are_drawn(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    found = CrooksTest(*_works(6, 7.5), 298.15)
    assert found.plot(str(tmp_path / "works.png"), "Cysteine") is True and (tmp_path / "works.png").stat().st_size > 10_000
    left, right = found._figure("Cysteine").axes
    assert left.get_title(loc="right").startswith("ΔG −3") and right.get_title(loc="right").startswith(f"slope {found.slope:.2f} ± ")
    line = right.lines[0].get_xydata()
    assert (line[1] - line[0])[1] / (line[1] - line[0])[0] == pytest.approx(1.0) and line[0][0] - line[0][1] == pytest.approx(found.deltaG)
    assert CrooksTest([[10.0, 11.0]], [[-5.0, -6.0]], 300.0).plot(str(tmp_path / "apart.png")) is True
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.warns(UserWarning, match="pip install matplotlib"):
        assert found.plot(str(tmp_path / "none.png")) is False
    assert not (tmp_path / "none.png").exists()


# ---------------------------------------------------------------------------
# The switches themselves
# ---------------------------------------------------------------------------

def _compound(engine=None, seed=1, residue="CYS", **settings):
    """A compound in vacuum: 23 atoms, whose switches take a millisecond."""
    from protonica.tests.test_hybrid import _vacuum_compound
    system, topology, positions, sites = _vacuum_compound(residue)
    simulation = CpHSimulation(topology, system, createCpHMDIntegrator(langevinTemperature=298.15 * u.kelvin), sites, seed=seed,
                               platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies(),
                               engine=engine or NCMCEngine(perturbationSteps=10, propagationSteps=2), **settings)
    simulation.context.setPositions(positions)
    simulation.minimizeEnergy(maxIterations=50)
    return simulation


_SHORT = {"chains": 2, "numSamples": 3, "sampleInterval": 5, "equilibrationSteps": 20}


def test_a_simulation_is_as_it_was_after_its_switch_was_tested():
    simulation, told = _compound(), []

    class Reporter:
        def describeNextReport(self, _simulation):
            pytest.fail("a reporter was asked")
    simulation.step(7)
    simulation.setProtonationState(0, 1)
    simulation.reporters.append(Reporter())
    before = simulation.context.getState(getPositions=True, getVelocities=True, getEnergy=True)
    found = crooksTest(simulation, 0, 1, **_SHORT, progress=lambda done, total: told.append((done, total)))
    after = simulation.context.getState(getPositions=True, getVelocities=True, getEnergy=True)
    for what in ("getPositions", "getVelocities"):
        assert np.array_equal(getattr(after, what)(asNumpy=True)._value, getattr(before, what)(asNumpy=True)._value)
    assert after.getPotentialEnergy() == before.getPotentialEnergy() and after.getTime() == before.getTime()
    assert simulation.currentStep == 7 and simulation.titrationSites[0].currentState == 1 and len(simulation.reporters) == 1
    assert told == [(k, 12) for k in range(1, 13)]
    assert [len(chain) for chain in found.forward + found.reverse] == [3] * 4 and found.switchTime == pytest.approx(0.04) and found.temperature == 298.15


def test_every_switch_starts_from_the_equilibrium_of_its_own_state(monkeypatch):
    simulation, seen = _compound(), []
    run, step = NCMCMove.run, CpHSimulation.step

    def spied(self, proposal):
        seen.append(("switch", proposal.oldStates[0], proposal.newStates[0], simulation.titrationSites[0].currentState,
                     {name: self.context.getParameter(name) for name in simulation._lambdas.names()}))
        return run(self, proposal)
    monkeypatch.setattr(NCMCMove, "run", spied)
    monkeypatch.setattr(CpHSimulation, "step", lambda self, steps: seen.append(("steps", steps, self.titrationSites[0].currentState)) or step(self, steps))
    drawn, draw = [], simulation.context.setVelocitiesToTemperature
    simulation.context.setVelocitiesToTemperature = lambda temperature, seed: drawn.append((temperature, seed)) or draw(temperature, seed)
    crooksTest(simulation, 0, 1, **_SHORT)
    assert len(drawn) == len({seed for _, seed in drawn}) == 4 and {temperature for temperature, _ in drawn} == {298.15}
    for k, (start, end) in enumerate(((0, 1), (1, 0), (0, 1), (1, 0))):
        chain = seen[7 * k:7 * k + 7]
        assert chain[0] == ("steps", 20, start) and [one[:3] for one in chain[1:]] == [("steps", 5, start), ("switch", start, end)] * 3
        assert all(one[3] == start for one in chain[2::2])
        assert len({tuple(one[4].items()) for one in chain[2::2]}) == 1          # (the parameters are those of the state again)


def test_switches_are_compared_from_the_same_configurations(monkeypatch, capsys):
    starts = {}
    run = NCMCMove.run

    def spied(self, proposal):
        state = self.context.getState(getPositions=True, getVelocities=True)
        starts.setdefault(self.driver.numSegments, []).append(
            (proposal.oldStates[0], state.getPositions(asNumpy=True)._value.copy(), state.getVelocities(asNumpy=True)._value.copy()))
        return run(self, proposal)
    monkeypatch.setattr(NCMCMove, "run", spied)
    engines = {"short": NCMCEngine(perturbationSteps=2, propagationSteps=2), "long": NCMCEngine(perturbationSteps=12, propagationSteps=2)}
    found = scanSwitch(_compound, engines, 0, 1, **_SHORT, titrationInterval=100, numSites=4)
    assert list(found) == ["short", "long"] and [round(one.switchTime, 6) for one in found.values()] == [0.008, 0.048]
    assert len(starts[2]) == len(starts[12]) == 12
    for one, other in zip(starts[2], starts[12]):
        assert one[0] == other[0] and np.allclose(one[1], other[1], atol=1e-12) and np.allclose(one[2], other[2], atol=1e-12)
    printed = capsys.readouterr().out
    assert "  short     0.008 ps" in printed and f"{found['long'].acceptedPerNanosecond(100, numSites=4):8.1f}" in printed and "came apart" not in printed
    scanSwitch(_compound, engines, 0, 1, **_SHORT)                   # (what a run of these simulations does, if nothing else is said)
    assert f"{found['long'].acceptance / (1e-3 * (0.048 + 2.0)):8.1f}" in capsys.readouterr().out
    # It says how far it is, at every tenth part.
    told = []
    scanSwitch(_compound, engines, 0, 1, chains=2, numSamples=5, sampleInterval=2, equilibrationSteps=2, progress=lambda done, total: told.append((done, total)))
    said = re.findall(r"^\[\d\d:\d\d\] (\d+) of 20 configurations$", capsys.readouterr().out, re.M)
    assert said == [str(2 * k) for k in range(1, 11)] and told == [(k, 20) for k in range(1, 21)]
    scanSwitch(_compound, engines, 0, 1, **_SHORT, verbose=False)
    assert capsys.readouterr().out == ""
    assert list(scanSwitch(_compound, dict(zip((2, 12), engines.values())), 0, 1, **_SHORT)) == [2, 12]      # (names can be numbers)
    with pytest.raises(ValueError, match="of the same system for each engine"):
        made = iter(("CYS", "LYS"))
        scanSwitch(lambda engine: _compound(engine, residue=next(made)), engines, 0, 1, **_SHORT)


def test_a_compound_that_is_solvated_for_each_engine_is_one_system(monkeypatch):
    # Hydrogens that are added are put at random, so each box of the acid is a little different: that of the first is taken for all.
    from openmm import app
    from protonica.calibration import buildSolvatedModelCompound, discoverModelCompounds
    from protonica.cphforcefield import CpHForceField
    made = []

    def make(engine):
        made.append(buildSolvatedModelCompound(app.PDBFile(discoverModelCompounds()["ASP"]), CpHForceField("amber10-constph.xml", "tip3p.xml"), padding=0.8,
                                               nonbondedCutoff=0.7, minimizeIterations=20, pressure=1.0, platform=Platform.getPlatformByName("CPU"),
                                               platformProperties={"Threads": "1"}, engine=engine))
        return made[-1]
    engines, boxes, run = {"a": NCMCEngine(perturbationSteps=2, propagationSteps=2), "b": NCMCEngine(perturbationSteps=3, propagationSteps=2)}, [], NCMCMove.run
    monkeypatch.setattr(NCMCMove, "run", lambda self, proposal: boxes.append(self.context.getState().getPeriodicBoxVectors()) or run(self, proposal))
    found = scanSwitch(make, engines, 1, 0, chains=1, numSamples=1, sampleInterval=2, equilibrationSteps=2, verbose=False)
    assert len(found) == 2 and all(math.isfinite(one.deltaG) for one in found.values())
    assert made[0].system.getDefaultPeriodicBoxVectors()[0][0] != made[1].system.getDefaultPeriodicBoxVectors()[0][0]
    assert len(boxes) == 4 and boxes[0] == boxes[1] and boxes[2] == boxes[3]


def test_a_box_that_has_not_relaxed_is_told_of(recwarn):
    # As addSolvent packs it, the box of a compound is 6 to 8 % too large, and cysteine 4.6 kJ/mol off. With a barostat it relaxes in the test.
    from openmm import app
    from protonica.calibration import buildSolvatedModelCompound, discoverModelCompounds
    from protonica.cphforcefield import CpHForceField
    settings = {"chains": 1, "numSamples": 1, "sampleInterval": 1, "equilibrationSteps": 1}

    def box(engine=None, **more):
        return buildSolvatedModelCompound(app.PDBFile(discoverModelCompounds()["CYS"]), CpHForceField("amber10-constph.xml", "tip3p.xml"), padding=1.0,
                                          nonbondedCutoff=0.9, minimizeIterations=20, platform=Platform.getPlatformByName("CPU"), platformProperties={"Threads": "1"},
                                          engine=engine or NCMCEngine(perturbationSteps=2, propagationSteps=2), **more)
    said = r"The box of this simulation has not relaxed: at 1 bar its contents take up about [\d.]+ nm\^3, and not [\d.]+ nm\^3"
    with pytest.warns(UserWarning, match=said) as caught:
        crooksTest(box(), 0, 1, **settings)
    with pytest.warns(UserWarning, match=said):
        scanSwitch(box, {"a": NCMCEngine(perturbationSteps=2, propagationSteps=2)}, 0, 1, **settings, verbose=False)
    assert [one.filename for one in caught if "relaxed" in str(one.message)] == [__file__]
    recwarn.clear()
    crooksTest(box(pressure=1.0), 0, 1, **settings)
    crooksTest(_chargeInAWell(), 0, 1, **settings)                   # (it has no box, and no water)
    assert not [one for one in recwarn if "relaxed" in str(one.message)]


def test_the_moves_of_the_hybrid_engine_are_no_switches():
    from protonica.hybrid import HybridGBEngine
    with pytest.raises(TypeError, match="no switches"):
        crooksTest(_compound(HybridGBEngine()), 0, 1, **_SHORT)


_STIFFNESS, _DISTANCE, _CHARGES = 5000.0, 0.3, (0.35, 0.05)


def _chargeInAWell(perturbationSteps=10, seed=1, charges=(_CHARGES,), switchStep=0.002):
    """
    A charge that changes, in a harmonic well beside a fixed one: its free energy is an integral, and it is in equilibrium in 0.1 ps. For each pair of
    ``charges`` there is one, thousands of nm from the others. (The well has a period of 0.3 ps: a ``switchStep`` of 0.1 ps does not hold it.)
    """
    from protonica.tests.test_calibration import _atom
    from protonica.titration_data import ProtonationState, TitrationSite
    system, force, well = mm.System(), mm.NonbondedForce(), mm.CustomExternalForce("0.5*k*((x-d)^2+y^2+z^2)")
    force.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    well.addGlobalParameter("k", _STIFFNESS)
    well.addPerParticleParameter("d")
    sites = []
    for n, own in enumerate(charges):
        for mass in (0.0, 12.0):
            system.addParticle(mass)
            force.addParticle(0.0, 0.1, 0.0)
        well.addParticle(2 * n + 1, [5000.0 * n + _DISTANCE])
        sites.append(TitrationSite(residueIndex=n, residueName="AS4", currentState=0, protonationStates=[
            ProtonationState(atoms=[_atom("A", 2 * n, 1.0), _atom("B", 2 * n + 1, charge)], protonCount=1 - k) for k, charge in enumerate(own)]))
    system.addForce(force)
    system.addForce(well)
    simulation = CpHSimulation(
        None, system, createCpHMDIntegrator(langevinTemperature=298.15 * u.kelvin, langevinFrictionCoefficient=20.0 / u.picosecond,
                                            vvStepSize=switchStep * u.picosecond), sites, seed=seed,
        platform=Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies(),
        engine=NCMCEngine(perturbationSteps=perturbationSteps, propagationSteps=2))
    simulation.context.setPositions([[5000.0 * n + x, 0.0, 0.0] for n in range(len(charges)) for x in (0.0, _DISTANCE)])
    return simulation


def _exact(charges=_CHARGES):
    """The free energy of taking the charge away, from the partition functions of both states (a sum over cylinders around the axis)."""
    x, r = np.meshgrid(np.linspace(-0.2, 0.7, 901), np.linspace(1e-4, 0.35, 700), indexing="ij")
    energies = [-(0.5 * _STIFFNESS * ((x - _DISTANCE) ** 2 + r ** 2) + 138.935456 * charge / np.hypot(x, r)) / _RT for charge in charges]
    before, after = (own.max() + math.log(np.sum(np.exp(own - own.max()) * r)) for own in energies)
    return -_RT * (after - before)


@pytest.mark.parametrize("perturbationSteps", [2, 10, 40])
def test_a_switch_of_any_length_gives_the_exact_free_energy(perturbationSteps):
    works = crooksTest(_chargeInAWell(perturbationSteps), 0, 1, chains=8, numSamples=50, sampleInterval=50, equilibrationSteps=500)
    assert _exact() == pytest.approx(-120.94, abs=0.01)
    assert works.obeyed and abs(works.deltaG - _exact()) < 4.0 * works.deltaGSD and works.deltaGSD < 1.0
    windows = chargingFreeEnergyMBAR(_chargeInAWell(), 0, 1, CalibrationProtocol(numWindows=8, equilibrationSteps=500, productionSteps=5000, sampleInterval=50))
    assert abs(works.deltaG - windows.deltaG) < 4.0 * math.hypot(works.deltaGSD, windows.std)


def test_a_switch_that_comes_apart_does_not_take_the_test_with_it(capsys, monkeypatch):
    # OpenMM raises an error in the middle of such a switch. The other engines go on.
    engines, short = {"sound": NCMCEngine(perturbationSteps=10, propagationSteps=2), "wild": NCMCEngine(perturbationSteps=400, propagationSteps=2)}, {
        "chains": 2, "numSamples": 5, "sampleInterval": 20, "equilibrationSteps": 50}

    def make(engine):
        return _chargeInAWell(engine.perturbationSteps, switchStep=0.002 if engine is engines["sound"] else 0.3)
    for order in (("sound", "wild"), ("wild", "sound")):
        found = scanSwitch(make, {name: engines[name] for name in order}, 0, 1, **short)
        assert found["wild"].numFailed == 20 and found["wild"].acceptance == 0.0
        assert found["sound"].numFailed == 0 and abs(found["sound"].deltaG - _exact()) < 10.0
        printed = capsys.readouterr().out
        assert "  wild: 20 of 20 switches came apart and count as refused." in printed and "sound:" not in printed and "nan" not in printed
    simulation = _chargeInAWell(400, switchStep=0.3)
    assert crooksTest(simulation, 0, 1, **short).numFailed == 20
    simulation.step(10)                                              # (it is as it was, and goes on)
    # (Whether a work comes out as nan, as here, or OpenMM finds a coordinate that is none first, as it does in water, is up to the platform.)
    run = NCMCMove.run

    def ends(self, proposal):
        if self.driver.numSegments == 400:
            raise mm.OpenMMException("Particle coordinate is NaN.  For more information, see the wiki")
        return run(self, proposal)
    with monkeypatch.context() as patched:
        patched.setattr(NCMCMove, "run", ends)
        found = scanSwitch(lambda engine: _chargeInAWell(engine.perturbationSteps), engines, 0, 1, **short, verbose=False)
    assert (found["wild"].numFailed, found["sound"].numFailed) == (20, 0) and abs(found["sound"].deltaG - _exact()) < 10.0
    # An error that is not about the switch is one of the test.
    monkeypatch.setattr(NCMCMove, "run", lambda self, proposal: (_ for _ in ()).throw(mm.OpenMMException("The GPU has gone")))
    with pytest.raises(mm.OpenMMException, match="The GPU has gone"):
        crooksTest(_chargeInAWell(), 0, 1, **short)


def test_the_site_that_is_named_is_the_one_that_is_switched():
    both = (_CHARGES, (0.05, 0.25))
    simulation = _chargeInAWell(charges=both)
    simulation.setProtonationStates([1, 0])
    works = crooksTest(simulation, 0, 1, siteIndex=1, chains=8, numSamples=50, sampleInterval=50, equilibrationSteps=500)
    assert works.obeyed and abs(works.deltaG - _exact(both[1])) < 4.0 * works.deltaGSD and works.deltaG > 50.0
    assert [site.currentState for site in simulation.titrationSites] == [1, 0]


def test_a_switch_that_does_not_start_from_equilibrium_is_found_out():
    # The charge that was just changed has not moved yet when the switch back begins: the free energy is wrong by 15 kJ/mol, with a small error.
    works = crooksTest(_chargeInAWell(), 0, 1, chains=8, numSamples=50, sampleInterval=1, equilibrationSteps=0)
    assert abs(works.deltaG - _exact()) > 10.0 and works.deltaGSD < 1.0
    assert not works.obeyed and works.slope < 0.7
