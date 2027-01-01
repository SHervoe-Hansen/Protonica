"""
Regression tests that compare a system built from the constant-pH XML force field with the system
prepared by Amber, which is the reference, for the titratable carboxylate residues AS4 and GL4.

Background
----------
The constant-pH force field (``data/amber10-constph.xml``) once had two *corrupted* improper torsion
definitions for the syn/anti dummy-proton carboxyl model. The ``periodicity`` and ``phase`` columns
were swapped (periodicity="180") and the force constants were zero (k="0.0"). OpenMM silently drops
any torsion term with k == 0, so three physically important impropers were missing from every system
built from the XML:

    * CB-CG-OD1-OD2   (planar carboxyl,     k = 43.932 kJ/mol)
    * CG-OD1-HD11-HD12 (geminal dummy H,    k =  4.184 kJ/mol)
    * CG-OD2-HD21-HD22 (geminal dummy H,    k =  4.184 kJ/mol)

Such an error does not show at the energy-minimized reference geometry, because the carboxyl group
is at the minimum of the improper and the term contributes about 0 energy there. These tests
therefore also use an out-of-plane geometry, where the impropers contribute a significant energy.

The tests compare with the Amber ``parm7``/``rst7`` reference files in ``tests/amber``. Amber lists
many explicit torsions with a zero barrier (k == 0) that OpenMM never creates. They have no physical
effect and are excluded from all comparisons.
"""
import os
import numpy as np
import pytest
from openmm.app import (
    AmberPrmtopFile, AmberInpcrdFile, NoCutoff,
)
from openmm import (
    Context, VerletIntegrator, Platform, Vec3,
    HarmonicBondForce, HarmonicAngleForce, PeriodicTorsionForce, NonbondedForce,
)
from openmm.unit import (
    radian, kilojoule_per_mole, nanometer, femtoseconds,
)

from protonica.cphforcefield import CpHForceField
from protonica.modeller import CpHModeller
from protonica.tests._amber_inputs import amber_input, TITRATABLE_PROTONS, STANDARD_NAME_CASES

# --------------------------------------------------------------------------
# Paths, independent of the directory from which pytest is started
# --------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))

XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")
AMBER_DIR = os.path.join(_HERE, "amber")

# All titratable residues with an Amber reference (parm7/rst7/leap.pdb/cpin) in tests/amber.
RESIDUES = ["AS4", "GL4", "CYS", "LYS", "TYR", "HIP"]
# The subset with the syn/anti dummy-proton model of the carboxyl group (specific impropers etc.).
CARBOXYL = ["AS4", "GL4"]

# The expected non-zero impropers of each residue, as (atom-name set) -> (periodicity, phase, k).
# These are the terms that Amber assigns and that the XML must reproduce.
EXPECTED_IMPROPERS = {
    "AS4": {
        frozenset({"CB", "CG", "OD1", "OD2"}): (2, round(np.pi, 4), 43.932),
        frozenset({"CG", "OD1", "HD11", "HD12"}): (2, round(np.pi, 4), 4.184),
        frozenset({"CG", "OD2", "HD21", "HD22"}): (2, round(np.pi, 4), 4.184),
    },
    "GL4": {
        frozenset({"CG", "CD", "OE1", "OE2"}): (2, round(np.pi, 4), 43.932),
        frozenset({"CD", "OE1", "HE11", "HE12"}): (2, round(np.pi, 4), 4.184),
        frozenset({"CD", "OE2", "HE21", "HE22"}): (2, round(np.pi, 4), 4.184),
    },
}


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _amber(res):
    """Return (system, topology, positions) built from the Amber reference files."""
    inp = AmberInpcrdFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.rst7"))
    prm = AmberPrmtopFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.parm7"),
                          periodicBoxVectors=inp.boxVectors)
    system = prm.createSystem(nonbondedMethod=NoCutoff, constraints=None)
    return system, prm.topology, inp.positions


def _xml_system(topology):
    """Return a system built from the constant-pH XML for the given topology."""
    ff = CpHForceField(XML)
    return ff.createSystem(topology, nonbondedMethod=NoCutoff, constraints=None)


def _nonzero_torsions_by_index(system):
    """Return frozenset(atom indices) -> sorted list of (periodicity, phase, k) for k != 0."""
    out = {}
    for f in system.getForces():
        if isinstance(f, PeriodicTorsionForce):
            for i in range(f.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = f.getTorsionParameters(i)
                kv = round(k.value_in_unit(kilojoule_per_mole), 3)
                if kv == 0.0:
                    continue
                key = frozenset((p1, p2, p3, p4))
                out.setdefault(key, []).append(
                    (per, round(phase.value_in_unit(radian), 4), kv))
    return {k: sorted(v) for k, v in out.items()}


def _nonzero_torsions_by_name(system, topology):
    """Return the multiset of (atom-name set, periodicity, phase, k) with k != 0."""
    atoms = list(topology.atoms())
    import collections
    out = collections.Counter()
    for f in system.getForces():
        if isinstance(f, PeriodicTorsionForce):
            for i in range(f.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = f.getTorsionParameters(i)
                kv = round(k.value_in_unit(kilojoule_per_mole), 3)
                if kv == 0.0:
                    continue
                names = frozenset(atoms[j].name for j in (p1, p2, p3, p4))
                out[(names, per, round(phase.value_in_unit(radian), 4), kv)] += 1
    return out


def _impropers_present(system, topology):
    """Return {atom-name set: (per, phase, k)} for the expected impropers only."""
    atoms = list(topology.atoms())
    wanted = set().union(*[set(v) for v in EXPECTED_IMPROPERS.values()])
    found = {}
    for f in system.getForces():
        if isinstance(f, PeriodicTorsionForce):
            for i in range(f.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = f.getTorsionParameters(i)
                names = frozenset(atoms[j].name for j in (p1, p2, p3, p4))
                if names in wanted:
                    found[names] = (per, round(phase.value_in_unit(radian), 4),
                                    round(k.value_in_unit(kilojoule_per_mole), 3))
    return found


def _bonded_energies(system, positions):
    """Return the potential energy of each force class (kJ/mol) at the given positions."""
    for gi, f in enumerate(system.getForces()):
        f.setForceGroup(gi)
    integ = VerletIntegrator(1.0 * femtoseconds)
    ctx = Context(system, integ, Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    out = {}
    for gi in range(system.getNumForces()):
        e = ctx.getState(getEnergy=True, groups={gi}).getPotentialEnergy()
        out[system.getForce(gi).__class__.__name__] = e.value_in_unit(kilojoule_per_mole)
    del ctx, integ
    return out


# ==========================================================================
# Tests with a shared topology: exact comparison by atom index
# ==========================================================================
@pytest.mark.parametrize("res", RESIDUES)
def test_bonds_and_angles_match_amber(res):
    sys_a, topo, _ = _amber(res)
    sys_x = _xml_system(topo)

    def bonds(s):
        return {frozenset((s.getForce(fi).getBondParameters(i)[0],
                           s.getForce(fi).getBondParameters(i)[1]))
                for fi, f in enumerate(s.getForces()) if isinstance(f, HarmonicBondForce)
                for i in range(f.getNumBonds())}

    def angles(s):
        out = set()
        for f in s.getForces():
            if isinstance(f, HarmonicAngleForce):
                for i in range(f.getNumAngles()):
                    p1, p2, p3, a, k = f.getAngleParameters(i)
                    out.add((min(p1, p3), p2, max(p1, p3)))
        return out

    assert bonds(sys_a) == bonds(sys_x)
    assert angles(sys_a) == angles(sys_x)


@pytest.mark.parametrize("res", RESIDUES)
def test_no_nonzero_amber_torsion_is_missing(res):
    """Check that the XML system reproduces every non-zero Amber torsion term."""
    sys_a, topo, _ = _amber(res)
    sys_x = _xml_system(topo)
    ta = _nonzero_torsions_by_index(sys_a)
    tx = _nonzero_torsions_by_index(sys_x)

    missing = []
    for key, terms in ta.items():
        xterms = tx.get(key, [])
        for t in terms:
            if t not in xterms:
                missing.append((sorted(key), t))
    assert not missing, f"Non-zero Amber torsions missing from XML system: {missing}"


@pytest.mark.parametrize("res", CARBOXYL)
def test_carboxyl_impropers_present_with_correct_parameters(res):
    """Check the parameters of the carboxyl impropers, as a guard against corrupted definitions."""
    sys_a, topo, _ = _amber(res)
    sys_x = _xml_system(topo)
    found = _impropers_present(sys_x, topo)
    for name_set, expected in EXPECTED_IMPROPERS[res].items():
        assert name_set in found, (
            f"Missing improper {sorted(name_set)} in XML system for {res}. "
            "The constant-pH carboxyl impropers in amber10-constph.xml are likely broken again."
        )
        per, phase, k = found[name_set]
        assert per == expected[0]
        assert phase == pytest.approx(expected[1], abs=1e-3)
        assert k == pytest.approx(expected[2], abs=1e-2)
        assert k > 0.0


@pytest.mark.parametrize("res", RESIDUES)
def test_bonded_energies_match_amber_at_reference(res):
    """Check that bond, angle and torsion energies match Amber at the reference geometry."""
    sys_a, topo, pos = _amber(res)
    sys_x = _xml_system(topo)

    ea = _bonded_energies(sys_a, pos)
    ex = _bonded_energies(sys_x, pos)
    for fclass in ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce"):
        assert ea[fclass] == pytest.approx(ex[fclass], abs=1e-2), (
            f"{fclass} energy mismatch at reference geometry for {res}")


@pytest.mark.parametrize("res", CARBOXYL)
def test_carboxyl_improper_energy_out_of_plane(res):
    """
    Move a carboxyl oxygen out of plane and check that the torsion energy still matches Amber.

    This tests the carboxyl improper, whose energy is about 0 at the planar reference geometry.
    """
    sys_a, topo, pos = _amber(res)
    sys_x = _xml_system(topo)
    ea = _bonded_energies(sys_a, pos)

    o_name = "OD1" if res == "AS4" else "OE1"
    atoms = list(topo.atoms())
    o_idx = next(i for i, a in enumerate(atoms) if a.name == o_name)
    arr = np.array(pos.value_in_unit(nanometer))
    arr[o_idx] += np.array([0.0, 0.0, 0.4])
    pert = [Vec3(*row) for row in arr] * nanometer

    ea_p = _bonded_energies(sys_a, pert)
    ex_p = _bonded_energies(sys_x, pert)
    assert ea_p["PeriodicTorsionForce"] == pytest.approx(
        ex_p["PeriodicTorsionForce"], abs=1e-2), (
        f"The torsion energy of {res} out of plane is wrong. The improper at the carboxyl carbon is wrong or missing.")
    # the displacement must raise the torsion energy substantially
    assert ea_p["PeriodicTorsionForce"] - ea["PeriodicTorsionForce"] > 50.0


@pytest.mark.parametrize("res", RESIDUES)
def test_lj_and_exceptions_match_amber(res):
    """
    Check that the Lennard-Jones parameters and the 1-4 exceptions match Amber.

    The charges of each atom are checked separately for every protonation state against the cpin
    files in test_charge_states.py. The charges from createSystem here are only template values.
    """
    sys_a, topo, _ = _amber(res)
    sys_x = _xml_system(topo)
    nb_a = next(f for f in sys_a.getForces() if isinstance(f, NonbondedForce))
    nb_x = next(f for f in sys_x.getForces() if isinstance(f, NonbondedForce))
    atoms = list(topo.atoms())

    assert nb_a.getNumParticles() == nb_x.getNumParticles()
    for i in range(nb_a.getNumParticles()):
        _, sa, epa = nb_a.getParticleParameters(i)
        _, sx, epx = nb_x.getParticleParameters(i)
        epa = epa.value_in_unit(kilojoule_per_mole)
        epx = epx.value_in_unit(kilojoule_per_mole)
        assert epa == pytest.approx(epx, abs=1e-4), f"{res} {atoms[i].name}: epsilon {epa} vs {epx}"
        # sigma only matters if epsilon != 0, otherwise the atom has no LJ interaction
        if epa > 1e-6:
            assert sa.value_in_unit(nanometer) == pytest.approx(
                sx.value_in_unit(nanometer), abs=1e-4), f"{res} {atoms[i].name}: sigma mismatch"

    def exceptions(nb):
        return {frozenset((nb.getExceptionParameters(i)[0], nb.getExceptionParameters(i)[1]))
                for i in range(nb.getNumExceptions())}
    assert exceptions(nb_a) == exceptions(nb_x), f"{res}: 1-4 exception structure differs"


# ==========================================================================
# Tests of the modeller, which adds hydrogens: comparison by atom name
# ==========================================================================
@pytest.mark.parametrize("res_std,res_cph", STANDARD_NAME_CASES)
def test_build_from_standard_name_matches_amber_torsions(res_std, res_cph):
    """
    Check that a system prepared from a standard residue name has the Amber torsions.

    A PDB with a residue name that is not a constant-pH one (ASP, GLU, LYN, ...) is loaded, so its
    connectivity comes from OpenMM's standard residue templates. It is then processed by the
    modeller (renaming and addHydrogens) with the constant-pH XML force field. The result must
    reproduce every non-zero Amber torsion of the corresponding constant-pH residue.

    This checks that PDB plus XML gives the Amber system through the actual entry point of the
    software, for every titratable residue and for standard and constant-pH input names. The
    positions of the hydrogens do not matter, because a System is built from the topology alone.
    """
    sys_a, topo_a, _ = _amber(res_cph)
    want = _nonzero_torsions_by_name(sys_a, topo_a)

    # as_pdb=True: the connectivity comes from templates, as for a PDB file of a user.
    source = amber_input(res_cph, strip=TITRATABLE_PROTONS[res_cph],
                         rename_to=res_std, as_pdb=True)
    ff = CpHForceField(XML)
    modeller = CpHModeller(source.topology, source.positions)
    modeller.addTitratableHydrogens(ff, residues=[list(modeller.topology.residues())[1]])
    topo = modeller.topology
    sys_x = ff.createSystem(topo, nonbondedMethod=NoCutoff, constraints=None)
    got = _nonzero_torsions_by_name(sys_x, topo)

    assert got == want, (
        f"[{res_std}->{res_cph}] torsion set differs from Amber golden.\n"
        f"missing={want - got}\nextra={got - want}")
