"""
Regression tests validating that a system prepared from the constant-pH XML force
field reproduces the AMBER-prepared system (the golden standard) for the titratable
carboxylate residues AS4 and GL4.

Background
----------
The constant-pH force field (``data/amber10-constph.xml``) once shipped with two
*corrupted* improper-torsion definitions for the syn/anti dummy-proton carboxyl model:
the ``periodicity`` and ``phase`` columns were swapped (periodicity="180") and the
force constants were zeroed (k="0.0"). Because OpenMM silently drops any torsion term
with k == 0, three physically important impropers were missing from every system built
from the XML:

    * CB-CG-OD1-OD2   (planar carboxyl,     k = 43.932 kJ/mol)
    * CG-OD1-HD11-HD12 (geminal dummy H,    k =  4.184 kJ/mol)
    * CG-OD2-HD21-HD22 (geminal dummy H,    k =  4.184 kJ/mol)

The bug was invisible at the energy-minimised reference geometry (the carboxyl sits at
the improper's minimum, contributing ~0 energy there), so these tests deliberately also
probe an out-of-plane geometry, where the impropers carry real energy.

These tests compare against the AMBER ``parm7``/``rst7`` reference files in
``tests/amber``. AMBER lists many explicit zero-barrier (k == 0) torsions that OpenMM
never emits; those are physically inert and are therefore excluded from all comparisons.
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
from protonica.protonationbuilder import ProtonationBuilder
from protonica.tests._amber_inputs import amber_input, TITRATABLE_PROTONS, STANDARD_NAME_CASES

# --------------------------------------------------------------------------
# Path resolution (robust to the working directory pytest is launched from)
# --------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))

XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")
HDEF = os.path.join(_ROOT, "protonica", "data", "carboxylprotons.xml")
AMBER_DIR = os.path.join(_HERE, "amber")

# All titratable residues with an AMBER reference (parm7/rst7/leap.pdb/cpin) in tests/amber.
RESIDUES = ["AS4", "GL4", "CYS", "LYS", "TYR", "HIP"]
# The subset that uses the carboxyl syn/anti dummy-proton model (specific impropers etc.).
CARBOXYL = ["AS4", "GL4"]

# Expected non-zero impropers keyed by residue: (atom-name set) -> (periodicity, phase, k)
# These are the exact terms AMBER assigns and that the XML must reproduce.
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
    """Return (system, topology, positions) built from the AMBER golden files."""
    inp = AmberInpcrdFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.rst7"))
    prm = AmberPrmtopFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.parm7"),
                          periodicBoxVectors=inp.boxVectors)
    system = prm.createSystem(nonbondedMethod=NoCutoff, constraints=None)
    return system, prm.topology, inp.positions


def _xml_system(topology):
    """Build a system from the constant-pH XML for the given topology."""
    ff = CpHForceField(XML)
    return ff.createSystem(topology, nonbondedMethod=NoCutoff, constraints=None)


def _nonzero_torsions_by_index(system):
    """Map frozenset(atom indices) -> sorted list of (periodicity, phase, k), k != 0."""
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
    """Multiset of (atom-name set, periodicity, phase, k) with k != 0."""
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
    """Return {atom-name set: (per, phase, k)} restricted to the expected improper keys."""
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
    """Per-force-class potential energy (kJ/mol) at the given positions."""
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
# Tests: deterministic path (shared topology -> exact index-level comparison)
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
def test_no_nonzero_torsion_missing_vs_amber(res):
    """Every non-zero AMBER torsion term must be reproduced by the XML system."""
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
    assert not missing, f"Non-zero AMBER torsions missing from XML system: {missing}"


@pytest.mark.parametrize("res", CARBOXYL)
def test_carboxyl_impropers_present_with_correct_parameters(res):
    """Direct regression guard for the corrupted-improper bug."""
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
    """Bond, angle and torsion energies must match AMBER at the reference geometry."""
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
    Kick a carboxyl oxygen out of plane and confirm the torsion energy still matches
    AMBER. This is what actually exercises the carboxyl improper -- it is ~0 at the
    planar reference geometry, so this is the check that the improper fix must pass.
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
        f"Torsion energy mismatch OUT OF PLANE for {res} -- carboxyl improper is wrong/missing")
    # sanity: the perturbation must actually raise the torsion energy substantially
    assert ea_p["PeriodicTorsionForce"] - ea["PeriodicTorsionForce"] > 50.0


@pytest.mark.parametrize("res", RESIDUES)
def test_lj_and_exceptions_match_amber(res):
    """
    Nonbonded Lennard-Jones parameters and the 1-4 exception structure must match AMBER.
    (Per-atom CHARGES are validated separately, per protonation state, against the cpin
    in test_charge_states.py -- the createSystem charges here are just template values.)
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
        # sigma only matters where epsilon != 0 (otherwise the atom does not interact via LJ)
        if epa > 1e-6:
            assert sa.value_in_unit(nanometer) == pytest.approx(
                sx.value_in_unit(nanometer), abs=1e-4), f"{res} {atoms[i].name}: sigma mismatch"

    def exceptions(nb):
        return {frozenset((nb.getExceptionParameters(i)[0], nb.getExceptionParameters(i)[1]))
                for i in range(nb.getNumExceptions())}
    assert exceptions(nb_a) == exceptions(nb_x), f"{res}: 1-4 exception structure differs"


# ==========================================================================
# Tests: stochastic builder path (add hydrogens) -> name-level comparison,
# repeated to account for random hydrogen placement.
# ==========================================================================
@pytest.mark.stochastic
@pytest.mark.parametrize("res_std,res_cph", STANDARD_NAME_CASES)
def test_stochastic_build_matches_amber_torsions(res_std, res_cph):
    """
    Genuine end-to-end preparation contract: a PDB carrying a NON-constant-pH residue name
    (ASP, GLU, LYN, ...), loaded so its connectivity is rebuilt from OpenMM's standard
    residue templates, run through the builder (rename + stochastic addHydrogens) with the
    constant-pH XML force field, must reproduce every non-zero AMBER torsion of the
    corresponding constant-pH residue.

    This is the "PDB + XML == AMBER" contract for the software's actual entry point,
    exercised for every titratable residue and independent of both the random hydrogen
    placement and the standard-vs-constant-pH input name. Repeated because
    Modeller.addHydrogens is stochastic.
    """
    sys_a, topo_a, _ = _amber(res_cph)
    want = _nonzero_torsions_by_name(sys_a, topo_a)

    for rep in range(5):
        # as_pdb=True: connectivity comes from templates, exactly as for a user's PDB.
        source = amber_input(res_cph, strip=TITRATABLE_PROTONS[res_cph],
                             rename_to=res_std, as_pdb=True)
        ff = CpHForceField(XML)
        builder = ProtonationBuilder(source, ff, hydrodef_xml=HDEF)
        builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True, verbose=False)
        topo = builder.getTopology()
        sys_x = ff.createSystem(topo, nonbondedMethod=NoCutoff, constraints=None)
        got = _nonzero_torsions_by_name(sys_x, topo)

        assert got == want, (
            f"[{res_std}->{res_cph} rep {rep}] torsion set differs from AMBER golden.\n"
            f"missing={want - got}\nextra={got - want}")
