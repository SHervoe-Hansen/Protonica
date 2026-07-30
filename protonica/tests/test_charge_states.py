"""
Validate every protonation-state's charges against the AMBER cpin files.

The ``.cpin`` (constant-pH input) files in ``tests/amber`` are AMBER's authoritative
definition of each titratable residue's protonation states:

  * ``CHRGDAT`` -- per-state partial charges (flat, ``num_states x num_atoms``),
  * ``PROTCNT`` -- proton count per state,
  * ``STATEINF(0)%FIRST_ATOM/NUM_ATOMS/NUM_STATES`` -- layout of the titratable residue.

These tests confirm the native constant-pH XML preparation (``amber10-constph.xml``,
parsed by :class:`CpHForceField`) reproduces the AMBER charge states exactly, for every
titratable residue that has an AMBER reference. Partial charges and proton counts are
force-field quantities and therefore solvent-model-independent, so they transfer directly.

NOTE: the cpin's ``STATENE`` (reference state energies) are deliberately NOT validated
here. They are calibrated for AMBER's Generalized-Born implicit-solvent constant-pH model
and are solvent-dependent; this project targets full explicit-solvent CpHMD, whose
reference free energies (g_k) must be calibrated separately and do not derive from the GB
cpin values.
"""
import os
import re

import numpy as np
import pytest
from openmm.app import AmberPrmtopFile

from protonica.cphforcefield import CpHForceField

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
XML = os.path.join(_ROOT, "protonica", "data", "amber10-constph.xml")
AMBER_DIR = os.path.join(_HERE, "amber")

RESIDUES = ["AS4", "GL4", "CYS", "LYS", "TYR", "HIP"]


# --------------------------------------------------------------------------
# Minimal cpin (Fortran namelist) parser
# --------------------------------------------------------------------------
def _grab_floats(txt, key):
    """Return the numeric list assigned to `key` in a cpin namelist."""
    m = re.search(key + r"\s*=\s*([-0-9.eE,\s]+?)(?:,\s*[A-Z]|/|\n\s*[A-Z])", txt)
    assert m, f"key {key} not found in cpin"
    return [float(x) for x in re.findall(r"[-+0-9.eE]+", m.group(1))]


def parse_cpin(path):
    txt = open(path).read()
    num_atoms = int(re.search(r"NUM_ATOMS=(\d+)", txt).group(1))
    num_states = int(re.search(r"NUM_STATES=(\d+)", txt).group(1))
    first_atom = int(re.search(r"FIRST_ATOM=(\d+)", txt).group(1))
    charges = np.array(_grab_floats(txt, "CHRGDAT")).reshape(num_states, num_atoms)
    # STATENE is intentionally not parsed: it is GB-implicit-solvent-calibrated and does
    # not apply to this explicit-solvent model (see module docstring).
    return {
        "charges": charges,                               # [state][atom]
        "protcnt": [int(round(x)) for x in _grab_floats(txt, "PROTCNT")],
        "num_atoms": num_atoms,
        "num_states": num_states,
        "first_atom": first_atom,                         # 1-indexed into the parm7
    }


def _cpin_and_atom_names(res):
    """Return (parsed cpin, ordered atom names of the titratable residue)."""
    cp = parse_cpin(os.path.join(AMBER_DIR, f"ACE-{res}-NME.cpin"))
    prm = AmberPrmtopFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.parm7"))
    atoms = list(prm.topology.atoms())
    start = cp["first_atom"] - 1
    names = [a.name for a in atoms[start:start + cp["num_atoms"]]]
    return cp, names


@pytest.fixture(scope="module")
def ff():
    return CpHForceField(XML)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------
# (State count vs cpin num_states is asserted inside test_per_state_charges_match_cpin below,
#  so the standalone test_state_count_matches_cpin was dropped as redundant.)


@pytest.mark.parametrize("res", RESIDUES)
def test_proton_counts_match_cpin(res, ff):
    cp, _ = _cpin_and_atom_names(res)
    xml_pc = [s.proton_count for s in ff.getResidueStates(res)]
    assert xml_pc == cp["protcnt"], f"{res}: proton counts xml={xml_pc} cpin={cp['protcnt']}"


@pytest.mark.parametrize("res", RESIDUES)
def test_per_state_charges_match_cpin(res, ff):
    """The core check: XML per-state charges reproduce the AMBER cpin CHRGDAT exactly."""
    cp, names = _cpin_and_atom_names(res)
    states = ff.getResidueStates(res)
    assert len(states) == cp["num_states"]

    for k, state in enumerate(states):
        cpin_q = {names[i]: cp["charges"][k][i] for i in range(cp["num_atoms"])}
        xml_q = {a.name: a.nonbonded_params.charge for a in state.atoms}
        assert set(xml_q) == set(cpin_q), (
            f"{res} state {k}: atom-name set differs "
            f"(xml-only={set(xml_q)-set(cpin_q)}, cpin-only={set(cpin_q)-set(xml_q)})")
        for name in cpin_q:
            assert xml_q[name] == pytest.approx(cpin_q[name], abs=1e-4), (
                f"{res} state {k} atom {name}: xml={xml_q[name]:+.5f} cpin={cpin_q[name]:+.5f}")


@pytest.mark.parametrize("res", RESIDUES)
def test_net_charge_per_state_is_integer(res, ff):
    """Each protonation state must carry an integer net charge (protonation changes it by 1)."""
    for k, state in enumerate(ff.getResidueStates(res)):
        net = sum(a.nonbonded_params.charge for a in state.atoms)
        assert net == pytest.approx(round(net), abs=2e-3), (
            f"{res} state {k}: non-integer net charge {net:.4f}")


# (No reference-energy test: the cpin STATENE is GB-implicit-solvent-specific and does
#  not apply to this explicit-solvent model; g_k is calibrated separately. See docstring.)
