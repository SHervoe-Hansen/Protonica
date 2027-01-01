"""
Check the charges of every protonation state against the Amber cpin files.

The ``.cpin`` (constant-pH input) files in ``tests/amber`` are Amber's authoritative definition of
the protonation states of each titratable residue:

  * ``CHRGDAT`` contains the partial charges of each state (flat, ``num_states x num_atoms``).
  * ``PROTCNT`` contains the proton count of each state.
  * ``STATEINF(0)%FIRST_ATOM/NUM_ATOMS/NUM_STATES`` describe the layout of the titratable residue.

These tests confirm that the native constant-pH XML preparation (``amber10-constph.xml``, parsed by
:class:`CpHForceField`) reproduces the Amber charge states exactly, for every titratable residue
with an Amber reference. Partial charges and proton counts are force-field quantities. They do not
depend on the solvent model, so they can be used directly.

NOTE: the reference state energies in ``STATENE`` of the cpin files are deliberately NOT checked
here. They are calibrated for Amber's constant-pH model with Generalized Born implicit solvent and
depend on the solvent. This project targets CpHMD in full explicit solvent. Its reference free
energies (g_k) must be calibrated separately and cannot be derived from the GB values in the cpin
files.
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
    """Return the list of numbers assigned to `key` in a cpin namelist."""
    m = re.search(key + r"\s*=\s*([-0-9.eE,\s]+?)(?:,\s*[A-Z]|/|\n\s*[A-Z])", txt)
    assert m, f"key {key} not found in cpin"
    return [float(x) for x in re.findall(r"[-+0-9.eE]+", m.group(1))]


def parse_cpin(path):
    txt = open(path).read()
    num_atoms = int(re.search(r"NUM_ATOMS=(\d+)", txt).group(1))
    num_states = int(re.search(r"NUM_STATES=(\d+)", txt).group(1))
    first_atom = int(re.search(r"FIRST_ATOM=(\d+)", txt).group(1))
    charges = np.array(_grab_floats(txt, "CHRGDAT")).reshape(num_states, num_atoms)
    # STATENE is not read on purpose. It is calibrated for GB implicit solvent and does not apply to
    # this explicit-solvent model (see the module docstring).
    return {
        "charges": charges,                               # [state][atom]
        "protcnt": [int(round(x)) for x in _grab_floats(txt, "PROTCNT")],
        "num_atoms": num_atoms,
        "num_states": num_states,
        "first_atom": first_atom,                         # index into the parm7, starting at 1
    }


def _cpin_and_atom_names(res):
    """Return the parsed cpin and the ordered atom names of the titratable residue."""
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
# test_per_state_charges_match_cpin below also checks the number of states against num_states of the
# cpin.


@pytest.mark.parametrize("res", RESIDUES)
def test_proton_counts_match_cpin(res, ff):
    cp, _ = _cpin_and_atom_names(res)
    xml_pc = [s.protonCount for s in ff.getResidueStates(res)]
    assert xml_pc == cp["protcnt"], f"{res}: proton counts xml={xml_pc} cpin={cp['protcnt']}"


@pytest.mark.parametrize("res", RESIDUES)
def test_per_state_charges_match_cpin(res, ff):
    """Check that the charges of each state in the XML equal CHRGDAT of the Amber cpin exactly."""
    cp, names = _cpin_and_atom_names(res)
    states = ff.getResidueStates(res)
    assert len(states) == cp["num_states"]

    for k, state in enumerate(states):
        cpin_q = {names[i]: cp["charges"][k][i] for i in range(cp["num_atoms"])}
        xml_q = {a.name: a.nonbondedParams.charge for a in state.atoms}
        assert set(xml_q) == set(cpin_q), (
            f"{res} state {k}: atom-name set differs "
            f"(xml-only={set(xml_q)-set(cpin_q)}, cpin-only={set(cpin_q)-set(xml_q)})")
        for name in cpin_q:
            assert xml_q[name] == pytest.approx(cpin_q[name], abs=1e-4), (
                f"{res} state {k} atom {name}: xml={xml_q[name]:+.5f} cpin={cpin_q[name]:+.5f}")


@pytest.mark.parametrize("res", RESIDUES)
def test_net_charge_per_state_is_integer(res, ff):
    """Check that each protonation state has an integer net charge (protonation changes it by 1)."""
    for k, state in enumerate(ff.getResidueStates(res)):
        net = sum(a.nonbondedParams.charge for a in state.atoms)
        assert net == pytest.approx(round(net), abs=2e-3), (
            f"{res} state {k}: non-integer net charge {net:.4f}")


# There is no test of the reference energies. STATENE of the cpin is specific to GB implicit solvent
# and does not apply to this explicit-solvent model, and g_k is calibrated separately. See the
# module docstring.
