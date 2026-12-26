"""
The shipped ``protonica/data/ff19SB-constph.xml`` is what ``tools/ff19sb/make_ff19sb_constph.py`` writes from
OpenMM's ff19SB and the two charge tables (``tools/ff19sb/ff19sb_constph_charges.json`` for the side chains,
``ff19sb_constph_termini.json`` for the termini): a table edited without regenerating the file, or the other
way round, fails here.
"""
import importlib.util
import os
import re

import openmm
import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_GENERATOR = os.path.join(_ROOT, "tools", "ff19sb", "make_ff19sb_constph.py")
_SHIPPED = os.path.join(_ROOT, "protonica", "data", "ff19SB-constph.xml")

pytestmark = pytest.mark.skipif(not os.path.isfile(_GENERATOR), reason="the generator comes with the repository, not with the installed package")


def _generator():
    spec = importlib.util.spec_from_file_location("make_ff19sb_constph", _GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_shipped_force_field_regenerates_from_its_charge_tables(tmp_path):
    generator = _generator()
    with open(_SHIPPED, encoding="utf-8") as fh:
        shipped = fh.read()
    # The file names the ff19SB file it was made from, by its checksum, and the OpenMM that brought it. Another OpenMM
    # with the same ff19SB file makes the same force field, and names itself.
    if generator._sha256(generator.SOURCE) not in shipped:
        pytest.skip("the shipped file was generated from another ff19SB file than this OpenMM has")
    out = tmp_path / "ff19SB-constph.xml"
    generator.main(str(out))
    named = re.search(r"from OpenMM (\S+)'s amber19", shipped).group(1)
    made = out.read_text(encoding="utf-8").replace(f"from OpenMM {openmm.__version__}'s", f"from OpenMM {named}'s", 1)
    assert made == shipped
