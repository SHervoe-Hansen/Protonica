"""
Check that the shipped ``protonica/data/ff19SB-constph.xml`` matches the output of
``tools/ff19sb/make_ff19sb_constph.py``.

The script builds it from OpenMM's ff19SB and the two charge tables,
``tools/ff19sb/ff19sb_constph_charges.json`` for the side chains and ``ff19sb_constph_termini.json``
for the termini. The test fails if a table is edited without regenerating the file, or the file
without the table.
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


def test_shipped_force_field_matches_generator_output(tmp_path):
    generator = _generator()
    with open(_SHIPPED, encoding="utf-8") as fh:
        shipped = fh.read()
    # The file records the checksum of the ff19SB file that it was made from and the OpenMM version
    # that shipped it. Another OpenMM with the same ff19SB file produces the same force field and
    # writes its own version.
    if generator._sha256(generator.SOURCE) not in shipped:
        pytest.skip("the shipped file was generated from a different ff19SB file than this OpenMM has")
    out = tmp_path / "ff19SB-constph.xml"
    generator.main(str(out))
    named = re.search(r"from OpenMM (\S+)'s amber19", shipped).group(1)
    made = out.read_text(encoding="utf-8").replace(f"from OpenMM {openmm.__version__}'s", f"from OpenMM {named}'s", 1)
    assert made == shipped
