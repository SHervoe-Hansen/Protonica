"""
Check that an installed Protonica is complete.

Run this script with the Python of an environment that contains only the wheel. Do not run it from
the source tree, because ``import protonica`` would then import the source::

    python /path/to/source/tools/check_wheel.py

The script looks for every file of ``protonica/data`` and for the ``protonica`` command. It also
checks that the description has no links that PyPI cannot follow. OpenMM is not needed. The
packaging job of ``tools/local_ci.sh`` runs this script as its last step.
"""
import pathlib
import re
import subprocess
import sys
from importlib.metadata import metadata

import protonica

source = pathlib.Path(__file__).resolve().parents[1] / "protonica" / "data"
data = pathlib.Path(protonica.DATA_DIR)
assert "site-packages" in str(data), f"this is not the installed wheel: {data}"
missing = [str(path.relative_to(source)) for path in sorted(source.rglob("*"))
           if path.is_file() and not (data / path.relative_to(source)).is_file()]
assert not missing, f"the installed wheel lacks bundled data: {missing}"

# The help of the command has to list the subcommands even without OpenMM, which is not installed
# here.
command = pathlib.Path(sys.executable).parent / "protonica"
listed = subprocess.run([command, "--help"], check=True, capture_output=True, text=True).stdout
assert all(f"\n    {name} " in listed for name in ("analyze", "demux", "exchanges", "calibrate")), listed

# The README is also the page of the package on PyPI, which does not resolve relative links and does
# not show formulas.
page = metadata("protonica").get_payload() or metadata("protonica")["Description"]
relative = re.findall(r"\]\((?!https?:|#)[^)]*\)|(?:src|srcset|href)=\"(?!https?:)[^\"]*\"|\$[^$\n]+\$", page)
assert "constant-pH" in page and not relative, f"the description for PyPI is incomplete or has relative links: {relative}"
print(f"protonica {protonica.__version__}: the wheel is complete (data files, command and description)")
