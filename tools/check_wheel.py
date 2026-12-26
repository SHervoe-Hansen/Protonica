"""
Is an installed Protonica whole? Run it with the python of an environment that has the wheel and nothing else, from a
directory that is not the source tree (``import protonica`` would be the source there)::

    python /path/to/source/tools/check_wheel.py

It asks for every file of ``protonica/data``, for the ``protonica`` command, and for a description without links that
PyPI cannot follow. No OpenMM is needed. The packaging job of ``tools/local_ci.sh`` ends with it.
"""
import pathlib
import re
import subprocess
import sys
from importlib.metadata import metadata

import protonica

source = pathlib.Path(__file__).resolve().parents[1] / "protonica" / "data"
data = pathlib.Path(protonica.DATA_DIR)
assert "site-packages" in str(data), f"not the installed wheel: {data}"
missing = [str(path.relative_to(source)) for path in sorted(source.rglob("*"))
           if path.is_file() and not (data / path.relative_to(source)).is_file()]
assert not missing, f"bundled data missing from the installed wheel: {missing}"

# The command, which lists what it does where there is no OpenMM, as here.
command = pathlib.Path(sys.executable).parent / "protonica"
listed = subprocess.run([command, "--help"], check=True, capture_output=True, text=True).stdout
assert all(f"\n    {name} " in listed for name in ("analyze", "demux", "exchanges", "calibrate")), listed

# The README is the page of the package on PyPI, which resolves no relative link and shows no formula.
page = metadata("protonica").get_payload() or metadata("protonica")["Description"]
relative = re.findall(r"\]\((?!https?:|#)[^)]*\)|(?:src|srcset|href)=\"(?!https?:)[^\"]*\"|\$[^$\n]+\$", page)
assert "constant-pH" in page and not relative, f"in the description, for PyPI: {relative}"
print(f"protonica {protonica.__version__}: the wheel installs, with every file of data/, the command and its page")
