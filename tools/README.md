# Maintainer's tools (`tools/`)

This folder contains the scripts for maintaining the repository. You do not need them to use Protonica, and they
are not part of the installed package. Run them from the root of the repository, in an environment that has
OpenMM. Only `check_wheel.py` is different. It needs an environment with the wheel and nothing else, and it has
to run outside the source tree.

| File | What it does |
| --- | --- |
| `local_ci.sh` | Runs the jobs of `.github/workflows/tests.yml` on this machine, for the files that are staged. The jobs are the whole test suite, the documentation, and the wheel in an empty environment. The monthly job with older versions of OpenMM and Python is not included. |
| `check_wheel.py` | Checks that an installed wheel is complete. It has to contain every file of `protonica/data`, the `protonica` command, and a description that PyPI can show. This is the last step of the packaging job. |
| `docs_example_curves.py`, `docs_example_crooks.py` | Draw the figures of the guide that show the output of `TitrationCurves.plot()` and `CrooksTest.plot()`. Run them again when these methods change. |
| `docs_box_offset.py` | Draws the figure of the guide that shows the offset of a protein's box. The script contains the results of the simulations. |
| `ff19sb/make_ff19sb_constph.py` | Writes `protonica/data/ff19SB-constph.xml` from OpenMM's ff19SB file and the two tables of charges in the same folder. A test checks that the bundled file is what this script writes. |

The tools for calibrating a force field are part of the package. The page on calibration in the user guide
describes them.
