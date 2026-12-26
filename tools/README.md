# Maintainer's tools (`tools/`)

What keeps the repository in order. None of it is needed to use Protonica, and none of it is in the installed package. Run everything from the
root of the repository, with an environment that has OpenMM.

| File | What it does |
| --- | --- |
| `local_ci.sh` | The three jobs of `.github/workflows/tests.yml` on this machine, for what is staged: the whole suite, the random tests again under six hash seeds, and the wheel in an empty environment. |
| `check_wheel.py` | Whether an installed wheel is whole: every file of `protonica/data`, the `protonica` command, and a description that PyPI can show. The last step of the packaging job. |
| `mutation_check.py` | Whether the tests have teeth: some 1800 deliberate breakages of the package, each with the test that has to notice it. Its docstring says how to run it on a copy. |
| `docs_example_curves.py`, `docs_example_crooks.py` | Draw the figures of the guide that show what `TitrationCurves.plot()` and `CrooksTest.plot()` draw. Run them again when these change. |
| `ff19sb/make_ff19sb_constph.py` | Writes `protonica/data/ff19SB-constph.xml` from OpenMM's ff19SB and the two tables of charges beside it. A test holds the shipped file to it. |

The tools for calibrating a force field are part of the package: see the guide's page on calibration.
