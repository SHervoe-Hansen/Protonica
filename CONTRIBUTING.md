# Questions, problems and contributions

## Something is wrong, or not clear

Please open an [issue](https://github.com/SHervoe-Hansen/Protonica/issues). Questions are welcome there too. What helps most:

- the script, or the part of it that shows the problem, and the structure if you can share it;
- the whole message, with the traceback;
- what `protonica --version` and `python -m openmm.testInstallation` print;
- for a pKa that looks wrong, the force field, the water model, the engine and the table that `protonica analyze` prints.

## Working on the code

```bash
git clone https://github.com/SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml && mamba activate protonica
pip install -e .
pytest -m "not slow"         # some minutes
pytest                       # with the long molecular dynamics
```

- A change comes with a test that fails without it. One that changes what is sampled needs a test against a distribution that is
  known.
- A test gives the same result every time. Python's generator starts from the same number before each one, a simulation gets a
  `seed=`, and a test that has to see many draws goes through named seeds and says which one failed.
- The API follows OpenMM: classes in `CapWords`, methods, arguments and attributes in `camelCase`. An argument that has a unit takes
  an `openmm.unit.Quantity`, and a result is a plain number in the unit that its docstring names.
- What a user can see belongs into the guide or the docstring, and into `CHANGELOG.md`.
- `tools/local_ci.sh` runs what GitHub runs for a pull request, but for the tests with older versions of OpenMM and Python.

Contributions are released under the MIT License, as Protonica is.
