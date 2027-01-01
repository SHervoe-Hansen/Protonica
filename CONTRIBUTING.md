# Questions, problems and contributions

## Something is wrong or not clear

Please open an [issue](https://github.com/SHervoe-Hansen/Protonica/issues). Questions are welcome there too. The
following information helps most:

- the script, or the part of it that shows the problem, and the structure if you can share it
- the complete error message with the traceback
- the output of `protonica --version` and `python -m openmm.testInstallation`
- for a pKa that looks wrong, the force field, the water model, the engine and the table that
  `protonica analyze` prints

## Working on the code

```bash
git clone https://github.com/SHervoe-Hansen/Protonica.git
cd Protonica
mamba env create -f environment.yml && mamba activate protonica
pip install -e .
pytest -m "not slow"         # a few minutes
pytest                       # includes the long molecular dynamics
```

- Every change needs a test that fails without it. If the change affects what is sampled, it needs a test
  against a known distribution.
- A test must give the same result every time. The random number generator of Python is set to the same seed
  before each test, and every simulation in a test needs a `seed=`. If a test needs many random draws, let it go
  through a list of fixed seeds and report the one that failed.
- The API follows OpenMM. Classes are written in `CapWords`, and methods, arguments and attributes in
  `camelCase`. An argument with a unit takes an `openmm.unit.Quantity`. A result is a plain number in the unit
  that its docstring gives.
- If users can see a change, describe it in the guide or in the docstring, and in `CHANGELOG.md`.
- `tools/local_ci.sh` runs the same checks that GitHub runs for a pull request.

Contributions are released under the MIT License, like Protonica itself.
