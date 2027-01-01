# protonica/__main__.py
"""
The ``protonica`` command. It processes the files of a finished run, and it runs calibrations:

.. code-block:: bash

    protonica analyze "replica_*.pro" --out-prefix lysozyme  # titration curves, pKa values
    protonica demux "replica_*.xtc"                          # one trajectory per pH
    protonica exchanges exchange.log                         # swap acceptance, round trips
    protonica calibrate settings.toml                        # reference free energies

``protonica <command> --help`` describes a command.

If the script is not on the path, ``python -m protonica`` does the same. The commands can also be
used from Python, with :meth:`protonica.analysis.TitrationCurves.fromLogs`,
:func:`protonica.demux.demuxXTC`, :func:`protonica.replica_exchange.loadExchangeLog` and
:class:`protonica.calibration.CalibrationCampaign`.
"""

import argparse
import sys
import warnings
from importlib import import_module
from typing import Optional, Sequence

from . import __version__

# For each command, the module whose main() is called and the description in the list of commands.
_COMMANDS = {
    "analyze": ("analysis", "calculate titration curves and pKa values from the protonation logs"),
    "demux": ("demux", "sort the files of a pH replica exchange, which are one per replica, into one per pH"),
    "exchanges": ("replica_exchange", "show the swap acceptance and the round trips of a pH replica exchange "
                                      "from its exchange log"),
    "calibrate": ("calibration", "calibrate the reference energies of a force field in tasks that many jobs can "
                                 "share"),
}


def main(argv: Optional[Sequence[str]] = None, prog: str = "protonica") -> int:
    """
    Run the command given by the first argument with the other arguments, and return its exit code.

    Only the module of this command is loaded, so the list of commands does not need OpenMM.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in _COMMANDS:
        module, _ = _COMMANDS[argv[0]]
        # Warnings are read by the user at the terminal here, so the file and the line of their
        # origin are left out.
        usual, warnings.formatwarning = warnings.formatwarning, lambda message, *_, **__: f"warning: {message}\n"
        try:
            return import_module(f".{module}", __package__).main(argv[1:], prog=f"{prog} {argv[0]}")
        finally:
            warnings.formatwarning = usual

    parser = argparse.ArgumentParser(
        prog=prog, description="Analyze the files of constant-pH simulations and calibrate force fields.",
        epilog=f"Use '{prog} <command> --help' for the description of a command.")
    parser.add_argument("--version", action="version", version=f"protonica {__version__}")
    commands = parser.add_subparsers(title="commands", metavar="<command>", required=True)
    for name, (_, what) in _COMMANDS.items():
        commands.add_parser(name, help=what)
    if not argv:
        parser.print_help(sys.stderr)
        return 2
    parser.parse_args(argv)                          # handles --help, --version and unknown commands
    parser.error("the command must come first")          # for example `protonica -- analyze`


if __name__ == "__main__":
    sys.exit(main(prog="python -m protonica"))
