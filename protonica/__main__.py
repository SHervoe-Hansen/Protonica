# protonica/__main__.py
"""
The ``protonica`` command, for what is done with the files of a run once it is over, and for calibrations:

.. code-block:: bash

    protonica analyze "replica_*.pro" --out-prefix lysozyme  # titration curves, pKa values
    protonica demux "replica_*.xtc"                          # one trajectory per pH
    protonica exchanges exchange.log                         # swap acceptance, round trips
    protonica calibrate settings.toml                        # reference free energies

``protonica <command> --help`` describes a command. ``python -m protonica`` is the same, where the script is
not on the path. Each of them is also a function: :meth:`protonica.analysis.TitrationCurves.fromLogs`,
:func:`protonica.demux.demuxXTC`, :func:`protonica.replica_exchange.loadExchangeLog` and
:class:`protonica.calibration.CalibrationCampaign`.
"""

import argparse
import sys
import warnings
from importlib import import_module
from typing import Optional, Sequence

from . import __version__

# The module whose main() a command is, and what the list of the commands says of it.
_COMMANDS = {
    "analyze": ("analysis", "titration curves and pKa values, from the protonation logs"),
    "demux": ("demux", "sort the files of a pH replica exchange, one per replica, into one per pH"),
    "exchanges": ("replica_exchange", "swap acceptance and round trips of a pH replica exchange, from its exchange log"),
    "calibrate": ("calibration", "reference energies of a force field, as tasks that many jobs share"),
}


def main(argv: Optional[Sequence[str]] = None, prog: str = "protonica") -> int:
    """
    Run the command that the first word names with the words after it, and return its exit code.

    Only the module of that command is loaded: the list of the commands needs no OpenMM.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in _COMMANDS:
        module, _ = _COMMANDS[argv[0]]
        # A warning is for the person at the terminal here, to whom the file and the line that it comes from say nothing.
        usual, warnings.formatwarning = warnings.formatwarning, lambda message, *_, **__: f"warning: {message}\n"
        try:
            return import_module(f".{module}", __package__).main(argv[1:], prog=f"{prog} {argv[0]}")
        finally:
            warnings.formatwarning = usual

    parser = argparse.ArgumentParser(
        prog=prog, description="What is done with the files of a constant-pH run once it is over, and the calibration of a force field.",
        epilog=f"'{prog} <command> --help' describes a command.")
    parser.add_argument("--version", action="version", version=f"protonica {__version__}")
    commands = parser.add_subparsers(title="commands", metavar="<command>", required=True)
    for name, (_, what) in _COMMANDS.items():
        commands.add_parser(name, help=what)
    if not argv:
        parser.print_help(sys.stderr)
        return 2
    parser.parse_args(argv)                          # --help, --version, or no such command
    parser.error("the command comes first")          # (`protonica -- analyze`)


if __name__ == "__main__":
    sys.exit(main(prog="python -m protonica"))
