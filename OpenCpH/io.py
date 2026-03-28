# io.py

from dataclasses import dataclass
from typing import Iterable, TextIO, Optional


@dataclass
class ProtonationState:
    residue_index: int
    state: int


class IOManager:
    """
    Central IO handler for simulation outputs.
    Designed to be extensible for:
        - protonation state reporting
        - replica exchange logging
        - parameter/input file handling
    """

    def __init__(self, output_file: str):
        self.output_file = output_file

    # ---------------------------
    # Core low-level writer
    # ---------------------------
    def _write(self, text: str, mode: str = "a"):
        with open(self.output_file, mode) as f:
            f.write(text)

    # ---------------------------
    # Protonation state reporter
    # ---------------------------
    def write_protonation_block(
        self,
        states: Iterable[ProtonationState],
        pH: float,
        block_separator: bool = True,
    ):
        """
        Writes a full Monte Carlo protonation state block.

        Each call corresponds to ONE MC attempt.
        """

        lines = []

        for s in states:
            lines.append(
                f"Residue {s.residue_index:4d} State: {s.state:2d} pH: {pH:6.3f}"
            )

        block_text = "\n".join(lines) + "\n"

        # optional blank line between blocks
        if block_separator:
            block_text += "\n"

        self._write(block_text)
