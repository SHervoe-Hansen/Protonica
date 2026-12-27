"""
Store the finished parts of a calculation in a folder, so that it can continue after it was stopped.

For the estimate of a free energy, these parts are the lambda windows. For a titration, they are
stretches of its sweeps.
"""
import hashlib
import itertools
import json
import os
import re
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import openmm as mm
from openmm import unit as u

from ..ncmc import _BAROSTAT_TYPES

# The arrays that describe the end of a piece.
_END = ("box", "positions", "velocities")

# The largest relative difference between the volumes of two boxes that count as the same box. If a
# box is fixed at its mean volume after about 50 ps, this volume is off by 0.3 %.
_SAME_VOLUME = 0.01


def writeWhole(path: str, write: Callable[[Any], None], mode: str = "w", replace: bool = True) -> bool:
    """
    Write a file with ``write(file)``, so that it appears under ``path`` only when it is complete
    and on the disk.

    Until then, every process that looks for ``path``, on this node or another, finds the previous
    file or nothing. Without ``replace``, an existing file is kept, even if another process creates
    it at this moment. The function returns whether the file at ``path`` is the one that was
    written.
    """
    unfinished = f"{path}.{os.getpid()}-{os.urandom(4).hex()}.tmp"           # two nodes can have the same process number
    try:
        with open(unfinished, mode, encoding=None if "b" in mode else "utf-8") as file:
            write(file)
            file.flush()
            os.fsync(file.fileno())
        if replace:
            os.replace(unfinished, path)
            return True
        try:
            os.link(unfinished, path)
        except FileExistsError:
            return False
        except OSError:                                                      # a file system without hard links
            if os.path.exists(path):
                return False
            os.rename(unfinished, path)
        return True
    finally:
        if os.path.exists(unfinished):
            os.remove(unfinished)


def fingerprintOf(simulation: Any) -> str:
    """
    Return a hash that is the same for two simulations with the same System and the same atoms.

    The seeds of the random numbers are not included. Only ten digits of each parameter are used,
    because the last digits can differ between processors, and a campaign may be created on one
    machine for another. The box is not included either, because a barostat changes it. The box of a
    compound also differs if the compound is solvated again, because the hydrogens are then placed
    differently. The volume of the box is available from :func:`fixedVolumeOf`.
    """
    system = re.sub(r'\b(?:randomSeed|openmmVersion)="[^"]*"|<PeriodicBoxVectors>.*?</PeriodicBoxVectors>', "",
                    mm.XmlSerializer.serialize(simulation.system), flags=re.S)
    system = re.sub(r'"(-?\d*\.\d+(?:e[-+]?\d+)?|-?\d+e[-+]?\d+)"', lambda found: f'"{float(found[1]):.10g}"', system)
    atoms = [] if simulation.topology is None else [f"{atom.residue.name} {atom.name}" for atom in simulation.topology.atoms()]
    return hashlib.sha256("\n".join([system, *atoms]).encode("utf-8")).hexdigest()


def fixedVolumeOf(simulation: Any) -> Optional[float]:
    """Return the volume of a box that does not change, in nm^3. The result is ``None`` if a
    barostat is active or if there is no box."""
    system = simulation.system
    if not system.usesPeriodicBoundaryConditions() or any(isinstance(force, _BAROSTAT_TYPES) and force.getFrequency() > 0 for force in system.getForces()):
        return None
    return float(simulation.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3))


class KeptPieces:
    """
    The finished pieces of one calculation.

    Each piece is one file. It contains the arrays that were sampled, the positions, velocities and
    box at its end, and a description of the calculation to which it belongs. The next piece starts
    from this end. If a calculation is stopped, only the unfinished piece is lost.

    Parameters
    ----------
    directory : str
        The folder to which the pieces are written. It is created if it does not exist.
    earlier : sequence of str, optional
        Folders with pieces of the same calculation that other processes have left, the latest
        first. Nothing is written to them.
    name : str, default="window"
        The name of a piece in file names and messages.
    """

    def __init__(self, directory: str, earlier: Sequence[str] = (), name: str = "window") -> None:
        self.directory, self.name = os.fspath(directory), name
        self.earlier = [os.fspath(path) for path in earlier]
        self._settings: Dict[str, Any] = {}
        self._last: Dict[str, np.ndarray] = {}                               # the end of the last piece that was read

    def read(self, settings: Dict[str, Any]) -> List[Dict[str, np.ndarray]]:
        """
        Return the arrays of the finished pieces, starting with the first one.

        ``settings`` describes everything on which a piece depends, in a form that JSON can store.
        Pieces of another calculation are refused. The ``"volume"`` in the settings may differ by
        one percent. A file that cannot be read does not count as a piece, and the calculation
        continues before it. A node that dies can leave such a file.
        """
        self._settings, pieces = json.loads(json.dumps(settings)), []
        here = self._settings
        for path, content in self._pieces():
            there = json.loads(str(content.pop("settings")))
            different = [f"{key} is {there.get(key)} there and {here.get(key)} here"
                         for key in sorted(there) if not _same(key, there[key], here.get(key))]        # an older file may not contain all of the settings, so only those that it has are compared
            if different:
                raise ValueError(f"{os.path.dirname(path)} contains {self.name} files of another calculation "
                                 f"({', '.join(different)}). Use another folder for this one.")
            self._last = {key: content.pop(key) for key in _END}
            pieces.append(content)
        return pieces

    def count(self) -> int:
        """Return how many pieces are finished and can be read, counted from the first one."""
        return sum(1 for _ in self._pieces())

    def _pieces(self) -> Iterator[Tuple[str, Dict[str, np.ndarray]]]:
        """Yield the path and the content of each piece, starting with the first one. This ends at
        the first piece that is in none of the folders."""
        for index in itertools.count():
            for folder in (self.directory, *self.earlier):
                path = os.path.join(folder, f"{self.name}_{index:03d}.npz")
                try:
                    with np.load(path) as file:                              # every array is read, because a file can be damaged anywhere
                        content = {key: file[key] for key in {*file.files, "settings", *_END}}
                    json.loads(str(content["settings"]))
                    break
                except Exception:                                            # np.load can raise various errors for a damaged file
                    continue
            else:
                return
            yield path, content

    def goOn(self, context: mm.Context) -> None:
        """Set a Context to the end of the last piece that was read."""
        context.setPeriodicBoxVectors(*self._last["box"])
        context.setPositions(self._last["positions"])
        context.setVelocities(self._last["velocities"])

    def write(self, index: int, context: mm.Context, **arrays: np.ndarray) -> None:
        """Save a finished piece together with the positions, velocities and box at its end."""
        os.makedirs(self.directory, exist_ok=True)
        state = context.getState(getPositions=True, getVelocities=True)
        if not np.isfinite(state.getPositions(asNumpy=True).value_in_unit(u.nanometer)).all():
            raise mm.OpenMMException("Particle coordinate is NaN")
        writeWhole(os.path.join(self.directory, f"{self.name}_{index:03d}.npz"), lambda file: np.savez(
            file, **arrays, settings=json.dumps(self._settings),
            box=np.array(state.getPeriodicBoxVectors().value_in_unit(u.nanometer), dtype=float),
            positions=state.getPositions(asNumpy=True).value_in_unit(u.nanometer),
            velocities=state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)), mode="wb")


def _same(key: str, there: Any, here: Any) -> bool:
    """Return whether two settings are the same."""
    if key == "volume" and there is not None and here is not None:
        return abs(there - here) <= _SAME_VOLUME * here
    return there == here
