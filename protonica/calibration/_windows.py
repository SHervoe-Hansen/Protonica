"""
The finished parts of a calculation, in a folder: what lets one that was stopped go on. Those of an estimate are its lambda windows, and
those of a titration are stretches of it.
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

# What a piece says of where it ended.
_END = ("box", "positions", "velocities")

# By how much the volumes of two boxes may differ that are to be one. (A box that is pinned at its mean volume after some 50 ps is off by 0.3 %.)
_SAME_VOLUME = 0.01


def writeWhole(path: str, write: Callable[[Any], None], mode: str = "w", replace: bool = True) -> bool:
    """
    Have ``write(file)`` fill a file that is under ``path`` when it is complete and on the disk, and not before.

    Whoever looks for ``path`` meanwhile, on this node or another, finds what was there or nothing. Without ``replace`` a file that
    is there already stays, also if another process puts it there in this moment. Returns whether the file is the one
    that was written.
    """
    unfinished = f"{path}.{os.getpid()}-{os.urandom(4).hex()}.tmp"           # (two nodes can have the same process number)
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
    A number that two simulations share if they have the same System and atoms, whatever the seeds of their random numbers are.

    Parameters count to ten digits: the last ones can differ between processors, and one machine may make a campaign for another. The box does not
    count: a barostat changes it, and that of a compound that is solvated again differs by where its hydrogens were put. (:func:`fixedVolumeOf` has it.)
    """
    system = re.sub(r'\b(?:randomSeed|openmmVersion)="[^"]*"|<PeriodicBoxVectors>.*?</PeriodicBoxVectors>', "",
                    mm.XmlSerializer.serialize(simulation.system), flags=re.S)
    system = re.sub(r'"(-?\d*\.\d+(?:e[-+]?\d+)?|-?\d+e[-+]?\d+)"', lambda found: f'"{float(found[1]):.10g}"', system)
    atoms = [] if simulation.topology is None else [f"{atom.residue.name} {atom.name}" for atom in simulation.topology.atoms()]
    return hashlib.sha256("\n".join([system, *atoms]).encode("utf-8")).hexdigest()


def fixedVolumeOf(simulation: Any) -> Optional[float]:
    """The volume of a box that stays as it is, in nm^3. ``None`` with a barostat at work, and without a box."""
    system = simulation.system
    if not system.usesPeriodicBoundaryConditions() or any(isinstance(force, _BAROSTAT_TYPES) and force.getFrequency() > 0 for force in system.getForces()):
        return None
    return float(simulation.context.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3))


class KeptPieces:
    """
    The finished pieces of one calculation.

    A piece is one file: the arrays that were sampled in it, where it ended (positions, velocities and box, from which the next one
    starts), and what it is a piece of. A calculation that is stopped loses the piece that it was in.

    Parameters
    ----------
    directory : str
        The folder that pieces are written to. It is made if there is none.
    earlier : sequence of str, optional
        Folders with pieces of the same calculation that others have left, the latest first. Nothing is written to them.
    name : str, default="window"
        What a piece is called, in the names of the files and in messages.
    """

    def __init__(self, directory: str, earlier: Sequence[str] = (), name: str = "window") -> None:
        self.directory, self.name = os.fspath(directory), name
        self.earlier = [os.fspath(path) for path in earlier]
        self._settings: Dict[str, Any] = {}
        self._last: Dict[str, np.ndarray] = {}                               # where the last of the pieces that were read ended

    def read(self, settings: Dict[str, Any]) -> List[Dict[str, np.ndarray]]:
        """
        The arrays of the pieces that are finished, from the first on.

        ``settings`` says, in terms that JSON has, what a piece depends on. The pieces of another calculation are refused. (Its ``"volume"`` may be
        one that differs by a percent.) A file that cannot be read, as a node that dies can leave one, is no piece, and the calculation goes on before it.
        """
        self._settings, pieces = json.loads(json.dumps(settings)), []
        here = self._settings
        for path, content in self._pieces():
            there = json.loads(str(content.pop("settings")))
            different = [f"{key} is {there.get(key)} there, and {here.get(key)} here"
                         for key in sorted(there) if not _same(key, there[key], here.get(key))]        # (an older one may not say all that this one asks)
            if different:
                raise ValueError(f"{os.path.dirname(path)} holds {self.name} files of another calculation ({'; '.join(different)}). Give this one a "
                                 f"folder of its own.")
            self._last = {key: content.pop(key) for key in _END}
            pieces.append(content)
        return pieces

    def count(self) -> int:
        """How many pieces are finished and can be read, from the first on."""
        return sum(1 for _ in self._pieces())

    def _pieces(self) -> Iterator[Tuple[str, Dict[str, np.ndarray]]]:
        """The pieces from the first on, up to one that is in none of the folders: its file, and all that is in it."""
        for index in itertools.count():
            for folder in (self.directory, *self.earlier):
                path = os.path.join(folder, f"{self.name}_{index:03d}.npz")
                try:
                    with np.load(path) as file:                              # (every array is read: a file can be damaged anywhere)
                        content = {key: file[key] for key in {*file.files, "settings", *_END}}
                    json.loads(str(content["settings"]))
                    break
                except Exception:                                            # (np.load has no one error for a damaged file)
                    continue
            else:
                return
            yield path, content

    def goOn(self, context: mm.Context) -> None:
        """Put a Context where the last of the pieces that were read ended."""
        context.setPeriodicBoxVectors(*self._last["box"])
        context.setPositions(self._last["positions"])
        context.setVelocities(self._last["velocities"])

    def write(self, index: int, context: mm.Context, **arrays: np.ndarray) -> None:
        """Keep a piece that is finished, with where it ended."""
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
    """Whether two settings are the same."""
    if key == "volume" and there is not None and here is not None:
        return abs(there - here) <= _SAME_VOLUME * here
    return there == here
