"""
The finished lambda windows of an estimate, in a folder: what lets a calculation that was stopped go on.
"""
import hashlib
import itertools
import json
import os
import re
from typing import Any, Callable, Dict, Iterator, List, Sequence, Tuple

import numpy as np
import openmm as mm
from openmm import unit as u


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

    Parameters count to ten digits: the last ones can differ between processors, and one machine may make a campaign for another.
    """
    system = re.sub(r'\b(?:randomSeed|openmmVersion)="[^"]*"', "", mm.XmlSerializer.serialize(simulation.system))
    system = re.sub(r'"(-?\d*\.\d+(?:e[-+]?\d+)?|-?\d+e[-+]?\d+)"', lambda found: f'"{float(found[1]):.10g}"', system)
    atoms = [] if simulation.topology is None else [f"{atom.residue.name} {atom.name}" for atom in simulation.topology.atoms()]
    return hashlib.sha256("\n".join([system, *atoms]).encode("utf-8")).hexdigest()


class KeptWindows:
    """
    The finished windows of one charging free energy.

    A window is one file: the reduced energies of its frames at every lambda, the volumes of the box, where the window ended
    (positions, velocities and box, from which the next one starts), and what it is a window of. A calculation that is stopped loses the
    window that it was in.

    Parameters
    ----------
    directory : str
        The folder that windows are written to. It is made if there is none.
    earlier : sequence of str, optional
        Folders with windows of the same calculation that others have left, the latest first. Nothing is written to them.
    """

    def __init__(self, directory: str, earlier: Sequence[str] = ()) -> None:
        self.directory = os.fspath(directory)
        self.earlier = [os.fspath(path) for path in earlier]
        self._settings: Dict[str, Any] = {}
        self._last = ""                                                      # the file of the last window that was read

    def read(self, settings: Dict[str, Any]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        The reduced energies and the volumes of the windows that are finished, from the first on.

        ``settings`` says, in terms that JSON has, what a window depends on. The windows of another calculation are refused. A file that
        cannot be read, as a node that dies can leave one, is no window, and the calculation goes on before it.
        """
        self._settings = here = json.loads(json.dumps(settings))
        energies: List[np.ndarray] = []
        volumes: List[np.ndarray] = []
        for path, there, *found in self._windows():
            different = [f"{key} is {there.get(key)} there, and {here.get(key)} here"
                         for key in sorted({*there, *here}) if there.get(key) != here.get(key)]
            if different:
                raise ValueError(f"{os.path.dirname(path)} holds the windows of another calculation ({'; '.join(different)}). Give this one a "
                                 f"folder of its own.")
            energies.append(found[0])
            volumes.append(found[1])
            self._last = path
        return energies, volumes

    def count(self) -> int:
        """How many windows are finished and can be read, from the first on."""
        return sum(1 for _ in self._windows())

    def _windows(self) -> Iterator[Tuple[str, Dict[str, Any], np.ndarray, np.ndarray]]:
        """The windows from the first on, up to one that is in none of the folders: its file, settings, energies and volumes."""
        for index in itertools.count():
            for folder in (self.directory, *self.earlier):
                path = os.path.join(folder, f"window_{index:03d}.npz")
                try:
                    with np.load(path) as window:                            # (every array is read: a file can be damaged anywhere)
                        content = {name: window[name] for name in ("settings", "energies", "volumes", "box", "positions", "velocities")}
                    found = path, json.loads(str(content["settings"])), content["energies"], content["volumes"]
                    break
                except Exception:                                            # (np.load has no one error for a damaged file)
                    continue
            else:
                return
            yield found

    def goOn(self, context: mm.Context) -> None:
        """Put a Context where the last of the windows that were read ended."""
        with np.load(self._last) as window:
            context.setPeriodicBoxVectors(*window["box"])
            context.setPositions(window["positions"])
            context.setVelocities(window["velocities"])

    def write(self, index: int, energies: np.ndarray, volumes: np.ndarray, context: mm.Context) -> None:
        """Keep a window that is finished, with where it ended."""
        os.makedirs(self.directory, exist_ok=True)
        state = context.getState(getPositions=True, getVelocities=True)
        if not np.isfinite(state.getPositions(asNumpy=True).value_in_unit(u.nanometer)).all():
            raise mm.OpenMMException("Particle coordinate is NaN")
        writeWhole(os.path.join(self.directory, f"window_{index:03d}.npz"), lambda file: np.savez(
            file, energies=energies, volumes=volumes, settings=json.dumps(self._settings),
            box=np.array(state.getPeriodicBoxVectors().value_in_unit(u.nanometer), dtype=float),
            positions=state.getPositions(asNumpy=True).value_in_unit(u.nanometer),
            velocities=state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)), mode="wb")
