"""
Tasks that any number of processes, on any number of nodes, share by way of a folder for each: who works on what.

A process claims a task by making a folder in the task's own, with the number after the highest that is there. Only one process can make a
folder, so only one has a number, and the highest number has the task. Whoever has it gives a sign of life; whoever
finds the highest number silent makes the next. A process that was given up for dead and wakes up has a lower number, sees that, and stops. It
has written below its own number only, so it has disturbed nobody. No lock is needed, and the clocks of the nodes have to agree to some
minutes only.
"""
import contextlib
import json
import os
import socket
import threading
import time
import traceback
from typing import Any, Dict, List, Optional

from ._windows import writeWhole

#: A claim that has given no sign of life for this many seconds is given up. It gives one every so many seconds, as long as its
#: calculation got on within so many. (The last is for one that hangs, and long, so that a slow machine is not taken for one.)
SILENT, BEAT, STUCK = 600.0, 30.0, 4.0 * 3600.0


class NotItsFault(Exception):
    """What ends the work on a task and is no failure of the task."""


class TakenOver(NotItsFault):
    """Another process has the task by now."""


def claimsOf(folder: str) -> List[str]:
    """The claims of a task, from the first to the one that has it."""
    try:
        return [os.path.join(folder, name) for name in sorted(os.listdir(folder)) if name.isdigit()]
    except FileNotFoundError:
        return []


def lastSignOf(claim: str) -> float:
    """When a claim gave its last sign of life, on the clock of the file system."""
    try:
        return os.stat(os.path.join(claim, "alive")).st_mtime
    except FileNotFoundError:                                    # (between the folder and the first sign)
        return os.stat(claim).st_mtime


def clockOf(folder: str) -> float:
    """What the time is on the clock by which the signs of life in a folder are dated."""
    path = os.path.join(folder, f".clock-{os.getpid()}-{os.urandom(4).hex()}")
    try:
        with open(path, "w"):
            pass
    except OSError:                                              # someone who may only read
        return time.time()
    try:
        return os.stat(path).st_mtime
    finally:
        os.remove(path)


def stateOf(claim: str, clock: float) -> str:
    """``"left"`` by a process that ended, ``"failed"``, ``"silent"`` or ``"alive"``."""
    for state in ("failed", "left"):
        if os.path.exists(os.path.join(claim, f"{state}.json")):
            return state
    return "silent" if clock - lastSignOf(claim) > SILENT else "alive"


def failuresOf(folder: str) -> List[Dict[str, Any]]:
    """What went wrong with a task so far, once for each claim that failed (and was not put aside since)."""
    found = []
    for claim in claimsOf(folder):
        with contextlib.suppress(FileNotFoundError):                 # (none, or put aside in this moment)
            with open(os.path.join(claim, "failed.json"), encoding="utf-8") as file:
                found.append(json.load(file))
    return found


def putAsideFailuresOf(folder: str) -> None:
    """Have a task that failed taken for one that was left. What went wrong stays to be read."""
    for claim in claimsOf(folder):
        with contextlib.suppress(FileNotFoundError):                 # (none, or another process was faster)
            os.replace(os.path.join(claim, "failed.json"), os.path.join(claim, "left.json"))


class Claim:
    """
    A task that is this process's for as long as no other has a higher number. A context manager: the task is given back at its end.

    Parameters
    ----------
    folder : str
        The task's folder.
    after : str or None
        The claim that was found left, failed or silent; ``None`` if there was none.

    Raises
    ------
    FileExistsError
        If another process was faster.
    """

    def __init__(self, folder: str, after: Optional[str] = None) -> None:
        number = 1 if after is None else int(os.path.basename(after)) + 1
        self.task = folder
        self.folder = os.path.join(folder, f"{number:04d}")
        os.makedirs(folder, exist_ok=True)
        os.mkdir(self.folder)
        self._alive = os.path.join(self.folder, "alive")
        self._sign()
        writeWhole(os.path.join(self.folder, "owner.json"), lambda file: json.dump(whoAmI(), file, indent=1))
        self._progressed = time.monotonic()
        self._over = threading.Event()
        self._thread = threading.Thread(target=self._live, name="sign of life", daemon=True)

    @property
    def earlier(self) -> List[str]:
        """The claims before this one, the latest first: what they finished can be used."""
        return [claim for claim in reversed(claimsOf(self.task)) if claim < self.folder]

    def _sign(self) -> None:
        with open(self._alive, "a"):
            os.utime(self._alive)

    def _live(self) -> None:
        # In a thread, because a step of the calculation can take minutes. A calculation that hangs does not live for ever.
        while not self._over.wait(BEAT):
            if time.monotonic() - self._progressed < STUCK:
                try:
                    self._sign()
                except OSError:                                  # (a file system that is away for a moment)
                    pass

    def progressed(self) -> None:
        """Say that the calculation got on. Raises :class:`TakenOver` if another process has the task by now."""
        self._progressed = time.monotonic()
        if claimsOf(self.task)[-1] != self.folder:
            raise TakenOver

    def __enter__(self) -> "Claim":
        self._thread.start()
        return self

    def __exit__(self, kind: Any, error: Any, trace: Any) -> None:
        self._over.set()
        self._thread.join()
        if kind is not None and issubclass(kind, Exception) and not issubclass(kind, NotItsFault):
            what = {**whoAmI(), "error": f"{kind.__name__}: {error}", "traceback": "".join(traceback.format_exception(kind, error, trace))}
            writeWhole(os.path.join(self.folder, "failed.json"), lambda file: json.dump(what, file, indent=1))
        else:                                                    # finished, taken over, or stopped from outside
            writeWhole(os.path.join(self.folder, "left.json"), lambda file: json.dump(whoAmI(), file, indent=1))


def whoAmI() -> Dict[str, Any]:
    """This process, for a person who looks for it."""
    job = next((os.environ[name] for name in ("PBS_JOBID", "SLURM_JOB_ID", "LSB_JOBID", "JOB_ID") if os.environ.get(name)), None)
    return {"host": socket.gethostname(), "process": os.getpid(), "job": job, "time": time.strftime("%Y-%m-%d %H:%M:%S %z")}
