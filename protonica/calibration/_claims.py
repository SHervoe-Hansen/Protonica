"""
Share tasks between any number of processes on any number of nodes, with one folder for each task.

A process claims a task by creating a folder inside the folder of the task. The name of the new
folder is the number after the highest one that exists. Only one process can create a folder, so
each number belongs to one process, and the process with the highest number has the task. This
process gives regular signs of life. If they stop, another process creates the next number.

A process that was given up may still be running and continue later. It then sees that its number is
no longer the highest, and it stops. It has only written to its own folder, so it has not disturbed
any other process. No lock is needed, and the clocks of the nodes only have to agree within some
minutes.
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

#: Three times in seconds. A claim is given up if it has given no sign of life for SILENT. It gives
#: one every BEAT, as long as its calculation has made progress within STUCK. The last time is for a
#: calculation that hangs. It is long, so that a slow machine is not mistaken for one that hangs.
SILENT, BEAT, STUCK = 600.0, 30.0, 4.0 * 3600.0


class NotItsFault(Exception):
    """An error that ends the work on a task, but is not a failure of the task."""


class TakenOver(NotItsFault):
    """Another process has taken over the task."""


def claimsOf(folder: str) -> List[str]:
    """Return the claims of a task, from the first one to the one that has the task."""
    try:
        return [os.path.join(folder, name) for name in sorted(os.listdir(folder)) if name.isdigit()]
    except FileNotFoundError:
        return []


def lastSignOf(claim: str) -> float:
    """Return the time of the last sign of life of a claim, on the clock of the file system."""
    try:
        return os.stat(os.path.join(claim, "alive")).st_mtime
    except FileNotFoundError:                                    # the folder was created, but there was no sign of life yet
        return os.stat(claim).st_mtime


def clockOf(folder: str) -> float:
    """Return the current time on the clock that dates the signs of life in a folder."""
    path = os.path.join(folder, f".clock-{os.getpid()}-{os.urandom(4).hex()}")
    try:
        with open(path, "w"):
            pass
    except OSError:                                              # a user who can only read the folder
        return time.time()
    try:
        return os.stat(path).st_mtime
    finally:
        os.remove(path)


def stateOf(claim: str, clock: float) -> str:
    """Return the state of a claim, which is ``"left"`` if its process has ended, ``"failed"``,
    ``"silent"`` or ``"alive"``."""
    for state in ("failed", "left"):
        if os.path.exists(os.path.join(claim, f"{state}.json")):
            return state
    return "silent" if clock - lastSignOf(claim) > SILENT else "alive"


def failuresOf(folder: str) -> List[Dict[str, Any]]:
    """Return what went wrong with a task so far, with one entry for each claim that failed.
    Failures that were put aside are not included."""
    found = []
    for claim in claimsOf(folder):
        with contextlib.suppress(FileNotFoundError):                 # no failure, or it was put aside at this moment
            with open(os.path.join(claim, "failed.json"), encoding="utf-8") as file:
                found.append(json.load(file))
    return found


def putAsideFailuresOf(folder: str) -> None:
    """Mark the failed claims of a task as left, so that the task is tried again. The record of what
    went wrong is kept."""
    for claim in claimsOf(folder):
        with contextlib.suppress(FileNotFoundError):                 # no failure, or another process was faster
            os.replace(os.path.join(claim, "failed.json"), os.path.join(claim, "left.json"))


class Claim:
    """
    The claim of this process to a task. It is valid as long as no other process has a higher
    number.

    The class is a context manager, and the task is given back at the end of the ``with`` block.

    Parameters
    ----------
    folder : str
        The folder of the task.
    after : str or None
        The previous claim, which was left, failed or silent. It is ``None`` if there was none.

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
        """The claims before this one, the latest first. Their finished work can be used."""
        return [claim for claim in reversed(claimsOf(self.task)) if claim < self.folder]

    def _sign(self) -> None:
        with open(self._alive, "a"):
            os.utime(self._alive)

    def _live(self) -> None:
        # This runs in a thread, because one step of the calculation can take minutes. If the
        # calculation hangs, the signs of life stop after some time.
        while not self._over.wait(BEAT):
            if time.monotonic() - self._progressed < STUCK:
                try:
                    self._sign()
                except OSError:                                  # the file system is unavailable for a moment
                    pass

    def progressed(self) -> None:
        """Record that the calculation has made progress. Raises :class:`TakenOver` if another
        process has taken over the task."""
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
    """Return the host, the process, the job and the time, so that a person can find this process."""
    job = next((os.environ[name] for name in ("PBS_JOBID", "SLURM_JOB_ID", "LSB_JOBID", "JOB_ID") if os.environ.get(name)), None)
    return {"host": socket.gethostname(), "process": os.getpid(), "job": job, "time": time.strftime("%Y-%m-%d %H:%M:%S %z")}
