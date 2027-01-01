"""
io.py: A crash-safe binary log for the protonation states of constant-pH molecular dynamics (CpHMD)
simulations.

New data are only ever appended to a log. It starts with a header that has a checksum. The header
contains the metadata of the system and a table of the titratable residues, with the protonation
states that each residue can have and the number of protons in each state. The records follow after
the header. Each record contains one output frame, with the step, the time, the pH and the state
index of every residue. A record starts with a magic marker and its length, and it ends with a CRC32
and a commit marker. It only counts as valid when the commit marker is on the disk.

If the writing process dies during an append, the log ends with at most one incomplete record. When
the log is opened again, this record is found and removed before new records are appended
(:class:`CpHMDLogWriter`). With ``sync=True`` an fsync follows every record, so the log survives a
hard crash. :func:`loadLog` reads a whole log into memory, and :func:`iterRecords` reads one record
at a time.

Two kinds of log have this format. The ``format`` string in the header shows which one it is
(:func:`isFrameLog`). A *protonation log* (:data:`PROTONATION_LOG_FORMAT`) is written by a
:class:`~protonica.reporters.ProtonationReporter` at an interval of MD steps, like a trajectory. The
titration curves are computed from it. A *frame log* (:data:`FRAME_LOG_FORMAT`) contains one record
for each frame of a trajectory file, and the record is written together with the frame. It is needed
to find the pH and the protonation states of a frame afterwards (see :mod:`protonica.reporters` and
:mod:`protonica.demux`).

In both kinds, a record contains the states in which the dynamics up to its step were run. If there
is a titration sweep at the same step, the record is written before the sweep.

If the box offset at a step is known, it is part of the record as well. This is the number of pH
units by which the pKa values of the run are too high because of its box
(:func:`protonica.calibration.boxOffset`). The analysis corrects the pH by this number. Logs in
version 1 of the format do not have it. They can still be read and continued as they are.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Yuming Sun
Contributors:
    Stefan Hervø-Hansen
    Nobuyuki Matubayasi

Institution: The University of Osaka

Copyright (c) 2025 Stefan Hervø-Hansen, Nobuyuki Matubayasi.
All rights reserved.

License: MIT License
See the LICENSE file for details.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

For citation details, see the `CITATION` file in the root directory.
"""
__author__ = "Yuming Sun"

import errno
import glob
import io
import json
import math
import os
import stat
import struct
import zlib
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Optional, Tuple, Union

from ._warnings import warnTheScript


# ============================================================
# Binary constants
# ============================================================

# noinspection SpellCheckingInspection
FILE_MAGIC = b"CPHMDLG1"      # 8 bytes
VERSION = 2                   # version of new logs, but version 1 can also be read and continued

#: The ``format`` string in the header of a protonation log. The records are written at an interval
#: of MD steps by a :class:`~protonica.reporters.ProtonationReporter`, and each of them contains the
#: states in which the dynamics up to its step were run. Logs that are older than this reporter have
#: the same string, but they contain one record per titration sweep, with the states after the
#: sweep. Both are read and analyzed in the same way.
PROTONATION_LOG_FORMAT = "CpHMD_protonation_states_v1"
#: The ``format`` string in the header of a frame log. It has one record for each frame of its
#: trajectory file, and record i describes frame i. A record contains the step, the time, the pH and
#: the protonation states of the system when the frame was written.
FRAME_LOG_FORMAT = "CpHMD_trajectory_frames_v1"

HEADER_COMMIT = b"HEND"
REC_MAGIC = b"REC0"
REC_COMMIT = b"DONE"

U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")
I32 = struct.Struct("<i")
F64 = struct.Struct("<d")

RECORD_FIXED = struct.Struct("<qddd")
# step : int64
# time : float64
# pH : float64
# boxOffset : float64 (NaN if it is not known)

# The fixed fields of a record for each version of the format. Version 1 ends with the pH.
_FIXED = {1: struct.Struct("<qdd"), VERSION: RECORD_FIXED}

CHUNK_ITEMS = 65536


# ============================================================
# Low-level helpers
# ============================================================

def _file_key(path: str) -> Any:
    """Return a key that identifies a file under any of its names, such as a link or a second name.

    The key consists of the device number and the inode number of the file. If the file has no inode
    number, the key is its full path. This is the case if the file does not exist yet, or if the
    file system does not number its files."""
    try:
        found = os.stat(path)
    except OSError:
        return os.path.realpath(path)
    return (found.st_dev, found.st_ino) if found.st_ino else os.path.realpath(path)


def _expand(paths: Union[str, "os.PathLike[str]", Iterable[Union[str, "os.PathLike[str]"]]]) -> List[str]:
    """Return the files that match the given paths and glob patterns, sorted and without duplicates.

    Each path or pattern must match at least one file. If a file with exactly this name exists, the
    name is not used as a pattern. A file that is found under two names (``latest.pro``, a link to
    ``run3.pro``) is returned once, under the name that comes first in alphabetical order."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    files = set()
    for item in paths:
        item = os.fspath(item)
        matches = [item] if os.path.exists(item) else glob.glob(item)
        if not matches:
            raise FileNotFoundError(f"No file matches {item!r}.")
        files.update(matches)
    return sorted({_file_key(file): file for file in sorted(files, reverse=True)}.values())


def _sync_file(f: BinaryIO) -> None:
    """
    Flush a file's buffers and force them to physical storage.

    Parameters
    ----------
    f : BinaryIO
        The open binary file to flush and ``fsync``.
    """
    f.flush()
    os.fsync(f.fileno())


def _read_exact(f: BinaryIO, n: int) -> bytes:
    """
    Read exactly ``n`` bytes, treating a short read as an error.

    Parameters
    ----------
    f : BinaryIO
        The file to read from.
    n : int
        The exact number of bytes required.

    Returns
    -------
    bytes
        The ``n`` bytes read.

    Raises
    ------
    EOFError
        If fewer than ``n`` bytes remain in the stream.
    """
    data = f.read(n)
    if len(data) != n:
        raise EOFError(f"Expected {n} bytes, got {len(data)}")
    return data


def _try_read_exact(f: BinaryIO, n: int) -> Optional[bytes]:
    """
    Read exactly ``n`` bytes, or return ``None`` if the stream is too short.

    In contrast to :func:`_read_exact`, a short read is not an error here. This function is used for
    reading records, where a short read marks the end of the valid records.

    Parameters
    ----------
    f : BinaryIO
        The file to read from.
    n : int
        The number of bytes wanted.

    Returns
    -------
    bytes or None
        The ``n`` bytes, or ``None`` if fewer were available.
    """
    data = f.read(n)
    if len(data) != n:
        return None
    return data


def _write_string(f: BinaryIO, value: str) -> None:
    """
    Write a UTF-8 string prefixed by its byte length (as a ``u64``).

    Parameters
    ----------
    f : BinaryIO
        The file to write to.
    value : str
        The string to encode.
    """
    raw = value.encode("utf-8")
    f.write(U64.pack(len(raw)))
    f.write(raw)


def _read_string(f: BinaryIO) -> str:
    """
    Read a length-prefixed UTF-8 string written by :func:`_write_string`.

    Parameters
    ----------
    f : BinaryIO
        The file to read from.

    Returns
    -------
    str
        The decoded string.
    """
    length = U64.unpack(_read_exact(f, 8))[0]
    return _read_exact(f, length).decode("utf-8")


def _check_i16(value: Any) -> int:
    """
    Convert a value to ``int`` and check that it fits into a signed 16-bit integer.

    The indices of the protonation states are stored as ``int16``, so every value is checked before
    it is packed.

    Parameters
    ----------
    value : Any
        The value to check (anything that ``int()`` accepts).

    Returns
    -------
    int
        The value as an ``int``.

    Raises
    ------
    ValueError
        If the integer does not fit into the signed 16-bit range.
    """
    x = int(value)

    if x < -32768 or x > 32767:
        raise ValueError(f"Value {x} does not fit int16")

    return x


def _pack_i16_chunk(values: List[int]) -> bytes:
    """
    Pack a list of ints into little-endian ``int16`` bytes.

    Parameters
    ----------
    values : list of int
        The values to pack. Their range must already be checked.

    Returns
    -------
    bytes
        The packed bytes (empty if ``values`` is empty).
    """
    if not values:
        return b""

    return struct.pack("<" + "h" * len(values), *values)


def _write_i16_array(f: BinaryIO, values: Iterable[int]) -> None:
    """
    Write integers as an ``int16`` array in chunks of a fixed size.

    The range of each value is checked with :func:`_check_i16`. The values are written in chunks of
    at most :data:`CHUNK_ITEMS`, so even a very long array does not need one large buffer.

    Parameters
    ----------
    f : BinaryIO
        The file to write to.
    values : iterable of int
        The values to write, in order.
    """
    chunk: List[int] = []

    for value in values:
        chunk.append(_check_i16(value))

        if len(chunk) >= CHUNK_ITEMS:
            f.write(_pack_i16_chunk(chunk))
            chunk.clear()

    if chunk:
        f.write(_pack_i16_chunk(chunk))


def _read_i16_array(f: BinaryIO, count: int) -> List[int]:
    """
    Read ``count`` ``int16`` values written by :func:`_write_i16_array`.

    Parameters
    ----------
    f : BinaryIO
        The file to read from.
    count : int
        The number of values to read.

    Returns
    -------
    list of int
        The decoded values.

    Raises
    ------
    EOFError
        If the stream ends before ``count`` values are read.
    """
    result: List[int] = []
    remaining = count

    while remaining > 0:
        n = min(CHUNK_ITEMS, remaining)
        raw = _read_exact(f, n * 2)

        result.extend(struct.unpack("<" + "h" * n, raw))
        remaining -= n

    return result


def _get_state_value(states: Dict[Any, Any], residueId: str) -> Any:
    """
    Look up the state of a residue in a mapping whose keys are strings or integers.

    The header stores the residue ids as strings. The keys of ``states`` can be these strings or the
    equivalent integers. The string is tried first, and then the integer if the id is numeric.

    Parameters
    ----------
    states : dict
        Mapping of residue id to state value.
    residueId : str
        The residue id to look up.

    Returns
    -------
    Any
        The state value for ``residueId``.

    Raises
    ------
    KeyError
        If neither the string nor the integer key is present.
    """
    if residueId in states:
        return states[residueId]

    # Integer keys are also accepted if the residue ids are numeric strings.
    try:
        int_id = int(residueId)
    except ValueError:
        pass
    else:
        if int_id in states:
            return states[int_id]

    raise KeyError(f"Missing state for residue ID {residueId!r}")


def _validate_states(states: Any, residueIds: List[str]) -> None:
    """
    Check a ``states`` argument against the residues of the header before it is written.

    The argument can be a mapping with one entry per residue id (see :func:`_get_state_value`), or a
    sequence with one value per residue in the order of the header. Every value must fit into an
    ``int16``.

    Parameters
    ----------
    states : dict or list or tuple
        The states to check.
    residueIds : list of str
        The residue ids of the header. They define the expected number of states and the keys of a
        mapping.

    Raises
    ------
    ValueError
        If the length of a sequence does not match the number of residues, or a value is out of
        range.
    TypeError
        If ``states`` is neither a mapping nor a sequence.
    KeyError
        If a residue is missing in a mapping.
    """
    n = len(residueIds)

    if isinstance(states, dict):
        for residueId in residueIds:
            _check_i16(_get_state_value(states, residueId))
        return

    if isinstance(states, list) or isinstance(states, tuple):
        if len(states) != n:
            raise ValueError(
                f"State vector length {len(states)} does not match residue count {n}"
            )

        for value in states:
            _check_i16(value)

        return

    raise TypeError("states must be either a dict or a list/tuple")


def _iter_state_values(states: Any, residueIds: List[str]) -> Iterator[int]:
    """
    Yield the state of every residue in the order of the header.

    Parameters
    ----------
    states : dict or sequence
        A mapping from residue id to state, or a sequence that is already in the order of the
        header.
    residueIds : list of str
        The residue ids of the header. They define the order in which a mapping is read.

    Yields
    ------
    int
        The state of each residue in the order of ``residueIds``. Its range is checked first.
    """
    if isinstance(states, dict):
        for residueId in residueIds:
            yield _check_i16(_get_state_value(states, residueId))
    else:
        for value in states:
            yield _check_i16(value)


def _write_i16_array_with_crc(
    f: BinaryIO,
    values: Iterable[int],
    crc: int,
) -> int:
    """
    Write an ``int16`` array and update a running CRC32 with each chunk.

    This is the version of :func:`_write_i16_array` that is used inside a record. The states are
    added to the checksum of the record while they are written.

    Parameters
    ----------
    f : BinaryIO
        The file to write to.
    values : iterable of int
        The values to write, in order.
    crc : int
        The running CRC32 so far.

    Returns
    -------
    int
        The updated CRC32 (masked to 32 bits).
    """
    chunk: List[int] = []

    for value in values:
        chunk.append(_check_i16(value))

        if len(chunk) >= CHUNK_ITEMS:
            raw = _pack_i16_chunk(chunk)
            f.write(raw)
            crc = zlib.crc32(raw, crc)
            chunk.clear()

    if chunk:
        raw = _pack_i16_chunk(chunk)
        f.write(raw)
        crc = zlib.crc32(raw, crc)

    return crc & 0xFFFFFFFF


def _read_i16_array_with_crc(
    f: BinaryIO,
    count: int,
    crc: int,
    *,
    strict: bool,
) -> Optional[Tuple[List[int], int]]:
    """
    Read ``count`` ``int16`` values and update a running CRC32.

    This is the counterpart of :func:`_write_i16_array_with_crc` for reading. If the stream is too
    short, the function returns ``None``, or raises an error if ``strict`` is set. An incomplete
    last record is therefore detected before its CRC is compared.

    Parameters
    ----------
    f : BinaryIO
        The file to read from.
    count : int
        The number of values to read.
    crc : int
        The running CRC32 so far.
    strict : bool
        If ``True``, a short read raises ``EOFError`` instead of returning ``None``.

    Returns
    -------
    tuple of (list of int, int) or None
        The values and the updated CRC32, or ``None`` on a short read if ``strict`` is not set.

    Raises
    ------
    EOFError
        If the stream is too short and ``strict`` is ``True``.
    """
    result: List[int] = []
    remaining = count

    while remaining > 0:
        n = min(CHUNK_ITEMS, remaining)
        raw = _try_read_exact(f, n * 2)

        if raw is None:
            if strict:
                raise EOFError("Incomplete state vector")
            return None

        crc = zlib.crc32(raw, crc)
        result.extend(struct.unpack("<" + "h" * n, raw))

        remaining -= n

    return result, crc & 0xFFFFFFFF


# ============================================================
# Header encoding / decoding
# ============================================================

def _encode_header_payload(data: Dict[str, Any]) -> bytes:
    """
    Convert the header to the bytes that are stored in the file.

    The metadata (``format``, ``system_name``, ``temperature_K``, ``ionic_strength_M``) are written
    first. The residue table follows. It starts with the number of residues and contains the id, the
    name, the chain, ``resSeq`` and the list of possible state indices of each residue. The residues
    are written in the order of ``data["residues"]``, and every record uses the same order.

    Data that only some logs have are added at the end as a JSON object. These are the number of
    protons in each state, the insertion codes of the residues, and a flag for a log that was sorted
    by pH. A log without any of them ends with the table.

    Parameters
    ----------
    data : dict
        The header fields (see :meth:`CpHMDLogWriter.create`).

    Returns
    -------
    bytes
        The encoded payload. The caller adds the length, the checksum and the markers.
    """
    buf = io.BytesIO()

    _write_string(buf, data["format"])
    _write_string(buf, data["system_name"])

    buf.write(F64.pack(float(data["temperature_K"])))
    buf.write(F64.pack(float(data["ionic_strength_M"])))

    residues = data["residues"]
    residueIds = list(residues.keys())

    buf.write(U64.pack(len(residueIds)))

    for residueId in residueIds:
        residue = residues[residueId]

        _write_string(buf, str(residueId))
        _write_string(buf, residue["name"])
        _write_string(buf, residue["chain"])

        buf.write(I32.pack(int(residue["resSeq"])))

        possible_states = residue["possible_states"]
        buf.write(U64.pack(len(possible_states)))

        _write_i16_array(buf, possible_states)

    codes = {str(residueId): residue["insertionCode"] for residueId, residue in residues.items()
             if residue.get("insertionCode")}
    protons = {str(residueId): [int(count) for count in residue["protonCounts"]] for residueId, residue in residues.items()
               if residue.get("protonCounts") is not None}
    for residueId, counts in protons.items():
        if len(counts) != len(residues[residueId]["possible_states"]):
            raise ValueError(f"Residue {residueId} has {len(residues[residueId]['possible_states'])} states, but "
                             f"protonCounts has {len(counts)} entries.")
    more = {**({"insertionCodes": codes} if codes else {}), **({"protonCounts": protons} if protons else {}),
            **({"sortedByPH": True} if data.get("sortedByPH") else {})}
    if more:
        _write_string(buf, json.dumps(more, sort_keys=True))

    return buf.getvalue()


def _sameResidues(one: Dict[str, Any], other: Dict[str, Any]) -> bool:
    """
    Return whether the residue tables of two logs are the same.

    Older logs do not contain the number of protons in each state. This alone does not count as a
    difference.
    """
    def told(residue: Dict[str, Any], beside: Dict[str, Any]) -> Dict[str, Any]:
        silent = residue.get("protonCounts") is None or beside.get("protonCounts") is None
        return {key: value for key, value in residue.items() if key != "protonCounts" or not silent}
    return one.keys() == other.keys() and all(told(one[residueId], other[residueId]) == told(other[residueId], one[residueId]) for residueId in one)


def _decode_header_payload(raw: bytes) -> Tuple[Dict[str, Any], List[str]]:
    """
    Decode a header payload that was written by :func:`_encode_header_payload`.

    Parameters
    ----------
    raw : bytes
        The exact header payload bytes.

    Returns
    -------
    data : dict
        The decoded header, including the ``residues`` table.
    residueIds : list of str
        The residue ids in the stored order, which is also the order of the states in each record.

    Raises
    ------
    ValueError
        If the payload has trailing bytes after its last field, or if it contains data that this
        version of Protonica does not know.
    """
    f = io.BytesIO(raw)

    data: Dict[str, Any] = {
        "format": _read_string(f),
        "system_name": _read_string(f),
        "temperature_K": F64.unpack(_read_exact(f, 8))[0],
        "ionic_strength_M": F64.unpack(_read_exact(f, 8))[0],
    }

    residue_count = U64.unpack(_read_exact(f, 8))[0]

    residues: Dict[str, Any] = {}
    residueIds: List[str] = []

    for _ in range(residue_count):
        residueId = _read_string(f)
        residueIds.append(residueId)

        name = _read_string(f)
        chain = _read_string(f)
        resSeq = I32.unpack(_read_exact(f, 4))[0]

        possible_state_count = U64.unpack(_read_exact(f, 8))[0]
        possible_states = _read_i16_array(f, possible_state_count)

        residues[residueId] = {
            "name": name,
            "chain": chain,
            "resSeq": resSeq,
            "possible_states": possible_states,
        }

    more: Dict[str, Any] = {}
    if f.tell() < len(raw):
        try:
            more = json.loads(_read_string(f))
        except (EOFError, ValueError):
            raise ValueError("Header payload has trailing bytes") from None
    if f.read(1) != b"":
        raise ValueError("Header payload has trailing bytes")
    unknown = sorted(set(more) - {"insertionCodes", "protonCounts", "sortedByPH"})
    if unknown:                                         # unknown data could change how the records have to be read
        raise ValueError(f"The header contains {', '.join(unknown)}, which this version of Protonica does not know")

    for residueId, residue in residues.items():
        residue["insertionCode"] = more.get("insertionCodes", {}).get(residueId, "")
        residue["protonCounts"] = more.get("protonCounts", {}).get(residueId)            # missing in older logs
    data["sortedByPH"] = bool(more.get("sortedByPH", False))
    data["residues"] = residues

    return data, residueIds


def _sync_dir(path: str) -> None:
    """
    Sync the directory of ``path`` to the disk, so that the name of a new file is stored safely.

    POSIX does not guarantee that an fsync of a file also stores its directory entry. This function
    is called after a log is created, so that the name of the log survives a crash as well. On
    platforms and file systems that cannot open or sync a directory (such as Windows) it does
    nothing and raises no error.

    Parameters
    ----------
    path : str
        The path of a file in the directory to sync.
    """
    directory = os.path.dirname(os.path.abspath(path))
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


#: Flags to open a path that can be any kind of file. They open a pipe without waiting for its other
#: end, and they read bytes. A flag that the system does not have is left out.
_NO_WAIT = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
#: Flag to open a path without following a symbolic link, if the system has it.
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _names_no_file(path: Any) -> bool:
    """Return whether ``path`` (a string, bytes or a path object) cannot be the name of a file.

    This is the case if it is empty, if it contains a NUL character, or if it ends in a separator,
    in ``.`` or in ``..``, as the path of a directory does."""
    path = os.fsdecode(path)
    return os.path.basename(path) in ("", ".", "..") or "\0" in path


def _no_file_reason(path: Any) -> str:
    """Return the reason why :func:`_names_no_file` refuses ``path``, for the error message."""
    if "\0" in os.fsdecode(path):
        return "it contains a NUL character"
    return "an empty path, or one that ends in a separator or in '.' or '..', belongs to a directory"


def _header_bytes(data: Dict[str, Any]) -> bytes:
    """Return the bytes at the start of a new log.

    These are the magic, the version, the length of the header payload, the payload, its CRC32 and
    the commit marker."""
    payload = _encode_header_payload(data)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return b"".join((FILE_MAGIC, U32.pack(VERSION), U64.pack(len(payload)), payload, U32.pack(crc),
                     HEADER_COMMIT))


def _remove_unfinished(path: str, header: bytes, *, whole: bool = False) -> bool:
    """
    Remove a file that a call has created but cannot finish, if the path still leads to this file.

    The file is removed by its name, and this name can belong to another file by now. For example, a
    second process that replaces the same log removes the first file and creates its own. The file
    is therefore only removed if it contains exactly what the call wrote. This is the complete
    ``header`` if ``whole`` is set. Otherwise it is the first part of the header, and an empty file
    counts as well.

    A file with any other content belongs to someone else and is kept. A file that cannot be read is
    also kept, and so is anything that is not a regular file, because the call created a regular
    file. A pipe or a symbolic link at the path is not opened. Opening it would wake up a process
    that waits at the other end of the pipe, or follow the link to a file somewhere else.

    If the check itself is stopped by a second interrupt, the file is regarded as the file of the
    call and removed. Two interrupts therefore leave no file behind either.

    Returns
    -------
    bool
        ``False`` if the file of the call could not be removed and is still there. ``True`` if it is
        gone, or if the path leads to something that the call did not create.
    """
    own = True
    try:
        try:
            found = None
            if stat.S_ISREG(os.lstat(path).st_mode):
                # A pipe or a link may have taken the place of the file since the line above. With
                # these flags the pipe is opened without waiting, and the link is not followed.
                # Without them, opening a pipe that nobody writes to would never return.
                descriptor = os.open(path, os.O_RDONLY | _NO_WAIT | _NO_FOLLOW)
                try:
                    f = open(descriptor, "rb")
                except BaseException:                     # open() does not close a descriptor that it was given
                    os.close(descriptor)
                    raise
                with f:
                    if stat.S_ISREG(os.fstat(f.fileno()).st_mode):
                        found = f.read(len(header) + 1)
        except OSError:
            own = False
        else:
            own = found is not None and (found == header if whole else header.startswith(found))
    finally:
        gone = True
        if own:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError:
                gone = False
    return gone


def _write_new_file(path: str, data: Dict[str, Any], *, overwrite: bool,
                    made: Optional[List[str]] = None, encoded: Optional[bytes] = None) -> None:
    """
    Create a new log file and write its complete header.

    The function writes the magic, the version, the length of the header payload, the payload, its
    CRC32 and the commit marker of the header. It then syncs the file to the disk. The commit marker
    distinguishes a complete header from an incomplete one.

    Parameters
    ----------
    path : str
        The path of the new log.
    data : dict
        The header fields to encode.
    overwrite : bool
        If ``True``, an existing file is replaced. If ``False``, an existing file raises an error.
        In both cases the call creates a new file (mode ``"xb"``). An existing regular file is
        removed first and is not emptied in place. A writer that still has the old file open then
        finds that its file is gone and stops, instead of writing into the new log. If ``path`` is a
        symbolic link, the log is written to the file it points to. With ``overwrite``, something
        that is not a regular file (a device) is opened as it is.
    made : list, optional
        A list for a caller that may have to remove the file later, because it cannot continue with
        it. The name of the file, with all symbolic links resolved, is added to the list before the
        file is created. If there is an interrupt, the list therefore contains the name whenever the
        file exists. The list stays empty if the header is written to something that already existed
        (a device). The name is removed from the list again when no file of this call is left at the
        path. This is the case if the call has removed its file, or if the file at the path belongs
        to someone else.
    encoded : bytes, optional
        The header as returned by :func:`_header_bytes`, if the caller has already encoded it.

    Raises
    ------
    FileExistsError
        If ``overwrite`` is ``False`` and ``path`` already exists. The existing file is kept.
    PermissionError
        If ``overwrite`` is set and the existing file is write-protected. The file is kept. The
        directory must be writable as well, because the file is removed and a new one is created.
    FileNotFoundError, NotADirectoryError
        If the directory of ``path`` does not exist or is not a directory. This is checked for the
        path as it was given (``missing/../run.log``, ``a_file/../run.log``), and also if ``path``
        is a link to such a path. Nothing is removed in this case, not even the log that the path
        would name without its ``..`` part.
    OSError
        If ``path`` is a symbolic link that leads nowhere (a loop), or if the header cannot be
        written.

    Notes
    -----
    If this call creates a file but cannot finish it, the file is removed again, so that it does not
    block the next attempt. This also happens after an interrupt. The file is only removed if it
    contains exactly what this call wrote (:func:`_remove_unfinished`), because another process may
    have put its own file at the path in the meantime.

    The file must be read for this check, so a file that cannot be read back is left behind. This
    happens if the process has no file descriptor left, or if its umask removes the read permission
    of the owner.
    """
    header = _header_bytes(data) if encoded is None else encoded

    # Check the directory of the path as it was given, before anything is removed. The call of
    # os.path.realpath() below removes a ".." together with the name in front of it, even if this
    # name is not a directory. "missing/../run.log" would become "run.log", although the system does
    # not open this log under the given name. If the directory does not exist, or if a part of its
    # path is a file, os.stat() raises an error.
    directory = os.path.dirname(path) or os.curdir
    if not stat.S_ISDIR(os.stat(directory).st_mode):
        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), os.fsdecode(directory))

    # Use the file that a symbolic link points to. An exclusive open of the link itself always
    # fails, whether or not this file exists. If the result is still a link, it cannot be followed.
    # A link can also point to a path like "missing/../run.log". If there is a file at the resolved
    # path, the given path must therefore lead to it as well, and os.stat() raises an error if it
    # does not.
    given, path = path, os.path.realpath(path)
    if os.path.islink(path):
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), path)
    if os.path.lexists(path):
        os.stat(given)

    # The open mode is written as a literal ("wb" or "xb"), so that type checkers know that
    # _sync_file() gets a buffered binary stream. With a variable mode they would only see IO[Any].
    # The mode "xb" fails if the path exists.
    #
    # ``made`` contains the path from the moment when a file there belongs to this call and must be
    # removed if the call cannot finish. The path is added before the file is opened, and the file
    # is opened inside the ``try``. If an interrupt comes right after the file was created, the path
    # is therefore already in the list.
    if made is None:
        made = []
    try:
        if overwrite and os.path.exists(path) and not os.path.isfile(path):
            f = open(path, "wb")
        else:
            if overwrite:
                # A write-protected log is kept, although the directory would allow its removal.
                if os.path.lexists(path) and not os.access(path, os.W_OK):
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
            # There is no file at the path now, so a file that appears from here on belongs to this
            # call. If someone else creates the file first, the exclusive open raises a
            # FileExistsError, which is handled below.
            if not os.path.lexists(path):
                made.append(path)
            f = open(path, "xb")

        with f:
            f.write(header)

            _sync_file(f)

        # Sync the parent directory as well. POSIX does not guarantee that the fsync of a file also
        # stores its name in the directory.
        _sync_dir(path)
    except FileExistsError:
        # Only the exclusive open raises this error. The file belongs to someone else, who created
        # it between the check above and the open. It is kept, and its name is removed from the
        # list.
        if path in made:
            made.remove(path)
        raise
    except BaseException:
        # If the header could not be written (a full disk, an interrupt), the incomplete file is
        # removed, so that it does not block the next attempt. If someone else has put a file at the
        # path in the meantime, that file is kept.
        if path in made and _remove_unfinished(path, header):
            made.remove(path)
        raise


def _read_header_from_file(f: BinaryIO) -> Tuple[Dict[str, Any], List[str], int]:
    """
    Read and check the header at the start of an open log file.

    The magic, the version, the CRC32 and the commit marker are checked before the payload is
    decoded.

    Parameters
    ----------
    f : BinaryIO
        A file positioned at the start of the log.

    Returns
    -------
    data : dict
        The decoded header, with the ``version`` of the format.
    residueIds : list of str
        The residue ids in the stored order.
    offset : int
        The byte offset directly after the header, where the records begin.

    Raises
    ------
    ValueError
        If the magic is wrong, the version is not supported, the CRC does not match or the commit
        marker is missing. The error is also raised if the length in the header is larger than the
        rest of the file. Then the length field is damaged, or the file was cut inside the payload.
    EOFError
        If the file ends inside the fixed fields before the payload, or inside the checksum or the
        commit marker after it.
    """
    magic = _read_exact(f, len(FILE_MAGIC))

    if magic != FILE_MAGIC:
        raise ValueError("Invalid file magic")

    version = U32.unpack(_read_exact(f, 4))[0]

    if version not in _FIXED:
        raise ValueError(f"Unsupported version: {version}")

    payload_len = U64.unpack(_read_exact(f, 8))[0]

    # Check the length before anything is read, because it may be damaged. Reading 2**40 bytes would
    # end in a MemoryError and reading 2**64 - 1 bytes in an OverflowError. Neither of these errors
    # says that the header is damaged.
    try:
        here = f.tell()
        left = f.seek(0, os.SEEK_END) - here
        f.seek(here)
    except (OSError, ValueError):                       # the length of the stream cannot be determined
        left = None
    if left is not None and payload_len > left:
        raise ValueError(f"According to its length field the header has {payload_len} bytes, but the file "
                         f"contains only {left} more")

    payload = _read_exact(f, payload_len)

    stored_crc = U32.unpack(_read_exact(f, 4))[0]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF

    if stored_crc != actual_crc:
        raise ValueError("Header CRC mismatch")

    commit = _read_exact(f, len(HEADER_COMMIT))

    if commit != HEADER_COMMIT:
        raise ValueError("Incomplete header commit marker")

    data, residueIds = _decode_header_payload(payload)
    data["version"] = version

    return data, residueIds, f.tell()


def _read_header_of(f: BinaryIO, path: Union[str, "os.PathLike[str]"]) -> Tuple[Dict[str, Any], List[str], int]:
    """Read the header of an open log, and name the file if there is an error."""
    try:
        return _read_header_from_file(f)
    except (EOFError, ValueError) as error:
        raise ValueError(f"'{os.fspath(path)}' is not a protonation or frame log, or is damaged: {error}") from None


# ============================================================
# Recovery scanning
# ============================================================

def _find_valid_end(
    path: str,
    *,
    check_crc: bool = False,
) -> Tuple[int, Dict[str, Any], List[str]]:
    """
    Scan the log and return the byte offset directly after the last complete record.

    The magic, the length and the commit marker of each record are checked, and optionally the CRC.
    The scan stops at the first record that is missing or damaged. If an earlier process died during
    an append, the bytes after the returned offset are its incomplete record. The caller removes
    them before it writes new records.

    Parameters
    ----------
    path : str
        The log file to scan.
    check_crc : bool, default=False
        If ``True``, the CRC32 of each record is checked as well. This is slower, but it also
        detects damaged data in a record whose length and markers are intact.

    Returns
    -------
    valid_end : int
        The byte offset after the last complete record.
    data : dict
        The decoded header.
    residueIds : list of str
        The residue ids in the stored order.
    """
    with open(path, "rb") as f:
        data, residueIds, header_end = _read_header_from_file(f)

        residue_count = len(residueIds)
        expected_payload_len = _FIXED[data["version"]].size + U64.size + residue_count * 2

        valid_end = header_end

        while True:
            magic = f.read(len(REC_MAGIC))

            if magic == b"":
                return valid_end, data, residueIds

            if len(magic) != len(REC_MAGIC) or magic != REC_MAGIC:
                return valid_end, data, residueIds

            raw_len = f.read(8)

            if len(raw_len) != 8:
                return valid_end, data, residueIds

            payload_len = U64.unpack(raw_len)[0]

            if payload_len != expected_payload_len:
                return valid_end, data, residueIds

            if check_crc:
                crc = 0
                remaining = payload_len

                while remaining > 0:
                    chunk = f.read(min(1024 * 1024, remaining))

                    if not chunk:
                        return valid_end, data, residueIds

                    crc = zlib.crc32(chunk, crc)
                    remaining -= len(chunk)

                raw_crc = f.read(4)

                if len(raw_crc) != 4:
                    return valid_end, data, residueIds

                stored_crc = U32.unpack(raw_crc)[0]

                if stored_crc != (crc & 0xFFFFFFFF):
                    return valid_end, data, residueIds
            else:
                f.seek(payload_len + 4, os.SEEK_CUR)

            commit = f.read(len(REC_COMMIT))

            if len(commit) != len(REC_COMMIT) or commit != REC_COMMIT:
                return valid_end, data, residueIds

            valid_end = f.tell()


# ============================================================
# Append-only writer wrapper
# ============================================================

class CpHMDLogWriter:
    """
    Append-only writer for a protonation-state log, which can be continued after a crash.

    A log consists of a header with a checksum and the records that follow it. Create a new log with
    :meth:`create`, or continue an existing one with :meth:`openExisting`, which removes an
    incomplete record that a crash has left at the end. Then add frames with :meth:`append`. If
    ``sync`` is set, each record is synced to the disk before :meth:`append` returns.

    The writer can be used as a context manager. Its :meth:`close` writes the remaining data and
    closes the file. A log must have only one writer. A writer that finds its file changed by
    another one raises an error at the next :meth:`append`.

    Parameters
    ----------
    path : str
        The path of the log file.
    fileObj : BinaryIO
        The open file, positioned for appending.
    header : dict
        The decoded header.
    residueIds : list of str
        The residue ids in the stored order, which is also the order of the states in each record.
    sync : bool
        Whether each record is synced to the disk when it is appended.
    """

    def __init__(
        self,
        path: str,
        fileObj: BinaryIO,
        header: Dict[str, Any],
        residueIds: List[str],
        *,
        sync: bool,
    ):
        """
        Create a writer for an open file whose header has already been checked.

        Use :meth:`create` or :meth:`openExisting` if possible. They write or check the header and
        position the file for appending. Call this constructor directly only with a file that was
        prepared in the same way. The parameters are described in the docstring of the class.

        From here on, only the writer may use the file object. The position of this object is the
        place of the writer in the log, so nothing else may read, write or seek with it. To read a
        log, use its path (:func:`readHeader`, :func:`iterRecords`).
        """
        self.path = path
        self._file = fileObj
        self.header = header
        self.residueIds = residueIds
        self.sync = sync
        self.closed = False
        self._refusal: Optional[str] = None        # the reason why this writer has stopped writing, if it has
        self._waiting = False                      # whether appended records are waiting in the write buffer
        try:
            # Whether the file has a name now. If it has none later, it was removed. A file system
            # that does not count links returns 0 from the start, and then the removal cannot be
            # checked.
            self._named = os.fstat(fileObj.fileno()).st_nlink > 0
        except (AttributeError, OSError, ValueError):   # not a file of the operating system
            self._named = False

    @classmethod
    def create(
        cls,
        path: str,
        headerData: Dict[str, Any],
        *,
        overwrite: bool = False,
        sync: bool = True,
    ) -> "CpHMDLogWriter":
        """
        Create a new log file, write its header, and open it for appending.

        Parameters
        ----------
        path : str
            The path of the new log.
        headerData : dict
            The header fields: ``format``, ``system_name``, ``temperature_K``, ``ionic_strength_M``
            and ``residues``. The last one is a mapping from each residue id to a dictionary
            ``{"name", "chain", "resSeq", "possible_states"}``. A residue can also have
            ``"protonCounts"``, the number of protons in each of these states, which makes it
            possible to analyze the log without its force field. If the residue has an insertion
            code, it is given as ``"insertionCode"``. ``sortedByPH`` is true for a log that
            ``protonica demux`` wrote. Any ``records`` are ignored.
        overwrite : bool, default=False
            If ``True``, an existing file is removed and a new one is created. A writer that still
            has the old log open then raises an error at its next record (:meth:`append`). If
            ``False``, an existing file raises an error. In both cases a symbolic link is followed,
            and the log is written to the file it points to. With ``False`` this file must not
            exist.
        sync : bool, default=True
            Whether each record is synced to the disk when it is appended.

        Returns
        -------
        CpHMDLogWriter
            A writer that is ready to append after the header.

        Raises
        ------
        FileExistsError
            If ``overwrite`` is ``False`` and ``path`` already exists.
        PermissionError
            If ``overwrite`` is set and the existing log is write-protected (it is kept), or if the
            directory is not writable. A log is replaced by removing it and creating a new file, so
            the directory must be writable whatever the permissions of the log are.
        FileNotFoundError, NotADirectoryError
            If the directory of ``path`` does not exist or is not a directory. This is checked for
            the path as it was given, and nothing is removed in this case. For example,
            ``missing/../run.log`` does not replace ``run.log``.
        OSError
            If ``path`` is a symbolic link that leads back to itself (``ELOOP``), or if the header
            cannot be written.
        ValueError
            If ``path`` cannot be the name of a file. This is the case if it is empty, if it
            contains a NUL character, or if it ends in a separator, in ``.`` or in ``..``. A file at
            the path without this ending is not changed.

        Notes
        -----
        If this method fails for any reason, including an interrupt, it removes the file that it
        created. The next attempt is therefore not blocked by an empty file, or by a log that has a
        header but no writer.

        The method only removes a file that contains exactly what it wrote itself, which is the
        header or the first part of it. If another process has put its own file at the path in the
        meantime, that file is kept. Apart from this, nothing prevents two processes with the same
        path from writing into each other's log, so give each process its own path.

        The method has to read the file to recognize it. A file that cannot be read back is
        therefore the only one that can be left behind. This happens if the process has no file
        descriptor left, or if its umask removes the read permission of the owner.
        """
        if _names_no_file(path):
            raise ValueError(f"The log path {os.fspath(path)!r} is not a valid file name, because "
                             f"{_no_file_reason(path)}.")
        header = _header_bytes(headerData)
        # _write_new_file() adds the name of its file to this list as soon as the file belongs to
        # this call. The list is created here, so that an interrupt at any time finds the name, even
        # between the two calls below. ``whole`` is set when the complete header is written. From
        # then on, only a file that contains the complete header is regarded as the file of this
        # call.
        made: List[str] = []
        whole = False
        try:
            _write_new_file(path, headerData, overwrite=overwrite, made=made, encoded=header)
            whole = True
            return cls.openExisting(path, sync=sync)
        except BaseException:
            # The list is empty if the path was already in use (FileExistsError). The file there
            # belongs to someone else, so _write_new_file() has not left a name in the list.
            for name in made:
                _remove_unfinished(name, header, whole=whole)
            raise

    @classmethod
    def openExisting(
        cls,
        path: str,
        *,
        sync: bool = True,
        recover: bool = True,
        checkCRCOnRecover: bool = True,
    ) -> "CpHMDLogWriter":
        """
        Open an existing log and position it for appending after the last complete record.

        Parameters
        ----------
        path : str
            The log file to open.
        sync : bool, default=True
            Whether each record is synced to the disk when it is appended.
        recover : bool, default=True
            If ``True``, an incomplete record that a crash has left at the end is removed, so that
            new records can be appended. If complete records follow after a damaged place, the log
            is refused, because these records would be removed as well. If ``False``, the file is
            continued at its end as it is.
        checkCRCOnRecover : bool, default=True
            Whether the CRC of each record is checked during the search for the last complete record
            (see ``_find_valid_end``). If ``False``, a record with a wrong byte counts as complete.
            A reader stops at such a record and never reaches the records that are appended after
            it.

        Returns
        -------
        CpHMDLogWriter
            A writer that is ready to append.
        """

        valid_end, header, residueIds = _find_valid_end(
            path,
            check_crc=checkCRCOnRecover,
        )
        if recover:
            with open(path, "rb") as f:
                if _damagedAt(f, valid_end, residueIds, _FIXED[header["version"]]):
                    raise ValueError(f"'{os.fspath(path)}' is damaged at byte {valid_end}, but there are complete "
                                     "records after this position. Continuing the log would delete them. "
                                     + ("Keep the log with its trajectory, and start another trajectory with a "
                                        "new frame log." if isFrameLog(header) else
                                        "Move the log away and start another one. The two can be analyzed "
                                        "together."))

        # The writer is created before its file is opened. If both are dropped together in a
        # reference cycle, the garbage collector finalizes the older object first. This is the order
        # in CPython, but it is not guaranteed. The writer must be finalized before its file object.
        # Otherwise the file object writes out its buffer without a check, or loses it if the file
        # below it was closed first. See __del__.
        self = cls.__new__(cls)
        f = open(path, "r+b")

        # Close the file if one of the next steps fails. Truncate, seek and fsync can raise an
        # error, for example on a read-only mount. Without this, the file would stay open until
        # garbage collection.
        try:
            if recover:
                f.truncate(valid_end)
                f.seek(valid_end)

                if sync:
                    _sync_file(f)
            else:
                f.seek(0, os.SEEK_END)

            cls.__init__(self, path, f, header, residueIds, sync=sync)
            return self
        except BaseException:
            f.close()
            raise

    def appendRecord(self, record: Dict[str, Any]) -> None:
        """
        Append one frame that is given as a dictionary.

        This method calls :meth:`append` with ``step``, ``time``, ``pH`` and ``states`` from
        ``record``, and with ``boxOffset`` if the record has one.

        Parameters
        ----------
        record : dict
            A mapping with the keys ``step``, ``time``, ``pH`` and ``states``, and with
            ``boxOffset`` if it is known.
        """
        self.append(
            step=record["step"],
            time=record["time"],
            pH=record["pH"],
            states=record["states"],
            boxOffset=record.get("boxOffset", math.nan),
        )

    def append(self, *, step: int, time: float, pH: float, states: Any, boxOffset: float = math.nan) -> None:
        """
        Append one record (a single output frame) to the log.

        The states are first checked against the residues in the header. Then the parts of the
        record are written in this order: the magic, the length, the fields ``step``, ``time``,
        ``pH`` and ``boxOffset``, the number of residues, the states, a CRC32 and the commit marker.
        If ``sync`` is set, the file is synced to the disk afterwards. A record is only valid when
        its commit marker is written. A crash before that leaves an incomplete record, which is
        removed when the log is opened again.

        Parameters
        ----------
        step : int
            The step index of this frame.
        time : float
            The simulation time of this frame.
        pH : float
            The solution pH of this frame.
        states : dict or sequence
            The state index of every residue. This is either a mapping from residue id to state, or
            a sequence in the order of the header.
        boxOffset : float, optional
            The number of pH units by which the pKa values of the run are too high because of its
            box at this frame. The default is NaN, which means that it is not known. A log in
            version 1 of the format does not store it.

        Raises
        ------
        ValueError
            If the writer is closed, if ``states`` does not have one state index for each residue of
            the header, or if an index does not fit into 16 bits.
        KeyError, TypeError
            If ``states`` is a dictionary in which a residue of the header is missing, or if it is
            not a dictionary, a list or a tuple.
        TypeError, ValueError, struct.error
            If ``step``, ``time``, ``pH`` or ``boxOffset`` is not a number, or if ``step`` does not
            fit into 64 bits.
        RuntimeError
            If the file no longer ends where this writer left it, because something else has written
            to it or cut it. The error is also raised if the file was removed or replaced by another
            file since this writer opened it. Nothing is written in this case, and this writer
            writes nothing afterwards either. Two writers of one log would overwrite each other's
            records. This can happen with two reporters that are given the same file, or with the
            processes of a parallel run that are given the same name. Anything that is written to a
            removed file is lost.

        Notes
        -----
        If a record is refused because of its content (its states, step, time or pH), nothing of it
        remains in the file or in the buffer of the writer. The records before and after it can be
        read completely, and the writer can still be used.
        """
        if self.closed:
            raise ValueError("Cannot append to a closed log writer")

        _validate_states(states, self.residueIds)
        # The numbers are packed before anything is written. If one of them is not a number, or if
        # the step is too large, the error is raised here. Otherwise a part of the record would stay
        # in the buffer, and the records after it could not be read.
        numbers = (int(step), float(time), float(pH), float(boxOffset))
        fixed = _FIXED[self.header["version"]].pack(*numbers[:3 if self.header["version"] == 1 else 4])
        self._refuseAChangedFile()

        residue_count = len(self.residueIds)

        payload_len = len(fixed) + U64.size + residue_count * 2

        f = self._file

        # A record is only valid after REC_COMMIT is written. If the program dies before that, the
        # incomplete record is removed when the log is opened again.
        f.write(REC_MAGIC)
        f.write(U64.pack(payload_len))

        crc = 0

        raw = fixed
        f.write(raw)
        crc = zlib.crc32(raw, crc)

        raw = U64.pack(residue_count)
        f.write(raw)
        crc = zlib.crc32(raw, crc)

        crc = _write_i16_array_with_crc(
            f,
            _iter_state_values(states, self.residueIds),
            crc,
        )

        f.write(U32.pack(crc))
        f.write(REC_COMMIT)

        self._waiting = True
        if self.sync:
            _sync_file(f)
            self._waiting = False

    def _refuseAChangedFile(self, _fstat=os.fstat, _lseek=os.lseek, _SEEK_CUR=os.SEEK_CUR) -> None:
        """
        Raise an error if something else has changed, removed or replaced the file.

        Every writer keeps its own position in the file. If two writers use the same file, each of
        them continues at its own position and overwrites what the other one wrote. The log is then
        damaged without any message. The length of the file shows this, because it is equal to the
        position of this writer as long as nobody else writes. Two reporters in one process are
        detected at the first record that would do damage. Between processes this is a check and not
        a lock. Two processes that write at the same instant are only detected when one of them is
        ahead.

        A file that was removed, or replaced by another file, keeps its length and can still be
        written to, but the data are lost. It is detected because it no longer has a name. This
        happens, for example, if a reporter is created for a log that another reporter is still
        writing. If the file was only renamed, writing continues under its new name. The same
        applies to a file with a second name (a hard link), if the name that was used to open it is
        removed or given to another file. It still exists under the other name.

        The check looks at the file that this writer has open, and not at the file at its path.

        After one refusal the writer refuses every further record, and it is disconnected from the
        file. Otherwise the records in its buffer would be written over those of the other writer
        when it is closed.

        The three functions of ``os`` that are needed here are default arguments, and callers must
        not set them. A writer that exists until the interpreter shuts down may be closed when the
        module ``os`` is already gone, and the check is needed then as well.
        """
        if self._refusal is None:
            try:
                descriptor = self._file.fileno()
                status = _fstat(descriptor)
                place = _lseek(descriptor, 0, _SEEK_CUR)        # end of the data that was passed to the system so far
            except (AttributeError, OSError, ValueError):       # not a file of the operating system
                return
            removed = self._named and status.st_nlink == 0
            if status.st_size == place and not removed:
                return
            if removed:
                self._refusal = (
                    f"The log '{self.path}' was removed after this writer had opened it, or another file was put "
                    "in its place, for example by a second reporter with the same file name. Records written now "
                    "would not be in any file. Give each reporter its own file, and do not move or delete the "
                    "log of a running simulation. This writer stops writing.")
            else:
                self._refusal = (
                    f"The log '{self.path}' has {status.st_size} bytes, but this writer left it with {place}. "
                    "Something else has written to it or shortened it. Two writers on one log overwrite each "
                    "other's records. This happens if two reporters or the processes of a parallel run use the "
                    "same file name, so give each of them its own file. This writer stops writing.")
            self._cutOff()
        raise RuntimeError(self._refusal)

    def _cutOff(self) -> None:
        """Close the file below the buffer of this writer, so that the data in the buffer do not
        reach the log.

        If the file below a buffer is closed, the buffer is discarded. If the file is open, the
        buffer is written out when its file object is closed. This function needs no file descriptor
        and leaves none open."""
        self._waiting = False
        try:
            self._file.raw.close()
        except (AttributeError, OSError, ValueError):   # there is no buffer, so no data are waiting
            pass

    def flush(self) -> None:
        """
        Pass the appended records to the operating system, without an fsync.

        With ``sync=False`` the appended records wait in the write buffer of the process, and they
        are lost if the process is killed. After a flush they survive the end of the process, but
        not a crash of the machine, for which ``sync=True`` is needed. This method does nothing if
        the writer is closed or has refused its file.

        Raises
        ------
        RuntimeError
            If records are waiting and the file is no longer as this writer left it (see
            :meth:`append`). The records are not written in this case.
        """
        if self.closed or self._refusal is not None:
            return
        if self._waiting:
            self._refuseAChangedFile()
        self._file.flush()
        self._waiting = False

    def close(self) -> None:
        """
        Write out the remaining records and close the log file.

        If ``sync`` is set, the file is synced to the disk as well. Calling this method again has no
        effect.

        Raises
        ------
        RuntimeError
            If records are waiting and the file is no longer as this writer left it (see
            :meth:`append`). The records are not written in this case, but the writer is closed.
        """
        if self.closed:
            return
        try:
            if self._refusal is None:
                if self._waiting:
                    self._refuseAChangedFile()
                if self.sync:
                    _sync_file(self._file)
        finally:
            try:
                self._file.close()
            finally:
                self.closed = True

    def __del__(self) -> None:
        # A writer that is dropped without close() is closed here, so that close() can check the
        # file. Otherwise the file object would write out its buffer without a check when it is
        # collected. This could overwrite the records of another writer that has continued the log.
        try:
            self.close()
        except Exception:                               # the file was refused, or the interpreter is shutting down
            pass

    def __enter__(self) -> "CpHMDLogWriter":
        """
        Enter the context manager.

        Returns
        -------
        CpHMDLogWriter
            This writer.
        """
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        """
        Close the writer at the end of the context.

        Parameters
        ----------
        exc_type, exc, tb
            The active exception (type, value, traceback), or ``None`` for all three. It is not
            suppressed.
        """
        self.close()


# ============================================================
# Reader
# ============================================================

def _read_one_record(
    f: BinaryIO,
    residueIds: List[str],
    *,
    statesAsDict: bool,
    strict: bool,
    fixed: struct.Struct = RECORD_FIXED,
) -> Optional[Dict[str, Any]]:
    """
    Read and check a single record at the current file position.

    The magic, the length, the CRC32 and the commit marker of the record are checked. At the end of
    the file the function returns ``None``. If the record is incomplete or damaged, it also returns
    ``None``, or it raises an error if ``strict`` is set. Callers therefore stop at the first
    incomplete record.

    Parameters
    ----------
    f : BinaryIO
        A file positioned at the start of a record.
    residueIds : list of str
        The residue ids of the header. They give the expected number of states and the keys of the
        mapping.
    statesAsDict : bool
        If ``True``, the ``states`` are returned as a mapping ``{residueId: value}``. If ``False``,
        they are returned as a list in the order of the header.
    strict : bool
        If ``True``, a damaged or incomplete record raises an error instead of returning ``None``.
    fixed : struct.Struct
        The fixed fields of a record in this log (:data:`_FIXED`).

    Returns
    -------
    dict or None
        A record ``{"step", "time", "pH", "states"}``, with ``"boxOffset"`` if it is known. ``None``
        at the end of the file, or at an incomplete record if ``strict`` is not set.

    Raises
    ------
    ValueError or EOFError
        If the record is damaged or incomplete and ``strict`` is ``True``.
    """
    pos = f.tell()

    magic = f.read(len(REC_MAGIC))

    if magic == b"":
        return None

    if len(magic) != len(REC_MAGIC) or magic != REC_MAGIC:
        if strict:
            raise ValueError(f"Bad record magic at byte offset {pos}")
        return None

    raw_len = _try_read_exact(f, 8)

    if raw_len is None:
        if strict:
            raise EOFError("Incomplete record length")
        return None

    payload_len = U64.unpack(raw_len)[0]

    residue_count = len(residueIds)
    expected_payload_len = fixed.size + U64.size + residue_count * 2

    if payload_len != expected_payload_len:
        if strict:
            raise ValueError(
                f"Invalid record payload length {payload_len}, "
                f"expected {expected_payload_len}"
            )
        return None

    crc = 0

    fixed_raw = _try_read_exact(f, fixed.size)

    if fixed_raw is None:
        if strict:
            raise EOFError("Incomplete record fixed fields")
        return None

    crc = zlib.crc32(fixed_raw, crc)
    step, time, pH, *more = fixed.unpack(fixed_raw)

    count_raw = _try_read_exact(f, 8)

    if count_raw is None:
        if strict:
            raise EOFError("Incomplete state count")
        return None

    crc = zlib.crc32(count_raw, crc)
    state_count = U64.unpack(count_raw)[0]

    if state_count != residue_count:
        if strict:
            raise ValueError(
                f"State count {state_count} does not match residue count {residue_count}"
            )
        return None

    states_result = _read_i16_array_with_crc(
        f,
        state_count,
        crc,
        strict=strict,
    )

    if states_result is None:
        return None

    stateVector, crc = states_result

    raw_crc = _try_read_exact(f, 4)

    if raw_crc is None:
        if strict:
            raise EOFError("Incomplete record CRC")
        return None

    stored_crc = U32.unpack(raw_crc)[0]

    commit = _try_read_exact(f, len(REC_COMMIT))

    if commit is None or commit != REC_COMMIT:
        if strict:
            raise EOFError("Incomplete record commit marker")
        return None

    if stored_crc != crc:
        if strict:
            raise ValueError(f"Record CRC mismatch at byte offset {pos}")
        return None

    if statesAsDict:
        states = {
            residueId: stateVector[i]
            for i, residueId in enumerate(residueIds)
        }
    else:
        states = stateVector

    return {
        "step": step,
        "time": time,
        "pH": pH,
        "states": states,
        **({"boxOffset": more[0]} if more and not math.isnan(more[0]) else {}),
    }


def _damagedAt(f: BinaryIO, end: int, residueIds: List[str], fixed: struct.Struct) -> bool:
    """
    Return whether a log is damaged at ``end``, the position where reading has stopped.

    It is damaged if there is a complete record after this position. A killed job leaves only a part
    of one record, and nothing follows after it. The complete record can start at any position. It
    is shifted if bytes are missing before it, or if records were written after a part of another
    record.
    """
    f.seek(end + 1)
    behind = f.read()
    found = behind.find(REC_MAGIC)
    while found >= 0:
        f.seek(end + 1 + found)
        if _read_one_record(f, residueIds, statesAsDict=False, strict=False, fixed=fixed) is not None:
            return True
        found = behind.find(REC_MAGIC, found + 1)
    return False


def _records(path: str, f: BinaryIO, residueIds: List[str], statesAsDict: bool, strict: bool,
             fixed: struct.Struct) -> Iterator[Dict[str, Any]]:
    """Yield the records from the current position to the first one that is not complete.

    If complete records follow after that one, a warning is given."""
    begin, number = f.tell(), 0
    while (record := _read_one_record(f, residueIds, statesAsDict=statesAsDict, strict=strict, fixed=fixed)) is not None:
        number += 1
        yield record
    frame = len(REC_MAGIC) + U64.size + fixed.size + U64.size + 2 * len(residueIds) + U32.size + len(REC_COMMIT)
    if _damagedAt(f, begin + number * frame, residueIds, fixed):
        warnTheScript(f"'{os.fspath(path)}' is damaged at record {number}. The records before this position were "
                      "read, and the rest is left out.")


def readHeader(path: str) -> Dict[str, Any]:
    """
    Read only the header of a log file.

    Parameters
    ----------
    path : str
        The log file to read.

    Returns
    -------
    dict
        The decoded header (metadata and the ``residues`` table), without records.

    Raises
    ------
    ValueError
        If the file is not a log, or if its header is damaged or incomplete.
    """
    with open(path, "rb") as f:
        header, _, _ = _read_header_of(f, path)

    return header


def isFrameLog(header: Dict[str, Any]) -> bool:
    """
    Return whether a log is a frame log, which has one record per trajectory frame.

    Parameters
    ----------
    header : dict
        A decoded header, as returned by :func:`readHeader` or :func:`loadLog`.

    Returns
    -------
    bool
        ``True`` for a frame log (:data:`FRAME_LOG_FORMAT`), ``False`` for anything else, such as a
        protonation log.
    """
    return header.get("format") == FRAME_LOG_FORMAT


def isVoidRecord(record: Dict[str, Any]) -> bool:
    """
    Return whether a record of a frame log marks a frame about which nothing is known.

    Record ``i`` of a frame log describes frame ``i`` of its trajectory. If a run is stopped after
    it wrote a frame but before it wrote the record, the trajectory has more frames than the log has
    records. When this trajectory is continued, the gap is filled with records of this kind, so that
    the later records keep their place. Their pH is NaN, and readers leave them out.

    Parameters
    ----------
    record : dict
        A record ``{"step", "time", "pH", "states"}`` as :func:`iterRecords` yields it.

    Returns
    -------
    bool
        ``True`` if the pH of the record is NaN.
    """
    return record["pH"] != record["pH"]


def iterRecords(
    path: str,
    *,
    statesAsDict: bool = True,
    strict: bool = False,
) -> Iterator[Dict[str, Any]]:
    """
    Yield the records of a log one at a time, without loading all of them into memory.

    Parameters
    ----------
    path : str
        The log file to read.
    statesAsDict : bool, default=True
        If ``True``, the ``states`` of each record are a mapping ``{residueId: value}``. If
        ``False``, they are a list in the order of the header.
    strict : bool, default=False
        If ``True``, a damaged or incomplete record raises an error. If ``False``, reading stops
        there.

    Yields
    ------
    dict
        Each record ``{"step", "time", "pH", "states"}`` in the order of the file, with
        ``"boxOffset"`` if it is known.
    """
    with open(path, "rb") as f:
        header, residueIds, _ = _read_header_of(f, path)
        yield from _records(path, f, residueIds, statesAsDict, strict, _FIXED[header["version"]])


def loadLog(
    path: str,
    *,
    statesAsDict: bool = True,
    strict: bool = False,
) -> Dict[str, Any]:
    """
    Read a whole log into memory, with its header and all records.

    Parameters
    ----------
    path : str
        The log file to read.
    statesAsDict : bool, default=True
        If ``True``, the ``states`` of each record are a mapping ``{residueId: value}``. If
        ``False``, they are a list in the order of the header.
    strict : bool, default=False
        If ``True``, a damaged or incomplete record raises an error. If ``False``, reading stops
        there.

    Returns
    -------
    dict
        The header, with all decoded records in an additional list ``"records"``.
    """
    with open(path, "rb") as f:
        data, residueIds, _ = _read_header_of(f, path)
        data["records"] = list(_records(path, f, residueIds, statesAsDict, strict, _FIXED[data["version"]]))
        return data
