"""
io.py: A crash-safe, append-only binary log for the per-frame protonation states sampled
during constant-pH molecular dynamics (CpHMD) simulations.

The on-disk format is a fixed, checksummed header -- system metadata plus the titratable
residues, the protonation states each may occupy and the protons it has in them -- followed by an open-ended stream of
records. Each record holds one output frame (step, time, pH, and the per-residue state
index) framed by a magic marker, a length, a CRC32, and a trailing commit marker; the record
counts as valid only once the commit marker reaches disk. A writer that dies mid-append
therefore leaves at most one torn trailing record, which reopening detects and truncates
before appending resumes (:class:`CpHMDLogWriter`). With ``sync=True`` every record is
fsync'd, so the log survives a hard crash. :func:`loadLog` reads a whole log eagerly and
:func:`iterRecords` streams it without holding every record in memory.

Two kinds of log share this container, told apart by the ``format`` string of the header
(:func:`isFrameLog`). A *protonation log* (:data:`PROTONATION_LOG_FORMAT`) is written at an
interval of MD steps, like a trajectory, by a :class:`~protonica.reporters.ProtonationReporter`,
and is what the titration curves are computed from. A *frame log* (:data:`FRAME_LOG_FORMAT`) holds
one record per frame of a trajectory file, written with that frame, and is what tells a frame's pH
and protonation states afterwards (see :mod:`protonica.reporters` and :mod:`protonica.demux`). In
both, a record holds the states the dynamics up to its step ran in: at a step at which a titration
sweep is made as well, the record is written first.

A record also says by how many pH units the run comes out too high in the box as it is at that step
(:func:`protonica.calibration.boxOffset`), where that is known. The analysis corrects the pH by it.
A log of version 1 of the format has no place for that number. It is read, and continued, as it is.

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
import warnings
import zlib
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Optional, Tuple, Union


# ============================================================
# Binary constants
# ============================================================

# noinspection SpellCheckingInspection
FILE_MAGIC = b"CPHMDLG1"      # 8 bytes
VERSION = 2                   # the one that is written; 1 is read and continued as well

#: The header's ``format`` string of a protonation log: records written at an interval of MD steps
#: by a :class:`~protonica.reporters.ProtonationReporter`, each holding the states the dynamics up to
#: its step ran in. (A log written before that reporter existed carries the same string and holds one
#: record per titration sweep, the states the sweep ended in; the two are read and analyzed alike.)
PROTONATION_LOG_FORMAT = "CpHMD_protonation_states_v1"
#: The header's ``format`` string of a frame log, which has one record per frame of the trajectory
#: file it accompanies, holding the step, time, pH and protonation states of the system as that frame
#: was written, record i describing frame i.
FRAME_LOG_FORMAT = "CpHMD_trajectory_frames_v1"

HEADER_COMMIT = b"HEND"
REC_MAGIC = b"REC0"
REC_COMMIT = b"DONE"

U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")
I32 = struct.Struct("<i")
F64 = struct.Struct("<d")

RECORD_FIXED = struct.Struct("<qddd")
# step: int64
# time: float64
# pH:   float64
# boxOffset: float64 (not a number where it is not known)

# The fixed numbers of a record, by the version of the format. Version 1 ends with the pH.
_FIXED = {1: struct.Struct("<qdd"), VERSION: RECORD_FIXED}

CHUNK_ITEMS = 65536


# ============================================================
# Low-level helpers
# ============================================================

def _file_key(path: str) -> Any:
    """What a file is known by under whatever name, a link or a second name of it: its number on its disk, or
    its full path where it has none (there is no file yet, or the file system does not number them)."""
    try:
        found = os.stat(path)
    except OSError:
        return os.path.realpath(path)
    return (found.st_dev, found.st_ino) if found.st_ino else os.path.realpath(path)


def _expand(paths: Union[str, "os.PathLike[str]", Iterable[Union[str, "os.PathLike[str]"]]]) -> List[str]:
    """Paths and glob patterns -> sorted, de-duplicated list of files; each of them must match something.
    A name that a file has is that file, whatever it would match as a pattern, and a file that is found
    under two names (``latest.pro``, a link to ``run3.pro``) counts once, under the first of them."""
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
    Read exactly ``n`` bytes, or return ``None`` if the stream is short.

    The non-raising counterpart of :func:`_read_exact`, used on the read path where a short
    read marks the end of the valid records rather than a hard error.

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
    Coerce a value to ``int`` and verify it fits a signed 16-bit integer.

    Protonation-state indices are stored as ``int16``; this bounds-checks every value before
    it is packed.

    Parameters
    ----------
    value : Any
        The value to validate (anything ``int()`` accepts).

    Returns
    -------
    int
        The value as an ``int``.

    Raises
    ------
    ValueError
        If the integer does not fit the signed 16-bit range.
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
        The already range-checked values to pack.

    Returns
    -------
    bytes
        The packed bytes (empty when ``values`` is empty).
    """
    if not values:
        return b""

    return struct.pack("<" + "h" * len(values), *values)


def _write_i16_array(f: BinaryIO, values: Iterable[int]) -> None:
    """
    Write an iterable of ints as an ``int16`` array, buffering into fixed-size chunks.

    Each value is range-checked with :func:`_check_i16` and flushed in blocks of at most
    :data:`CHUNK_ITEMS`, so an arbitrarily long array never materializes one giant buffer.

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
    Look up a residue's state in a mapping, tolerating int-vs-str key mismatches.

    The header stores residue ids as strings; a caller may key its ``states`` dict by either
    the string id or the equivalent integer. The string key is tried first, then the integer
    form when the id is numeric.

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

    # Convenience: allow integer keys when residue IDs are numeric strings.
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
    Validate a ``states`` argument against the header's residues before writing.

    Accepts either a mapping (one entry per residue id, looked up via
    :func:`_get_state_value`) or a dense sequence (one value per residue, in header order).
    Every value must fit an ``int16``.

    Parameters
    ----------
    states : dict or list or tuple
        The states to validate.
    residueIds : list of str
        The header residue ids, defining the expected count and (for dicts) the keys.

    Raises
    ------
    ValueError
        If a sequence length does not match the residue count, or a value is out of range.
    TypeError
        If ``states`` is neither a mapping nor a sequence.
    KeyError
        If a mapping is missing a residue.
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
    Yield per-residue state values in header order, from a mapping or a sequence.

    Parameters
    ----------
    states : dict or sequence
        A mapping keyed by residue id, or a dense sequence already in header order.
    residueIds : list of str
        The header residue ids defining the emission order (used for dict lookups).

    Yields
    ------
    int
        Each residue's range-checked state value, in ``residueIds`` order.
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
    Write an ``int16`` array while folding each block into a running CRC32.

    The chunked twin of :func:`_write_i16_array` used inside a record, so the state values
    contribute to the record's checksum as they are written.

    Parameters
    ----------
    f : BinaryIO
        The file to write to.
    values : iterable of int
        The values to write, in order.
    crc : int
        The running CRC32 accumulated so far.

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
    Read ``count`` ``int16`` values while updating a running CRC32.

    The read-side twin of :func:`_write_i16_array_with_crc`. A short read returns ``None``
    (lenient) or raises (strict), so a truncated final record is detected without corrupting
    the CRC comparison.

    Parameters
    ----------
    f : BinaryIO
        The file to read from.
    count : int
        The number of values to read.
    crc : int
        The running CRC32 accumulated so far.
    strict : bool
        If ``True``, a short read raises ``EOFError`` instead of returning ``None``.

    Returns
    -------
    tuple of (list of int, int) or None
        The values and the updated CRC32, or ``None`` on a short read when not ``strict``.

    Raises
    ------
    EOFError
        If the stream is short and ``strict`` is ``True``.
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
    Serialize the header payload to its on-disk byte layout.

    Encodes the scalar metadata (``format``, ``system_name``, ``temperature_K``,
    ``ionic_strength_M``) followed by the residue table: a count, then per residue the id,
    name, chain, ``resSeq``, and the list of possible state indices. Residues are written in
    ``data["residues"]`` iteration order, which fixes the residue order used by every record.
    What only some logs have follows as a JSON object: the protons of each state, the insertion codes of the
    residues, and that the log was sorted by pH. A log that has none of them ends with the table.

    Parameters
    ----------
    data : dict
        The header fields (see :meth:`CpHMDLogWriter.create`).

    Returns
    -------
    bytes
        The encoded payload (checksummed and framed by the caller).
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
            raise ValueError(f"Residue {residueId} has {len(residues[residueId]['possible_states'])} states, and protonCounts for {len(counts)}.")
    more = {**({"insertionCodes": codes} if codes else {}), **({"protonCounts": protons} if protons else {}),
            **({"sortedByPH": True} if data.get("sortedByPH") else {})}
    if more:
        _write_string(buf, json.dumps(more, sort_keys=True))

    return buf.getvalue()


def _sameResidues(one: Dict[str, Any], other: Dict[str, Any]) -> bool:
    """
    Whether the residue tables of two logs are the same. A log that was written before they had the protons of each state is not
    another one for that.
    """
    def told(residue: Dict[str, Any], beside: Dict[str, Any]) -> Dict[str, Any]:
        silent = residue.get("protonCounts") is None or beside.get("protonCounts") is None
        return {key: value for key, value in residue.items() if key != "protonCounts" or not silent}
    return one.keys() == other.keys() and all(told(one[residueId], other[residueId]) == told(other[residueId], one[residueId]) for residueId in one)


def _decode_header_payload(raw: bytes) -> Tuple[Dict[str, Any], List[str]]:
    """
    Decode a header payload produced by :func:`_encode_header_payload`.

    Parameters
    ----------
    raw : bytes
        The exact header payload bytes.

    Returns
    -------
    data : dict
        The decoded header, including the ``residues`` table.
    residueIds : list of str
        The residue ids in stored order (the per-record state order).

    Raises
    ------
    ValueError
        If the payload has trailing bytes after its last field.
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
    if unknown:                                         # (what it says could change how the records are to be read)
        raise ValueError(f"The header says {', '.join(unknown)}, which this version of Protonica does not know")

    for residueId, residue in residues.items():
        residue["insertionCode"] = more.get("insertionCodes", {}).get(residueId, "")
        residue["protonCounts"] = more.get("protonCounts", {}).get(residueId)            # (older logs do not say it)
    data["sortedByPH"] = bool(more.get("sortedByPH", False))
    data["residues"] = residues

    return data, residueIds


def _sync_dir(path: str) -> None:
    """
    fsync the directory containing ``path`` so a newly created file's directory entry is durable.

    POSIX does not guarantee that fsync'ing a file also persists the directory entry that names it,
    so after creating a log this makes the name itself crash-safe. Best-effort: silently skipped on
    platforms or filesystems that cannot open or fsync a directory (e.g. Windows).

    Parameters
    ----------
    path : str
        A path whose containing directory should be fsync'd.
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


#: the flags with which a file that may be anything is opened to be looked at: without waiting for
#: the other end of a pipe, and as bytes (where the system has the two flags)
_NO_WAIT = getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
#: and the flag with which a symbolic link is not followed there (where the system has it)
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)


def _names_no_file(path: Any) -> bool:
    """Whether ``path`` (a string, bytes or a path object) is one that no file can be made under:
    it is empty, ends in a separator or in ``.`` or ``..`` (a directory's), or holds a NUL."""
    path = os.fsdecode(path)
    return os.path.basename(path) in ("", ".", "..") or "\0" in path


def _no_file_reason(path: Any) -> str:
    """Why :func:`_names_no_file` refuses ``path``, for the message."""
    if "\0" in os.fsdecode(path):
        return "it holds a NUL character"
    return "a path that is empty, or ends in a separator or in '.' or '..', is a directory's"


def _header_bytes(data: Dict[str, Any]) -> bytes:
    """What a new log begins with: the magic, the version, the header payload behind its length,
    the payload's CRC32, and the commit marker."""
    payload = _encode_header_payload(data)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return b"".join((FILE_MAGIC, U32.pack(VERSION), U64.pack(len(payload)), payload, U32.pack(crc),
                     HEADER_COMMIT))


def _remove_unfinished(path: str, header: bytes, *, whole: bool = False) -> bool:
    """
    Remove the file that a call was making and cannot finish, if it still is that file.

    The file is removed by its name, and the name may have gone to another's file since: a second
    process that was told to replace the same log removes the file of the first and makes its
    own. So the file goes only while it holds what the call wrote and nothing else: ``header``
    itself once that was written out (``whole``), and before that a leading part of it, which an
    empty file is too. A file that holds anything else is another's and stays, as does one that
    cannot be read, and what is no regular file (the call made one): a pipe or a symbolic link
    that stands there is not opened, so that nobody who waits at the pipe's other end is woken
    and no link is followed to a file somewhere else. A look that is itself stopped (a second
    interrupt) counts as the call's own file: two interrupts leave no file either.

    Returns
    -------
    bool
        ``False`` if the call's file is still there because it could not be removed, and ``True``
        otherwise: it is gone, or what stands at the path is not the call's.
    """
    own = True
    try:
        try:
            found = None
            if stat.S_ISREG(os.lstat(path).st_mode):
                # Without waiting and without following a link, should a pipe or a link have
                # taken the file's place since the line above: to open a pipe that nobody writes
                # to would never return.
                descriptor = os.open(path, os.O_RDONLY | _NO_WAIT | _NO_FOLLOW)
                try:
                    f = open(descriptor, "rb")
                except BaseException:                     # open() leaves a descriptor it was given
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
    Create a new log file and write its committed header.

    Writes the magic, version, length-prefixed header payload, header CRC32, and the header
    commit marker, then fsyncs. The commit marker is what distinguishes a complete header
    from a half-written one.

    Parameters
    ----------
    path : str
        Destination path.
    data : dict
        The header fields to encode.
    overwrite : bool
        Replace an existing file when ``True``; otherwise fail if ``path`` already exists.
        Either way the log is a file that this call made (mode ``"xb"``): a regular file that
        stood there is removed first and not emptied in place, so that a writer which still has
        it open finds its file gone and is refused, where it would have written into the new
        log. A symbolic link is written through, to the file it points to. What is no regular
        file (a device) is opened as it is when ``overwrite`` is set.
    made : list, optional
        A list of the caller's, for one that may not be able to go on with the file and has to
        remove it then. The file's name, behind every symbolic link, is put into it at the moment
        from which what stands at the path is this call's own, which is before the file is made:
        an interrupt finds the name there whenever it finds the file. The list stays empty if the
        header is written into what stood there (a device), and the name is taken out again when
        nothing of this call's is left at the path: this call has removed its file, or the file
        that stands there is another's.
    encoded : bytes, optional
        The header as :func:`_header_bytes` gives it, for a caller that has encoded it already.

    Raises
    ------
    FileExistsError
        If ``overwrite`` is ``False`` and ``path`` already exists. What is there stays.
    PermissionError
        If ``overwrite`` is set and the file that is there may not be written to: a log that was
        write-protected is kept. To replace a log takes a directory that can be written to as
        well, since the file is removed and a new one made.
    FileNotFoundError, NotADirectoryError
        If the directory of ``path``, as the path was given, is not there or is no directory
        (``missing/../run.log``, ``a_file/../run.log``), or if ``path`` is a link to such a path.
        Nothing is removed then, also not the log that the path names once its ``..`` is taken away.
    OSError
        If ``path`` is a symbolic link that leads nowhere (a loop), or the header cannot be
        written.

    Notes
    -----
    A file that this call made and could not finish is removed again, whatever stopped it, an
    interrupt included: no file is left in the way of the next attempt. It is removed while it
    holds what this call wrote and nothing else (:func:`_remove_unfinished`): a file that another
    process has put at the path in the meantime is not this call's to remove. For that the file
    is read, so one that cannot be read back stays (the process has no file descriptor left, or
    its umask takes the owner's permission to read).
    """
    header = _header_bytes(data) if encoded is None else encoded

    # The directory of the path as it was given has to be one, before anything is removed:
    # os.path.realpath() below takes a ".." away together with the name in front of it whether or
    # not that name is a directory, so that "missing/../run.log" would become "run.log", a log
    # which the system does not open under the name that was given. (os.stat refuses a directory
    # that is not there, or that lies behind a file, by itself.)
    directory = os.path.dirname(path) or os.curdir
    if not stat.S_ISDIR(os.stat(directory).st_mode):
        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), os.fsdecode(directory))

    # The file a symbolic link points to: an exclusive open of the link itself is refused whether
    # or not that file exists. A link that is still one afterwards cannot be followed. What a link
    # says may be such a "missing/../run.log" as well, so where a file is there, the path that was
    # given has to lead to it (os.stat refuses one that does not).
    given, path = path, os.path.realpath(path)
    if os.path.islink(path):
        raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), path)
    if os.path.lexists(path):
        os.stat(given)

    # A literal open mode ("wb"/"xb") keeps the buffered-binary stream type flowing through
    # to _sync_file (a variable mode would widen it to IO[Any]); "xb" fails if path exists.
    #
    # ``made`` holds the path from the moment at which what stands there is this call's own, to
    # remove if the call cannot finish. The file is opened inside the ``try``, and the path is
    # put down before it is: an interrupt that comes when the file has just been made finds both.
    if made is None:
        made = []
    try:
        if overwrite and os.path.exists(path) and not os.path.isfile(path):
            f = open(path, "wb")
        else:
            if overwrite:
                # A log that was write-protected is kept, though the directory would let it go.
                if os.path.lexists(path) and not os.access(path, os.W_OK):
                    raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
            # Nothing stands there now, so what does from here on is this call's; if another
            # makes the file first, the exclusive open refuses it (FileExistsError, below).
            if not os.path.lexists(path):
                made.append(path)
            f = open(path, "xb")

        with f:
            f.write(header)

            _sync_file(f)

        # Also fsync the parent directory so the new file's directory entry is durable, not just its
        # contents: POSIX does not guarantee the name is persisted by the file fsync alone.
        _sync_dir(path)
    except FileExistsError:
        # Only the exclusive open raises this, and the file it met is another's, made between the
        # look and the open: it stays, and the list does not name it.
        if path in made:
            made.remove(path)
        raise
    except BaseException:
        # A header that could not be written (a full disk, an interrupt) leaves no file in the
        # way of the next attempt: what stands at the path is this call's own, and no log, unless
        # another has put a file of its own there since, which stays.
        if path in made and _remove_unfinished(path, header):
            made.remove(path)
        raise


def _read_header_from_file(f: BinaryIO) -> Tuple[Dict[str, Any], List[str], int]:
    """
    Read and validate the header from the start of an open log file.

    Checks the magic and version, verifies the header CRC32, and confirms the commit marker
    before decoding the payload.

    Parameters
    ----------
    f : BinaryIO
        A file positioned at the start of the log.

    Returns
    -------
    data : dict
        The decoded header, with the ``version`` of the format.
    residueIds : list of str
        The residue ids in stored order.
    offset : int
        The byte offset immediately after the header (where records begin).

    Raises
    ------
    ValueError
        On a bad magic, unsupported version, a length that the file does not hold (a damaged
        length field, or a header that was cut short inside its payload), CRC mismatch, or
        missing commit marker.
    EOFError
        If the file ends inside the fixed fields before the payload, or inside the checksum and
        the commit marker after it.
    """
    magic = _read_exact(f, len(FILE_MAGIC))

    if magic != FILE_MAGIC:
        raise ValueError("Invalid file magic")

    version = U32.unpack(_read_exact(f, 4))[0]

    if version not in _FIXED:
        raise ValueError(f"Unsupported version: {version}")

    payload_len = U64.unpack(_read_exact(f, 8))[0]

    # A damaged length is not asked of the file: reading 2**40 bytes ends in a MemoryError, and
    # 2**64 - 1 of them in an OverflowError, neither of which says that the header is damaged.
    try:
        here = f.tell()
        left = f.seek(0, os.SEEK_END) - here
        f.seek(here)
    except (OSError, ValueError):                       # a stream that cannot say its length
        left = None
    if left is not None and payload_len > left:
        raise ValueError(f"The header gives its length as {payload_len} bytes, and the file holds "
                         f"{left} after that")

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
    """The header of an open log, for a reader of the whole file: an error names the file."""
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
    Scan the log and return the byte offset just past the last complete record.

    Walks the record stream, validating each record's magic, declared length, optional CRC,
    and commit marker; the scan stops at the first frame that is absent or malformed. If a
    previous process died mid-append, the bytes after the returned offset are that torn
    trailing frame, which the caller truncates before writing new records.

    Parameters
    ----------
    path : str
        The log file to scan.
    check_crc : bool, default=False
        If ``True``, verify each record's CRC32 while scanning (slower, but also detects
        silent corruption of an otherwise well-framed record).

    Returns
    -------
    valid_end : int
        Byte offset after the last fully committed record.
    data : dict
        The decoded header.
    residueIds : list of str
        The residue ids in stored order.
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
    Append-only writer for the protonation-state log, with crash-safe recovery.

    A log is a checksummed header followed by a stream of committed records. Create a fresh
    log with :meth:`create` or resume one with :meth:`openExisting` (which truncates a torn
    trailing record left by a crash), then append frames with :meth:`append`. Each append
    writes the record and, when ``sync`` is set, fsyncs it, so a record is durable once
    :meth:`append` returns. The writer is a context manager; :meth:`close` flushes and
    releases the file. A log has one writer: one that finds its file changed by another
    refuses to append (:meth:`append`).

    Parameters
    ----------
    path : str
        The log file path.
    fileObj : BinaryIO
        The open, append-positioned file.
    header : dict
        The decoded header.
    residueIds : list of str
        The residue ids in stored order, defining each record's state order.
    sync : bool
        Whether every append is fsync'd to disk.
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
        Bind the writer to an already-open, header-validated file.

        Prefer the :meth:`create` and :meth:`openExisting` constructors, which write or
        validate the header and position the file for appending; call this directly only
        with a file already prepared that way. See the class docstring for the parameters.

        The file object is the writer's alone from here on: the writer knows its place in the
        log by it, so nothing else may read, write or seek through it. (A log is read through
        its path: :func:`readHeader`, :func:`iterRecords`.)
        """
        self.path = path
        self._file = fileObj
        self.header = header
        self.residueIds = residueIds
        self.sync = sync
        self.closed = False
        self._refusal: Optional[str] = None        # why this writer writes no more, once it does not
        self._waiting = False                      # whether appended records wait in the write buffer
        try:
            # Whether the file has a name now, by which its removal is known later. A filesystem
            # that counts no links says 0 from the start, and is not asked again.
            self._named = os.fstat(fileObj.fileno()).st_nlink > 0
        except (AttributeError, OSError, ValueError):   # not a file of the operating system's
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
            Destination path.
        headerData : dict
            The header fields: ``format``, ``system_name``, ``temperature_K``,
            ``ionic_strength_M``, and ``residues`` (a mapping of residue id to
            ``{"name", "chain", "resSeq", "possible_states"}``, with ``"protonCounts"``, the protons
            in each of these states, by which the log is analyzed without its force field, and
            ``"insertionCode"`` where the residue has one). ``sortedByPH`` is true of a log that ``protonica demux``
            wrote. Any ``records`` present are ignored.
        overwrite : bool, default=False
            Replace an existing file when ``True``; otherwise fail if ``path`` exists. A file
            that is replaced is removed and a new one made, so a writer that still has the old
            log open is refused at its next record (:meth:`append`). A symbolic link is written
            through either way: with ``False`` the file it points to must not exist.
        sync : bool, default=True
            Whether every appended record is fsync'd.

        Returns
        -------
        CpHMDLogWriter
            A writer positioned to append after the header.

        Raises
        ------
        FileExistsError
            If ``overwrite`` is ``False`` and ``path`` already exists.
        PermissionError
            If ``overwrite`` is set and the log that is there is write-protected (it is kept), or
            the directory cannot be written to: a log is replaced by removing it and making a new
            file, whatever its own permissions allow.
        FileNotFoundError, NotADirectoryError
            If the directory of ``path``, as the path was given, is not there or is no directory.
            Nothing is removed then: ``missing/../run.log`` does not replace ``run.log``.
        OSError
            If ``path`` is a symbolic link that leads back to itself (``ELOOP``), or the header
            cannot be written.
        ValueError
            If ``path`` names no file: it is empty, ends in a separator or in ``.`` or ``..``, or
            holds a NUL character. What stands at the path without that ending is not touched.

        Notes
        -----
        A call that does not return a writer leaves no file that it made, whatever stopped it, an
        interrupt included: neither an empty file nor a log with a header and nobody to write it
        stands in the way of the next attempt. What it removes is its own file: one that holds
        the header this call wrote, or the part of it that was written, and nothing else. A file
        that another process has put at the path in the meantime stays (two processes that are
        given one log path are not kept from writing into each other's log otherwise: give each
        its own). The call reads the file to know it for its own, so the one file it can leave
        behind is one that it cannot read back: where the process has no file descriptor left,
        or its umask takes the owner's permission to read.
        """
        if _names_no_file(path):
            raise ValueError(f"The log path {os.fspath(path)!r} names no file: {_no_file_reason(path)}.")
        header = _header_bytes(headerData)
        # The file that _write_new_file() makes, from the moment it is this call's: named in a
        # list of this method's so that an interrupt at any instant, also the one between the two
        # calls below, finds it here. ``whole`` says that its header is written out, from when on
        # only a file that holds all of the header is this call's.
        made: List[str] = []
        whole = False
        try:
            _write_new_file(path, headerData, overwrite=overwrite, made=made, encoded=header)
            whole = True
            return cls.openExisting(path, sync=sync)
        except BaseException:
            # The list is empty where the path was taken (FileExistsError): what stands there is
            # another's file, and the function that met it has named nothing.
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
        Open an existing log and position it to append after the last complete record.

        Parameters
        ----------
        path : str
            The log file to open.
        sync : bool, default=True
            Whether every appended record is fsync'd.
        recover : bool, default=True
            If ``True``, truncate a torn trailing record (left by a crash mid-append) so new
            records append cleanly; if ``False``, seek to the raw end of the file. A log that is
            damaged before whole records is refused, since they would be cut off with it.
        checkCRCOnRecover : bool, default=True
            Whether to verify each record's CRC while locating the valid end (see
            :func:`_find_valid_end`). If ``False``, a record with a wrong byte counts as whole, and a
            reader, which stops at it, never comes to what is appended behind it.

        Returns
        -------
        CpHMDLogWriter
            A writer positioned to append.
        """

        valid_end, header, residueIds = _find_valid_end(
            path,
            check_crc=checkCRCOnRecover,
        )
        if recover:
            with open(path, "rb") as f:
                if _damagedAt(f, valid_end, residueIds, _FIXED[header["version"]]):
                    raise ValueError(f"'{os.fspath(path)}' is damaged at byte {valid_end}, and to continue it would "
                                     f"cut off the whole records that stand behind that place. "
                                     + ("Keep it with its trajectory, and begin another trajectory with a frame log of "
                                        "its own." if isFrameLog(header) else
                                        "Move it away and begin another log. The two are analyzed together."))

        # The writer is made before its file is opened. Of objects that are dropped together, in a
        # reference cycle, the collector finalizes the older first (CPython's order, no promise),
        # and the writer has to be asked before its file object is: that one writes its buffer out
        # unasked, or loses it when the file under it was closed first. See __del__.
        self = cls.__new__(cls)
        f = open(path, "r+b")

        # Close the handle on any failure during the post-open setup (truncate/seek/fsync can raise,
        # e.g. on a read-only mount or an fsync error) rather than leaking it until garbage collection.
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
        Append one frame from a record dict.

        A thin adapter over :meth:`append` that unpacks ``step``, ``time``, ``pH``,
        ``states`` and, where there is one, ``boxOffset`` from ``record``.

        Parameters
        ----------
        record : dict
            A mapping with keys ``step``, ``time``, ``pH``, and ``states``, and ``boxOffset`` if it is
            known.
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
        Append one committed record (a single output frame) to the log.

        Validates ``states`` against the header residues, then writes the framed record --
        magic, length, the fixed ``(step, time, pH, boxOffset)`` block, the residue count, the state
        vector, a CRC32, and the commit marker -- fsyncing when ``sync`` is set. The record
        becomes valid only once the commit marker is written, so a crash before that leaves a
        torn frame that recovery truncates.

        Parameters
        ----------
        step : int
            The step index of this frame.
        time : float
            The simulation time of this frame.
        pH : float
            The solution pH at this frame.
        states : dict or sequence
            The per-residue state indices, either keyed by residue id or as a dense sequence
            in header order.
        boxOffset : float, optional
            By how many pH units the run comes out too high in its box at this frame; not a number
            (the default) where that is not known. A log of version 1 has no place for it.

        Raises
        ------
        ValueError
            If the writer is closed, or ``states`` has not one state index for each residue of
            the header, each within 16 bits.
        KeyError, TypeError
            If ``states`` is a dictionary that lacks a residue of the header, or is neither a
            dictionary nor a list or tuple.
        TypeError, ValueError, struct.error
            If ``step``, ``time``, ``pH`` or ``boxOffset`` is no number, or ``step`` does not fit in 64 bits.
        RuntimeError
            If the file no longer ends where this writer left it (something else has written to
            it or cut it), or has been removed or replaced by another file since this writer
            opened it. Nothing is written then, nor by this writer afterwards. Two writers on
            one log overwrite each other's records, which is what two reporters given the same
            file would do, or the processes of a parallel run given one name; and what is
            written to a file that was removed is in no file.

        Notes
        -----
        A record that is refused for what it holds (its states, step, time or pH) leaves nothing
        behind, in the file or in the writer's buffer: the records before it and after it are
        read back whole, and the writer can be used on.
        """
        if self.closed:
            raise ValueError("Cannot append to a closed log writer")

        _validate_states(states, self.residueIds)
        # Packed before anything is written: a step, time or pH that is no number, or a step
        # that does not fit, raises here and leaves no half of a record in the buffer, behind
        # which the records that follow could not be read.
        numbers = (int(step), float(time), float(pH), float(boxOffset))
        fixed = _FIXED[self.header["version"]].pack(*numbers[:3 if self.header["version"] == 1 else 4])
        self._refuseAChangedFile()

        residue_count = len(self.residueIds)

        payload_len = len(fixed) + U64.size + residue_count * 2

        f = self._file

        # A record is valid only after REC_COMMIT is written.
        # If the program dies before that, recovery truncates this partial frame.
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
        Raise if the file does not end where this writer stands, or is no longer in its place.

        A writer keeps its own place in the file. If another one writes the same file, each goes
        on from where it left, over what the other wrote, and the log is garbled without a word.
        The length of the file tells: it is this writer's place for as long as nobody else writes.
        Two reporters of one process are found out at the first record that would do harm. Between
        processes this is a check and not a lock: two that write in the same instant are found out
        only when one of them is ahead.

        A file that was removed, or that another file was put in the place of, keeps its length and
        takes what is written to it, into nothing: it has no name left, which is what tells. (A
        reporter made for a log that another one still writes does this to it.) A file that was
        only renamed is written on, under its new name; and so is one that has a second name, a
        hard link, when the name it was opened by is removed or given to another file: it is
        still a file, under the name that is left.

        The file that is asked is the one this writer has open, not the one of its path.

        A writer that has refused once refuses from then on, and is cut off from the file: records
        still waiting in its buffer would otherwise be written over the other writer's when it is
        closed.

        The three functions of ``os`` that it asks with are its own (default arguments, which are
        not to be given): a writer that lives until the interpreter shuts down is closed when
        the module ``os`` may be gone already, and the question has to be asked then as well.
        """
        if self._refusal is None:
            try:
                descriptor = self._file.fileno()
                status = _fstat(descriptor)
                place = _lseek(descriptor, 0, _SEEK_CUR)        # where what was handed over so far ends
            except (AttributeError, OSError, ValueError):       # not a file of the operating system's
                return
            removed = self._named and status.st_nlink == 0
            if status.st_size == place and not removed:
                return
            if removed:
                self._refusal = (
                    f"The log '{self.path}' has been removed since this writer opened it, or another "
                    f"file was put in its place, as a second reporter made for the same file does: "
                    f"what this writer writes would be in no file. Give each reporter a file of its "
                    f"own, and leave the log of a running simulation where it is. This writer "
                    f"writes nothing more.")
            else:
                self._refusal = (
                    f"The log '{self.path}' is {status.st_size} bytes long, and this writer left it "
                    f"at {place}: something else has written to it or cut it. Two writers on one "
                    f"log overwrite each other's records (two reporters given the same file, or "
                    f"the processes of a parallel run given one name); give each a file of its "
                    f"own. This writer writes nothing more.")
            self._cutOff()
        raise RuntimeError(self._refusal)

    def _cutOff(self) -> None:
        """Close the file under this writer's buffer, so that nothing it still holds reaches the
        log: a buffer whose file is closed is dropped, where one that is open is written out when
        its file object is closed. No descriptor is needed for it, and none is left behind."""
        self._waiting = False
        try:
            self._file.raw.close()
        except (AttributeError, OSError, ValueError):   # no buffer over it: nothing is held back
            pass

    def flush(self) -> None:
        """
        Hand the records appended so far to the operating system, without an fsync.

        With ``sync=False`` appended records wait in the process's write buffer, and a process
        that is killed loses them. After a flush they survive the death of the process (though
        not that of the machine, which only ``sync=True`` covers). A no-op once closed, and for a
        writer that has refused its file.

        Raises
        ------
        RuntimeError
            If records are waiting and the file is no longer as this writer left it (see
            :meth:`append`). They are not written then.
        """
        if self.closed or self._refusal is not None:
            return
        if self._waiting:
            self._refuseAChangedFile()
        self._file.flush()
        self._waiting = False

    def close(self) -> None:
        """
        Flush (and fsync, when ``sync`` is set) and close the log file.

        Idempotent: a no-op once already closed.

        Raises
        ------
        RuntimeError
            If records are waiting and the file is no longer as this writer left it (see
            :meth:`append`). They are not written, and the writer is closed all the same.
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
        # A writer that is dropped without close() is closed here, with close()'s question of
        # the file: the buffer of the file object would otherwise be written out unasked when
        # that object is collected, over the records of a writer that has taken the log since.
        try:
            self.close()
        except Exception:                               # refused, or the interpreter is shutting down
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
        Close the writer on context-manager exit.

        Parameters
        ----------
        exc_type, exc, tb
            The active exception (type, value, traceback), or all ``None``. Not suppressed.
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
    Read and validate a single record at the current file position.

    Verifies the record magic, declared length, per-field CRC32, and commit marker. On a
    clean end-of-stream or any malformed/torn frame it returns ``None`` (lenient) or raises
    (strict), so callers stop at the first incomplete record.

    Parameters
    ----------
    f : BinaryIO
        A file positioned at a record boundary.
    residueIds : list of str
        The header residue ids, giving the expected state count and (for dicts) the keys.
    statesAsDict : bool
        If ``True``, return ``states`` as a ``{residueId: value}`` mapping; otherwise as a
        dense list in header order.
    strict : bool
        If ``True``, raise on a malformed or truncated record instead of returning ``None``.
    fixed : struct.Struct
        The fixed numbers of a record of this log (:data:`_FIXED`).

    Returns
    -------
    dict or None
        A record ``{"step", "time", "pH", "states"}``, with ``"boxOffset"`` where it is known, or
        ``None`` at end-of-stream / on a torn record when not ``strict``.

    Raises
    ------
    ValueError or EOFError
        On a malformed or truncated record when ``strict`` is ``True``.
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
    Whether a log is damaged at ``end``, the place at which reading it stopped, because a whole record stands behind it.

    What a job that was killed left there is a part of one record, with nothing after it. (The whole one may stand
    anywhere: bytes that are missing before it, or a part of a record that others were written behind, move it.)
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
    """The records from here on, up to the first that is not whole. If whole ones follow it, a warning says so."""
    begin, number = f.tell(), 0
    while (record := _read_one_record(f, residueIds, statesAsDict=statesAsDict, strict=strict, fixed=fixed)) is not None:
        number += 1
        yield record
    frame = len(REC_MAGIC) + U64.size + fixed.size + U64.size + 2 * len(residueIds) + U32.size + len(REC_COMMIT)
    if _damagedAt(f, begin + number * frame, residueIds, fixed):
        warnings.warn(f"'{os.fspath(path)}' is damaged at its record {number}. It was read up to there, and the records "
                      f"behind that place are left out.", UserWarning,
                      skip_file_prefixes=(os.path.dirname(os.path.abspath(__file__)) + os.sep,))


def readHeader(path: str) -> Dict[str, Any]:
    """
    Read just the header of a log file.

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
        If the file is no log, or its header is damaged or was cut short.
    """
    with open(path, "rb") as f:
        header, _, _ = _read_header_of(f, path)

    return header


def isFrameLog(header: Dict[str, Any]) -> bool:
    """
    Whether a log holds one record per trajectory frame, and is not a protonation log.

    Parameters
    ----------
    header : dict
        A decoded header, as :func:`readHeader` or :func:`loadLog` return it.

    Returns
    -------
    bool
        ``True`` for a frame log (:data:`FRAME_LOG_FORMAT`), ``False`` for anything else.
    """
    return header.get("format") == FRAME_LOG_FORMAT


def isVoidRecord(record: Dict[str, Any]) -> bool:
    """
    Whether a frame-log record stands for a frame nothing is known about.

    Record ``i`` of a frame log describes frame ``i`` of its trajectory. When a trajectory is
    continued that holds more frames than its log has records (a run stopped between writing
    a frame and its record), the gap is filled with records of this kind so that the later
    ones keep their place. Their pH is not a number, and readers leave them out.

    Parameters
    ----------
    record : dict
        A record ``{"step", "time", "pH", "states"}`` as :func:`iterRecords` yields it.

    Returns
    -------
    bool
        ``True`` if the record's pH is NaN.
    """
    return record["pH"] != record["pH"]


def iterRecords(
    path: str,
    *,
    statesAsDict: bool = True,
    strict: bool = False,
) -> Iterator[Dict[str, Any]]:
    """
    Stream a log's records one at a time, without holding them all in memory.

    Parameters
    ----------
    path : str
        The log file to read.
    statesAsDict : bool, default=True
        Return each record's ``states`` as a ``{residueId: value}`` mapping (``True``) or a
        dense list in header order (``False``).
    strict : bool, default=False
        If ``True``, raise on a malformed or truncated record instead of stopping cleanly.

    Yields
    ------
    dict
        Each record ``{"step", "time", "pH", "states"}`` in file order, with ``"boxOffset"`` where it is
        known.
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
    Read an entire log -- header and all records -- into memory.

    Parameters
    ----------
    path : str
        The log file to read.
    statesAsDict : bool, default=True
        Return each record's ``states`` as a ``{residueId: value}`` mapping (``True``) or a
        dense list in header order (``False``).
    strict : bool, default=False
        If ``True``, raise on a malformed or truncated record instead of stopping cleanly.

    Returns
    -------
    dict
        The header with an added ``"records"`` list of all decoded records.
    """
    with open(path, "rb") as f:
        data, residueIds, _ = _read_header_of(f, path)
        data["records"] = list(_records(path, f, residueIds, statesAsDict, strict, _FIXED[data["version"]]))
        return data
