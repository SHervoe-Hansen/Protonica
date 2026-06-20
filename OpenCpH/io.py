import io
import os
import struct
import zlib
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Tuple


# ============================================================
# Binary constants
# ============================================================

FILE_MAGIC = b"CPHMDLG1"      # 8 bytes
VERSION = 1

HEADER_COMMIT = b"HEND"
REC_MAGIC = b"REC0"
REC_COMMIT = b"DONE"

U32 = struct.Struct("<I")
U64 = struct.Struct("<Q")
I32 = struct.Struct("<i")
F64 = struct.Struct("<d")

RECORD_FIXED = struct.Struct("<qdd")
# step: int64
# time: float64
# pH:   float64

CHUNK_ITEMS = 65536


# ============================================================
# Low-level helpers
# ============================================================

def _sync_file(f: BinaryIO) -> None:
    f.flush()
    os.fsync(f.fileno())


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise EOFError(f"Expected {n} bytes, got {len(data)}")
    return data


def _try_read_exact(f: BinaryIO, n: int):
    data = f.read(n)
    if len(data) != n:
        return None
    return data


def _write_string(f: BinaryIO, value: str) -> None:
    raw = value.encode("utf-8")
    f.write(U64.pack(len(raw)))
    f.write(raw)


def _read_string(f: BinaryIO) -> str:
    length = U64.unpack(_read_exact(f, 8))[0]
    return _read_exact(f, length).decode("utf-8")


def _check_i16(value: Any) -> int:
    x = int(value)

    if x < -32768 or x > 32767:
        raise ValueError(f"Value {x} does not fit int16")

    return x


def _pack_i16_chunk(values: List[int]) -> bytes:
    if not values:
        return b""

    return struct.pack("<" + "h" * len(values), *values)


def _write_i16_array(f: BinaryIO, values: Iterable[int]) -> None:
    chunk: List[int] = []

    for value in values:
        chunk.append(_check_i16(value))

        if len(chunk) >= CHUNK_ITEMS:
            f.write(_pack_i16_chunk(chunk))
            chunk.clear()

    if chunk:
        f.write(_pack_i16_chunk(chunk))


def _read_i16_array(f: BinaryIO, count: int) -> List[int]:
    result: List[int] = []
    remaining = count

    while remaining > 0:
        n = min(CHUNK_ITEMS, remaining)
        raw = _read_exact(f, n * 2)

        result.extend(struct.unpack("<" + "h" * n, raw))
        remaining -= n

    return result


def _get_state_value(states: Dict[Any, Any], residue_id: str) -> Any:
    if residue_id in states:
        return states[residue_id]

    # Convenience: allow integer keys when residue IDs are numeric strings.
    try:
        int_id = int(residue_id)
    except ValueError:
        pass
    else:
        if int_id in states:
            return states[int_id]

    raise KeyError(f"Missing state for residue ID {residue_id!r}")


def _validate_states(states: Any, residue_ids: List[str]) -> None:
    n = len(residue_ids)

    if isinstance(states, dict):
        for residue_id in residue_ids:
            _check_i16(_get_state_value(states, residue_id))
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


def _iter_state_values(states: Any, residue_ids: List[str]) -> Iterator[int]:
    if isinstance(states, dict):
        for residue_id in residue_ids:
            yield _check_i16(_get_state_value(states, residue_id))
    else:
        for value in states:
            yield _check_i16(value)


def _write_i16_array_with_crc(
    f: BinaryIO,
    values: Iterable[int],
    crc: int,
) -> int:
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
):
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
    buf = io.BytesIO()

    _write_string(buf, data["format"])
    _write_string(buf, data["system_name"])

    buf.write(F64.pack(float(data["temperature_K"])))
    buf.write(F64.pack(float(data["ionic_strength_M"])))

    residues = data["residues"]
    residue_ids = list(residues.keys())

    buf.write(U64.pack(len(residue_ids)))

    for residue_id in residue_ids:
        residue = residues[residue_id]

        _write_string(buf, str(residue_id))
        _write_string(buf, residue["name"])
        _write_string(buf, residue["chain"])

        buf.write(I32.pack(int(residue["resSeq"])))

        possible_states = residue["possible_states"]
        buf.write(U64.pack(len(possible_states)))

        _write_i16_array(buf, possible_states)

    return buf.getvalue()


def _decode_header_payload(raw: bytes) -> Tuple[Dict[str, Any], List[str]]:
    f = io.BytesIO(raw)

    data: Dict[str, Any] = {
        "format": _read_string(f),
        "system_name": _read_string(f),
        "temperature_K": F64.unpack(_read_exact(f, 8))[0],
        "ionic_strength_M": F64.unpack(_read_exact(f, 8))[0],
    }

    residue_count = U64.unpack(_read_exact(f, 8))[0]

    residues: Dict[str, Any] = {}
    residue_ids: List[str] = []

    for _ in range(residue_count):
        residue_id = _read_string(f)
        residue_ids.append(residue_id)

        name = _read_string(f)
        chain = _read_string(f)
        resSeq = I32.unpack(_read_exact(f, 4))[0]

        possible_state_count = U64.unpack(_read_exact(f, 8))[0]
        possible_states = _read_i16_array(f, possible_state_count)

        residues[residue_id] = {
            "name": name,
            "chain": chain,
            "resSeq": resSeq,
            "possible_states": possible_states,
        }

    if f.read(1) != b"":
        raise ValueError("Header payload has trailing bytes")

    data["residues"] = residues

    return data, residue_ids


def _write_new_file(path: str, data: Dict[str, Any], *, overwrite: bool) -> None:
    mode = "wb" if overwrite else "xb"

    payload = _encode_header_payload(data)
    crc = zlib.crc32(payload) & 0xFFFFFFFF

    with open(path, mode) as f:
        f.write(FILE_MAGIC)
        f.write(U32.pack(VERSION))
        f.write(U64.pack(len(payload)))
        f.write(payload)
        f.write(U32.pack(crc))
        f.write(HEADER_COMMIT)

        _sync_file(f)


def _read_header_from_file(f: BinaryIO) -> Tuple[Dict[str, Any], List[str], int]:
    magic = _read_exact(f, len(FILE_MAGIC))

    if magic != FILE_MAGIC:
        raise ValueError("Invalid file magic")

    version = U32.unpack(_read_exact(f, 4))[0]

    if version != VERSION:
        raise ValueError(f"Unsupported version: {version}")

    payload_len = U64.unpack(_read_exact(f, 8))[0]
    payload = _read_exact(f, payload_len)

    stored_crc = U32.unpack(_read_exact(f, 4))[0]
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF

    if stored_crc != actual_crc:
        raise ValueError("Header CRC mismatch")

    commit = _read_exact(f, len(HEADER_COMMIT))

    if commit != HEADER_COMMIT:
        raise ValueError("Incomplete header commit marker")

    data, residue_ids = _decode_header_payload(payload)

    return data, residue_ids, f.tell()


# ============================================================
# Recovery scanning
# ============================================================

def _find_valid_end(
    path: str,
    *,
    check_crc: bool = False,
) -> Tuple[int, Dict[str, Any], List[str]]:
    """
    Returns byte offset after the last complete record.

    If the previous process died while appending, bytes after this offset are
    ignored/truncated before writing new records.
    """

    with open(path, "rb") as f:
        data, residue_ids, header_end = _read_header_from_file(f)

        residue_count = len(residue_ids)
        expected_payload_len = RECORD_FIXED.size + U64.size + residue_count * 2

        valid_end = header_end

        while True:
            magic = f.read(len(REC_MAGIC))

            if magic == b"":
                return valid_end, data, residue_ids

            if len(magic) != len(REC_MAGIC) or magic != REC_MAGIC:
                return valid_end, data, residue_ids

            raw_len = f.read(8)

            if len(raw_len) != 8:
                return valid_end, data, residue_ids

            payload_len = U64.unpack(raw_len)[0]

            if payload_len != expected_payload_len:
                return valid_end, data, residue_ids

            if check_crc:
                crc = 0
                remaining = payload_len

                while remaining > 0:
                    chunk = f.read(min(1024 * 1024, remaining))

                    if not chunk:
                        return valid_end, data, residue_ids

                    crc = zlib.crc32(chunk, crc)
                    remaining -= len(chunk)

                raw_crc = f.read(4)

                if len(raw_crc) != 4:
                    return valid_end, data, residue_ids

                stored_crc = U32.unpack(raw_crc)[0]

                if stored_crc != (crc & 0xFFFFFFFF):
                    return valid_end, data, residue_ids
            else:
                f.seek(payload_len + 4, os.SEEK_CUR)

            commit = f.read(len(REC_COMMIT))

            if len(commit) != len(REC_COMMIT) or commit != REC_COMMIT:
                return valid_end, data, residue_ids

            valid_end = f.tell()


# ============================================================
# Append-only writer wrapper
# ============================================================

class CpHMDLogWriter:
    def __init__(
        self,
        path: str,
        file_obj: BinaryIO,
        header: Dict[str, Any],
        residue_ids: List[str],
        *,
        sync: bool,
    ):
        self.path = path
        self._file = file_obj
        self.header = header
        self.residue_ids = residue_ids
        self.sync = sync
        self.closed = False

    @classmethod
    def create(
        cls,
        path: str,
        header_data: Dict[str, Any],
        *,
        overwrite: bool = False,
        sync: bool = True,
    ) -> "CpHMDLogWriter":
        """
        Create a new log file and open it for appending.

        header_data should contain:
        - format
        - system_name
        - temperature_K
        - ionic_strength_M
        - residues

        Existing records in header_data are ignored.
        """

        _write_new_file(path, header_data, overwrite=overwrite)

        return cls.open_existing(path, sync=sync)

    @classmethod
    def open_existing(
        cls,
        path: str,
        *,
        sync: bool = True,
        recover: bool = True,
        check_crc_on_recover: bool = False,
    ) -> "CpHMDLogWriter":
        """
        Open an existing log and append after the last complete record.

        recover=True truncates a partial final record left by a crash.
        """

        valid_end, header, residue_ids = _find_valid_end(
            path,
            check_crc=check_crc_on_recover,
        )

        f = open(path, "r+b")

        if recover:
            f.truncate(valid_end)
            f.seek(valid_end)

            if sync:
                _sync_file(f)
        else:
            f.seek(0, os.SEEK_END)

        return cls(path, f, header, residue_ids, sync=sync)

    def append_record(self, record: Dict[str, Any]) -> None:
        self.append(
            step=record["step"],
            time=record["time"],
            pH=record["pH"],
            states=record["states"],
        )

    def append(self, *, step: int, time: float, pH: float, states: Any) -> None:
        if self.closed:
            raise ValueError("Cannot append to a closed log writer")

        _validate_states(states, self.residue_ids)

        residue_count = len(self.residue_ids)

        payload_len = RECORD_FIXED.size + U64.size + residue_count * 2

        f = self._file

        # A record is valid only after REC_COMMIT is written.
        # If the program dies before that, recovery truncates this partial frame.
        f.write(REC_MAGIC)
        f.write(U64.pack(payload_len))

        crc = 0

        raw = RECORD_FIXED.pack(int(step), float(time), float(pH))
        f.write(raw)
        crc = zlib.crc32(raw, crc)

        raw = U64.pack(residue_count)
        f.write(raw)
        crc = zlib.crc32(raw, crc)

        crc = _write_i16_array_with_crc(
            f,
            _iter_state_values(states, self.residue_ids),
            crc,
        )

        f.write(U32.pack(crc))
        f.write(REC_COMMIT)

        if self.sync:
            _sync_file(f)

    def close(self) -> None:
        if not self.closed:
            if self.sync:
                _sync_file(self._file)

            self._file.close()
            self.closed = True

    def __enter__(self) -> "CpHMDLogWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ============================================================
# Reader
# ============================================================

def _read_one_record(
    f: BinaryIO,
    residue_ids: List[str],
    *,
    states_as_dict: bool,
    strict: bool,
):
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

    residue_count = len(residue_ids)
    expected_payload_len = RECORD_FIXED.size + U64.size + residue_count * 2

    if payload_len != expected_payload_len:
        if strict:
            raise ValueError(
                f"Invalid record payload length {payload_len}, "
                f"expected {expected_payload_len}"
            )
        return None

    crc = 0

    fixed_raw = _try_read_exact(f, RECORD_FIXED.size)

    if fixed_raw is None:
        if strict:
            raise EOFError("Incomplete record fixed fields")
        return None

    crc = zlib.crc32(fixed_raw, crc)
    step, time, pH = RECORD_FIXED.unpack(fixed_raw)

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

    state_vector, crc = states_result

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

    if states_as_dict:
        states = {
            residue_id: state_vector[i]
            for i, residue_id in enumerate(residue_ids)
        }
    else:
        states = state_vector

    return {
        "step": step,
        "time": time,
        "pH": pH,
        "states": states,
    }


def read_header(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        header, _, _ = _read_header_from_file(f)

    return header


def iter_records(
    path: str,
    *,
    states_as_dict: bool = True,
    strict: bool = False,
) -> Iterator[Dict[str, Any]]:
    with open(path, "rb") as f:
        _, residue_ids, _ = _read_header_from_file(f)

        while True:
            record = _read_one_record(
                f,
                residue_ids,
                states_as_dict=states_as_dict,
                strict=strict,
            )

            if record is None:
                break

            yield record


def load_log(
    path: str,
    *,
    states_as_dict: bool = True,
    strict: bool = False,
) -> Dict[str, Any]:
    with open(path, "rb") as f:
        data, residue_ids, _ = _read_header_from_file(f)
        records = []

        while True:
            record = _read_one_record(
                f,
                residue_ids,
                states_as_dict=states_as_dict,
                strict=strict,
            )

            if record is None:
                break

            records.append(record)

        data["records"] = records

        return data
    


# if __name__ == '__main__':

#     header = {
#         "format": "CpHMD_protonation_states_v1",
#         "system_name": "insulin_7mer",
#         "temperature_K": 300.0,
#         "ionic_strength_M": 0.1,
#         "residues": {
#             "12": {
#                 "name": "GLU",
#                 "chain": "A",
#                 "resSeq": 45,
#                 "possible_states": [0, 1],
#             },
#             "15": {
#                 "name": "HIS",
#                 "chain": "B",
#                 "resSeq": 12,
#                 "possible_states": [0, 1, 2],
#             },
#             "27": {
#                 "name": "ASP",
#                 "chain": "A",
#                 "resSeq": 91,
#                 "possible_states": [0, 1],
#             },
#         },
#     }

#     path = "cphmd_states.logbin"


    # # Create file and append records
    # with CpHMDLogWriter.create(path, header, overwrite=True,sync=False) as log:
    #     log.append(
    #         step=1,
    #         time=1.0,
    #         pH=2.3,
    #         states={
    #             "12": 1,
    #             "15": 2,
    #             "27": 0,
    #         },
    #     )

    #     for i in range(1,10000000):
    #         # Dense list form is also supported.
    #         # Order is the residue order stored in the header: ["12", "15", "27"].
    #         log.append(
    #             step=i,
    #             time=2.0,
    #             pH=2.3,
    #             states=[0, 1, 1],
    #         )


    # # Reopen later and append more
    # with CpHMDLogWriter.open_existing(path) as log:
    #     log.append(
    #         step=3,
    #         time=3.0,
    #         pH=2.3,
    #         states={
    #             "12": 1,
    #             "15": 0,
    #             "27": 1,
    #         },
    #     )


    # Load entire file
    # decoded = load_log(path)
    # print(decoded)


    # Stream records without loading all records into memory
    # for record in iter_records(path, states_as_dict=False):
    #     print(record)