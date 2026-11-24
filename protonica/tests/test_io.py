"""
Tests for protonica.io (the crash-safe protonation-state log) and its wiring into
CpHSimulation.

Two layers:

* io.py directly -- header/record round-trip through both the dict and dense-list state
  forms, streaming vs. eager reads, and the crash-recovery guarantee (a torn trailing
  record is truncated on reopen, and appending resumes cleanly).
* the simulation wiring -- ``openProtonationLog`` builds the header from the titratable
  sites (name / chain / resSeq / possible_states, with a topology-less fallback), and one
  record is appended per completed ``run_ncmc_stage`` sweep (suppressible, and a no-op when
  no log is attached), with step / time / pH read from the running context.
"""
import math
import os

import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

import protonica.io as cph_io
from protonica.io import (
    CpHMDLogWriter,
    load_log,
    iter_records,
    read_header,
    is_frame_log,
    is_void_record,
    FRAME_LOG_FORMAT,
    SWEEP_LOG_FORMAT,
    REC_MAGIC,
    RECORD_FIXED,
    U64,
    _decode_header_payload,
    _encode_header_payload,
)
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite
from protonica.moves import Scheduler


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _atom(name, index, charge, sigma=0.3, epsilon=0.5):
    return Atom(name, index, NonBondedParams(charge, sigma, epsilon))


def _header(**overrides):
    """A minimal, valid CpHMDLogWriter header with two residues (2- and 3-state)."""
    header = {
        "format": "CpHMD_protonation_states_v1",
        "system_name": "test_system",
        "temperature_K": 300.0,
        "ionic_strength_M": 0.15,
        "residues": {
            "0": {"name": "AS4", "chain": "A", "resSeq": 10, "possible_states": [0, 1]},
            "1": {"name": "HIP", "chain": "A", "resSeq": 20, "possible_states": [0, 1, 2]},
        },
    }
    header.update(overrides)
    return header


# ---------------------------------------------------------------------------
# io.py directly: round-trip and recovery
# ---------------------------------------------------------------------------

def test_io_roundtrip_dict_and_list_states(tmp_path):
    path = str(tmp_path / "states.logbin")

    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=0.5, pH=7.0, states={"0": 1, "1": 2})   # dict form
        log.append(step=2, time=1.0, pH=7.0, states=[0, 1])             # dense-list form

    decoded = load_log(path, states_as_dict=True)

    # Header round-trips verbatim.
    assert decoded["system_name"] == "test_system"
    assert decoded["temperature_K"] == pytest.approx(300.0)
    assert decoded["ionic_strength_M"] == pytest.approx(0.15)
    assert set(decoded["residues"]) == {"0", "1"}

    records = decoded["records"]
    assert [r["step"] for r in records] == [1, 2]
    assert [r["time"] for r in records] == [pytest.approx(0.5), pytest.approx(1.0)]
    # dict form preserved as-is; dense list mapped back onto the header residue order.
    assert records[0]["states"] == {"0": 1, "1": 2}
    assert records[1]["states"] == {"0": 0, "1": 1}


def test_io_possible_states_and_metadata_roundtrip(tmp_path):
    path = str(tmp_path / "hdr.logbin")
    CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False).close()

    header = read_header(path)
    assert header["residues"]["0"]["possible_states"] == [0, 1]
    assert header["residues"]["1"]["possible_states"] == [0, 1, 2]
    assert header["residues"]["1"]["name"] == "HIP"
    assert header["residues"]["1"]["resSeq"] == 20
    assert header["residues"]["0"]["chain"] == "A"


def test_io_iter_records_streams_same_as_load(tmp_path):
    path = str(tmp_path / "stream.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        for i in range(5):
            log.append(step=i, time=float(i), pH=6.0, states=[i % 2, i % 3])

    streamed = list(iter_records(path, states_as_dict=False))
    assert [r["step"] for r in streamed] == [0, 1, 2, 3, 4]
    assert [r["states"] for r in streamed] == [[0, 0], [1, 1], [0, 2], [1, 0], [0, 1]]


def test_io_crash_recovery_truncates_partial_record(tmp_path):
    """A torn trailing frame (writer died mid-append) is dropped on reopen, and the log
    stays appendable -- the crash-safety contract the simulation relies on."""
    path = str(tmp_path / "torn.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[1, 2])
        log.append(step=2, time=2.0, pH=7.0, states=[0, 0])

    # Simulate a crash mid-write: a record magic + length, then bytes that stop before the
    # DONE commit marker. Recovery must discard exactly this partial frame.
    with open(path, "ab") as f:
        f.write(REC_MAGIC)
        f.write(U64.pack(999))          # plausible header, but the payload never completes
        f.write(b"\x00" * 4)

    torn_size = os.path.getsize(path)

    # Reopen with recovery: the partial frame is truncated, and the two committed records
    # survive. A fresh append then lands cleanly after them.
    with CpHMDLogWriter.open_existing(path, sync=False, recover=True) as log:
        assert os.path.getsize(path) < torn_size          # partial frame was truncated
        log.append(step=3, time=3.0, pH=7.0, states=[1, 1])

    records = load_log(path, states_as_dict=False)["records"]
    assert [r["step"] for r in records] == [1, 2, 3]
    assert records[-1]["states"] == [1, 1]


# ---------------------------------------------------------------------------
# io.py edge cases: empty/degenerate logs, reopen/overwrite, corruption, and the
# validation + framing boundaries the crash-safe format rests on.
# ---------------------------------------------------------------------------

def _header1():
    """A single-residue (2-state) header, for the value-validation edge tests."""
    return _header(residues={
        "0": {"name": "AS4", "chain": "A", "resSeq": 1, "possible_states": [0, 1]},
    })


def test_empty_log_has_header_but_no_records(tmp_path):
    # A log created and closed without appending: header intact, zero records, and the
    # readers agree there is nothing to iterate.
    path = str(tmp_path / "empty.logbin")
    CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False).close()

    decoded = load_log(path)
    assert decoded["records"] == []
    assert list(iter_records(path)) == []
    assert set(decoded["residues"]) == {"0", "1"}


def test_zero_residue_log_roundtrips(tmp_path):
    # A system with no titratable sites: the header carries no residues and each record's
    # state vector is empty. The format must still round-trip (step/time/pH with empty state),
    # accepting the empty vector in both list and dict form.
    path = str(tmp_path / "zero.logbin")
    with CpHMDLogWriter.create(path, _header(residues={}), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[])
        log.append(step=2, time=2.0, pH=7.0, states={})

    decoded = load_log(path, states_as_dict=True)
    assert decoded["residues"] == {}
    assert [r["step"] for r in decoded["records"]] == [1, 2]
    assert decoded["records"][0]["states"] == {}


def test_create_without_overwrite_on_existing_file_raises(tmp_path):
    # Exclusive create ("xb"): a second create without overwrite must not clobber the file.
    path = str(tmp_path / "exists.logbin")
    CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False).close()
    with pytest.raises(FileExistsError):
        CpHMDLogWriter.create(path, _header(), overwrite=False)


def test_open_existing_nonexistent_path_raises(tmp_path):
    # Reopening a log that does not exist must fail cleanly (the file is opened to find the valid end).
    with pytest.raises(FileNotFoundError):
        CpHMDLogWriter.open_existing(str(tmp_path / "does_not_exist.logbin"))


def test_create_overwrite_replaces_existing_log(tmp_path):
    # Overwriting a longer existing log with a fresh (shorter) header must leave no trace of
    # the old records -- the "wb" truncation, not a partial overlay.
    path = str(tmp_path / "replace.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        for i in range(5):
            log.append(step=i, time=float(i), pH=7.0, states=[0, 0])

    new_header = _header(system_name="fresh", residues={
        "0": {"name": "CYS", "chain": "A", "resSeq": 3, "possible_states": [0, 1]},
    })
    CpHMDLogWriter.create(path, new_header, overwrite=True, sync=False).close()

    decoded = load_log(path)
    assert decoded["system_name"] == "fresh"
    assert set(decoded["residues"]) == {"0"}
    assert decoded["records"] == []


def test_open_existing_reopen_and_append(tmp_path):
    # The documented resume flow: reopen a cleanly-closed log and append more; every record
    # survives, in order.
    path = str(tmp_path / "reopen.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
        log.append(step=2, time=2.0, pH=7.0, states=[1, 1])

    with CpHMDLogWriter.open_existing(path, sync=False) as log:
        log.append(step=3, time=3.0, pH=7.0, states=[0, 2])

    records = load_log(path, states_as_dict=False)["records"]
    assert [r["step"] for r in records] == [1, 2, 3]
    assert records[-1]["states"] == [0, 2]


def test_open_existing_recover_false_is_nondestructive_on_clean_log(tmp_path):
    # recover=False seeks to the raw end instead of scan-truncating; on a clean log it must
    # append without dropping anything.
    path = str(tmp_path / "norecover.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])

    size_before = os.path.getsize(path)
    with CpHMDLogWriter.open_existing(path, sync=False, recover=False) as log:
        log.append(step=2, time=2.0, pH=7.0, states=[1, 1])

    assert os.path.getsize(path) > size_before          # appended at the end, nothing truncated
    records = load_log(path, states_as_dict=False)["records"]
    assert [r["step"] for r in records] == [1, 2]


@pytest.mark.parametrize("offset, match", [
    (0, "magic"),                       # first magic byte
    (8, "Unsupported version"),         # version field
    (20, "CRC"),                        # first header-payload byte -> CRC mismatch
])
def test_corrupt_header_rejected(tmp_path, offset, match):
    # Flipping a byte in the magic, version, or payload must be caught on read, before any
    # record is returned. The header CRC guards the payload; magic/version are checked first.
    path = str(tmp_path / "corrupt_hdr.logbin")
    CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False).close()

    with open(path, "r+b") as f:
        f.seek(offset)
        original = f.read(1)
        f.seek(offset)
        f.write(bytes([original[0] ^ 0xFF]))

    with pytest.raises(ValueError, match=match):
        read_header(path)


def test_record_crc_corruption_lenient_stops_strict_raises(tmp_path):
    # Corrupt the LAST record's stored CRC (the 4 bytes just before its DONE marker). Lenient
    # reads return the good prefix and stop; strict reads raise.
    path = str(tmp_path / "rec_crc.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
        log.append(step=2, time=2.0, pH=7.0, states=[1, 1])

    with open(path, "r+b") as f:
        f.seek(-8, os.SEEK_END)             # CRC := bytes[-8:-4], commit := bytes[-4:]
        original = f.read(1)
        f.seek(-8, os.SEEK_END)
        f.write(bytes([original[0] ^ 0xFF]))

    lenient = load_log(path, states_as_dict=False)["records"]
    assert [r["step"] for r in lenient] == [1]              # good record kept, corrupt one dropped
    with pytest.raises(ValueError, match="CRC"):
        load_log(path, strict=True)


def test_truncated_trailing_record_strict_raises_lenient_stops(tmp_path):
    # A torn trailing frame with a correct length prefix but a truncated payload: lenient
    # reads ignore it, strict reads raise.
    path = str(tmp_path / "torn_strict.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 1])

    payload_len = RECORD_FIXED.size + U64.size + 2 * 2      # 2 residues
    with open(path, "ab") as f:
        f.write(REC_MAGIC)
        f.write(U64.pack(payload_len))                      # correct length...
        f.write(b"\x00\x00")                                # ...but far short of the payload

    lenient = load_log(path, states_as_dict=False)["records"]
    assert [r["step"] for r in lenient] == [1]
    with pytest.raises((EOFError, ValueError)):
        load_log(path, strict=True)


def test_corrupt_record_commit_marker_lenient_stops_strict_raises(tmp_path):
    # The LAST record is fully written but its DONE commit marker (final 4 bytes) is overwritten with
    # a present-but-wrong value, so the record was never committed: lenient reads drop it, strict raise.
    path = str(tmp_path / "rec_commit.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
        log.append(step=2, time=2.0, pH=7.0, states=[1, 1])

    with open(path, "r+b") as f:
        f.seek(-4, os.SEEK_END)             # the trailing REC_COMMIT ("DONE") marker
        f.write(b"XXXX")                    # 4 bytes, present but not "DONE"

    lenient = load_log(path, states_as_dict=False)["records"]
    assert [r["step"] for r in lenient] == [1]              # the uncommitted record is dropped
    with pytest.raises((EOFError, ValueError)):
        load_log(path, strict=True)


def _layout_sizes(tmp_path):
    """(header_size, record_size) for the default 2-residue header, measured on disk so the
    torn-frame offsets below do not hard-code the binary layout."""
    hdr = str(tmp_path / "_probe_hdr.logbin")
    CpHMDLogWriter.create(hdr, _header(), overwrite=True, sync=False).close()
    header_size = os.path.getsize(hdr)
    rec = str(tmp_path / "_probe_rec.logbin")
    with CpHMDLogWriter.create(rec, _header(), overwrite=True, sync=False) as log:
        log.append(step=0, time=0.0, pH=7.0, states=[0, 0])
    return header_size, os.path.getsize(rec) - header_size


def test_open_existing_crc_recovery_truncates_bitrotted_record(tmp_path):
    # A COMMITTED record whose payload has silently bit-rotted (framing, declared length and
    # commit marker all still valid -- only the stored CRC no longer matches). check_crc_on_recover
    # must detect it during the recovery scan and truncate from that record on; the default
    # framing-only scan cannot see it. The existing record-CRC test only exercises the *reader*.
    header_size, record_size = _layout_sizes(tmp_path)
    path = str(tmp_path / "bitrot.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        for step in (0, 1, 2):
            log.append(step=step, time=float(step), pH=7.0, states=[step % 2, step % 3])
    assert os.path.getsize(path) == header_size + 3 * record_size

    # Bit-rot the first payload byte of record index 1 (leaves magic/length/commit intact).
    corrupt_at = header_size + record_size + len(REC_MAGIC) + U64.size
    with open(path, "r+b") as f:
        f.seek(corrupt_at)
        byte = f.read(1)
        f.seek(corrupt_at)
        f.write(bytes([byte[0] ^ 0xFF]))

    # Framing-only recovery keeps all three frames (it never checks the CRC).
    with CpHMDLogWriter.open_existing(path, sync=False, recover=True, check_crc_on_recover=False):
        pass
    assert os.path.getsize(path) == header_size + 3 * record_size

    # CRC-aware recovery detects the bit-rot and truncates record 1 (and everything after it).
    with CpHMDLogWriter.open_existing(path, sync=False, recover=True, check_crc_on_recover=True) as log:
        assert os.path.getsize(path) == header_size + record_size    # only record 0 survived
        log.append(step=99, time=99.0, pH=7.0, states=[1, 0])
    assert [r["step"] for r in load_log(path, states_as_dict=False)["records"]] == [0, 99]


def _torn_frame_offsets(record_size):
    """Truncation offsets (bytes into the 2nd record) that land inside each reader field, so a
    strict read raises at that boundary and a lenient read stops after the good first record."""
    m, length, fixed = len(REC_MAGIC), U64.size, RECORD_FIXED.size
    payload_len = fixed + length + 2 * 2                              # 2-residue record payload
    return {
        "incomplete length":       m + 3,
        "incomplete fixed fields": m + length + 2,
        "incomplete state count":  m + length + fixed + 3,
        "incomplete state vector": m + length + fixed + length + 2,   # _read_i16_array_with_crc
        "incomplete record CRC":   m + length + payload_len + 2,
        "incomplete commit marker": record_size - 1,
    }


@pytest.mark.parametrize("boundary", list(_torn_frame_offsets(0)))
def test_reader_torn_frame_boundaries_strict_vs_lenient(tmp_path, boundary):
    # Walk every torn-frame boundary of the record reader: truncate the 2nd record partway into a
    # given field; a lenient read returns the good prefix and stops, a strict read raises.
    header_size, record_size = _layout_sizes(tmp_path)
    path = str(tmp_path / "torn_walk.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=0, time=0.0, pH=7.0, states=[0, 0])
        log.append(step=1, time=1.0, pH=7.0, states=[1, 1])

    cut = header_size + record_size + _torn_frame_offsets(record_size)[boundary]
    with open(path, "r+b") as f:
        f.truncate(cut)

    assert [r["step"] for r in load_log(path, states_as_dict=False)["records"]] == [0]   # lenient
    with pytest.raises((EOFError, ValueError)):
        load_log(path, strict=True)


def test_reader_bad_record_magic_strict_raises_lenient_stops(tmp_path):
    # A full-length but wrong record magic after a good record: lenient stops, strict raises.
    path = str(tmp_path / "bad_magic.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    with open(path, "ab") as f:
        f.write(b"\xff" * len(REC_MAGIC))
    assert [r["step"] for r in load_log(path, states_as_dict=False)["records"]] == [1]
    with pytest.raises(ValueError, match="Bad record magic"):
        load_log(path, strict=True)


def test_reader_wrong_payload_length_strict_raises_lenient_stops(tmp_path):
    # Valid magic but an impossible declared payload length: lenient stops, strict raises.
    path = str(tmp_path / "bad_len.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    with open(path, "ab") as f:
        f.write(REC_MAGIC)
        f.write(U64.pack(999999))
    assert [r["step"] for r in load_log(path, states_as_dict=False)["records"]] == [1]
    with pytest.raises(ValueError, match="payload length"):
        load_log(path, strict=True)


def test_corrupt_header_commit_marker_rejected(tmp_path):
    # The header CRC covers only the payload; the trailing commit marker is a separate integrity
    # check. Corrupt its last byte (past the CRC) and the header must be rejected on read.
    path = str(tmp_path / "bad_hdr_commit.logbin")
    CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False).close()
    with open(path, "r+b") as f:
        f.seek(-1, os.SEEK_END)                                      # last byte is the commit marker's
        last = f.read(1)
        f.seek(-1, os.SEEK_END)
        f.write(bytes([last[0] ^ 0xFF]))
    with pytest.raises(ValueError, match="commit marker"):
        read_header(path)


def test_decode_header_payload_rejects_trailing_bytes():
    # After the residue table is decoded, any leftover payload bytes signal a malformed header.
    payload = _encode_header_payload(_header())
    _decode_header_payload(payload)                                  # the clean payload decodes
    with pytest.raises(ValueError, match="trailing bytes"):
        _decode_header_payload(payload + b"\x00")


@pytest.mark.parametrize("states, exc", [
    ({}, KeyError),                     # dict missing the residue
    ({"9": 0}, KeyError),               # dict keyed on a residue not in the header
    ([], ValueError),                   # dense vector too short
    ([0, 1], ValueError),               # dense vector too long (header has 1 residue)
    (5, TypeError),                     # neither mapping nor sequence
    ("0", TypeError),                   # a str is not an accepted state container
    ([40000], ValueError),             # state index above the int16 range
    ([-40000], ValueError),            # state index below the int16 range
])
def test_invalid_states_rejected(tmp_path, states, exc):
    # append validates the state argument against the header residues (presence, length, type,
    # and int16 range) before writing anything.
    path = str(tmp_path / "bad_states.logbin")
    with CpHMDLogWriter.create(path, _header1(), overwrite=True, sync=False) as log:
        with pytest.raises(exc):
            log.append(step=1, time=1.0, pH=7.0, states=states)


def test_state_index_at_int16_bounds_roundtrips(tmp_path):
    # The signed-int16 storage means the extreme in-range indices must survive a round-trip.
    path = str(tmp_path / "bounds.logbin")
    with CpHMDLogWriter.create(path, _header1(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[32767])
        log.append(step=2, time=2.0, pH=7.0, states=[-32768])

    states = [r["states"]["0"] for r in load_log(path)["records"]]
    assert states == [32767, -32768]


def test_append_after_close_raises(tmp_path):
    # A closed writer must refuse further appends rather than write past a synced/closed file.
    path = str(tmp_path / "closed.logbin")
    log = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    log.close()
    with pytest.raises(ValueError, match="closed"):
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])


def test_int_keyed_states_dict_roundtrips(tmp_path):
    # Residue ids are numeric strings in the header; a caller keying its states dict by int
    # must still resolve (the int-key fallback in _get_state_value).
    path = str(tmp_path / "intkeys.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states={0: 1, 1: 2})   # int keys, not "0"/"1"

    rec = load_log(path, states_as_dict=True)["records"][0]
    assert rec["states"] == {"0": 1, "1": 2}


def test_append_record_matches_append(tmp_path):
    # The append_record dict adapter writes the same frame as the keyword append.
    path = str(tmp_path / "adapter.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append_record({"step": 7, "time": 3.5, "pH": 6.2, "states": {"0": 1, "1": 0}})

    rec = load_log(path)["records"][0]
    assert (rec["step"], rec["time"], rec["pH"]) == (7, pytest.approx(3.5), pytest.approx(6.2))
    assert rec["states"] == {"0": 1, "1": 0}


def test_sync_true_roundtrips(tmp_path):
    # The other tests use sync=False for speed; exercise the default fsync-every-record path.
    path = str(tmp_path / "synced.logbin")
    with CpHMDLogWriter.create(path, _header(), sync=True) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[1, 2])

    assert load_log(path)["records"][0]["states"] == {"0": 1, "1": 2}


def test_flush_makes_records_readable_while_the_log_is_open(tmp_path):
    # With sync=False a record waits in the writer's buffer; a reader (or a process killed right
    # after) sees it only once flushed. FrameLogReporter relies on this to keep log and
    # trajectory in step without paying for an fsync per frame.
    path = str(tmp_path / "open.logbin")
    log = CpHMDLogWriter.create(path, _header(), sync=False)
    log.append(step=1, time=0.002, pH=7.0, states=[1, 2])
    assert load_log(path)["records"] == []
    log.flush()
    assert [r["step"] for r in load_log(path)["records"]] == [1]
    log.append(step=2, time=0.004, pH=7.0, states=[0, 0])
    log.flush()
    assert [r["step"] for r in iter_records(path)] == [1, 2]
    log.close()
    log.flush()                                           # a no-op once closed
    assert len(load_log(path)["records"]) == 2


def test_frame_logs_are_told_from_sweep_logs_by_their_format(tmp_path):
    # The strings are written into every log: changing one orphans the logs that hold the other.
    assert SWEEP_LOG_FORMAT == "CpHMD_protonation_states_v1"
    assert FRAME_LOG_FORMAT == "CpHMD_trajectory_frames_v1"
    sweeps, frames = str(tmp_path / "run.pro"), str(tmp_path / "run.frames.pro")
    CpHMDLogWriter.create(sweeps, _header(), sync=False).close()
    CpHMDLogWriter.create(frames, _header(format=FRAME_LOG_FORMAT), sync=False).close()
    assert is_frame_log(read_header(frames)) and is_frame_log(load_log(frames))
    assert not is_frame_log(read_header(sweeps)) and not is_frame_log({})


def test_a_record_without_a_ph_marks_an_unknown_frame(tmp_path):
    # The placeholder FrameLogReporter writes for a frame it has no record of: it round-trips,
    # keeps its place among the records, and is recognized by its pH alone.
    path = str(tmp_path / "run.frames.pro")
    with CpHMDLogWriter.create(path, _header(format=FRAME_LOG_FORMAT), sync=False) as log:
        log.append(step=5, time=0.01, pH=4.0, states=[1, 2])
        log.append(step=-1, time=math.nan, pH=math.nan, states=[0, 0])
        log.append(step=15, time=0.03, pH=4.0, states=[0, 1])
    records = load_log(path)["records"]
    assert [is_void_record(r) for r in records] == [False, True, False]
    assert records[1]["step"] == -1 and math.isnan(records[1]["time"])
    assert [is_void_record(r) for r in iter_records(path, states_as_dict=False)] == [False, True, False]


def test_multichunk_state_vector_and_possible_states_roundtrip(tmp_path, monkeypatch):
    # Shrink the chunk size so both int16-array paths span several chunks: the CRC'd record
    # state vector (10 > 4) and the plain possible_states array (9 > 4). A miscounted chunk or
    # a CRC not carried across chunks would corrupt the read; the exact round-trip proves it.
    monkeypatch.setattr(cph_io, "CHUNK_ITEMS", 4)

    residues = {
        str(i): {"name": "AS4", "chain": "A", "resSeq": i, "possible_states": [0, 1]}
        for i in range(10)
    }
    residues["0"]["possible_states"] = list(range(9))       # crosses the non-CRC array path
    states = [i % 2 for i in range(10)]                     # crosses the CRC array path

    path = str(tmp_path / "chunks.logbin")
    with CpHMDLogWriter.create(path, _header(residues=residues), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=states)

    decoded = load_log(path, states_as_dict=False)
    assert decoded["residues"]["0"]["possible_states"] == list(range(9))
    assert decoded["records"][0]["states"] == states


@pytest.mark.parametrize("content", [
    b"",                    # empty file
    b"CPHMDLG1",            # magic only, no version
    b"CPHMDLG1\x01\x00",    # magic + a partial version field
])
def test_read_header_on_truncated_file_raises(tmp_path, content):
    # A file shorter than a full header must fail loudly, not read garbage.
    path = tmp_path / "trunc.logbin"
    path.write_bytes(content)
    with pytest.raises((EOFError, ValueError)):
        read_header(str(path))


# ---------------------------------------------------------------------------
# Simulation fixtures
# ---------------------------------------------------------------------------

def _live_single_site(pH=7.0):
    """One AS4-like site (2 states) + a water, real topology, on the Reference platform --
    the same shape proven end-to-end in test_ncmc, so run_ncmc_stage really switches."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(3):                                      # OD1, HD11, water O
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)

    top = app.Topology()
    chain = top.addChain(id="A")
    res = top.addResidue("AS4", chain, id="10")
    top.addAtom("OD1", app.element.oxygen, res)
    top.addAtom("HD11", app.element.hydrogen, res)
    hoh = top.addResidue("HOH", chain, id="11")
    top.addAtom("O", app.element.oxygen, hoh)

    site = TitrationSite(
        residue_index=0, residue_name="AS4", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], proton_count=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], proton_count=1),
        ],
    )
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                        mm.Platform.getPlatformByName("Reference"),
                        scheduler=Scheduler(pair_probability=0.0))
    sim.setpH(pH)
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0), mm.Vec3(0.4, 0, 0)] * u.nanometer)
    sim.context.setVelocitiesToTemperature(300 * u.kelvin, 7)
    return sim


def _two_site_header_sim():
    """Two titratable residues with different state counts (2 and 3), real topology, so the
    header exercises multi-residue metadata and possible_states. Never swept, so the made-up
    3-state residue needs no pKa data."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(6):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)

    top = app.Topology()
    chain = top.addChain(id="B")
    as4 = top.addResidue("AS4", chain, id="7")
    top.addAtom("OD1", app.element.oxygen, as4)
    top.addAtom("HD11", app.element.hydrogen, as4)
    his = top.addResidue("HIP", chain, id="42")
    top.addAtom("ND1", app.element.nitrogen, his)
    top.addAtom("HD1", app.element.hydrogen, his)
    top.addAtom("NE2", app.element.nitrogen, his)
    top.addAtom("HE2", app.element.hydrogen, his)

    as4_site = TitrationSite(
        residue_index=0, residue_name="AS4", current_state=0,
        protonation_states=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], proton_count=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], proton_count=1),
        ],
    )
    his_site = TitrationSite(
        residue_index=1, residue_name="HIP", current_state=2,
        protonation_states=[
            ProtonationState(atoms=[_atom("ND1", 2, -0.5), _atom("HD1", 3, 0.0),
                                    _atom("NE2", 4, -0.5), _atom("HE2", 5, 0.4)], proton_count=1),
            ProtonationState(atoms=[_atom("ND1", 2, -0.5), _atom("HD1", 3, 0.4),
                                    _atom("NE2", 4, -0.5), _atom("HE2", 5, 0.0)], proton_count=1),
            ProtonationState(atoms=[_atom("ND1", 2, -0.5), _atom("HD1", 3, 0.4),
                                    _atom("NE2", 4, -0.5), _atom("HE2", 5, 0.4)], proton_count=2),
        ],
    )
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [as4_site, his_site],
                        mm.Platform.getPlatformByName("Reference"),
                        scheduler=Scheduler(pair_probability=0.0))
    sim.context.setPositions([mm.Vec3(i, 0, 0) for i in range(6)] * u.nanometer)
    return sim


def _topology_less_sim(pH=7.0):
    """A topology-less CpHSimulation (residue_index used for the log's resSeq fallback)."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)
    site = TitrationSite(
        residue_index=5, residue_name="AS4", current_state=1,
        protonation_states=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], proton_count=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], proton_count=1),
        ],
    )
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        mm.Platform.getPlatformByName("Reference"),
                        scheduler=Scheduler(pair_probability=0.0))
    sim.setpH(pH)
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0)] * u.nanometer)
    return sim


# ---------------------------------------------------------------------------
# Simulation wiring: header construction
# ---------------------------------------------------------------------------

def test_open_log_builds_header_from_sites(tmp_path):
    sim = _two_site_header_sim()
    path = str(tmp_path / "run.logbin")
    sim.openProtonationLog(path, system_name="dipeptide", ionic_strength_M=0.1)
    sim.closeProtonationLog()

    header = read_header(path)
    assert header["system_name"] == "dipeptide"
    assert header["temperature_K"] == pytest.approx(298.15)   # createCpHMDIntegrator default
    assert header["ionic_strength_M"] == pytest.approx(0.1)

    residues = header["residues"]
    assert set(residues) == {"0", "1"}                        # keyed by residue_index
    assert residues["0"] == {"name": "AS4", "chain": "B", "resSeq": 7, "possible_states": [0, 1]}
    assert residues["1"] == {"name": "HIP", "chain": "B", "resSeq": 42, "possible_states": [0, 1, 2]}


def test_topology_less_header_falls_back_to_residue_index(tmp_path):
    sim = _topology_less_sim()
    path = str(tmp_path / "topo_less.logbin")
    sim.openProtonationLog(path)
    sim.closeProtonationLog()

    res = read_header(path)["residues"]["5"]                  # residue_index 5 -> key "5"
    assert res["chain"] == ""                                 # no topology -> empty chain
    assert res["resSeq"] == 5                                 # falls back to residue_index
    assert res["possible_states"] == [0, 1]


# ---------------------------------------------------------------------------
# Simulation wiring: one record per completed sweep
# ---------------------------------------------------------------------------

def test_run_ncmc_stage_appends_one_record_per_sweep(tmp_path):
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "sweeps.logbin")
    sim.openProtonationLog(path, sync=False)

    n_sweeps = 6
    last_vec = None
    for _ in range(n_sweeps):
        last_vec = sim.titration.run_ncmc_stage()
    sim.closeProtonationLog()

    records = load_log(path, states_as_dict=True)["records"]
    assert len(records) == n_sweeps                           # exactly one line per sweep
    # Every record carries the pH it was sampled at and a valid AS4 state index.
    assert all(r["pH"] == pytest.approx(7.0) for r in records)
    assert all(r["states"]["0"] in (0, 1) for r in records)
    # The final logged state matches the sweep's returned vector (and the live bookkeeping).
    assert records[-1]["states"]["0"] == last_vec[0]
    assert records[-1]["states"]["0"] == sim.protonation.getStateVector()[0]


def test_record_step_defaults_to_md_clock(tmp_path):
    # step defaults to currentStep, which tracks structural MD only. With 10 MD steps
    # between outputs, the logged step advances by exactly 10 each time -- NCMC switching
    # in the sweep does not perturb it.
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "mdclock.logbin")
    sim.openProtonationLog(path, sync=False)
    for _ in range(3):
        sim.step(10)                                         # structural MD between outputs
        sim.titration.run_ncmc_stage()
    sim.closeProtonationLog()

    steps = [r["step"] for r in load_log(path)["records"]]
    assert steps == [10, 20, 30]                             # advances only with MD, by 10


def test_ncmc_switch_does_not_advance_md_clock(tmp_path):
    # Regression: the NCMC switch snapshots and restores the context step count/time, so a
    # sweep that fires a real switch (previously +~140 steps) leaves the MD clock untouched.
    import random
    random.seed(7)                                           # this seed fires a real switch
    sim = _live_single_site(pH=7.0)
    assert sim.currentStep == 0
    path = str(tmp_path / "restored.logbin")
    sim.openProtonationLog(path, sync=False)
    sim.titration.run_ncmc_stage()
    sim.closeProtonationLog()

    assert sim.currentStep == 0                              # switch restored the clock
    assert load_log(path)["records"][0]["step"] == 0


def test_record_step_and_time_overridable(tmp_path):
    # A driver that wants a different step/time convention can pass them explicitly.
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "explicit.logbin")
    sim.openProtonationLog(path, sync=False)
    sim.recordProtonationState(step=1000, time=12.5)
    sim.closeProtonationLog()

    rec = load_log(path)["records"][0]
    assert rec["step"] == 1000
    assert rec["time"] == pytest.approx(12.5)


def test_record_false_suppresses_append(tmp_path):
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "suppressed.logbin")
    sim.openProtonationLog(path, sync=False)

    sim.titration.run_ncmc_stage(record=False)               # sweep runs, but nothing logged
    sim.closeProtonationLog()

    assert load_log(path)["records"] == []


def test_record_is_noop_without_open_log(tmp_path):
    sim = _live_single_site(pH=7.0)
    # No log attached: neither the explicit call nor a sweep should raise or write anything.
    assert sim.protonation_log is None
    sim.recordProtonationState()
    vec = sim.titration.run_ncmc_stage()
    assert len(vec) == 1
    assert not any(p.suffix == ".logbin" for p in tmp_path.iterdir())


def test_recorded_states_match_statevector_dict_keys(tmp_path):
    sim = _live_single_site(pH=7.0)
    path = str(tmp_path / "keys.logbin")
    sim.openProtonationLog(path, sync=False)
    sim.recordProtonationState()                             # record without a sweep
    sim.closeProtonationLog()

    rec = load_log(path, states_as_dict=True)["records"][0]
    # Keyed by str(residue_index); value is the site's live current_state.
    assert rec["states"] == {"0": sim.titrationSites[0].current_state}


def test_record_without_pH_raises(tmp_path):
    sim = _topology_less_sim()
    # Clear the pH the fixture set, to hit the "no pH" guard on recording.
    sim.pH = None
    sim.openProtonationLog(str(tmp_path / "nopH.logbin"), sync=False)
    with pytest.raises(AttributeError):
        sim.recordProtonationState()
    sim.closeProtonationLog()


def test_close_log_is_idempotent(tmp_path):
    sim = _live_single_site(pH=7.0)
    sim.openProtonationLog(str(tmp_path / "close.logbin"), sync=False)
    assert sim.protonation_log is not None
    sim.closeProtonationLog()
    assert sim.protonation_log is None
    sim.closeProtonationLog()                                # second close is a safe no-op
    assert sim.protonation_log is None
