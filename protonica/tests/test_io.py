"""
Tests for protonica.io (the crash-safe protonation-state log) and its wiring into
CpHSimulation.

Two layers:

* io.py directly -- header/record round-trip through both the dict and dense-list state
  forms, streaming vs. eager reads, and the crash-recovery guarantee (a torn trailing
  record is truncated on reopen, and appending resumes cleanly).
* the simulation wiring -- a reporter's log gets its header from the simulation's titratable
  sites (name / chain / resSeq / possible_states, with a topology-less fallback), and a
  record's step is the MD clock, which a titration sweep leaves where it was. What the
  reporters write, and when, is tested in test_reporters.py.
"""
import errno
import gc
import json
import math
import os
import stat
import struct
import subprocess
import sys
import textwrap
import zlib

import pytest
import openmm as mm
import openmm.app as app
from openmm import unit as u

import protonica.io as cph_io
from protonica.io import (
    CpHMDLogWriter,
    loadLog,
    iterRecords,
    readHeader,
    isFrameLog,
    isVoidRecord,
    FRAME_LOG_FORMAT,
    PROTONATION_LOG_FORMAT,
    REC_MAGIC,
    RECORD_FIXED,
    U64,
    _decode_header_payload,
    _encode_header_payload,
    _sameResidues,
)
from protonica.cphsimulation import CpHSimulation
from protonica.integrator import createCpHMDIntegrator
from protonica.reporters import ProtonationReporter
from protonica.titration_data import Atom, NonBondedParams, ProtonationState, TitrationSite
from protonica.moves import MoveSet
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests._one_water import bundledEnergies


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

    decoded = loadLog(path, statesAsDict=True)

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

    header = readHeader(path)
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

    streamed = list(iterRecords(path, statesAsDict=False))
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
    with CpHMDLogWriter.openExisting(path, sync=False, recover=True) as log:
        assert os.path.getsize(path) < torn_size          # partial frame was truncated
        log.append(step=3, time=3.0, pH=7.0, states=[1, 1])

    records = loadLog(path, statesAsDict=False)["records"]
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

    decoded = loadLog(path)
    assert decoded["records"] == []
    assert list(iterRecords(path)) == []
    assert set(decoded["residues"]) == {"0", "1"}


def test_zero_residue_log_roundtrips(tmp_path):
    # A system with no titratable sites: the header carries no residues and each record's
    # state vector is empty. The format must still round-trip (step/time/pH with empty state),
    # accepting the empty vector in both list and dict form.
    path = str(tmp_path / "zero.logbin")
    with CpHMDLogWriter.create(path, _header(residues={}), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[])
        log.append(step=2, time=2.0, pH=7.0, states={})

    decoded = loadLog(path, statesAsDict=True)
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
        CpHMDLogWriter.openExisting(str(tmp_path / "does_not_exist.logbin"))


def test_create_overwrite_replaces_existing_log(tmp_path):
    # Overwriting a longer existing log with a fresh (shorter) header must leave no trace of
    # the old records: the new log is a new file, not a partial overlay.
    path = str(tmp_path / "replace.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        for i in range(5):
            log.append(step=i, time=float(i), pH=7.0, states=[0, 0])

    new_header = _header(system_name="fresh", residues={
        "0": {"name": "CYS", "chain": "A", "resSeq": 3, "possible_states": [0, 1]},
    })
    CpHMDLogWriter.create(path, new_header, overwrite=True, sync=False).close()

    decoded = loadLog(path)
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

    with CpHMDLogWriter.openExisting(path, sync=False) as log:
        log.append(step=3, time=3.0, pH=7.0, states=[0, 2])

    records = loadLog(path, statesAsDict=False)["records"]
    assert [r["step"] for r in records] == [1, 2, 3]
    assert records[-1]["states"] == [0, 2]


def test_open_existing_recover_false_is_nondestructive_on_clean_log(tmp_path):
    # recover=False seeks to the raw end instead of scan-truncating; on a clean log it must
    # append without dropping anything.
    path = str(tmp_path / "norecover.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])

    size_before = os.path.getsize(path)
    with CpHMDLogWriter.openExisting(path, sync=False, recover=False) as log:
        log.append(step=2, time=2.0, pH=7.0, states=[1, 1])

    assert os.path.getsize(path) > size_before          # appended at the end, nothing truncated
    records = loadLog(path, statesAsDict=False)["records"]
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
        readHeader(path)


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

    lenient = loadLog(path, statesAsDict=False)["records"]
    assert [r["step"] for r in lenient] == [1]              # good record kept, corrupt one dropped
    with pytest.raises(ValueError, match="CRC"):
        loadLog(path, strict=True)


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

    lenient = loadLog(path, statesAsDict=False)["records"]
    assert [r["step"] for r in lenient] == [1]
    with pytest.raises((EOFError, ValueError)):
        loadLog(path, strict=True)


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

    lenient = loadLog(path, statesAsDict=False)["records"]
    assert [r["step"] for r in lenient] == [1]              # the uncommitted record is dropped
    with pytest.raises((EOFError, ValueError)):
        loadLog(path, strict=True)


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


def test_open_existing_crc_recovery_finds_a_bitrotted_record(tmp_path):
    # A COMMITTED record whose payload has silently bit-rotted (framing, declared length and
    # commit marker all still valid -- only the stored CRC no longer matches). The recovery scan
    # must detect it; one that is asked to look at the framing alone cannot see it. The existing
    # record-CRC test only exercises the *reader*.
    header_size, record_size = _layout_sizes(tmp_path)
    path = str(tmp_path / "bitrot.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        for step in (0, 1, 2):
            log.append(step=step, time=float(step), pH=7.0, states=[step % 2, step % 3])
    assert os.path.getsize(path) == header_size + 3 * record_size

    # Bit-rot the first payload byte of one record (leaves magic/length/commit intact).
    def rot(index):
        with open(path, "r+b") as f:
            f.seek(header_size + index * record_size + len(REC_MAGIC) + U64.size)
            byte = f.read(1)
            f.seek(-1, os.SEEK_CUR)
            f.write(bytes([byte[0] ^ 0xFF]))
    rot(2)

    # Framing-only recovery keeps all three frames (it never checks the CRC).
    with CpHMDLogWriter.openExisting(path, sync=False, recover=True, checkCRCOnRecover=False):
        pass
    assert os.path.getsize(path) == header_size + 3 * record_size

    # CRC-aware recovery detects the bit-rot and truncates the last record.
    with CpHMDLogWriter.openExisting(path, sync=False) as log:
        assert os.path.getsize(path) == header_size + 2 * record_size
        log.append(step=99, time=99.0, pH=7.0, states=[1, 0])
    assert [r["step"] for r in loadLog(path, statesAsDict=False)["records"]] == [0, 1, 99]

    # Before whole records it is not the end of a killed job, and cutting there would take those with it.
    rot(1)
    with open(path, "rb") as f:
        before = f.read()
    with pytest.raises(ValueError, match=f"is damaged at byte {header_size + record_size}, and to continue it would cut off"):
        CpHMDLogWriter.openExisting(path, sync=False)
    with open(path, "rb") as f:
        assert f.read() == before


def test_a_log_that_is_damaged_before_whole_records_is_not_read_as_a_short_one(tmp_path, recwarn):
    header_size, record_size = _layout_sizes(tmp_path)
    log_file = tmp_path / "damaged.logbin"
    path = str(log_file)
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        for step in range(5):
            log.append(step=step, time=float(step), pH=7.0, states=[0, 0])
    whole = log_file.read_bytes()

    readers = lambda: loadLog(path)["records"], lambda: list(iterRecords(path))

    # What a killed job leaves at the end is a part of a record: nothing is said of it.
    log_file.write_bytes(whole[:-3])
    assert [[r["step"] for r in read()] for read in readers] == [[0, 1, 2, 3]] * 2
    CpHMDLogWriter.openExisting(path, sync=False).close()
    assert os.path.getsize(path) == header_size + 4 * record_size and not recwarn
    # A block of zeros in the middle, as a failing disk leaves one.
    hole = header_size + 2 * record_size
    log_file.write_bytes(whole[:hole + 4] + bytes(record_size) + whole[hole + record_size + 4:])
    for read in readers:
        with pytest.warns(UserWarning, match=r"damaged\.logbin' is damaged at its record 2\. It was read up to there, and "
                                             r"the records behind that place are left out\.$") as said:
            assert [r["step"] for r in read()] == [0, 1]
        assert len(said) == 1 and not said[0].filename.startswith(os.path.dirname(cph_io.__file__))   # the caller's line
    with pytest.raises(ValueError, match=r"Move it away and begin another log\. The two are analyzed together\."):
        CpHMDLogWriter.openExisting(path, sync=False)
    with pytest.raises((EOFError, ValueError)):
        loadLog(path, strict=True)
    # The whole records need not stand where they were: some bytes are lost, or a part of a record is before them.
    for content in (whole[:hole] + whole[hole + 7:], whole[:hole + 9] + whole[hole:],
                    whole[:hole + 9] + whole[hole:hole + 11] + whole[-record_size:]):
        log_file.write_bytes(content)
        with pytest.warns(UserWarning, match=r"is damaged at its record 2\."):
            assert [r["step"] for r in loadLog(path)["records"]] == [0, 1]
        with pytest.raises(ValueError, match=f"is damaged at byte {hole}, and to continue it would cut off"):
            CpHMDLogWriter.openExisting(path, sync=False)
        assert log_file.read_bytes() == content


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

    assert [r["step"] for r in loadLog(path, statesAsDict=False)["records"]] == [0]   # lenient
    with pytest.raises((EOFError, ValueError)):
        loadLog(path, strict=True)


def test_reader_bad_record_magic_strict_raises_lenient_stops(tmp_path):
    # A full-length but wrong record magic after a good record: lenient stops, strict raises.
    path = str(tmp_path / "bad_magic.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    with open(path, "ab") as f:
        f.write(b"\xff" * len(REC_MAGIC))
    assert [r["step"] for r in loadLog(path, statesAsDict=False)["records"]] == [1]
    with pytest.raises(ValueError, match="Bad record magic"):
        loadLog(path, strict=True)


def test_reader_wrong_payload_length_strict_raises_lenient_stops(tmp_path):
    # Valid magic but an impossible declared payload length: lenient stops, strict raises.
    path = str(tmp_path / "bad_len.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    with open(path, "ab") as f:
        f.write(REC_MAGIC)
        f.write(U64.pack(999999))
    assert [r["step"] for r in loadLog(path, statesAsDict=False)["records"]] == [1]
    with pytest.raises(ValueError, match="payload length"):
        loadLog(path, strict=True)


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
        readHeader(path)


def test_insertion_codes_and_the_sorting_are_kept_in_the_header(tmp_path):
    residues = _header()["residues"]
    with_code = {"0": {**residues["0"], "insertionCode": "A"}, "1": residues["1"]}
    header, ids = _decode_header_payload(_encode_header_payload(_header(residues=with_code, sortedByPH=True)))
    assert ids == ["0", "1"] and header["sortedByPH"] is True
    assert [residue["insertionCode"] for residue in header["residues"].values()] == ["A", ""]
    assert header["residues"]["0"] == {**with_code["0"], "protonCounts": None}
    # A log that has neither is written as it was before there were any.
    plain = _encode_header_payload(_header())
    assert plain == _encode_header_payload(_header(residues={key: {**own, "insertionCode": ""} for key, own in residues.items()},
                                                   sortedByPH=False))
    assert _decode_header_payload(plain)[0]["sortedByPH"] is False and b"{" not in plain


def test_the_protons_of_each_state_are_kept_in_the_header():
    residues = _header()["residues"]
    with_counts = {"0": residues["0"], "1": {**residues["1"], "protonCounts": [2, 1, 1]}}
    header, _ = _decode_header_payload(_encode_header_payload(_header(residues=with_counts)))
    assert [residue["protonCounts"] for residue in header["residues"].values()] == [None, [2, 1, 1]]
    with pytest.raises(ValueError, match="Residue 1 has 3 states, and protonCounts for 2"):
        _encode_header_payload(_header(residues={"0": residues["0"], "1": {**residues["1"], "protonCounts": [2, 1]}}))
    # A log from before they were kept is of the same residues, one with other numbers is not.
    older, other = _decode_header_payload(_encode_header_payload(_header()))[0], _header(residues={**with_counts, "1": {**with_counts["1"], "protonCounts": [1, 0, 0]}})
    other = _decode_header_payload(_encode_header_payload(other))[0]
    tables = [own["residues"] for own in (header, older, other)]
    assert [[_sameResidues(one, two) for two in tables] for one in tables] == [[True, True, False], [True, True, True], [False, True, True]]
    assert not _sameResidues(tables[0], {"1": tables[0]["1"]}) and not _sameResidues({}, tables[0])
    renamed = {**tables[1], "0": {**tables[1]["0"], "resSeq": 11}}
    assert not _sameResidues(tables[0], renamed) and not _sameResidues(renamed, tables[1])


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

    states = [r["states"]["0"] for r in loadLog(path)["records"]]
    assert states == [32767, -32768]


def test_append_after_close_raises(tmp_path):
    # A closed writer must refuse further appends rather than write past a synced/closed file.
    path = str(tmp_path / "closed.logbin")
    log = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    log.close()
    with pytest.raises(ValueError, match="closed"):
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])


@pytest.mark.parametrize("sync", [False, True])
def test_a_writer_refuses_a_log_that_another_writer_has_changed(tmp_path, sync):
    # Every writer has a place of its own in the file, so two of them write over each other's
    # records. The one that finds the file longer or shorter than it left it stops.
    path = str(tmp_path / "shared.logbin")
    first = CpHMDLogWriter.create(path, _header(), sync=sync)
    first.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    first.flush()
    second = CpHMDLogWriter.openExisting(path, sync=sync)    # stands after the record of step 1
    second.append(step=2, time=2.0, pH=7.0, states=[1, 1])
    second.flush()
    with pytest.raises(RuntimeError, match="shared.logbin' is .* bytes long, and this writer left it at"):
        first.append(step=3, time=3.0, pH=7.0, states=[0, 2])
    with pytest.raises(RuntimeError, match="This writer writes nothing more"):
        first.append(step=3, time=3.0, pH=7.0, states=[0, 2])   # and not when it is asked again
    first.close()
    second.append(step=4, time=4.0, pH=7.0, states=[1, 0])   # alone again, the other goes on
    second.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 2, 4]

    # A file cut under its writer (emptied from a shell, say) is refused the same way.
    log = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=sync)
    log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    log.flush()
    with open(path, "r+b") as handle:
        handle.truncate(os.path.getsize(path) - 3)
    with pytest.raises(RuntimeError, match="something else has written to it or cut it"):
        log.append(step=2, time=2.0, pH=7.0, states=[0, 0])
    log.close()


def test_a_refused_writer_does_not_write_what_it_had_buffered_either(tmp_path):
    # Without a flush a record waits in its writer's buffer, and closing the writer would put it
    # where the writer stands: over the record the other one wrote there in the meantime.
    path = str(tmp_path / "shared.logbin")
    first = CpHMDLogWriter.create(path, _header(), sync=False)
    first.append(step=1, time=1.0, pH=7.0, states=[0, 0])    # waits in the first writer's buffer
    second = CpHMDLogWriter.openExisting(path, sync=False)
    second.append(step=2, time=2.0, pH=7.0, states=[1, 1])
    second.flush()                                           # on disk, where step 1 would go
    with pytest.raises(RuntimeError, match="Two writers on one log"):
        first.append(step=3, time=3.0, pH=7.0, states=[0, 2])
    first.flush()
    first.close()
    second.append(step=4, time=4.0, pH=7.0, states=[1, 0])
    second.close()
    assert [(r["step"], r["states"]) for r in loadLog(path)["records"]] == [(2, {"0": 1, "1": 1}),
                                                                             (4, {"0": 1, "1": 0})]


def test_a_writer_that_is_alone_is_never_refused(tmp_path):
    # Whatever lies in its buffer and whenever that is handed over: many records, flushed at odd
    # moments or not at all, written through a link, and read by others on the way.
    target = tmp_path / "long.logbin"
    link = tmp_path / "link.logbin"
    link.symlink_to(target)
    with CpHMDLogWriter.create(str(link), _header(), overwrite=True, sync=False) as log:
        for step in range(3000):                              # several buffers full
            log.append(step=step, time=0.0, pH=7.0, states=[step % 2, step % 3])
            if step % 700 == 0:
                log.flush()
                assert loadLog(str(target))["records"][-1]["step"] == step
    with CpHMDLogWriter.openExisting(str(target), sync=True) as log:
        log.append(step=3000, time=0.0, pH=7.0, states=[0, 0])
    assert [r["step"] for r in loadLog(str(link))["records"]] == list(range(3001))


def test_int_keyed_states_dict_roundtrips(tmp_path):
    # Residue ids are numeric strings in the header; a caller keying its states dict by int
    # must still resolve (the int-key fallback in _get_state_value).
    path = str(tmp_path / "intkeys.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states={0: 1, 1: 2})   # int keys, not "0"/"1"

    rec = loadLog(path, statesAsDict=True)["records"][0]
    assert rec["states"] == {"0": 1, "1": 2}


def test_append_record_matches_append(tmp_path):
    # The appendRecord dict adapter writes the same frame as the keyword append.
    path = str(tmp_path / "adapter.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.appendRecord({"step": 7, "time": 3.5, "pH": 6.2, "states": {"0": 1, "1": 0}})

    rec = loadLog(path)["records"][0]
    assert (rec["step"], rec["time"], rec["pH"]) == (7, pytest.approx(3.5), pytest.approx(6.2))
    assert rec["states"] == {"0": 1, "1": 0}


def test_sync_true_roundtrips(tmp_path):
    # The other tests use sync=False for speed; exercise the default fsync-every-record path.
    path = str(tmp_path / "synced.logbin")
    with CpHMDLogWriter.create(path, _header(), sync=True) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[1, 2])

    assert loadLog(path)["records"][0]["states"] == {"0": 1, "1": 2}


def test_flush_makes_records_readable_while_the_log_is_open(tmp_path):
    # With sync=False a record waits in the writer's buffer; a reader (or a process killed right
    # after) sees it only once flushed. FrameLogReporter relies on this to keep log and
    # trajectory in step without paying for an fsync per frame.
    path = str(tmp_path / "open.logbin")
    log = CpHMDLogWriter.create(path, _header(), sync=False)
    log.append(step=1, time=0.002, pH=7.0, states=[1, 2])
    assert loadLog(path)["records"] == []
    log.flush()
    assert [r["step"] for r in loadLog(path)["records"]] == [1]
    log.append(step=2, time=0.004, pH=7.0, states=[0, 0])
    log.flush()
    assert [r["step"] for r in iterRecords(path)] == [1, 2]
    log.close()
    log.flush()                                           # a no-op once closed
    assert len(loadLog(path)["records"]) == 2


def test_frame_logs_are_told_from_protonation_logs_by_their_format(tmp_path):
    # The strings are written into every log: changing one orphans the logs that hold the other.
    assert PROTONATION_LOG_FORMAT == "CpHMD_protonation_states_v1"
    assert FRAME_LOG_FORMAT == "CpHMD_trajectory_frames_v1"
    sweeps, frames = str(tmp_path / "run.pro"), str(tmp_path / "run.frames.pro")
    CpHMDLogWriter.create(sweeps, _header(), sync=False).close()
    CpHMDLogWriter.create(frames, _header(format=FRAME_LOG_FORMAT), sync=False).close()
    assert isFrameLog(readHeader(frames)) and isFrameLog(loadLog(frames))
    assert not isFrameLog(readHeader(sweeps)) and not isFrameLog({})


def test_a_record_without_a_ph_marks_an_unknown_frame(tmp_path):
    # The placeholder FrameLogReporter writes for a frame it has no record of: it round-trips,
    # keeps its place among the records, and is recognized by its pH alone.
    path = str(tmp_path / "run.frames.pro")
    with CpHMDLogWriter.create(path, _header(format=FRAME_LOG_FORMAT), sync=False) as log:
        log.append(step=5, time=0.01, pH=4.0, states=[1, 2])
        log.append(step=-1, time=math.nan, pH=math.nan, states=[0, 0])
        log.append(step=15, time=0.03, pH=4.0, states=[0, 1])
    records = loadLog(path)["records"]
    assert [isVoidRecord(r) for r in records] == [False, True, False]
    assert records[1]["step"] == -1 and math.isnan(records[1]["time"])
    assert [isVoidRecord(r) for r in iterRecords(path, statesAsDict=False)] == [False, True, False]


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

    decoded = loadLog(path, statesAsDict=False)
    assert decoded["residues"]["0"]["possible_states"] == list(range(9))
    assert decoded["records"][0]["states"] == states


def test_a_writer_whose_log_was_removed_or_replaced_is_refused(tmp_path):
    # A removed file keeps its length and takes what is written to it, into nothing: what tells
    # is that it has no name left.
    path = str(tmp_path / "gone.logbin")
    log = CpHMDLogWriter.create(path, _header(), sync=False)
    log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    log.flush()
    os.remove(path)
    with pytest.raises(RuntimeError, match="gone.logbin' has been removed since this writer opened it"):
        log.append(step=2, time=2.0, pH=7.0, states=[0, 0])
    with pytest.raises(RuntimeError, match="This writer writes nothing more"):
        log.append(step=2, time=2.0, pH=7.0, states=[0, 0])
    log.close()
    assert not os.path.exists(path)

    # Another log made in its place, as long as the first writer's own: the length says nothing.
    first = CpHMDLogWriter.create(path, _header(), sync=False)
    first.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    first.flush()
    os.remove(path)
    second = CpHMDLogWriter.create(path, _header(), sync=False)
    second.append(step=10, time=1.0, pH=7.0, states=[1, 1])
    second.flush()
    assert os.path.getsize(path) == os.lseek(first._file.fileno(), 0, os.SEEK_CUR)
    with pytest.raises(RuntimeError, match="another file was put in its place"):
        first.append(step=2, time=2.0, pH=7.0, states=[0, 0])
    first.close()
    second.append(step=11, time=2.0, pH=7.0, states=[1, 0])
    second.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [10, 11]

    # A file that had no name when its writer got it (a temporary file) is written as it is.
    import tempfile
    with tempfile.TemporaryFile(dir=tmp_path) as handle:
        handle.write(open(path, "rb").read())
        nameless = CpHMDLogWriter(path, handle, readHeader(path), ["0", "1"], sync=False)
        nameless.append(step=12, time=3.0, pH=7.0, states=[0, 0])
        nameless.flush()
        assert handle.tell() > os.path.getsize(path)


def test_a_writer_follows_its_file_and_not_its_name(tmp_path):
    # A log that is renamed while it is written is written on, under its new name. What is then
    # put where it was is another file, and its length says nothing of this one.
    path, kept = str(tmp_path / "run.logbin"), str(tmp_path / "kept.logbin")
    log = CpHMDLogWriter.create(path, _header(), sync=False)
    log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    log.flush()
    os.rename(path, kept)
    log.append(step=2, time=2.0, pH=7.0, states=[0, 0])    # nothing stands where it was
    log.flush()
    with open(path, "wb") as other:
        other.write(b"something else")
    log.append(step=3, time=3.0, pH=7.0, states=[0, 0])    # another file stands there
    log.close()
    assert [r["step"] for r in loadLog(kept)["records"]] == [1, 2, 3]
    assert open(path, "rb").read() == b"something else"


def test_records_that_wait_are_not_written_over_another_writers(tmp_path):
    # With sync=False a record waits in its writer's buffer until a flush or the close, and two
    # writers whose records all wait have seen nothing of each other when they append. The one
    # that hands its records over second would put them over the first one's.
    path = str(tmp_path / "shared.logbin")
    first = CpHMDLogWriter.create(path, _header(), sync=False)
    second = CpHMDLogWriter.openExisting(path, sync=False)
    for step in (1, 2, 3):
        first.append(step=step, time=0.0, pH=7.0, states=[0, 0])
    for step in (101, 102):
        second.append(step=step, time=0.0, pH=7.0, states=[1, 1])
    first.close()
    with pytest.raises(RuntimeError, match="Two writers on one log"):
        second.close()
    assert second.closed
    second.close()                                           # closed all the same, and quiet now
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 2, 3]

    # The same at a flush, after which the writer does nothing more.
    first = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    second = CpHMDLogWriter.openExisting(path, sync=False)
    first.append(step=1, time=0.0, pH=7.0, states=[0, 0])
    second.append(step=101, time=0.0, pH=7.0, states=[1, 1])
    first.flush()
    with pytest.raises(RuntimeError, match="Two writers on one log"):
        second.flush()
    second.flush()
    second.close()
    first.append(step=2, time=0.0, pH=7.0, states=[0, 0])
    first.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 2]

    # A writer that holds nothing back is closed without a word, whatever became of its file:
    # it does no harm, and the reporter that is kept while another continues its log is such a one.
    idle = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    idle.append(step=1, time=0.0, pH=7.0, states=[0, 0])
    idle.flush()
    with CpHMDLogWriter.openExisting(path, sync=False) as other:
        other.append(step=2, time=0.0, pH=7.0, states=[0, 0])
    idle.flush()
    idle.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 2]


def test_a_refused_writer_needs_no_descriptor_to_drop_what_it_holds(tmp_path, monkeypatch):
    # What waits in the buffer of a writer that is refused must not reach the file when the writer
    # is closed. The file under the buffer is closed for that, which takes no descriptor (a process
    # that has used up its own could not open another) and leaves none behind.
    path = str(tmp_path / "shared.logbin")
    first = CpHMDLogWriter.create(path, _header(), sync=False)
    first.append(step=1, time=1.0, pH=7.0, states=[0, 0])    # waits
    second = CpHMDLogWriter.openExisting(path, sync=False)
    second.append(step=2, time=2.0, pH=7.0, states=[1, 1])
    second.flush()

    def none_left(*args, **kwargs):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(os, "open", none_left)
    with pytest.raises(RuntimeError, match="Two writers on one log"):
        first.append(step=3, time=3.0, pH=7.0, states=[0, 2])
    monkeypatch.undo()
    assert first._file.closed                                # at once, not when the writer is closed
    first.close()
    second.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [2]


def test_a_new_log_is_not_made_over_a_file_that_is_there(tmp_path):
    # Without overwrite a log is created only where there is none, also through a symbolic link:
    # the link is written through if the file it points to does not exist, and refused if it does.
    target, link = tmp_path / "target.logbin", tmp_path / "link.logbin"
    link.symlink_to(target)
    CpHMDLogWriter.create(str(link), _header(), sync=False).close()
    assert link.is_symlink() and loadLog(str(target))["records"] == []
    for path in (link, target):
        with pytest.raises(FileExistsError):
            CpHMDLogWriter.create(str(path), _header(), sync=False)
    # What is no regular file is a file that is there, too: a device is written into only when
    # the caller says so.
    with pytest.raises(FileExistsError):
        CpHMDLogWriter.create(os.devnull, _header(), sync=False)


@pytest.mark.parametrize("length", [2**64 - 1, 2**40, 10**6])
def test_a_header_length_the_file_does_not_hold_is_refused_as_damage(tmp_path, length):
    # Not asked of the file: 2**40 bytes would end in a MemoryError and 2**64 - 1 in an
    # OverflowError, neither of which says that the header is damaged.
    path = tmp_path / "length.logbin"
    CpHMDLogWriter.create(str(path), _header(), sync=False).close()
    content = bytearray(path.read_bytes())
    content[12:20] = U64.pack(length)                        # after the magic and the version
    path.write_bytes(bytes(content))
    with pytest.raises(ValueError, match=f"gives its length as {length} bytes, and the file holds"):
        readHeader(str(path))
    with pytest.raises(ValueError, match="gives its length as"):
        CpHMDLogWriter.openExisting(str(path))
    assert path.read_bytes() == bytes(content)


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
        readHeader(str(path))


def test_a_header_cut_short_says_where_the_file_ends(tmp_path):
    # Inside its payload, the length says more than the file holds, which is the refusal of a
    # damaged length. With the payload whole, it is the checksum or the marker that is missing.
    path = tmp_path / "cut.logbin"
    CpHMDLogWriter.create(str(path), _header(), sync=False).close()
    whole = path.read_bytes()
    fixed = 20                                               # the magic, the version, the length
    length = U64.unpack(whole[12:fixed])[0]
    assert len(whole) == fixed + length + 4 + len(cph_io.HEADER_COMMIT)
    path.write_bytes(whole[:fixed + length - 5])             # five bytes of the payload are missing
    with pytest.raises(ValueError, match=f"gives its length as {length} bytes, and the file holds "
                                         f"{length - 5} after that"):
        readHeader(str(path))
    for kept in (fixed + length, fixed + length + 2, len(whole) - 1):
        path.write_bytes(whole[:kept])
        with pytest.raises(ValueError, match="is damaged: Expected 4 bytes, got"):
            readHeader(str(path))


@pytest.mark.parametrize("read", [readHeader, loadLog, lambda path: list(iterRecords(path))],
                         ids=["readHeader", "loadLog", "iterRecords"])
@pytest.mark.parametrize("content", [b"", b"a text file, and no log at all\n"], ids=["empty", "text"])
def test_what_is_no_log_is_named(tmp_path, read, content):
    path = tmp_path / "notes.txt"
    path.write_bytes(content)
    for name in (str(path), path):
        with pytest.raises(ValueError, match=r"notes\.txt' is not a protonation or frame log, or is damaged: "):
            read(name)


def test_a_log_that_could_not_be_started_is_not_left_in_the_way(tmp_path, monkeypatch):
    # The header cannot be written (a full disk), or the creation is interrupted: what was made
    # is removed again, and the next attempt does not find a file of its own in its way.
    path = tmp_path / "new.logbin"

    def full(handle):
        raise OSError(errno.ENOSPC, "No space left on device")

    def interrupted(handle):
        raise KeyboardInterrupt

    for failing, error in ((full, OSError), (interrupted, KeyboardInterrupt)):
        monkeypatch.setattr(cph_io, "_sync_file", failing)
        with pytest.raises(error):
            CpHMDLogWriter.create(str(path), _header(), sync=False)
        assert not path.exists()
    monkeypatch.undo()
    CpHMDLogWriter.create(str(path), _header(), sync=False).close()
    assert loadLog(str(path))["records"] == []

    # A symbolic link that leads nowhere is said to be one, and not a log that is there already.
    loop = tmp_path / "loop.logbin"
    loop.symlink_to(loop)
    for overwrite in (False, True):
        with pytest.raises(OSError, match="symbolic links") as refused:
            CpHMDLogWriter.create(str(loop), _header(), overwrite=overwrite, sync=False)
        assert refused.value.errno == errno.ELOOP and not isinstance(refused.value, FileExistsError)
        assert refused.value.filename == os.path.join(os.path.realpath(tmp_path), "loop.logbin")
        assert loop.is_symlink()


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit, GeneratorExit, OSError])
@pytest.mark.parametrize("through", ["create()", "the function that makes the file"])
def test_a_log_that_is_stopped_when_its_file_has_just_been_made_is_not_left(tmp_path, monkeypatch, stop, overwrite,
                                                                           through):
    # An interrupt does not wait for a statement to end: it may come when the file exists and
    # nothing has been said of it yet. Whatever stops the call there, the file goes again, also
    # where a log that was there has been removed to make room. The function that makes the file
    # removes it, and so does create(), which calls it: each is asked, the function by itself.
    path = tmp_path / "new.logbin"
    if overwrite:
        CpHMDLogWriter.create(str(path), _header(system_name="before"), sync=False).close()
    made = []

    def made_and_stopped(name, mode="r", *args, **kwargs):
        handle = open(name, mode, *args, **kwargs)
        if "x" in mode:
            made.append(name)
            handle.close()
            raise stop()
        return handle

    monkeypatch.setattr(cph_io, "open", made_and_stopped, raising=False)
    with pytest.raises(stop):
        if through == "create()":
            CpHMDLogWriter.create(str(path), _header(), overwrite=overwrite, sync=False)
        else:
            cph_io._write_new_file(str(path), _header(), overwrite=overwrite)
    assert made == [os.path.realpath(path)] and list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    CpHMDLogWriter.create(str(path), _header(), sync=False).close()
    assert loadLog(str(path))["records"] == []


@pytest.mark.parametrize("first", ["when the header is written", "when the file has just been made"])
@pytest.mark.parametrize("second", ["in the removal", "in the look before it"])
@pytest.mark.parametrize("through", ["create()", "the function that makes the file"])
def test_a_second_interrupt_that_stops_the_removal_leaves_no_log_either(tmp_path, monkeypatch, first, second,
                                                                       through):
    # Whoever presses Ctrl-C twice may stop the removal of the unfinished file as well, or the
    # look at the file that comes before it. The function that made the file has put its name
    # where create() finds it, and takes it out only when the file is gone: create() removes what
    # the function was kept from removing, be it a whole header or a file with nothing in it yet.
    # A look that is stopped keeps nothing: the file was the call's a moment ago, and goes.
    path = tmp_path / "new.logbin"
    unlink, descriptor, stopped = os.unlink, os.open, []

    def interrupted(handle):
        raise KeyboardInterrupt

    def opened(name, mode="r", *args, **kwargs):
        if "x" in mode and first == "when the file has just been made":
            open(name, mode, *args, **kwargs).close()
            raise KeyboardInterrupt
        return open(name, mode, *args, **kwargs)

    def looked_at(name, flags, *args, **kwargs):           # the look opens the file to read, by os.open
        if name == os.path.realpath(path) and not stopped:
            stopped.append(name)
            raise KeyboardInterrupt
        return descriptor(name, flags, *args, **kwargs)

    def interrupted_once(name, **options):
        if not stopped:
            stopped.append(name)
            raise KeyboardInterrupt
        return unlink(name, **options)

    monkeypatch.setattr(cph_io, "_sync_file", interrupted)
    monkeypatch.setattr(cph_io, "open", opened, raising=False)
    monkeypatch.setattr(os, "unlink" if second == "in the removal" else "open",
                        interrupted_once if second == "in the removal" else looked_at)
    made = []
    with pytest.raises(KeyboardInterrupt):
        if through == "create()":
            CpHMDLogWriter.create(str(path), _header(), sync=False)
        else:
            cph_io._write_new_file(str(path), _header(), overwrite=False, made=made)
    assert stopped == [os.path.realpath(path)]
    if through == "create()" or second == "in the look before it":
        assert list(tmp_path.iterdir()) == []
    else:                                                  # by itself the function says what it left
        assert made == [os.path.realpath(path)] and path.exists()


@pytest.mark.parametrize("stop", [OSError(errno.EMFILE, "Too many open files"), KeyboardInterrupt()],
                         ids=["no descriptor", "interrupt"])
def test_a_log_that_gets_no_writer_is_not_left(tmp_path, monkeypatch, stop):
    # The header is written, and the log cannot be opened to append to. A log with a header and
    # nobody to write it would be in the way of the next attempt, as a file of somebody else's.
    path = tmp_path / "new.logbin"

    def fails(cls, path, **options):
        raise stop

    monkeypatch.setattr(CpHMDLogWriter, "openExisting", classmethod(fails))
    for overwrite in (False, True, True):                  # the third time over nothing
        with pytest.raises(type(stop)):
            CpHMDLogWriter.create(str(path), _header(), overwrite=overwrite, sync=False)
        assert list(tmp_path.iterdir()) == []
    # What the call did not make, it does not remove: a pipe that the header was written into.
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)    # so that opening it for writing returns
    monkeypatch.setattr(cph_io, "_sync_file", lambda handle: None)     # a pipe cannot be synced
    try:
        with pytest.raises(type(stop)):
            CpHMDLogWriter.create(str(pipe), _header(), overwrite=True, sync=False)
        assert stat.S_ISFIFO(os.stat(pipe).st_mode)
    finally:
        os.close(reader)
    monkeypatch.undo()
    CpHMDLogWriter.create(str(path), _header(), sync=False).close()
    assert loadLog(str(path))["records"] == []


def test_an_interrupt_between_the_header_and_the_opening_leaves_no_log(tmp_path):
    # create() writes the header and then opens the log to append to. No instant between the two
    # is uncovered: an interrupt that is raised when the first has just returned finds the file
    # named where the method removes it from. (A trace function raises it there, at the first
    # line of create() that runs after the header is written.)
    path = tmp_path / "new.logbin"
    create, write = CpHMDLogWriter.create.__func__.__code__, cph_io._write_new_file.__code__
    written = []

    def in_write(frame, event, argument):
        if event == "return":
            written.append(True)
        return in_write

    def in_create(frame, event, argument):
        if event == "line" and written:
            raise KeyboardInterrupt
        return in_create

    def tracer(frame, event, argument):
        return in_create if frame.f_code is create else in_write if frame.f_code is write else None

    before = sys.gettrace()
    sys.settrace(tracer)
    try:
        with pytest.raises(KeyboardInterrupt):
            CpHMDLogWriter.create(str(path), _header(), sync=False)
    finally:
        sys.settrace(before)
    assert written and list(tmp_path.iterdir()) == []


def test_a_file_that_another_made_in_the_same_instant_is_not_removed(tmp_path, monkeypatch):
    # The path was free when it was looked at and is taken when the file is to be made: the
    # exclusive open refuses, and what stands there is another's log, which stays.
    path = tmp_path / "taken.logbin"
    with CpHMDLogWriter.create(str(path), _header(system_name="another's"), sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    monkeypatch.setattr(os.path, "lexists", lambda name: False)      # it was not there a moment ago
    with pytest.raises(FileExistsError):
        CpHMDLogWriter.create(str(path), _header(), sync=False)
    taken = loadLog(str(path))
    assert taken["system_name"] == "another's" and [r["step"] for r in taken["records"]] == [1]
    # ... also one that holds what this call would have written, to the last byte: the refusal
    # of the open says whose it is, and nothing is looked at.
    same = tmp_path / "same.logbin"
    same.write_bytes(_another_log(same, 0))
    with pytest.raises(FileExistsError):
        CpHMDLogWriter.create(str(same), _header(), sync=False)
    monkeypatch.undo()
    assert loadLog(str(same))["records"] == []


def _another_log(path, records=1, **header):
    """A log as another process makes it: its bytes, written without a function of the module."""
    scratch = str(path) + ".scratch"
    with CpHMDLogWriter.create(scratch, _header(**header), sync=False) as log:
        for step in range(1, records + 1):
            log.append(step=step, time=float(step), pH=7.0, states=[0, 0])
    with open(scratch, "rb") as source:
        content = source.read()
    os.remove(scratch)
    return content


@pytest.mark.parametrize("stop", [KeyboardInterrupt, OSError], ids=["interrupt", "error"])
@pytest.mark.parametrize("theirs", ["empty", "half a header", "a log with a record", "the same header and a record"])
def test_a_file_that_another_has_put_there_since_is_not_removed_with_the_unfinished_one(tmp_path, monkeypatch,
                                                                                        theirs, stop):
    # Two processes that are told to replace one log, in the same instant: the second removes
    # the file of the first and makes its own, between the first's header and the first's
    # opening of the log. The first cannot go on, and what it removes then is what it made: a
    # file that holds its header and nothing else. What stands at the path is the second's.
    path = tmp_path / "shared.logbin"
    content = {"empty": b"", "half a header": _another_log(path, 0, system_name="second")[:40],
               "a log with a record": _another_log(path, 1, system_name="second"),
               "the same header and a record": _another_log(path, 1)}[theirs]
    opening = CpHMDLogWriter.openExisting.__func__

    def the_second_replaces_it_first(cls, name, **options):
        os.unlink(name)
        with open(name, "xb") as other:
            other.write(content)
        if stop is OSError:
            return opening(cls, name, **options)           # the first reads what is not its log
        raise stop()

    monkeypatch.setattr(CpHMDLogWriter, "openExisting", classmethod(the_second_replaces_it_first))
    if stop is OSError and theirs.endswith("a record"):
        # ... unless what the second made is a log by then: two writers on one log, which is
        # older than this and for the one who gave two processes one path to mend
        CpHMDLogWriter.create(str(path), _header(), overwrite=True, sync=False).close()
    else:
        with pytest.raises((stop, EOFError, ValueError)):
            CpHMDLogWriter.create(str(path), _header(), overwrite=True, sync=False)
    assert path.read_bytes() == content


@pytest.mark.parametrize("when", ["before the header is written out", "after it"])
def test_what_is_no_regular_file_is_not_looked_at_as_the_unfinished_one(tmp_path, monkeypatch, when):
    # The call made a regular file. A pipe that stands at the path when the call is stopped is
    # another's, however it came there: it stays, and the look does not wait for somebody to
    # write to it, as opening a pipe to read does.
    path = tmp_path / "shared.logbin"

    def a_pipe_stands_there_now(*args, **options):
        os.unlink(path)
        os.mkfifo(path)
        raise KeyboardInterrupt

    if when == "after it":
        monkeypatch.setattr(CpHMDLogWriter, "openExisting", classmethod(a_pipe_stands_there_now))
    else:
        monkeypatch.setattr(cph_io, "_sync_file", a_pipe_stands_there_now)
    with pytest.raises(KeyboardInterrupt):
        CpHMDLogWriter.create(str(path), _header(), sync=False)
    assert stat.S_ISFIFO(os.stat(path).st_mode)


def test_a_log_that_stood_there_is_not_removed_by_an_interrupt_before_it_is_refused(tmp_path, monkeypatch):
    # overwrite=False and a file at the path: the call is on its way to FileExistsError. An
    # interrupt that comes before the open has refused finds nothing of this call's to remove,
    # also where the file holds the very header this call would have written.
    path = tmp_path / "taken.logbin"
    CpHMDLogWriter.create(str(path), _header(), sync=False).close()
    content = path.read_bytes()

    def interrupted(name, mode="r", *args, **kwargs):
        if "x" in mode:
            raise KeyboardInterrupt
        return open(name, mode, *args, **kwargs)

    monkeypatch.setattr(cph_io, "open", interrupted, raising=False)
    for call in (lambda: CpHMDLogWriter.create(str(path), _header(), sync=False),
                 lambda: cph_io._write_new_file(str(path), _header(), overwrite=False)):
        with pytest.raises(KeyboardInterrupt):
            call()
        assert path.read_bytes() == content


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser reads every file")
def test_a_file_that_cannot_be_read_is_not_taken_for_the_unfinished_one(tmp_path, monkeypatch):
    # What the call removes it has looked at. A file that does not let itself be read is left.
    path = tmp_path / "shared.logbin"

    def the_second_replaces_it_first(cls, name, **options):
        os.unlink(name)
        with open(name, "xb"):
            pass
        os.chmod(name, 0o200)
        raise KeyboardInterrupt

    monkeypatch.setattr(CpHMDLogWriter, "openExisting", classmethod(the_second_replaces_it_first))
    with pytest.raises(KeyboardInterrupt):
        CpHMDLogWriter.create(str(path), _header(), sync=False)
    assert path.exists() and path.stat().st_size == 0


def test_the_list_of_what_a_call_made_names_its_own_file_only(tmp_path, monkeypatch):
    # The caller's list says what there is to remove. It does not name a file that another made
    # between the last look and the open, ...
    path = str(tmp_path / "new.logbin")
    theirs = _another_log(path, 1, system_name="another's")

    def another_is_first(name, mode="r", **options):
        if name == path and mode == "xb":
            with open(path, "xb") as other:
                other.write(theirs)
        return open(name, mode, **options)

    monkeypatch.setattr(cph_io, "open", another_is_first, raising=False)
    made = []
    with pytest.raises(FileExistsError):
        cph_io._write_new_file(path, _header(), overwrite=False, made=made)
    monkeypatch.undo()
    assert made == [] and open(path, "rb").read() == theirs

    # ... nor, in a list that is used a second time, a log that this call refused to replace,
    if os.geteuid() != 0:
        os.chmod(path, 0o400)
        made = [path]
        with pytest.raises(PermissionError):
            cph_io._write_new_file(path, _header(), overwrite=True, made=made)
        assert made == [] and open(path, "rb").read() == theirs
        os.chmod(path, 0o600)
    os.remove(path)

    # ... and it goes on naming a file of this call's that could not be removed.
    def full(handle):
        raise OSError(errno.ENOSPC, "No space left on device")

    def refusing(name, **options):
        raise PermissionError(errno.EACCES, "Permission denied", name)

    monkeypatch.setattr(cph_io, "_sync_file", full)
    monkeypatch.setattr(os, "unlink", refusing)
    made = []
    with pytest.raises(OSError, match="No space left"):
        cph_io._write_new_file(path, _header(), overwrite=False, made=made)
    monkeypatch.undo()
    assert made == [path] and os.path.exists(path)


@pytest.mark.parametrize("ending", [os.sep, os.sep + ".", os.sep + ".."])
def test_a_path_that_names_no_file_is_refused_before_a_log_is_replaced(tmp_path, ending):
    # 'run.logbin/' is read as 'run.logbin' where the file is made and as it stands where the log
    # is opened: the log that was there would be replaced, and the new one then removed.
    path = tmp_path / "run.logbin"
    with CpHMDLogWriter.create(str(path), _header(system_name="kept"), sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    for overwrite in (False, True):
        for name in (str(path) + ending, str(tmp_path / "new.logbin") + ending, ""):
            with pytest.raises(ValueError, match="The log path '.*' names no file"):
                CpHMDLogWriter.create(name, _header(), overwrite=overwrite, sync=False)
    kept = loadLog(str(path))
    assert kept["system_name"] == "kept" and [r["step"] for r in kept["records"]] == [1]
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["run.logbin"]
    # a NUL is in no file's name, and the message says that and not something of directories
    for name in (str(path) + "\0", os.fsencode(str(path)) + b"\0", "a\0b"):
        with pytest.raises(ValueError, match=r"names no file: it holds a NUL character\.$"):
            CpHMDLogWriter.create(name, _header(), overwrite=True, sync=False)
    with pytest.raises(ValueError, match=r"names no file: a path that is empty, or ends in a separator or in "
                                         r"'\.' or '\.\.', is a directory's\.$"):
        CpHMDLogWriter.create(str(path) + os.sep, _header(), overwrite=True, sync=False)
    assert loadLog(str(path))["system_name"] == "kept"


@pytest.mark.parametrize("through, error", [("missing", FileNotFoundError), ("run.logbin", NotADirectoryError),
                                            ("a_file", NotADirectoryError)])
@pytest.mark.parametrize("direct", [False, True])
def test_a_log_is_not_replaced_through_a_path_that_the_system_does_not_open(tmp_path, monkeypatch, through, error,
                                                                            direct):
    # 'missing/../run.logbin' names 'run.logbin' once its '..' is taken away with the name in front
    # of it, which is how the file to make is found (os.path.realpath); the system does not open
    # the log under that name, with no directory 'missing' or with a file in its place. The log that
    # is there would be removed, a new one made, and that one removed when it cannot be opened.
    monkeypatch.chdir(tmp_path)
    with CpHMDLogWriter.create("run.logbin", _header(system_name="kept"), sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    (tmp_path / "a_file").write_text("kept")
    content = (tmp_path / "run.logbin").read_bytes()
    for name in (os.path.join(through, os.pardir, "run.logbin"),
                 str(tmp_path / through / os.pardir / "run.logbin"),
                 os.fsencode(os.path.join(through, os.pardir, "run.logbin"))):
        for overwrite in (True, False):
            with pytest.raises(error):
                if direct:
                    cph_io._write_new_file(name, _header(), overwrite=overwrite)
                else:
                    CpHMDLogWriter.create(name, _header(), overwrite=overwrite, sync=False)
            assert (tmp_path / "run.logbin").read_bytes() == content
            # nor is a new one made where the name that was given does not lead
            new = os.path.join(os.path.dirname(name), os.fsencode("new.logbin") if isinstance(name, bytes) else "new.logbin")
            with pytest.raises(error):
                cph_io._write_new_file(new, _header(), overwrite=overwrite)
    # a file where a directory is asked for, without a '..' behind it
    with pytest.raises(NotADirectoryError):
        CpHMDLogWriter.create(os.path.join("a_file", "new.logbin"), _header(), overwrite=True, sync=False)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["a_file", "run.logbin"]
    assert (tmp_path / "a_file").read_text() == "kept"
    # through a directory that is one, the log is replaced as under its plain name
    (tmp_path / "results").mkdir()
    CpHMDLogWriter.create(os.path.join("results", os.pardir, "run.logbin"), _header(system_name="second"),
                          overwrite=True, sync=False).close()
    assert loadLog("run.logbin")["system_name"] == "second" and loadLog("run.logbin")["records"] == []


@pytest.mark.parametrize("target, error", [("missing/../run.logbin", FileNotFoundError),
                                           ("a_file/../run.logbin", NotADirectoryError),
                                           ("run.logbin/", NotADirectoryError)])
def test_a_log_is_not_replaced_through_a_link_that_the_system_does_not_follow(tmp_path, monkeypatch, target, error):
    # What a link says is a path like any other. os.path.realpath() finds 'run.logbin' in each of
    # these, and the system finds nothing: the log that is there would be removed for one that cannot
    # be opened under the name that was given.
    monkeypatch.chdir(tmp_path)
    with CpHMDLogWriter.create("run.logbin", _header(system_name="kept"), sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    (tmp_path / "a_file").write_text("kept")
    os.symlink(target, "a_link")
    content = (tmp_path / "run.logbin").read_bytes()
    for name in ("a_link", str(tmp_path / "a_link"), b"a_link"):
        for overwrite in (True, False):
            with pytest.raises(error):
                CpHMDLogWriter.create(name, _header(), overwrite=overwrite, sync=False)
            assert (tmp_path / "run.logbin").read_bytes() == content
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["a_file", "a_link", "run.logbin"]
    # ... and one that it follows is written through
    os.symlink("run.logbin", "another")
    CpHMDLogWriter.create("another", _header(system_name="second"), overwrite=True, sync=False).close()
    assert os.path.islink("another") and loadLog("run.logbin")["system_name"] == "second"


def test_a_log_path_is_taken_as_text_as_bytes_and_as_a_path_object(tmp_path):
    import pathlib
    for k, name in enumerate((str(tmp_path / "text.logbin"), os.fsencode(str(tmp_path / "bytes.logbin")),
                              pathlib.Path(tmp_path) / "object.logbin")):
        with CpHMDLogWriter.create(name, _header(system_name=f"log {k}"), sync=False) as log:
            log.append(step=k, time=1.0, pH=7.0, states=[0, 0])
        with CpHMDLogWriter.create(name, _header(system_name=f"again {k}"), overwrite=True, sync=False) as log:
            log.append(step=10 + k, time=1.0, pH=7.0, states=[0, 0])
        read = loadLog(os.fsdecode(name))
        assert read["system_name"] == f"again {k}" and [r["step"] for r in read["records"]] == [10 + k]
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["bytes.logbin", "object.logbin", "text.logbin"]
    # ... and one that names no file is refused in each of the three
    for name in (str(tmp_path) + os.sep, os.fsencode(str(tmp_path)) + os.fsencode(os.sep),
                 pathlib.Path(tmp_path) / os.pardir):
        assert cph_io._names_no_file(name)
        with pytest.raises(ValueError, match="names no file"):
            CpHMDLogWriter.create(name, _header(), sync=False)


def test_the_look_at_an_unfinished_file_opens_a_regular_file_only_and_leaves_no_descriptor(tmp_path, monkeypatch):
    # What the call made is a regular file. A pipe, a link or a directory that stands at the path
    # when the call is stopped is another's: it is not opened (somebody may wait at a pipe's other
    # end, and a link leads to a file elsewhere), it stays, and the look answers that nothing of
    # the call's is left.
    header = cph_io._header_bytes(_header())
    opened = []
    plain_open = os.open

    def recording(path, flags, *args, **kwargs):
        descriptor = plain_open(path, flags, *args, **kwargs)
        opened.append((os.fspath(path), flags, descriptor))
        return descriptor

    monkeypatch.setattr(os, "open", recording)
    target, link, pipe, directory = (str(tmp_path / name) for name in ("target", "link", "pipe", "directory"))
    with open(target, "wb") as handle:                       # what an unfinished file of the call's would hold
        handle.write(header[:20])
    os.symlink(target, link)
    os.mkfifo(pipe)
    os.mkdir(directory)
    for other in (link, pipe, directory):
        assert cph_io._remove_unfinished(other, header) is True
        assert os.path.lexists(other)
    assert opened == [] and os.path.islink(link) and open(target, "rb").read() == header[:20]
    # the call's own file is opened without waiting and without following a link, read and removed,
    # and its descriptor is closed
    assert cph_io._remove_unfinished(target, header) is True and not os.path.exists(target)
    (name, flags, descriptor), = opened
    assert name == target
    for flag in ("O_NONBLOCK", "O_NOFOLLOW"):
        assert hasattr(os, flag) and flags & getattr(os, flag), flag
    with pytest.raises(OSError):
        os.fstat(descriptor)
    # a directory that takes the file's place between the look and the open: the descriptor that
    # the open handed out is closed when it turns out to be no file's
    del opened[:]
    monkeypatch.setattr(os, "lstat", lambda path, **options: os.stat(__file__))   # "a regular file"
    assert cph_io._remove_unfinished(directory, header) is True and os.path.isdir(directory)
    (name, flags, descriptor), = opened
    with pytest.raises(OSError):
        os.fstat(descriptor)
    # ... and a pipe that does: what was opened is asked once more whether it is a file, so the
    # pipe is not read (it reads as empty with nobody at its other end, which an unfinished file
    # of the call's may be) and stays
    del opened[:]
    assert cph_io._remove_unfinished(pipe, header) is True and stat.S_ISFIFO(os.stat(pipe).st_mode)
    (name, flags, descriptor), = opened
    with pytest.raises(OSError):
        os.fstat(descriptor)


def test_what_stopped_a_log_is_not_hidden_by_a_removal_that_fails(tmp_path, monkeypatch):
    # The file that could not be finished cannot be removed either: the caller is told why the
    # log was not written, which is what there is to act on.
    path = tmp_path / "new.logbin"

    def full(handle):
        raise OSError(errno.ENOSPC, "No space left on device")

    def refusing(name, **options):
        raise PermissionError(errno.EACCES, "Permission denied", name)

    monkeypatch.setattr(cph_io, "_sync_file", full)
    monkeypatch.setattr(os, "unlink", refusing)
    with pytest.raises(OSError, match="No space left") as stopped:
        CpHMDLogWriter.create(str(path), _header(), sync=False)
    assert stopped.value.errno == errno.ENOSPC
    monkeypatch.undo()
    path.unlink()


@pytest.mark.skipif(os.geteuid() == 0, reason="the superuser is refused nothing")
def test_a_log_is_replaced_only_where_its_file_and_its_directory_allow(tmp_path):
    # create(overwrite=True) removes the log and makes a new file, which the directory decides.
    # A log that was write-protected is kept all the same, as it was when logs were emptied in
    # place; and one in a directory that cannot be written to stays, whatever it allows itself.
    folder = tmp_path / "logs"
    folder.mkdir()
    path, link = folder / "kept.logbin", tmp_path / "link.logbin"
    with CpHMDLogWriter.create(str(path), _header(system_name="kept"), sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    link.symlink_to(path)
    path.chmod(0o400)
    for name in (path, link):
        with pytest.raises(PermissionError) as refused:
            CpHMDLogWriter.create(str(name), _header(), overwrite=True, sync=False)
        assert refused.value.errno == errno.EACCES and refused.value.filename == os.path.realpath(path)
    path.chmod(0o600)
    folder.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            CpHMDLogWriter.create(str(path), _header(), overwrite=True, sync=False)
    finally:
        folder.chmod(0o700)
    kept = loadLog(str(path))
    assert kept["system_name"] == "kept" and [r["step"] for r in kept["records"]] == [1]
    CpHMDLogWriter.create(str(link), _header(system_name="new"), overwrite=True, sync=False).close()
    assert link.is_symlink() and loadLog(str(path))["system_name"] == "new"


def test_a_log_that_is_replaced_is_a_new_file_and_its_old_writer_is_told(tmp_path):
    # create(overwrite=True) over a log that a writer still has open. Emptied in place, the file
    # would still be the old writer's, and at the length that writer left it, it would write on,
    # into the new log.
    path = str(tmp_path / "replaced.logbin")
    old = CpHMDLogWriter.create(path, _header(), sync=False)
    old.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    old.flush()
    new = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    new.append(step=101, time=1.0, pH=7.0, states=[1, 1])
    new.flush()
    assert os.path.getsize(path) == os.lseek(old._file.fileno(), 0, os.SEEK_CUR)   # the length says nothing
    with pytest.raises(RuntimeError, match="has been removed since this writer opened it, or another file"):
        old.append(step=2, time=2.0, pH=7.0, states=[0, 0])
    old.close()
    new.append(step=102, time=2.0, pH=7.0, states=[1, 0])
    new.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [101, 102]

    # Through a symbolic link it is the file the link points to that is replaced; the link stays.
    target, link = tmp_path / "target.logbin", tmp_path / "link.logbin"
    link.symlink_to(target)
    CpHMDLogWriter.create(str(link), _header(), sync=False).close()
    CpHMDLogWriter.create(str(link), _header(system_name="second"), overwrite=True, sync=False).close()
    assert link.is_symlink() and loadLog(str(target))["system_name"] == "second"

    # What is no regular file is not removed to make room: a pipe stays a pipe.
    pipe = str(tmp_path / "pipe")
    os.mkfifo(pipe)
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)      # so that opening it for writing returns
    try:
        try:
            cph_io._write_new_file(pipe, _header(), overwrite=True)
        except OSError:                                      # a pipe cannot be synced
            pass
        assert stat.S_ISFIFO(os.stat(pipe).st_mode)
    finally:
        os.close(reader)


def test_a_synced_writer_holds_nothing_back_and_closes_without_a_word(tmp_path):
    # With sync=True a record has left the writer when append() returns. A writer that is kept
    # while another continues its log can then do no harm, and closes as an idle one does.
    path = str(tmp_path / "kept.logbin")
    idle = CpHMDLogWriter.create(path, _header(), sync=True)
    idle.append(step=1, time=0.0, pH=7.0, states=[0, 0])
    with CpHMDLogWriter.openExisting(path, sync=True) as other:
        other.append(step=2, time=0.0, pH=7.0, states=[0, 0])
    idle.flush()
    idle.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 2]


@pytest.mark.parametrize("ask", ["append", "flush", "close"])
def test_a_record_that_waits_is_not_written_to_a_log_that_was_removed(tmp_path, ask):
    # Nothing of the writer's has reached the file yet, so its length is as the writer left it:
    # that the file has no name any more is all there is to tell.
    path = str(tmp_path / "gone.logbin")
    log = CpHMDLogWriter.create(path, _header(), sync=False)
    log.append(step=1, time=1.0, pH=7.0, states=[0, 0])     # waits in the buffer
    os.remove(path)
    with pytest.raises(RuntimeError, match="has been removed since this writer opened it"):
        if ask == "append":
            log.append(step=2, time=2.0, pH=7.0, states=[0, 0])
        else:
            getattr(log, ask)()
    log.close()
    assert not os.path.exists(path)


def test_a_writer_that_is_dropped_unclosed_asks_its_file_like_one_that_is_closed(tmp_path):
    # The buffer of a file object is written out when the object is collected, unasked. A writer
    # that is dropped with records waiting, after another has taken the log, would put them over
    # that one's records.
    path = str(tmp_path / "dropped.logbin")
    first = CpHMDLogWriter.create(path, _header(), sync=False)
    for step in (1, 2):
        first.append(step=step, time=0.0, pH=7.0, states=[0, 0])     # they wait
    with CpHMDLogWriter.openExisting(path, sync=False) as second:
        for step in (101, 102, 103):
            second.append(step=step, time=0.0, pH=7.0, states=[1, 1])
    del first
    gc.collect()
    assert [r["step"] for r in loadLog(path)["records"]] == [101, 102, 103]
    # One that is alone has its records written, as it had.
    alone = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    alone.append(step=1, time=0.0, pH=7.0, states=[0, 0])
    del alone
    gc.collect()
    assert [r["step"] for r in loadLog(path)["records"]] == [1]


def test_a_writer_that_is_collected_says_nothing_and_writes_what_waits(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(sys, "unraisablehook", lambda unraisable: said.append(unraisable.exc_value))
    # One that was never finished, as openExisting() leaves it when its file cannot be opened: it
    # has nothing to close, and says so to nobody.
    unfinished = CpHMDLogWriter.__new__(CpHMDLogWriter)
    del unfinished
    gc.collect()
    assert said == []
    # One whose file fails as it is closed.
    path = str(tmp_path / "cycle.logbin")
    failing = CpHMDLogWriter.create(path, _header(), sync=False)
    handle, failing._file = failing._file, None            # close() meets an AttributeError
    del failing
    gc.collect()
    handle.close()
    assert said == []
    # One in a reference cycle, which only the collector finds. It finalizes the objects of a
    # cycle in the order they were made, and the file object, asked first, would close the file
    # under the writer: the records that wait would be lost, or written unasked.
    log = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    for step in (1, 2):
        log.append(step=step, time=0.0, pH=7.0, states=[0, 0])       # they wait
    log.itself = log
    del log
    gc.collect()
    assert said == [] and [r["step"] for r in loadLog(path)["records"]] == [1, 2]
    # ... and it is asked as a writer that is closed is: not over another's records.
    first = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    for step in (1, 2):
        first.append(step=step, time=0.0, pH=7.0, states=[0, 0])
    first.itself = first
    with CpHMDLogWriter.openExisting(path, sync=False) as second:
        for step in (101, 102, 103):
            second.append(step=step, time=0.0, pH=7.0, states=[1, 1])
    del first
    gc.collect()
    assert said == [] and [r["step"] for r in loadLog(path)["records"]] == [101, 102, 103]


def test_a_writer_alive_when_the_interpreter_ends_asks_its_file_as_well(tmp_path):
    # When the interpreter shuts down, the modules are taken apart before the last objects go. A
    # writer that is closed only then finds the module os gone; it has to ask its file all the
    # same, or its waiting records go over those of the writer that continued the log.
    path = tmp_path / "kept.logbin"
    script = textwrap.dedent(f"""
        import os, sys
        import protonica
        from protonica.io import CpHMDLogWriter
        assert os.path.samefile(os.path.dirname(os.path.dirname(protonica.__file__)), os.getcwd()), protonica.__file__
        path = sys.argv[1]
        first = CpHMDLogWriter.create(path, {_header()!r}, sync=False)
        for step in (1, 2):
            first.append(step=step, time=0.0, pH=7.0, states=[0, 0])       # they wait
        with CpHMDLogWriter.openExisting(path, sync=False) as second:
            for step in (101, 102, 103):
                second.append(step=step, time=0.0, pH=7.0, states=[1, 1])
        sys.kept = first                                    # alive until the modules are gone
    """)
    root = os.path.dirname(os.path.dirname(os.path.abspath(cph_io.__file__)))
    done = subprocess.run([sys.executable, "-c", script, str(path)], cwd=root, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0 and done.stderr == "", done.stderr
    assert [r["step"] for r in loadLog(str(path))["records"]] == [101, 102, 103]


@pytest.mark.parametrize("bad, error", [
    (dict(time=None), TypeError),
    (dict(pH="seven"), ValueError),
    (dict(step=None), TypeError),
    (dict(step=2**70), struct.error),
])
def test_a_record_that_cannot_be_packed_leaves_nothing_behind(tmp_path, bad, error):
    # Its magic and length went into the buffer before the step, time and pH were packed, and the
    # records appended after it could not be read.
    path = str(tmp_path / "packed.logbin")
    with CpHMDLogWriter.create(path, _header(), sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
        with pytest.raises(error):
            log.append(**{**dict(step=2, time=2.0, pH=7.0, states=[0, 0]), **bad})
        log.append(step=3, time=3.0, pH=7.0, states=[0, 0])
        log.append(step=4, time=4.0, pH=7.0, states=[0, 0])
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 3, 4]


# ---------------------------------------------------------------------------
# Simulation fixtures
# ---------------------------------------------------------------------------

def _live_single_site(pH=7.0, seed=None):
    """One AS4-like site (2 states) + a water, real topology, on the Reference platform --
    the same shape proven end-to-end in test_ncmc, so runNCMCStage really switches."""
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
        residueIndex=0, residueName="AS4", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], protonCount=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], protonCount=1),
        ],
    )
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [site],
                        platform=mm.Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), seed=seed,
                        referenceEnergies=bundledEnergies())
    sim.pH = pH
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
    his = top.addResidue("HIP", chain, id="42", insertionCode="A")
    top.addAtom("ND1", app.element.nitrogen, his)
    top.addAtom("HD1", app.element.hydrogen, his)
    top.addAtom("NE2", app.element.nitrogen, his)
    top.addAtom("HE2", app.element.hydrogen, his)

    as4_site = TitrationSite(
        residueIndex=0, residueName="AS4", currentState=0,
        protonationStates=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], protonCount=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], protonCount=1),
        ],
    )
    his_site = TitrationSite(
        residueIndex=1, residueName="HIP", currentState=2,
        protonationStates=[
            ProtonationState(atoms=[_atom("ND1", 2, -0.5), _atom("HD1", 3, 0.0),
                                    _atom("NE2", 4, -0.5), _atom("HE2", 5, 0.4)], protonCount=1),
            ProtonationState(atoms=[_atom("ND1", 2, -0.5), _atom("HD1", 3, 0.4),
                                    _atom("NE2", 4, -0.5), _atom("HE2", 5, 0.0)], protonCount=1),
            ProtonationState(atoms=[_atom("ND1", 2, -0.5), _atom("HD1", 3, 0.4),
                                    _atom("NE2", 4, -0.5), _atom("HE2", 5, 0.4)], protonCount=2),
        ],
    )
    sim = CpHSimulation(top, system, createCpHMDIntegrator(), [as4_site, his_site],
                        platform=mm.Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    sim.context.setPositions([mm.Vec3(i, 0, 0) for i in range(6)] * u.nanometer)
    return sim


def _topology_less_sim(pH=7.0):
    """A topology-less CpHSimulation (residueIndex used for the log's resSeq fallback)."""
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(2):
        system.addParticle(12.0)
        nb.addParticle(0.0, 0.3, 0.5)
    system.addForce(nb)
    site = TitrationSite(
        residueIndex=5, residueName="AS4", currentState=1,
        protonationStates=[
            ProtonationState(atoms=[_atom("OD1", 0, -0.8), _atom("HD11", 1, 0.0)], protonCount=0),
            ProtonationState(atoms=[_atom("OD1", 0, -0.5), _atom("HD11", 1, 0.4)], protonCount=1),
        ],
    )
    sim = CpHSimulation(None, system, createCpHMDIntegrator(), [site],
                        platform=mm.Platform.getPlatformByName("Reference"),
                        moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies())
    sim.pH = pH
    sim.context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.1, 0, 0)] * u.nanometer)
    return sim


# ---------------------------------------------------------------------------
# Simulation wiring: header construction
# ---------------------------------------------------------------------------

def _opened_and_closed(sim, path, **label):
    """A new log of ``sim``, opened as a reporter opens it (when the simulation first asks when a
    record is due) and closed again without a record."""
    reporter = ProtonationReporter(path, 1, sync=False, **label)
    reporter.describeNextReport(sim)
    reporter.close()


def test_a_reporters_log_gets_its_header_from_the_sites(tmp_path):
    sim = _two_site_header_sim()
    sim.pH = 7.0
    path = str(tmp_path / "run.logbin")
    _opened_and_closed(sim, path, systemName="dipeptide", ionicStrength=0.1)

    header = readHeader(path)
    assert header["system_name"] == "dipeptide"
    assert header["temperature_K"] == pytest.approx(298.15)   # createCpHMDIntegrator default
    assert header["ionic_strength_M"] == pytest.approx(0.1)

    residues = header["residues"]
    assert set(residues) == {"0", "1"}                        # keyed by residueIndex
    assert residues["0"] == {"name": "AS4", "chain": "B", "resSeq": 7, "insertionCode": "", "possible_states": [0, 1],
                             "protonCounts": [state.protonCount for state in sim.titrationSites[0].protonationStates]}
    assert residues["1"] == {"name": "HIP", "chain": "B", "resSeq": 42, "insertionCode": "A", "possible_states": [0, 1, 2],
                             "protonCounts": [state.protonCount for state in sim.titrationSites[1].protonationStates]}


def test_topology_less_header_falls_back_to_residue_index(tmp_path):
    sim = _topology_less_sim()
    path = str(tmp_path / "topo_less.logbin")
    _opened_and_closed(sim, path)

    res = readHeader(path)["residues"]["5"]                  # residueIndex 5 -> key "5"
    assert res["chain"] == ""                                 # no topology -> empty chain
    assert res["resSeq"] == 5                                 # falls back to residueIndex
    assert res["possible_states"] == [0, 1]


# ---------------------------------------------------------------------------
# Simulation wiring: a record's step is the MD clock
# ---------------------------------------------------------------------------

def test_ncmc_switch_does_not_advance_md_clock(tmp_path):
    # Regression: the NCMC switch snapshots and restores the context step count/time, so a
    # sweep that fires a real switch (previously +~140 steps) leaves the MD clock untouched,
    # and the records that follow it are at the steps the dynamics reached.
    sim = _live_single_site(pH=7.0, seed=12)                 # this seed fires a real switch
    assert sim.currentStep == 0
    path = str(tmp_path / "restored.logbin")
    reporter = ProtonationReporter(path, 10, sync=False)
    sim.reporters.append(reporter)
    sim.titrate()
    assert sim.titration.numSwitches == 1                    # or the rest would assert nothing
    assert sim.currentStep == 0                              # switch restored the clock
    assert sim.context.getState().getTime().value_in_unit(u.picosecond) == 0.0

    for _ in range(3):
        sim.step(10)                                         # structural MD between sweeps
        sim.titrate()
    reporter.close()
    records = loadLog(path)["records"]
    assert [r["step"] for r in records] == [10, 20, 30]      # advances only with MD, by 10
    assert [r["time"] for r in records] == pytest.approx([0.02, 0.04, 0.06])


# ---------------------------------------------------------------------------
# By how much a run comes out too high in its box, in every record
# ---------------------------------------------------------------------------

def _oldLog(path, records):
    """A log as version 1 of the format has it, whose records end with the pH."""
    header = cph_io._encode_header_payload(_header())
    with open(path, "wb") as f:
        f.write(b"CPHMDLG1" + struct.pack("<IQ", 1, len(header)) + header + struct.pack("<I", zlib.crc32(header)) + b"HEND")
        for record in records:
            body = struct.pack("<qddQ2h", record["step"], record["time"], record["pH"], 2, *record["states"].values())
            f.write(b"REC0" + struct.pack("<Q", len(body)) + body + struct.pack("<I", zlib.crc32(body)) + b"DONE")


def _numbered(count, **more):
    return [{"step": k, "time": 0.002 * k, "pH": 4.0, "states": {"0": 1, "1": 2}, **more} for k in range(count)]


def test_a_record_holds_the_offset_of_its_box_where_it_is_known(tmp_path):
    path = str(tmp_path / "states.pro")
    written = [*_numbered(2, boxOffset=1.1), *_numbered(1)]
    with CpHMDLogWriter.create(path, _header(), sync=False) as log:
        for record in written:
            log.appendRecord(record)
        log.append(step=9, time=0.0, pH=4.0, states=[1, 2], boxOffset=math.nan)
    assert readHeader(path)["version"] == 2
    assert loadLog(path)["records"][:3] == list(iterRecords(path))[:3] == written
    assert "boxOffset" not in loadLog(path)["records"][3]


def test_a_log_of_the_first_version_is_read_and_continued_as_it_is(tmp_path):
    path = str(tmp_path / "old.pro")
    records = _numbered(3)
    _oldLog(path, records)
    size = os.path.getsize(path)
    assert readHeader(path)["version"] == 1 and loadLog(path)["records"] == records
    # Continued with a record that was cut short, it stays one of version 1: there is no place for an offset.
    with open(path, "r+b") as handle:
        handle.truncate(size - 5)
    with CpHMDLogWriter.openExisting(path, sync=False) as log:
        log.appendRecord({**records[2], "boxOffset": 1.1})
    assert os.path.getsize(path) == size and loadLog(path)["records"] == records
    # Damage before a whole record is found in it as in a new one, also far behind the header.
    many = _numbered(10)
    _oldLog(path, many)
    record = (os.path.getsize(path) - size) // 7
    with open(path, "r+b") as handle:
        handle.seek(-2 * record + 20, os.SEEK_END)
        handle.write(b"\xff\xff")
    with pytest.warns(UserWarning, match="is damaged at its record 8"):
        assert loadLog(path)["records"] == many[:8]


def test_a_header_that_says_more_than_is_known_is_refused(tmp_path, monkeypatch):
    # The records behind it may be made in another way. (They were read as none, and cut off when the log was continued.)
    path = str(tmp_path / "newer.pro")
    dumps = json.dumps
    monkeypatch.setattr(cph_io.json, "dumps", lambda more, **settings: dumps({**more, "charges": True}, **settings))
    with pytest.raises(ValueError, match="The header says charges, which this version of Protonica does not know"):
        CpHMDLogWriter.create(path, _header(sortedByPH=True), sync=False)
