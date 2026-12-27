"""
Tests for protonica.io, the crash-safe log of protonation states, and for its use in CpHSimulation.

There are two layers:

* io.py on its own. The header and the records survive a round trip with states given as a dict or
  as a list. Reading works record by record and all at once. A record that was cut short at the end
  is removed when the log is reopened, and appending then continues.
* The connection to the simulation. A reporter takes the header of its log from the titratable sites
  of the simulation (name, chain, resSeq and possible_states), with a fallback when there is no
  topology. The step of a record is the MD clock, which a titration sweep does not change.
  test_reporters.py tests what the reporters write, and when.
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
    """Return a small valid CpHMDLogWriter header with two residues, with 2 and 3 states."""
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
# io.py on its own: round trip and recovery
# ---------------------------------------------------------------------------

def test_io_roundtrip_dict_and_list_states(tmp_path):
    path = str(tmp_path / "states.logbin")

    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=0.5, pH=7.0, states={"0": 1, "1": 2})   # states as a dict
        log.append(step=2, time=1.0, pH=7.0, states=[0, 1])             # states as a list

    decoded = loadLog(path, statesAsDict=True)

    # The header is read back unchanged.
    assert decoded["system_name"] == "test_system"
    assert decoded["temperature_K"] == pytest.approx(300.0)
    assert decoded["ionic_strength_M"] == pytest.approx(0.15)
    assert set(decoded["residues"]) == {"0", "1"}

    records = decoded["records"]
    assert [r["step"] for r in records] == [1, 2]
    assert [r["time"] for r in records] == [pytest.approx(0.5), pytest.approx(1.0)]
    # A dict is stored as it is. A list is mapped to the residues in the order of the header.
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


def test_reopening_log_removes_truncated_record(tmp_path):
    """Reopening a log removes a record that was cut short at its end, and appending still works.

    The writer may die in the middle of an append. The simulation relies on the log surviving this."""
    path = str(tmp_path / "torn.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[1, 2])
        log.append(step=2, time=2.0, pH=7.0, states=[0, 0])

    # Simulate a crash during a write. The magic and the length of a record are followed by bytes
    # that end before the commit marker "DONE". Recovery must remove exactly this unfinished record.
    with open(path, "ab") as f:
        f.write(REC_MAGIC)
        f.write(U64.pack(999))          # a plausible length, but the payload is never completed
        f.write(b"\x00" * 4)

    torn_size = os.path.getsize(path)

    # Reopening with recovery removes the unfinished record and keeps the two committed ones. A new
    # record is then appended after them.
    with CpHMDLogWriter.openExisting(path, sync=False, recover=True) as log:
        assert os.path.getsize(path) < torn_size          # the unfinished record was removed
        log.append(step=3, time=3.0, pH=7.0, states=[1, 1])

    records = loadLog(path, statesAsDict=False)["records"]
    assert [r["step"] for r in records] == [1, 2, 3]
    assert records[-1]["states"] == [1, 1]


# ---------------------------------------------------------------------------
# io.py edge cases: empty logs, reopening and overwriting, damage, and the limits of validation and
# record layout
# ---------------------------------------------------------------------------

def _header1():
    """Return a header with a single residue of 2 states, for the tests of value validation."""
    return _header(residues={
        "0": {"name": "AS4", "chain": "A", "resSeq": 1, "possible_states": [0, 1]},
    })


def test_empty_log_has_header_but_no_records(tmp_path):
    # A log that is closed without any append has an intact header and no records, and both readers
    # find nothing to iterate over.
    path = str(tmp_path / "empty.logbin")
    CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False).close()

    decoded = loadLog(path)
    assert decoded["records"] == []
    assert list(iterRecords(path)) == []
    assert set(decoded["residues"]) == {"0", "1"}


def test_zero_residue_log_roundtrips(tmp_path):
    # In a system without titratable sites the header has no residues, and the states of each record
    # are empty. Step, time and pH must still survive a round trip. Empty states are accepted both
    # as a list and as a dict.
    path = str(tmp_path / "zero.logbin")
    with CpHMDLogWriter.create(path, _header(residues={}), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[])
        log.append(step=2, time=2.0, pH=7.0, states={})

    decoded = loadLog(path, statesAsDict=True)
    assert decoded["residues"] == {}
    assert [r["step"] for r in decoded["records"]] == [1, 2]
    assert decoded["records"][0]["states"] == {}


def test_create_without_overwrite_on_existing_file_raises(tmp_path):
    # Without overwrite=True a second create must not replace the file.
    path = str(tmp_path / "exists.logbin")
    CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False).close()
    with pytest.raises(FileExistsError):
        CpHMDLogWriter.create(path, _header(), overwrite=False)


def test_open_existing_nonexistent_path_raises(tmp_path):
    # Reopening a log that does not exist raises an error. The file is opened to find its valid end.
    with pytest.raises(FileNotFoundError):
        CpHMDLogWriter.openExisting(str(tmp_path / "does_not_exist.logbin"))


def test_create_overwrite_replaces_existing_log(tmp_path):
    # A longer log is overwritten with a new header, which is shorter. Nothing of the old records
    # may remain, because the new log is a new file.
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
    # Resuming as documented: a log that was closed normally is reopened and appended to. All
    # records are kept, in order.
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
    # With recover=False the writer does not scan the log and goes to the end of the file. On an
    # intact log, appending then removes nothing.
    path = str(tmp_path / "norecover.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])

    size_before = os.path.getsize(path)
    with CpHMDLogWriter.openExisting(path, sync=False, recover=False) as log:
        log.append(step=2, time=2.0, pH=7.0, states=[1, 1])

    assert os.path.getsize(path) > size_before          # appended at the end, nothing was removed
    records = loadLog(path, statesAsDict=False)["records"]
    assert [r["step"] for r in records] == [1, 2]


@pytest.mark.parametrize("offset, match", [
    (0, "magic"),                       # first byte of the magic
    (8, "Unsupported version"),         # the version field
    (20, "CRC"),                        # first byte of the header payload, so the CRC does not match
])
def test_corrupt_header_rejected(tmp_path, offset, match):
    # A changed byte in the magic, the version or the payload must be detected when the header is
    # read, before any record is returned. The header CRC protects the payload. The magic and the
    # version are checked first.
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
    # Damage the stored CRC of the last record, which is in the 4 bytes before its commit marker. A
    # lenient read returns the records before it and stops. A strict read raises.
    path = str(tmp_path / "rec_crc.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
        log.append(step=2, time=2.0, pH=7.0, states=[1, 1])

    with open(path, "r+b") as f:
        f.seek(-8, os.SEEK_END)             # the CRC is bytes[-8:-4], the commit marker bytes[-4:]
        original = f.read(1)
        f.seek(-8, os.SEEK_END)
        f.write(bytes([original[0] ^ 0xFF]))

    lenient = loadLog(path, statesAsDict=False)["records"]
    assert [r["step"] for r in lenient] == [1]              # the good record is kept, the damaged one is dropped
    with pytest.raises(ValueError, match="CRC"):
        loadLog(path, strict=True)


def test_truncated_trailing_record_strict_raises_lenient_stops(tmp_path):
    # The last record has a correct length but its payload is cut short. A lenient read ignores it
    # and a strict read raises.
    path = str(tmp_path / "torn_strict.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 1])

    payload_len = RECORD_FIXED.size + U64.size + 2 * 2      # 2 residues
    with open(path, "ab") as f:
        f.write(REC_MAGIC)
        f.write(U64.pack(payload_len))                      # a correct length
        f.write(b"\x00\x00")                                # but far less than the payload

    lenient = loadLog(path, statesAsDict=False)["records"]
    assert [r["step"] for r in lenient] == [1]
    with pytest.raises((EOFError, ValueError)):
        loadLog(path, strict=True)


def test_corrupt_record_commit_marker_lenient_stops_strict_raises(tmp_path):
    # The last record is written completely, but its commit marker (the last 4 bytes) is overwritten
    # with a wrong value. The record was therefore never committed. A lenient read drops it and a
    # strict read raises.
    path = str(tmp_path / "rec_commit.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
        log.append(step=2, time=2.0, pH=7.0, states=[1, 1])

    with open(path, "r+b") as f:
        f.seek(-4, os.SEEK_END)             # the commit marker "DONE" (REC_COMMIT)
        f.write(b"XXXX")                    # 4 bytes that are not "DONE"

    lenient = loadLog(path, statesAsDict=False)["records"]
    assert [r["step"] for r in lenient] == [1]              # the uncommitted record is dropped
    with pytest.raises((EOFError, ValueError)):
        loadLog(path, strict=True)


def _layout_sizes(tmp_path):
    """Return (header_size, record_size) for the default header with 2 residues.

    The sizes are measured on disk, so the offsets of the cut records below do not depend on a
    hard-coded binary layout."""
    hdr = str(tmp_path / "_probe_hdr.logbin")
    CpHMDLogWriter.create(hdr, _header(), overwrite=True, sync=False).close()
    header_size = os.path.getsize(hdr)
    rec = str(tmp_path / "_probe_rec.logbin")
    with CpHMDLogWriter.create(rec, _header(), overwrite=True, sync=False) as log:
        log.append(step=0, time=0.0, pH=7.0, states=[0, 0])
    return header_size, os.path.getsize(rec) - header_size


def test_open_existing_crc_recovery_finds_a_bitrotted_record(tmp_path):
    # A byte in the payload of a committed record has changed on disk. The layout, the declared
    # length and the commit marker are still valid, and only the stored CRC no longer matches. The
    # recovery scan must detect this, which it cannot if it checks only the layout. The other test
    # of the record CRC covers only the reader.
    header_size, record_size = _layout_sizes(tmp_path)
    path = str(tmp_path / "bitrot.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        for step in (0, 1, 2):
            log.append(step=step, time=float(step), pH=7.0, states=[step % 2, step % 3])
    assert os.path.getsize(path) == header_size + 3 * record_size

    # Change the first payload byte of one record. Magic, length and commit marker stay intact.
    def rot(index):
        with open(path, "r+b") as f:
            f.seek(header_size + index * record_size + len(REC_MAGIC) + U64.size)
            byte = f.read(1)
            f.seek(-1, os.SEEK_CUR)
            f.write(bytes([byte[0] ^ 0xFF]))
    rot(2)

    # Recovery without the CRC check keeps all three records.
    with CpHMDLogWriter.openExisting(path, sync=False, recover=True, checkCRCOnRecover=False):
        pass
    assert os.path.getsize(path) == header_size + 3 * record_size

    # Recovery with the CRC check detects the damage and removes the last record.
    with CpHMDLogWriter.openExisting(path, sync=False) as log:
        assert os.path.getsize(path) == header_size + 2 * record_size
        log.append(step=99, time=99.0, pH=7.0, states=[1, 0])
    assert [r["step"] for r in loadLog(path, statesAsDict=False)["records"]] == [0, 1, 99]

    # Damage that is followed by whole records was not left by a killed job. Cutting the log there
    # would remove those records too.
    rot(1)
    with open(path, "rb") as f:
        before = f.read()
    with pytest.raises(ValueError, match=rf"is damaged at byte {header_size + record_size}, but there are complete records after this position\. "
                                         rf"Continuing the log would delete them"):
        CpHMDLogWriter.openExisting(path, sync=False)
    with open(path, "rb") as f:
        assert f.read() == before


def test_damage_before_whole_records_is_an_error(tmp_path, recwarn):
    header_size, record_size = _layout_sizes(tmp_path)
    log_file = tmp_path / "damaged.logbin"
    path = str(log_file)
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        for step in range(5):
            log.append(step=step, time=float(step), pH=7.0, states=[0, 0])
    whole = log_file.read_bytes()

    readers = lambda: loadLog(path)["records"], lambda: list(iterRecords(path))

    # A killed job leaves part of a record at the end. This gives no warning.
    log_file.write_bytes(whole[:-3])
    assert [[r["step"] for r in read()] for read in readers] == [[0, 1, 2, 3]] * 2
    CpHMDLogWriter.openExisting(path, sync=False).close()
    assert os.path.getsize(path) == header_size + 4 * record_size and not recwarn
    # A block of zeros in the middle, as a failing disk can leave it.
    hole = header_size + 2 * record_size
    log_file.write_bytes(whole[:hole + 4] + bytes(record_size) + whole[hole + record_size + 4:])
    for read in readers:
        with pytest.warns(UserWarning, match=r"damaged\.logbin' is damaged at record 2\. The records before this position were read, and the rest "
                                             r"is left out\.$") as said:
            assert [r["step"] for r in read()] == [0, 1]
        assert len(said) == 1 and not said[0].filename.startswith(os.path.dirname(cph_io.__file__))   # the caller's line
    with pytest.raises(ValueError, match=r"Move the log away and start another one\. The two can be analyzed together\."):
        CpHMDLogWriter.openExisting(path, sync=False)
    with pytest.raises((EOFError, ValueError)):
        loadLog(path, strict=True)
    # The whole records after the damage may also be shifted, because some bytes are missing or part
    # of a record comes before them.
    for content in (whole[:hole] + whole[hole + 7:], whole[:hole + 9] + whole[hole:],
                    whole[:hole + 9] + whole[hole:hole + 11] + whole[-record_size:]):
        log_file.write_bytes(content)
        with pytest.warns(UserWarning, match=r"is damaged at record 2\."):
            assert [r["step"] for r in loadLog(path)["records"]] == [0, 1]
        with pytest.raises(ValueError, match=rf"is damaged at byte {hole}, but there are complete records after this position\. Continuing the log "
                                             rf"would delete them"):
            CpHMDLogWriter.openExisting(path, sync=False)
        assert log_file.read_bytes() == content


def _torn_frame_offsets(record_size):
    """Return cut positions inside the 2nd record, one in each field that the reader reads.

    The positions are in bytes from the start of the record. A strict read raises at each of them,
    and a lenient read stops after the first record."""
    m, length, fixed = len(REC_MAGIC), U64.size, RECORD_FIXED.size
    payload_len = fixed + length + 2 * 2                              # payload of a record with 2 residues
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
    # Cut the 2nd record inside each field that the reader reads. A lenient read returns the first
    # record and stops, and a strict read raises.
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
    # A record magic of the full length but with wrong bytes follows a good record. A lenient read
    # stops and a strict read raises.
    path = str(tmp_path / "bad_magic.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    with open(path, "ab") as f:
        f.write(b"\xff" * len(REC_MAGIC))
    assert [r["step"] for r in loadLog(path, statesAsDict=False)["records"]] == [1]
    with pytest.raises(ValueError, match="Bad record magic"):
        loadLog(path, strict=True)


def test_reader_wrong_payload_length_strict_raises_lenient_stops(tmp_path):
    # The magic is valid but the declared payload length is impossible. A lenient read stops and a
    # strict read raises.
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
    # The header CRC covers only the payload, and the commit marker at the end is a separate check.
    # Damage its last byte, which is after the CRC. Reading the header must then fail.
    path = str(tmp_path / "bad_hdr_commit.logbin")
    CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False).close()
    with open(path, "r+b") as f:
        f.seek(-1, os.SEEK_END)                                      # the last byte of the commit marker
        last = f.read(1)
        f.seek(-1, os.SEEK_END)
        f.write(bytes([last[0] ^ 0xFF]))
    with pytest.raises(ValueError, match="commit marker"):
        readHeader(path)


def test_header_keeps_insertion_codes_and_sorted_flag(tmp_path):
    residues = _header()["residues"]
    with_code = {"0": {**residues["0"], "insertionCode": "A"}, "1": residues["1"]}
    header, ids = _decode_header_payload(_encode_header_payload(_header(residues=with_code, sortedByPH=True)))
    assert ids == ["0", "1"] and header["sortedByPH"] is True
    assert [residue["insertionCode"] for residue in header["residues"].values()] == ["A", ""]
    assert header["residues"]["0"] == {**with_code["0"], "protonCounts": None}
    # A log without insertion codes and without sorting has the same bytes as before these existed.
    plain = _encode_header_payload(_header())
    assert plain == _encode_header_payload(_header(residues={key: {**own, "insertionCode": ""} for key, own in residues.items()},
                                                   sortedByPH=False))
    assert _decode_header_payload(plain)[0]["sortedByPH"] is False and b"{" not in plain


def test_header_keeps_proton_counts_of_states():
    residues = _header()["residues"]
    with_counts = {"0": residues["0"], "1": {**residues["1"], "protonCounts": [2, 1, 1]}}
    header, _ = _decode_header_payload(_encode_header_payload(_header(residues=with_counts)))
    assert [residue["protonCounts"] for residue in header["residues"].values()] == [None, [2, 1, 1]]
    with pytest.raises(ValueError, match="Residue 1 has 3 states, but protonCounts has 2"):
        _encode_header_payload(_header(residues={"0": residues["0"], "1": {**residues["1"], "protonCounts": [2, 1]}}))
    # A log without proton counts matches the same residues. A log with other counts does not.
    older, other = _decode_header_payload(_encode_header_payload(_header()))[0], _header(residues={**with_counts, "1": {**with_counts["1"], "protonCounts": [1, 0, 0]}})
    other = _decode_header_payload(_encode_header_payload(other))[0]
    tables = [own["residues"] for own in (header, older, other)]
    assert [[_sameResidues(one, two) for two in tables] for one in tables] == [[True, True, False], [True, True, True], [False, True, True]]
    assert not _sameResidues(tables[0], {"1": tables[0]["1"]}) and not _sameResidues({}, tables[0])
    renamed = {**tables[1], "0": {**tables[1]["0"], "resSeq": 11}}
    assert not _sameResidues(tables[0], renamed) and not _sameResidues(renamed, tables[1])


def test_decode_header_payload_rejects_trailing_bytes():
    # Bytes left over after the residue table mean that the header is malformed.
    payload = _encode_header_payload(_header())
    _decode_header_payload(payload)                                  # the unchanged payload is decoded
    with pytest.raises(ValueError, match="trailing bytes"):
        _decode_header_payload(payload + b"\x00")


@pytest.mark.parametrize("states, exc", [
    ({}, KeyError),                     # dict without the residue
    ({"9": 0}, KeyError),               # dict with a residue that is not in the header
    ([], ValueError),                   # list too short
    ([0, 1], ValueError),               # list too long (the header has 1 residue)
    (5, TypeError),                     # neither a mapping nor a sequence
    ("0", TypeError),                   # a str is not accepted for the states
    ([40000], ValueError),             # state index above the int16 range
    ([-40000], ValueError),            # state index below the int16 range
])
def test_invalid_states_rejected(tmp_path, states, exc):
    # append() checks the states against the residues of the header before it writes anything: that
    # no residue is missing, and the length, the type and the int16 range.
    path = str(tmp_path / "bad_states.logbin")
    with CpHMDLogWriter.create(path, _header1(), overwrite=True, sync=False) as log:
        with pytest.raises(exc):
            log.append(step=1, time=1.0, pH=7.0, states=states)


def test_state_index_at_int16_bounds_roundtrips(tmp_path):
    # States are stored as signed int16, so the largest and smallest values must survive a round
    # trip.
    path = str(tmp_path / "bounds.logbin")
    with CpHMDLogWriter.create(path, _header1(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[32767])
        log.append(step=2, time=2.0, pH=7.0, states=[-32768])

    states = [r["states"]["0"] for r in loadLog(path)["records"]]
    assert states == [32767, -32768]


def test_append_after_close_raises(tmp_path):
    # A closed writer must not accept another record.
    path = str(tmp_path / "closed.logbin")
    log = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    log.close()
    with pytest.raises(ValueError, match="closed"):
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])


@pytest.mark.parametrize("sync", [False, True])
def test_writer_refuses_log_changed_by_another_writer(tmp_path, sync):
    # Every writer has its own position in the file, so two writers overwrite each other's records.
    # A writer stops if the file is longer or shorter than it left it.
    path = str(tmp_path / "shared.logbin")
    first = CpHMDLogWriter.create(path, _header(), sync=sync)
    first.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    first.flush()
    second = CpHMDLogWriter.openExisting(path, sync=sync)    # its position is after the record of step 1
    second.append(step=2, time=2.0, pH=7.0, states=[1, 1])
    second.flush()
    with pytest.raises(RuntimeError, match=r"shared\.logbin' has.*bytes, but this writer left it with"):
        first.append(step=3, time=3.0, pH=7.0, states=[0, 2])
    with pytest.raises(RuntimeError, match="This writer stops writing"):
        first.append(step=3, time=3.0, pH=7.0, states=[0, 2])   # it is refused again on a second try
    first.close()
    second.append(step=4, time=4.0, pH=7.0, states=[1, 0])   # the other writer is now alone and continues
    second.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 2, 4]

    # A file that is shortened while a writer has it open is refused in the same way, for example if
    # it is emptied from a shell.
    log = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=sync)
    log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    log.flush()
    with open(path, "r+b") as handle:
        handle.truncate(os.path.getsize(path) - 3)
    with pytest.raises(RuntimeError, match="Something else has written to it or shortened it"):
        log.append(step=2, time=2.0, pH=7.0, states=[0, 0])
    log.close()


def test_refused_writer_does_not_write_its_buffer(tmp_path):
    # Without a flush a record stays in the buffer of its writer. Closing that writer would write it
    # at the writer's position, over the record that the other writer put there in the meantime.
    path = str(tmp_path / "shared.logbin")
    first = CpHMDLogWriter.create(path, _header(), sync=False)
    first.append(step=1, time=1.0, pH=7.0, states=[0, 0])    # stays in the buffer of the first writer
    second = CpHMDLogWriter.openExisting(path, sync=False)
    second.append(step=2, time=2.0, pH=7.0, states=[1, 1])
    second.flush()                                           # written to disk, where step 1 would go
    with pytest.raises(RuntimeError, match="Two writers on one log"):
        first.append(step=3, time=3.0, pH=7.0, states=[0, 2])
    first.flush()
    first.close()
    second.append(step=4, time=4.0, pH=7.0, states=[1, 0])
    second.close()
    assert [(r["step"], r["states"]) for r in loadLog(path)["records"]] == [(2, {"0": 1, "1": 1}),
                                                                             (4, {"0": 1, "1": 0})]


def test_single_writer_is_never_refused(tmp_path):
    # Many records are written through a symbolic link, with flushes at irregular points or none,
    # while another reader reads the log. The content must be right however the buffer is emptied.
    target = tmp_path / "long.logbin"
    link = tmp_path / "link.logbin"
    link.symlink_to(target)
    with CpHMDLogWriter.create(str(link), _header(), overwrite=True, sync=False) as log:
        for step in range(3000):                              # enough to fill the buffer several times
            log.append(step=step, time=0.0, pH=7.0, states=[step % 2, step % 3])
            if step % 700 == 0:
                log.flush()
                assert loadLog(str(target))["records"][-1]["step"] == step
    with CpHMDLogWriter.openExisting(str(target), sync=True) as log:
        log.append(step=3000, time=0.0, pH=7.0, states=[0, 0])
    assert [r["step"] for r in loadLog(str(link))["records"]] == list(range(3001))


def test_int_keyed_states_dict_roundtrips(tmp_path):
    # The header stores residue ids as strings of numbers. A dict of states with int keys must also
    # work (the fallback for int keys in _get_state_value).
    path = str(tmp_path / "intkeys.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states={0: 1, 1: 2})   # int keys instead of "0" and "1"

    rec = loadLog(path, statesAsDict=True)["records"][0]
    assert rec["states"] == {"0": 1, "1": 2}


def test_append_record_matches_append(tmp_path):
    # appendRecord takes a dict and writes the same record as append with keywords.
    path = str(tmp_path / "adapter.logbin")
    with CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False) as log:
        log.appendRecord({"step": 7, "time": 3.5, "pH": 6.2, "states": {"0": 1, "1": 0}})

    rec = loadLog(path)["records"][0]
    assert (rec["step"], rec["time"], rec["pH"]) == (7, pytest.approx(3.5), pytest.approx(6.2))
    assert rec["states"] == {"0": 1, "1": 0}


def test_sync_true_roundtrips(tmp_path):
    # The other tests use sync=False to be fast. This one uses the default, with an fsync after
    # every record.
    path = str(tmp_path / "synced.logbin")
    with CpHMDLogWriter.create(path, _header(), sync=True) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[1, 2])

    assert loadLog(path)["records"][0]["states"] == {"0": 1, "1": 2}


def test_flush_makes_records_readable_while_the_log_is_open(tmp_path):
    # With sync=False a record stays in the buffer of the writer. A reader sees it only after a
    # flush, and it is lost if the process is killed before that. FrameLogReporter relies on flush
    # to keep the log in step with the trajectory without an fsync for every frame.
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
    log.flush()                                           # does nothing once the log is closed
    assert len(loadLog(path)["records"]) == 2


def test_format_distinguishes_frame_and_protonation_logs(tmp_path):
    # These strings are written into every log. If one is changed, existing logs are no longer
    # recognized.
    assert PROTONATION_LOG_FORMAT == "CpHMD_protonation_states_v1"
    assert FRAME_LOG_FORMAT == "CpHMD_trajectory_frames_v1"
    sweeps, frames = str(tmp_path / "run.pro"), str(tmp_path / "run.frames.pro")
    CpHMDLogWriter.create(sweeps, _header(), sync=False).close()
    CpHMDLogWriter.create(frames, _header(format=FRAME_LOG_FORMAT), sync=False).close()
    assert isFrameLog(readHeader(frames)) and isFrameLog(loadLog(frames))
    assert not isFrameLog(readHeader(sweeps)) and not isFrameLog({})


def test_a_record_without_a_ph_marks_an_unknown_frame(tmp_path):
    # FrameLogReporter writes a placeholder for a frame that has no record. It survives a round
    # trip, keeps its place among the records, and is recognized by its pH alone.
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
    # Use a small chunk size, so that both int16 arrays span several chunks. These are the states of
    # a record, which have a CRC (10 > 4), and possible_states, which has none (9 > 4). A wrong
    # chunk count, or a CRC that is not carried over between chunks, would corrupt the data.
    monkeypatch.setattr(cph_io, "CHUNK_ITEMS", 4)

    residues = {
        str(i): {"name": "AS4", "chain": "A", "resSeq": i, "possible_states": [0, 1]}
        for i in range(10)
    }
    residues["0"]["possible_states"] = list(range(9))       # read without a CRC
    states = [i % 2 for i in range(10)]                     # read with a CRC

    path = str(tmp_path / "chunks.logbin")
    with CpHMDLogWriter.create(path, _header(residues=residues), overwrite=True, sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=states)

    decoded = loadLog(path, statesAsDict=False)
    assert decoded["residues"]["0"]["possible_states"] == list(range(9))
    assert decoded["records"][0]["states"] == states


def test_writer_of_removed_or_replaced_log_is_refused(tmp_path):
    # A removed file keeps its length and still accepts data, which is then lost. The writer detects
    # this because the file has no name anymore.
    path = str(tmp_path / "gone.logbin")
    log = CpHMDLogWriter.create(path, _header(), sync=False)
    log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    log.flush()
    os.remove(path)
    with pytest.raises(RuntimeError, match=r"gone\.logbin' was removed after this writer had opened it"):
        log.append(step=2, time=2.0, pH=7.0, states=[0, 0])
    with pytest.raises(RuntimeError, match="This writer stops writing"):
        log.append(step=2, time=2.0, pH=7.0, states=[0, 0])
    log.close()
    assert not os.path.exists(path)

    # Another log is created at the same path, with the same length as the file of the first writer.
    # The length alone does not show the change.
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

    # A file that already had no name when the writer got it, such as a temporary file, is written
    # normally.
    import tempfile
    with tempfile.TemporaryFile(dir=tmp_path) as handle:
        handle.write(open(path, "rb").read())
        nameless = CpHMDLogWriter(path, handle, readHeader(path), ["0", "1"], sync=False)
        nameless.append(step=12, time=3.0, pH=7.0, states=[0, 0])
        nameless.flush()
        assert handle.tell() > os.path.getsize(path)


def test_writer_keeps_writing_to_renamed_log(tmp_path):
    # A log that is renamed while it is written is still written, under its new name. A file that is
    # then put at the old path is a different file, and its length does not matter to this writer.
    path, kept = str(tmp_path / "run.logbin"), str(tmp_path / "kept.logbin")
    log = CpHMDLogWriter.create(path, _header(), sync=False)
    log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    log.flush()
    os.rename(path, kept)
    log.append(step=2, time=2.0, pH=7.0, states=[0, 0])    # no file at the old path
    log.flush()
    with open(path, "wb") as other:
        other.write(b"something else")
    log.append(step=3, time=3.0, pH=7.0, states=[0, 0])    # another file at the old path
    log.close()
    assert [r["step"] for r in loadLog(kept)["records"]] == [1, 2, 3]
    assert open(path, "rb").read() == b"something else"


def test_buffered_records_do_not_overwrite_other_writer(tmp_path):
    # With sync=False records stay in the buffer until a flush or the close. Two writers may then
    # both append without seeing each other. The one that writes its buffer second would overwrite
    # the records of the first.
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
    second.close()                                           # closed anyway, and without another error
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 2, 3]

    # The same happens at a flush, after which the writer writes nothing more.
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

    # A writer with an empty buffer is closed without an error, whatever happened to its file,
    # because it can do no harm. An example is a reporter that still exists while another one
    # continues its log.
    idle = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    idle.append(step=1, time=0.0, pH=7.0, states=[0, 0])
    idle.flush()
    with CpHMDLogWriter.openExisting(path, sync=False) as other:
        other.append(step=2, time=0.0, pH=7.0, states=[0, 0])
    idle.flush()
    idle.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 2]


def test_refused_writer_drops_buffer_without_descriptor(tmp_path, monkeypatch):
    # The buffer of a refused writer must not reach the file when the writer is closed. For this,
    # the file under the buffer is closed. This needs no new file descriptor, which a process
    # without free descriptors could not open, and it leaves none open.
    path = str(tmp_path / "shared.logbin")
    first = CpHMDLogWriter.create(path, _header(), sync=False)
    first.append(step=1, time=1.0, pH=7.0, states=[0, 0])    # stays in the buffer
    second = CpHMDLogWriter.openExisting(path, sync=False)
    second.append(step=2, time=2.0, pH=7.0, states=[1, 1])
    second.flush()

    def none_left(*args, **kwargs):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(os, "open", none_left)
    with pytest.raises(RuntimeError, match="Two writers on one log"):
        first.append(step=3, time=3.0, pH=7.0, states=[0, 2])
    monkeypatch.undo()
    assert first._file.closed                                # closed immediately, not only with the writer
    first.close()
    second.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [2]


def test_existing_file_is_not_replaced_without_overwrite(tmp_path):
    # Without overwrite a log is created only if no file exists, also through a symbolic link. If
    # the target of the link does not exist, the log is written through the link. If it exists, the
    # log is refused.
    target, link = tmp_path / "target.logbin", tmp_path / "link.logbin"
    link.symlink_to(target)
    CpHMDLogWriter.create(str(link), _header(), sync=False).close()
    assert link.is_symlink() and loadLog(str(target))["records"] == []
    for path in (link, target):
        with pytest.raises(FileExistsError):
            CpHMDLogWriter.create(str(path), _header(), sync=False)
    # A file that is not a regular file also counts as existing. A device is written to only if the
    # caller asks for it.
    with pytest.raises(FileExistsError):
        CpHMDLogWriter.create(os.devnull, _header(), sync=False)


@pytest.mark.parametrize("length", [2**64 - 1, 2**40, 10**6])
def test_impossible_header_length_is_refused_as_damage(tmp_path, length):
    # The damaged length must not be used to read from the file. 2**40 bytes would raise a
    # MemoryError and 2**64 - 1 an OverflowError, and neither says that the header is damaged.
    path = tmp_path / "length.logbin"
    CpHMDLogWriter.create(str(path), _header(), sync=False).close()
    content = bytearray(path.read_bytes())
    content[12:20] = U64.pack(length)                        # after the magic and the version
    path.write_bytes(bytes(content))
    with pytest.raises(ValueError, match=f"has {length} bytes, but the file contains only"):
        readHeader(str(path))
    with pytest.raises(ValueError, match="the header has"):
        CpHMDLogWriter.openExisting(str(path))
    assert path.read_bytes() == bytes(content)


@pytest.mark.parametrize("content", [
    b"",                    # empty file
    b"CPHMDLG1",            # magic only, no version
    b"CPHMDLG1\x01\x00",    # magic + a partial version field
])
def test_read_header_on_truncated_file_raises(tmp_path, content):
    # A file shorter than a full header must raise an error instead of returning wrong data.
    path = tmp_path / "trunc.logbin"
    path.write_bytes(content)
    with pytest.raises((EOFError, ValueError)):
        readHeader(str(path))


def test_truncated_header_error_names_what_is_missing(tmp_path):
    # If the file ends inside the payload, the length is larger than the file, and it is reported as
    # a damaged length. If the payload is complete, the checksum or the commit marker is reported as
    # missing.
    path = tmp_path / "cut.logbin"
    CpHMDLogWriter.create(str(path), _header(), sync=False).close()
    whole = path.read_bytes()
    fixed = 20                                               # magic, version and length
    length = U64.unpack(whole[12:fixed])[0]
    assert len(whole) == fixed + length + 4 + len(cph_io.HEADER_COMMIT)
    path.write_bytes(whole[:fixed + length - 5])             # five bytes of the payload are missing
    with pytest.raises(ValueError, match=f"has {length} bytes, but the file contains only {length - 5} more"):
        readHeader(str(path))
    for kept in (fixed + length, fixed + length + 2, len(whole) - 1):
        path.write_bytes(whole[:kept])
        with pytest.raises(ValueError, match="is damaged: Expected 4 bytes, got"):
            readHeader(str(path))


@pytest.mark.parametrize("read", [readHeader, loadLog, lambda path: list(iterRecords(path))],
                         ids=["readHeader", "loadLog", "iterRecords"])
@pytest.mark.parametrize("content", [b"", b"a text file, and no log at all\n"], ids=["empty", "text"])
def test_error_names_file_that_is_not_a_log(tmp_path, read, content):
    path = tmp_path / "notes.txt"
    path.write_bytes(content)
    for name in (str(path), path):
        with pytest.raises(ValueError, match=r"notes\.txt' is not a protonation or frame log, or is damaged: "):
            read(name)


def test_failed_creation_leaves_no_file(tmp_path, monkeypatch):
    # If the header cannot be written (a full disk), or the creation is interrupted, the new file is
    # removed. The next attempt is then not blocked by it.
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

    # A symbolic link that cannot be resolved is reported as such, and not as an existing log.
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
def test_interrupt_after_file_creation_leaves_no_file(tmp_path, monkeypatch, stop, overwrite,
                                                                           through):
    # An interrupt can arrive at any point, also after the file exists but before the function has
    # recorded it. The file must be removed wherever the call is stopped, also if an old log was
    # removed to make room. The function that creates the file removes it, and so does create(),
    # which calls that function. Both are tested, the function on its own.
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
def test_second_interrupt_during_removal_leaves_no_log(tmp_path, monkeypatch, first, second,
                                                                       through):
    # A second Ctrl-C may stop the removal of the unfinished file, or the check of the file before
    # it. The function that created the file has stored its name where create() finds it. It takes
    # the name out only when the file is gone. create() therefore removes what the function could
    # not remove, whether it is a whole header or an empty file. An interrupted check does not keep
    # the file either, because this call created it just before.
    path = tmp_path / "new.logbin"
    unlink, descriptor, stopped = os.unlink, os.open, []

    def interrupted(handle):
        raise KeyboardInterrupt

    def opened(name, mode="r", *args, **kwargs):
        if "x" in mode and first == "when the file has just been made":
            open(name, mode, *args, **kwargs).close()
            raise KeyboardInterrupt
        return open(name, mode, *args, **kwargs)

    def looked_at(name, flags, *args, **kwargs):           # the check opens the file for reading with os.open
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
    else:                                                  # called on its own, the function reports what it left
        assert made == [os.path.realpath(path)] and path.exists()


@pytest.mark.parametrize("stop", [OSError(errno.EMFILE, "Too many open files"), KeyboardInterrupt()],
                         ids=["no descriptor", "interrupt"])
def test_log_that_gets_no_writer_is_removed(tmp_path, monkeypatch, stop):
    # The header is written but the log cannot be opened for appending. A log with only a header and
    # no writer would block the next attempt, like a file of another program.
    path = tmp_path / "new.logbin"

    def fails(cls, path, **options):
        raise stop

    monkeypatch.setattr(CpHMDLogWriter, "openExisting", classmethod(fails))
    for overwrite in (False, True, True):                  # in the third pass there is no old file
        with pytest.raises(type(stop)):
            CpHMDLogWriter.create(str(path), _header(), overwrite=overwrite, sync=False)
        assert list(tmp_path.iterdir()) == []
    # The call does not remove what it did not create, such as a pipe that the header was written
    # into.
    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)    # so that opening the pipe for writing does not block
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


def test_interrupt_between_header_and_open_leaves_no_log(tmp_path):
    # create() writes the header and then opens the log for appending. There must be no gap between
    # the two. An interrupt right after the first step still finds the name of the file, so that
    # create() can remove it. A trace function raises the interrupt at the first line of create()
    # after the header is written.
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


def test_file_created_concurrently_is_not_removed(tmp_path, monkeypatch):
    # The path is free when it is checked but taken when the file is created. The exclusive open
    # then fails, and the file at the path, which is another log, is kept.
    path = tmp_path / "taken.logbin"
    with CpHMDLogWriter.create(str(path), _header(system_name="another's"), sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    monkeypatch.setattr(os.path, "lexists", lambda name: False)      # the file did not exist at the check
    with pytest.raises(FileExistsError):
        CpHMDLogWriter.create(str(path), _header(), sync=False)
    taken = loadLog(str(path))
    assert taken["system_name"] == "another's" and [r["step"] for r in taken["records"]] == [1]
    # The same holds if the other file contains exactly the bytes that this call would have written.
    # The failed open shows that the file belongs to another, so it is not examined.
    same = tmp_path / "same.logbin"
    same.write_bytes(_another_log(same, 0))
    with pytest.raises(FileExistsError):
        CpHMDLogWriter.create(str(same), _header(), sync=False)
    monkeypatch.undo()
    assert loadLog(str(same))["records"] == []


def _another_log(path, records=1, **header):
    """Write a log as another process would, from its bytes and without any function of the module."""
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
def test_cleanup_keeps_file_put_there_by_another(tmp_path, monkeypatch,
                                                                                        theirs, stop):
    # Two processes replace the same log at the same moment. The second removes the file of the
    # first and creates its own, after the first has written its header and before the first opens
    # the log. The first cannot continue. It may then only remove what it created, a file with its
    # header alone. The file at the path belongs to the second.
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
            return opening(cls, name, **options)           # the first process now reads a log that is not its own
        raise stop()

    monkeypatch.setattr(CpHMDLogWriter, "openExisting", classmethod(the_second_replaces_it_first))
    if stop is OSError and theirs.endswith("a record"):
        # This changes if the file of the second process is already a log with records. Two writers
        # then use one log. That problem is older than this case, and it has to be solved by whoever
        # gave two processes the same path.
        CpHMDLogWriter.create(str(path), _header(), overwrite=True, sync=False).close()
    else:
        with pytest.raises((stop, EOFError, ValueError)):
            CpHMDLogWriter.create(str(path), _header(), overwrite=True, sync=False)
    assert path.read_bytes() == content


@pytest.mark.parametrize("when", ["before the header is written out", "after it"])
def test_cleanup_keeps_pipe_at_the_log_path(tmp_path, monkeypatch, when):
    # The call created a regular file. A pipe that is at the path when the call is stopped belongs
    # to another, however it got there. It is kept. The check must not wait for a writer either, as
    # opening a pipe for reading normally does.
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


def test_interrupt_before_refusal_keeps_existing_log(tmp_path, monkeypatch):
    # With overwrite=False and an existing file the call will raise FileExistsError. An interrupt
    # before the open has failed must not remove that file, even if it contains exactly the header
    # that this call would have written.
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
def test_cleanup_keeps_unreadable_file(tmp_path, monkeypatch):
    # The call removes only files that it has examined. A file that cannot be read is kept.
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


def test_created_file_list_names_only_own_file(tmp_path, monkeypatch):
    # The list of the caller names the files to remove. It must not name a file that another process
    # created between the last check and the open.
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

    # If the list is used a second time, it must also not name a log that this call refused to
    # replace.
    if os.geteuid() != 0:
        os.chmod(path, 0o400)
        made = [path]
        with pytest.raises(PermissionError):
            cph_io._write_new_file(path, _header(), overwrite=True, made=made)
        assert made == [] and open(path, "rb").read() == theirs
        os.chmod(path, 0o600)
    os.remove(path)

    # It must still name a file of this call that could not be removed.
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
def test_path_naming_no_file_is_refused_before_replacing(tmp_path, ending):
    # When the file is created, 'run.logbin/' is read as 'run.logbin', but it is used as it is when
    # the log is opened. The existing log would be replaced and the new one then removed.
    path = tmp_path / "run.logbin"
    with CpHMDLogWriter.create(str(path), _header(system_name="kept"), sync=False) as log:
        log.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    for overwrite in (False, True):
        for name in (str(path) + ending, str(tmp_path / "new.logbin") + ending, ""):
            with pytest.raises(ValueError, match="The log path '.*' is not a valid file"):
                CpHMDLogWriter.create(name, _header(), overwrite=overwrite, sync=False)
    kept = loadLog(str(path))
    assert kept["system_name"] == "kept" and [r["step"] for r in kept["records"]] == [1]
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["run.logbin"]
    # No file name contains a NUL byte. The message must say this and not mention directories.
    for name in (str(path) + "\0", os.fsencode(str(path)) + b"\0", "a\0b"):
        with pytest.raises(ValueError, match=r"is not a valid file name, because it contains a NUL character\.$"):
            CpHMDLogWriter.create(name, _header(), overwrite=True, sync=False)
    with pytest.raises(ValueError, match=r"is not a valid file name, because an empty path, or one that ends in a separator or in '\.' or '\.\.', "
                                         r"belongs to a directory\.$"):
        CpHMDLogWriter.create(str(path) + os.sep, _header(), overwrite=True, sync=False)
    assert loadLog(str(path))["system_name"] == "kept"


@pytest.mark.parametrize("through, error", [("missing", FileNotFoundError), ("run.logbin", NotADirectoryError),
                                            ("a_file", NotADirectoryError)])
@pytest.mark.parametrize("direct", [False, True])
def test_unopenable_path_does_not_replace_log(tmp_path, monkeypatch, through, error,
                                                                            direct):
    # os.path.realpath() turns 'missing/../run.logbin' into 'run.logbin', and this finds the file to
    # create. The system cannot open the log under the given name if the directory 'missing' does
    # not exist or is a file. The existing log would be removed, a new one created, and that one
    # removed again because it cannot be opened.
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
            # and no new log is created at a place other than the given name
            new = os.path.join(os.path.dirname(name), os.fsencode("new.logbin") if isinstance(name, bytes) else "new.logbin")
            with pytest.raises(error):
                cph_io._write_new_file(new, _header(), overwrite=overwrite)
    # a file is used as a directory, without '..' after it
    with pytest.raises(NotADirectoryError):
        CpHMDLogWriter.create(os.path.join("a_file", "new.logbin"), _header(), overwrite=True, sync=False)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["a_file", "run.logbin"]
    assert (tmp_path / "a_file").read_text() == "kept"
    # through a real directory the log is replaced as under its plain name
    (tmp_path / "results").mkdir()
    CpHMDLogWriter.create(os.path.join("results", os.pardir, "run.logbin"), _header(system_name="second"),
                          overwrite=True, sync=False).close()
    assert loadLog("run.logbin")["system_name"] == "second" and loadLog("run.logbin")["records"] == []


@pytest.mark.parametrize("target, error", [("missing/../run.logbin", FileNotFoundError),
                                           ("a_file/../run.logbin", NotADirectoryError),
                                           ("run.logbin/", NotADirectoryError)])
def test_unfollowable_link_does_not_replace_log(tmp_path, monkeypatch, target, error):
    # The target of a link is a path like any other. os.path.realpath() resolves each of these to
    # 'run.logbin', but the system does not. The existing log would be removed for a new one that
    # cannot be opened under the given name.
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
    # A link that the system can follow is written through.
    os.symlink("run.logbin", "another")
    CpHMDLogWriter.create("another", _header(system_name="second"), overwrite=True, sync=False).close()
    assert os.path.islink("another") and loadLog("run.logbin")["system_name"] == "second"


def test_log_path_may_be_str_bytes_or_path(tmp_path):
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
    # A path that names no file is refused in all three cases.
    for name in (str(tmp_path) + os.sep, os.fsencode(str(tmp_path)) + os.fsencode(os.sep),
                 pathlib.Path(tmp_path) / os.pardir):
        assert cph_io._names_no_file(name)
        with pytest.raises(ValueError, match="is not a valid file"):
            CpHMDLogWriter.create(name, _header(), sync=False)


def test_cleanup_opens_only_regular_files_without_leaks(tmp_path, monkeypatch):
    # The call created a regular file. A pipe, a link or a directory that is at the path when the
    # call is stopped belongs to another. It is not opened, because a process may be waiting at the
    # other end of a pipe, and a link leads to a file elsewhere. It is kept, and the check reports
    # that nothing of this call is left.
    header = cph_io._header_bytes(_header())
    opened = []
    plain_open = os.open

    def recording(path, flags, *args, **kwargs):
        descriptor = plain_open(path, flags, *args, **kwargs)
        opened.append((os.fspath(path), flags, descriptor))
        return descriptor

    monkeypatch.setattr(os, "open", recording)
    target, link, pipe, directory = (str(tmp_path / name) for name in ("target", "link", "pipe", "directory"))
    with open(target, "wb") as handle:                       # the content that an unfinished file of this call would have
        handle.write(header[:20])
    os.symlink(target, link)
    os.mkfifo(pipe)
    os.mkdir(directory)
    for other in (link, pipe, directory):
        assert cph_io._remove_unfinished(other, header) is True
        assert os.path.lexists(other)
    assert opened == [] and os.path.islink(link) and open(target, "rb").read() == header[:20]
    # The file of the call is opened without blocking and without following a link, then read and
    # removed. Its descriptor is closed.
    assert cph_io._remove_unfinished(target, header) is True and not os.path.exists(target)
    (name, flags, descriptor), = opened
    assert name == target
    for flag in ("O_NONBLOCK", "O_NOFOLLOW"):
        assert hasattr(os, flag) and flags & getattr(os, flag), flag
    with pytest.raises(OSError):
        os.fstat(descriptor)
    # A directory replaces the file between the check and the open. The descriptor returned by the
    # open is closed once it turns out not to belong to a regular file.
    del opened[:]
    monkeypatch.setattr(os, "lstat", lambda path, **options: os.stat(__file__))   # "a regular file"
    assert cph_io._remove_unfinished(directory, header) is True and os.path.isdir(directory)
    (name, flags, descriptor), = opened
    with pytest.raises(OSError):
        os.fstat(descriptor)
    # The same with a pipe. The opened object is checked again for being a regular file, so the pipe
    # is not read and is kept. A pipe with no writer reads as empty, and an unfinished file of the
    # call may also be empty.
    del opened[:]
    assert cph_io._remove_unfinished(pipe, header) is True and stat.S_ISFIFO(os.stat(pipe).st_mode)
    (name, flags, descriptor), = opened
    with pytest.raises(OSError):
        os.fstat(descriptor)


def test_failed_removal_does_not_hide_original_error(tmp_path, monkeypatch):
    # The unfinished file cannot be removed either. The error must still report why the log was not
    # written, because that is what the user can act on.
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
def test_overwrite_respects_file_and_directory_permissions(tmp_path):
    # create(overwrite=True) removes the log and creates a new file, which only needs a writable
    # directory. A write-protected log is kept anyway, as when logs were emptied in place. A log in
    # a directory that is not writable also stays, whatever its own permissions are.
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


def test_overwrite_makes_new_file_and_stops_old_writer(tmp_path):
    # create(overwrite=True) replaces a log that a writer still has open. If the file were emptied
    # in place, it would still be the file of the old writer. Once it reached the length that the
    # old writer left, that writer would write into the new log.
    path = str(tmp_path / "replaced.logbin")
    old = CpHMDLogWriter.create(path, _header(), sync=False)
    old.append(step=1, time=1.0, pH=7.0, states=[0, 0])
    old.flush()
    new = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    new.append(step=101, time=1.0, pH=7.0, states=[1, 1])
    new.flush()
    assert os.path.getsize(path) == os.lseek(old._file.fileno(), 0, os.SEEK_CUR)   # the length does not show the change
    with pytest.raises(RuntimeError, match="was removed after this writer had opened it, or another file"):
        old.append(step=2, time=2.0, pH=7.0, states=[0, 0])
    old.close()
    new.append(step=102, time=2.0, pH=7.0, states=[1, 0])
    new.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [101, 102]

    # Through a symbolic link, the file that the link points to is replaced, and the link is kept.
    target, link = tmp_path / "target.logbin", tmp_path / "link.logbin"
    link.symlink_to(target)
    CpHMDLogWriter.create(str(link), _header(), sync=False).close()
    CpHMDLogWriter.create(str(link), _header(system_name="second"), overwrite=True, sync=False).close()
    assert link.is_symlink() and loadLog(str(target))["system_name"] == "second"

    # A file that is not a regular file is not removed to make room, so a pipe stays a pipe.
    pipe = str(tmp_path / "pipe")
    os.mkfifo(pipe)
    reader = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)      # so that opening the pipe for writing does not block
    try:
        try:
            cph_io._write_new_file(pipe, _header(), overwrite=True)
        except OSError:                                      # a pipe cannot be synced
            pass
        assert stat.S_ISFIFO(os.stat(pipe).st_mode)
    finally:
        os.close(reader)


def test_idle_synced_writer_closes_silently(tmp_path):
    # With sync=True a record is on disk when append() returns. A writer that still exists while
    # another continues its log can then do no harm, and it closes like an idle one.
    path = str(tmp_path / "kept.logbin")
    idle = CpHMDLogWriter.create(path, _header(), sync=True)
    idle.append(step=1, time=0.0, pH=7.0, states=[0, 0])
    with CpHMDLogWriter.openExisting(path, sync=True) as other:
        other.append(step=2, time=0.0, pH=7.0, states=[0, 0])
    idle.flush()
    idle.close()
    assert [r["step"] for r in loadLog(path)["records"]] == [1, 2]


@pytest.mark.parametrize("ask", ["append", "flush", "close"])
def test_buffered_record_for_removed_log_is_refused(tmp_path, ask):
    # The writer has not written anything to the file yet, so the length is as it left it. Only the
    # missing name shows that the file is gone.
    path = str(tmp_path / "gone.logbin")
    log = CpHMDLogWriter.create(path, _header(), sync=False)
    log.append(step=1, time=1.0, pH=7.0, states=[0, 0])     # stays in the buffer
    os.remove(path)
    with pytest.raises(RuntimeError, match="was removed after this writer had opened it"):
        if ask == "append":
            log.append(step=2, time=2.0, pH=7.0, states=[0, 0])
        else:
            getattr(log, ask)()
    log.close()
    assert not os.path.exists(path)


def test_dropped_unclosed_writer_checks_its_file(tmp_path):
    # Python writes out the buffer of a file object when the object is collected. A writer that is
    # dropped with records in its buffer, after another has taken over the log, would overwrite the
    # records of that one.
    path = str(tmp_path / "dropped.logbin")
    first = CpHMDLogWriter.create(path, _header(), sync=False)
    for step in (1, 2):
        first.append(step=step, time=0.0, pH=7.0, states=[0, 0])     # they stay in the buffer
    with CpHMDLogWriter.openExisting(path, sync=False) as second:
        for step in (101, 102, 103):
            second.append(step=step, time=0.0, pH=7.0, states=[1, 1])
    del first
    gc.collect()
    assert [r["step"] for r in loadLog(path)["records"]] == [101, 102, 103]
    # A writer that is alone still writes its records.
    alone = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    alone.append(step=1, time=0.0, pH=7.0, states=[0, 0])
    del alone
    gc.collect()
    assert [r["step"] for r in loadLog(path)["records"]] == [1]


def test_collected_writer_writes_its_buffer_silently(tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(sys, "unraisablehook", lambda unraisable: said.append(unraisable.exc_value))
    # A writer that was never fully set up, as openExisting() leaves one when the file cannot be
    # opened, has nothing to close and reports nothing.
    unfinished = CpHMDLogWriter.__new__(CpHMDLogWriter)
    del unfinished
    gc.collect()
    assert said == []
    # A writer whose file fails while it is closed.
    path = str(tmp_path / "cycle.logbin")
    failing = CpHMDLogWriter.create(path, _header(), sync=False)
    handle, failing._file = failing._file, None            # close() raises an AttributeError
    del failing
    gc.collect()
    handle.close()
    assert said == []
    # A writer in a reference cycle is only found by the garbage collector. The collector finalizes
    # the objects of a cycle in the order of their creation. If it started with the file object, the
    # file would be closed under the writer, and the records in the buffer would be lost or written
    # without a check.
    log = CpHMDLogWriter.create(path, _header(), overwrite=True, sync=False)
    for step in (1, 2):
        log.append(step=step, time=0.0, pH=7.0, states=[0, 0])       # they stay in the buffer
    log.itself = log
    del log
    gc.collect()
    assert said == [] and [r["step"] for r in loadLog(path)["records"]] == [1, 2]
    # It is checked like a writer that is closed normally, so it does not overwrite another's
    # records.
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


def test_writer_checks_its_file_at_interpreter_exit(tmp_path):
    # When the interpreter shuts down, modules are torn down before the last objects. A writer that
    # is closed at that point finds that the module os is gone. It must still check its file, or its
    # buffered records overwrite those of the writer that continued the log.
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
def test_unpackable_record_writes_nothing(tmp_path, bad, error):
    # The magic and the length were already in the buffer when packing the step, time and pH failed,
    # and the records appended after that could not be read.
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
    """Return a simulation with one AS4-like site (2 states) and a water, with a real topology.

    It runs on the Reference platform. test_ncmc uses the same setup, so runNCMCStage really
    switches."""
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
    """Return a simulation with two titratable residues of 2 and 3 states and a real topology.

    The header then contains metadata for several residues and their possible_states. The simulation
    is never swept, so the invented residue with 3 states needs no pKa data."""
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
    """Return a CpHSimulation without a topology, so that the resSeq of the log falls back to
    residueIndex."""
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
# Connection to the simulation: the header
# ---------------------------------------------------------------------------

def _opened_and_closed(sim, path, **label):
    """Open a new log of ``sim`` as a reporter does and close it without a record.

    A reporter opens its log when the simulation first asks when a record is due."""
    reporter = ProtonationReporter(path, 1, sync=False, **label)
    reporter.describeNextReport(sim)
    reporter.close()


def test_reporter_log_header_is_built_from_sites(tmp_path):
    sim = _two_site_header_sim()
    sim.pH = 7.0
    path = str(tmp_path / "run.logbin")
    _opened_and_closed(sim, path, systemName="dipeptide", ionicStrength=0.1)

    header = readHeader(path)
    assert header["system_name"] == "dipeptide"
    assert header["temperature_K"] == pytest.approx(298.15)   # the default of createCpHMDIntegrator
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
    assert res["chain"] == ""                                 # no topology, so the chain is empty
    assert res["resSeq"] == 5                                 # falls back to residueIndex
    assert res["possible_states"] == [0, 1]


# ---------------------------------------------------------------------------
# Connection to the simulation: the step of a record is the MD clock
# ---------------------------------------------------------------------------

def test_ncmc_switch_does_not_advance_md_clock(tmp_path):
    # The NCMC switch saves and restores the step count and time of the context. A sweep with a real
    # switch therefore leaves the MD clock unchanged, and the records after it are at the steps that
    # the dynamics reached.
    sim = _live_single_site(pH=7.0, seed=12)                 # this seed fires a real switch
    assert sim.currentStep == 0
    path = str(tmp_path / "restored.logbin")
    reporter = ProtonationReporter(path, 10, sync=False)
    sim.reporters.append(reporter)
    sim.titrate()
    assert sim.titration.numSwitches == 1                    # otherwise the rest would test nothing
    assert sim.currentStep == 0                              # the switch restored the clock
    assert sim.context.getState().getTime().value_in_unit(u.picosecond) == 0.0

    for _ in range(3):
        sim.step(10)                                         # MD between sweeps
        sim.titrate()
    reporter.close()
    records = loadLog(path)["records"]
    assert [r["step"] for r in records] == [10, 20, 30]      # the step advances only with MD, by 10
    assert [r["time"] for r in records] == pytest.approx([0.02, 0.04, 0.06])


# ---------------------------------------------------------------------------
# The box offset in every record
# ---------------------------------------------------------------------------

def _oldLog(path, records):
    """Write a log in version 1 of the format, whose records end after the pH."""
    header = cph_io._encode_header_payload(_header())
    with open(path, "wb") as f:
        f.write(b"CPHMDLG1" + struct.pack("<IQ", 1, len(header)) + header + struct.pack("<I", zlib.crc32(header)) + b"HEND")
        for record in records:
            body = struct.pack("<qddQ2h", record["step"], record["time"], record["pH"], 2, *record["states"].values())
            f.write(b"REC0" + struct.pack("<Q", len(body)) + body + struct.pack("<I", zlib.crc32(body)) + b"DONE")


def _numbered(count, **more):
    return [{"step": k, "time": 0.002 * k, "pH": 4.0, "states": {"0": 1, "1": 2}, **more} for k in range(count)]


def test_record_keeps_box_offset_when_known(tmp_path):
    path = str(tmp_path / "states.pro")
    written = [*_numbered(2, boxOffset=1.1), *_numbered(1)]
    with CpHMDLogWriter.create(path, _header(), sync=False) as log:
        for record in written:
            log.appendRecord(record)
        log.append(step=9, time=0.0, pH=4.0, states=[1, 2], boxOffset=math.nan)
    assert readHeader(path)["version"] == 2
    assert loadLog(path)["records"][:3] == list(iterRecords(path))[:3] == written
    assert "boxOffset" not in loadLog(path)["records"][3]


def test_version_1_log_is_read_and_stays_version_1(tmp_path):
    path = str(tmp_path / "old.pro")
    records = _numbered(3)
    _oldLog(path, records)
    size = os.path.getsize(path)
    assert readHeader(path)["version"] == 1 and loadLog(path)["records"] == records
    # A version 1 log that is continued after a cut record stays in version 1, which has no place
    # for an offset.
    with open(path, "r+b") as handle:
        handle.truncate(size - 5)
    with CpHMDLogWriter.openExisting(path, sync=False) as log:
        log.appendRecord({**records[2], "boxOffset": 1.1})
    assert os.path.getsize(path) == size and loadLog(path)["records"] == records
    # Damage before a whole record is detected in such a log as in a new one, also far behind the
    # header.
    many = _numbered(10)
    _oldLog(path, many)
    record = (os.path.getsize(path) - size) // 7
    with open(path, "r+b") as handle:
        handle.seek(-2 * record + 20, os.SEEK_END)
        handle.write(b"\xff\xff")
    with pytest.warns(UserWarning, match="is damaged at record 8"):
        assert loadLog(path)["records"] == many[:8]


def test_header_with_unknown_field_is_refused(tmp_path, monkeypatch):
    # The records after this point may have another format. The log must not be read as if they were
    # absent, and continuing it must not cut them off.
    path = str(tmp_path / "newer.pro")
    dumps = json.dumps
    monkeypatch.setattr(cph_io.json, "dumps", lambda more, **settings: dumps({**more, "charges": True}, **settings))
    with pytest.raises(ValueError, match="The header contains charges, which this version of Protonica does not know"):
        CpHMDLogWriter.create(path, _header(sortedByPH=True), sync=False)
