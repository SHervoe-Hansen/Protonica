"""
Integrity checks on the shipped reference data.

The experimental pKa table (``data/pKa.json``) and the calibrated reference energies
(``data/reference_energies/amber10_tip3p/charge_accumulation.json``) must describe exactly the
residues the builder can titrate, key for key: the acceptance criterion pairs each channel's pKa
1:1 with a reference energy, so a stray entry in one table without a match in the other (the old
ARG/NTER/CTER placeholders) would either sit unused or, once made reachable, feed the criterion an
uncalibrated 0.0. These tests pin that the three sources agree.
"""
import json
import math

from protonica import DATA_DIR
from protonica.protonationbuilder import TITRATABLE_NAME_MAP

# The residues the builder can actually build (the values of the name map): AS4, GL4, HIP, CYS,
# LYS, TYR. This is the single source of truth the data tables are checked against.
SUPPORTED = set(TITRATABLE_NAME_MAP.values())


def _load(*parts):
    with open(DATA_DIR.joinpath(*parts), encoding="utf-8") as handle:
        return json.load(handle)


def _channels(residues):
    """The flat set of (residue, channel) keys of a ``{residue: {channel: value}}`` table."""
    return {(res, ch) for res, channels in residues.items() for ch in channels}


def test_pka_table_covers_exactly_the_builder_supported_residues():
    pka = _load("pKa.json")["residues"]
    assert set(pka) == SUPPORTED


def test_pka_and_reference_energies_share_identical_keys():
    pka = _load("pKa.json")["residues"]
    acc = _load("reference_energies", "amber10_tip3p", "charge_accumulation.json")["residues"]
    assert _channels(pka) == _channels(acc)


def test_every_calibrated_reference_energy_is_finite_and_nonzero():
    # 0.0 is the uncalibrated placeholder sentinel and a real dG_ref is never exactly zero, so a 0.0
    # (or NaN) in the shipped default would silently drop or corrupt the reference term.
    acc = _load("reference_energies", "amber10_tip3p", "charge_accumulation.json")["residues"]
    for res, channels in acc.items():
        for ch, dg in channels.items():
            assert math.isfinite(dg) and dg != 0.0, f"{res}:{ch} = {dg}"


def test_experimental_pka_values_are_plausible():
    pka = _load("pKa.json")["residues"]
    for res, channels in pka.items():
        for ch, value in channels.items():
            assert 0.0 < value < 14.0, f"{res}:{ch} pKa = {value}"


def test_unsupported_residues_are_not_titratable():
    # ARG/NTER/CTER are titratable in principle, but Protonica ships no model compound or calibrated
    # reference energy for them. The builder is the upstream gate: it must not recognize them as
    # titratable, so an uncalibrated residue can never reach the acceptance criterion.
    for name in ("ARG", "NTER", "CTER"):
        assert name not in TITRATABLE_NAME_MAP


def test_no_reference_energy_file_ships_placeholders():
    # An uncalibrated scheme is expressed in code (a NotImplementedError), not shipped as a data file
    # of zeros. Every reference-energy file under data/reference_energies must therefore carry only
    # real, finite, non-zero values and no PLACEHOLDER status marker.
    for path in (DATA_DIR / "reference_energies").glob("*/*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        status = data.get("metadata", {}).get("quantity", {}).get("status", "")
        assert not str(status).upper().startswith("PLACEHOLDER"), f"{path} carries a PLACEHOLDER status"
        for res, channels in data["residues"].items():
            for ch, dg in channels.items():
                assert math.isfinite(dg) and dg != 0.0, f"{path} {res}:{ch} = {dg}"
