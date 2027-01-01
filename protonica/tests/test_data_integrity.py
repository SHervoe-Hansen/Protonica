"""
Integrity checks on the shipped reference data.

The experimental pKa table (``data/pKa.json``) must list exactly what the modeller makes titratable,
key for key. These are the residues of its name map and the terminal families of
``ff19SB-constph.xml``. The calibrated reference energies
(``data/reference_energies/amber10_tip3p/charge_accumulation.json``) must list exactly what
``amber10-constph.xml`` titrates, which is the side chains.

The acceptance criterion pairs the pKa of each channel one to one with a reference energy. An entry
in one table without a partner in the other would either stay unused or enter the criterion as an
uncalibrated 0.0. These tests check that the sources agree.

They also check which pKa each of the two channels of histidine has. The table is keyed by the
proton that a channel removes, but a tautomer is named after the proton that it keeps. The two
values are therefore easy to assign to the wrong tautomer, as Amber's reference set does.
"""
import hashlib
import json
import math

import pytest
from openmm import unit as u

from protonica import DATA_DIR
from protonica.cphforcefield import CpHForceField
from protonica.modeller import TITRATABLE_NAME_MAP
from protonica.moves import Proposal
from protonica.titration import protonationBias
from protonica.titration_data import TitrationSite

# The residues that the modeller can make titratable (the values of its name map): AS4, GL4, HIP,
# CYS, LYS and TYR. The data tables are checked against this set.
SUPPORTED = set(TITRATABLE_NAME_MAP.values())
# The families of the titratable termini, which only ff19SB-constph.xml defines: NTERM, NTERM_GLY,
# NTERM_PRO, CTERM, CTERM_GLY and CTERM_PRO.
TERMINAL_FAMILIES = set(CpHForceField(str(DATA_DIR / "ff19SB-constph.xml")).protonationFamilies.values())


def _load(*parts):
    with open(DATA_DIR.joinpath(*parts), encoding="utf-8") as handle:
        return json.load(handle)


def _channels(residues):
    """Return the set of all (residue, channel) keys of a ``{residue: {channel: value}}`` table."""
    return {(res, ch) for res, channels in residues.items() for ch in channels}


def test_pka_table_covers_exactly_titratable_residues():
    pka = _load("pKa.json")["residues"]
    assert TERMINAL_FAMILIES == {"NTERM", "NTERM_GLY", "NTERM_PRO", "CTERM", "CTERM_GLY", "CTERM_PRO"}
    assert set(pka) == SUPPORTED | TERMINAL_FAMILIES


def test_pka_and_reference_energies_share_identical_keys():
    # The shipped reference energies cover the side chains that amber10-constph.xml titrates. It has
    # no titratable termini.
    amber10 = CpHForceField(str(DATA_DIR / "amber10-constph.xml"))
    assert SUPPORTED <= set(amber10.listTitratableResidues()) and not amber10.protonationFamilies
    pka = _load("pKa.json")["residues"]
    acc = _load("reference_energies", "amber10_tip3p", "charge_accumulation.json")["residues"]
    assert _channels({k: v for k, v in pka.items() if k in SUPPORTED}) == _channels(acc)


def test_ff19sb_reference_energies_cover_every_channel():
    # ff19SB-constph.xml titrates the side chains and the termini, so its set covers the whole pKa
    # table.
    acc = _load("reference_energies", "ff19sb_opc", "charge_accumulation.json")["residues"]
    assert _channels(acc) == _channels(_load("pKa.json")["residues"])


def test_ff19sb_reference_energies_match_force_field_hash():
    # A reference energy belongs to the parameters that it was sampled with. A change to
    # ff19SB-constph.xml (a charge, a CMAP map) invalidates the set. Calibrate and validate again,
    # then release a new set.
    meta = _load("reference_energies", "ff19sb_opc", "charge_accumulation.json")["metadata"]
    record = meta["calibration"]["forcefield_file"]
    assert hashlib.sha256((DATA_DIR / record["name"]).read_bytes()).hexdigest() == record["sha256"]


@pytest.mark.parametrize("folder", ["amber10_tip3p", "ff19sb_opc"])
def test_reference_energies_match_recorded_microstates(folder):
    # The file keeps the free energy of every microstate. A value that was edited, exchanged with
    # another channel or given the wrong sign no longer follows from these free energies.
    data = _load("reference_energies", folder, "charge_accumulation.json")
    rt = 8.31446261815324e-3 * data["metadata"]["conditions"]["temperature"]
    recorded = data["metadata"]["calibration"]["microstates"]
    checked = 0
    for name, channels in data["residues"].items():
        for channel, value in channels.items():
            record = recorded[name][channel]
            sign = -1.0 if record.get("side") == "deprotonated" else 1.0
            energies = [sign * m["dG_ref_kJ_per_mol"] / rt for m in record["microstates"]]
            top = max(energies)
            mean = sum(math.exp(e - top) for e in energies) / len(energies)
            assert sign * rt * (top + math.log(mean)) == pytest.approx(value, abs=1e-3), f"{name}:{channel}"
            checked += 1
    assert checked == sum(map(len, data["residues"].values()))


def test_every_released_ff19sb_compound_was_validated():
    data = _load("reference_energies", "ff19sb_opc", "charge_accumulation.json")
    validated = data["metadata"]["validation"]["compounds"]
    assert set(validated) == set(data["residues"])
    for name, result in validated.items():
        assert result["replicas"] == 2
        assert abs(result["dpka"]) <= 0.1 and result["ci95_pka"] <= 0.15, name


def test_every_calibrated_reference_energy_is_finite_and_nonzero():
    # 0.0 marks an uncalibrated placeholder, and a real dG_ref is never exactly zero. A 0.0 or NaN
    # in the shipped default would silently drop or corrupt the reference term.
    acc = _load("reference_energies", "amber10_tip3p", "charge_accumulation.json")["residues"]
    for res, channels in acc.items():
        for ch, dg in channels.items():
            assert math.isfinite(dg) and dg != 0.0, f"{res}:{ch} = {dg}"


def test_experimental_pka_values_are_plausible():
    pka = _load("pKa.json")["residues"]
    for res, channels in pka.items():
        for ch, value in channels.items():
            assert 0.0 < value < 14.0, f"{res}:{ch} pKa = {value}"


def test_histidine_pka_is_keyed_by_leaving_proton():
    # NMR finds that the neutral form of the blocked amino acid is mostly the N-epsilon2-H tautomer,
    # HIE. Tanokura (Biochim. Biophys. Acta 742, 576, 1983) reports a pK of 6.53 for the
    # dissociation of the cation to HIE and 6.92 for the dissociation to the N-delta1-H tautomer,
    # HID. The values 6.5 and 7.1 in the table follow this order. Forming HIE removes HD1 and
    # forming HID removes HE2, so each value is stored under the proton of the OTHER tautomer.
    #
    # Regression: the cpin file of Amber assigns the two values to the tautomer names instead. Its
    # PKA_CORR values are 7.1, 0.6 and 0.0 for HIP, HID and HIE, which means 6.5 for HIP to HID and
    # 7.1 for HIP to HIE. Copying this exchanges the populations of the tautomers. It also shifts
    # the pKa of every histidine whose environment distinguishes them.
    pka = _load("pKa.json")["residues"]["HIP"]
    assert pka["HD1"] == pytest.approx(6.5)      # HIP to HIE
    assert pka["HE2"] == pytest.approx(7.1)      # HIP to HID


def test_histidine_tautomers_titrate_at_their_experimental_channel_pka():
    # The same assignment is checked through the acceptance bias with the HIP states of the shipped
    # force field. Each tautomer is identified by the proton that it keeps, not by its state index.
    # With a zero reference energy, the bias of a deprotonation is -RT ln10 (pH - pKa).
    states = CpHForceField(str(DATA_DIR / "amber10-constph.xml")).getResidueStates("HIP")
    site = TitrationSite(residueIndex=0, residueName="HIP", protonationStates=states,
                         currentState=0)
    carried = [{atom.name for atom in state.atoms
                if atom.name in ("HD1", "HE2") and atom.nonbondedParams.charge != 0}
               for state in states]
    hip, hid, hie = (carried.index(protons) for protons in ({"HD1", "HE2"}, {"HD1"}, {"HE2"}))

    rt = u.MOLAR_GAS_CONSTANT_R * (298.15 * u.kelvin)
    no_reference = {"residues": {"HIP": {"HD1": 0.0, "HE2": 0.0}}}

    def bias(old, new, pH=7.0):
        proposal = Proposal(sites=[0], oldStates=[old], newStates=[new])
        return float(protonationBias(proposal, [site], _load("pKa.json"), no_reference,
                                      pH=pH, rtEnergy=rt) / rt)

    ln10 = math.log(10.0)
    assert 7.0 + bias(hip, hie) / ln10 == pytest.approx(6.5)
    assert 7.0 + bias(hip, hid) / ln10 == pytest.approx(7.1)
    # The neutral forms of the model compound then split four to one in favor of HIE, as in
    # experiment.
    assert math.exp(-bias(hid, hie)) == pytest.approx(10.0 ** 0.6)


# Every bundled constant-pH force field, with the label that its reference energy tables declare and
# the SHA-256 of the file. A state records the name of the bundled file that it was read from, and
# the label follows from that name. It cannot distinguish two versions of one file. If a bundled
# file changes, update the hash here on purpose, together with the tables calibrated for it.
BUNDLED_FORCE_FIELDS = {
    "amber10-constph.xml": ("amber10", "66db5ca30ffbb098b9a37c7bf8bf91d84a265be9d655b251bd54144a087907eb"),
    "ff19SB-constph.xml": ("ff19sb", "ddc420be128b990ecd1e0dc4914258308892acbeb76082978e2ea2af7dfe73f9"),
}


def test_bundled_force_fields_match_pinned_content():
    from protonica.cphforcefield import _bundledDigests
    from protonica.titration_data import bundledForceFieldLabel
    found = {name: (bundledForceFieldLabel(name), digest) for digest, name in _bundledDigests().items()}
    assert found == BUNDLED_FORCE_FIELDS
    assert sorted(path.name for path in DATA_DIR.glob("*-constph.xml")) == sorted(BUNDLED_FORCE_FIELDS)


def test_unsupported_residues_are_not_titratable():
    # ARG, NTER and CTER can titrate in principle, but Protonica ships no model compound or
    # calibrated reference energy for them. The modeller must not recognize them as titratable, so
    # that an uncalibrated residue can never reach the acceptance criterion.
    for name in ("ARG", "NTER", "CTER"):
        assert name not in TITRATABLE_NAME_MAP


def test_reference_file_metadata_matches_its_path():
    # A simulation finds its table by the force field label of its sites, its water model and the
    # model of its engine, <forcefield>_<water_model>/<model>.json. It uses the table only if the
    # table declares the same. The label is that of a bundled constant-pH force field.
    from protonica.titration_data import SHIPPED_FORCE_FIELD, bundledForceFieldLabel
    from protonica.referenceenergies import WATER_MODELS
    bundled = {bundledForceFieldLabel(path.name) for path in DATA_DIR.glob("*-constph.xml")}
    paths = list((DATA_DIR / "reference_energies").glob("*/*.json"))
    assert paths
    labels = set()
    for path in paths:
        meta = json.loads(path.read_text(encoding="utf-8"))["metadata"]
        assert meta.get("forcefield") in bundled, f"{path} declares no bundled force field"
        assert meta.get("water_model") in WATER_MODELS, f"{path} declares no water model that is recognized"
        assert path.parent.name == f"{meta['forcefield']}_{meta['water_model']}", path
        assert path.stem == meta.get("model"), path
        labels.add(meta["forcefield"])
    assert bundledForceFieldLabel(SHIPPED_FORCE_FIELD) in labels


def test_hybrid_tables_record_compared_settings():
    # A simulation does not warn about a setting that its table does not record, and the GB energies
    # depend on all of these.
    from protonica.hybrid import HybridGBEngine
    tables = [json.loads(path.read_text(encoding="utf-8"))["metadata"]
              for path in (DATA_DIR / "reference_energies").glob("*/hybrid_*.json")]
    assert tables
    for meta in tables:
        gb = meta["gb"]
        assert {"model", "saltcon_M", "carboxylate_radius_nm", "solute_dielectric", "solvent_dielectric"} <= set(gb)
        assert meta["conditions"]["ionic_strength"] == gb["saltcon_M"]        # the value that is compared
        engine = HybridGBEngine(gbModel=gb["model"])
        assert engine.referenceModel == meta["model"]
        # Each of these is also the default of the engine, so its table is found for it.
        assert (gb["saltcon_M"], gb["carboxylate_radius_nm"], gb["solute_dielectric"], gb["solvent_dielectric"]) == (
            engine.saltConcentration, engine.carboxylateRadius, engine.soluteDielectric, engine.solventDielectric)


#: The keys of each bundled force field that have no reference energy in its tables. A simulation
#: that titrates one of them does not use a bundled table. These are the nucleic acid residues of
#: Amber's constant-pH set, which are not calibrated.
LEFT_OUT = {"amber10": {"AP", "CP", "DAP", "DCP", "DG", "DT", "G", "U"}}


def test_bundled_tables_cover_force_field_or_listed_gaps():
    # The simulation checks the table that it finds for every site that the file can create. Each
    # titratable proton needs its own value or the default of its key.
    from protonica.cphforcefield import CpHForceField
    from protonica.referenceenergies import ReferenceEnergies, _bundledNames
    from protonica.titration_data import TitrationSite, _toggling_names, bundledForceFieldLabel
    files = {bundledForceFieldLabel(path.name): path for path in DATA_DIR.glob("*-constph.xml")}
    assert _bundledNames()
    for name in _bundledNames():
        table = ReferenceEnergies.load(name)
        forcefield = CpHForceField(str(files[table.forcefield]))
        left = set()
        for residue in forcefield.listTitratableResidues():
            site = TitrationSite(residueIndex=0, residueName=residue,
                                 protonationStates=forcefield.getResidueStates(residue),
                                 family=forcefield.getResidueFamily(residue))
            protons = _toggling_names(site)
            assert protons, (name, residue)
            held = table.getChannels(site.referenceKey) if site.referenceKey in table.getResidues() else []
            if any(proton not in held and "default" not in held for proton in protons):
                left.add(site.referenceKey)
        assert left == LEFT_OUT.get(table.forcefield, set()), name
        assert set(table.getResidues()).isdisjoint(left), name


def test_no_reference_energy_file_ships_placeholders():
    # A combination that is not calibrated has no table, and no simulation uses it. It is not
    # shipped as a data file of zeros. Every file under data/reference_energies must contain only
    # real, finite, nonzero values and no PLACEHOLDER status marker.
    for path in (DATA_DIR / "reference_energies").glob("*/*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        status = data.get("metadata", {}).get("quantity", {}).get("status", "")
        assert not str(status).upper().startswith("PLACEHOLDER"), f"{path} carries a PLACEHOLDER status"
        for res, channels in data["residues"].items():
            for ch, dg in channels.items():
                assert math.isfinite(dg) and dg != 0.0, f"{path} {res}:{ch} = {dg}"
