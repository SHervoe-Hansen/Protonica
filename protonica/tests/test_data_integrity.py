"""
Integrity checks on the shipped reference data.

The experimental pKa table (``data/pKa.json``) must describe exactly what the modeller makes titratable,
key for key: the residues of its name map and the terminal families of ``ff19SB-constph.xml``; the
calibrated reference energies (``data/reference_energies/amber10_tip3p/charge_accumulation.json``)
exactly what ``amber10-constph.xml`` titrates, the side chains. The acceptance criterion pairs each
channel's pKa 1:1 with a reference energy, so a stray entry in one table without a match in the
other (the old ARG/NTER/CTER placeholders) would either sit unused or, once made reachable, feed the
criterion an uncalibrated 0.0. These tests pin that the sources agree.

They also pin which of histidine's two channels holds which pKa. The table is keyed by the proton a
channel removes, while a tautomer is named after the proton it keeps, so the two values are easy to
attach to the wrong tautomer, as Amber's reference set does.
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

# The residues the modeller can make titratable (the values of its name map): AS4, GL4, HIP, CYS,
# LYS, TYR. This is the single source of truth the data tables are checked against.
SUPPORTED = set(TITRATABLE_NAME_MAP.values())
# The families of the titratable termini, which only ff19SB-constph.xml defines: NTERM, NTERM_GLY,
# NTERM_PRO, CTERM, CTERM_GLY, CTERM_PRO.
TERMINAL_FAMILIES = set(CpHForceField(str(DATA_DIR / "ff19SB-constph.xml")).protonationFamilies.values())


def _load(*parts):
    with open(DATA_DIR.joinpath(*parts), encoding="utf-8") as handle:
        return json.load(handle)


def _channels(residues):
    """The flat set of (residue, channel) keys of a ``{residue: {channel: value}}`` table."""
    return {(res, ch) for res, channels in residues.items() for ch in channels}


def test_pka_table_covers_exactly_the_residues_the_modeller_titrates():
    pka = _load("pKa.json")["residues"]
    assert TERMINAL_FAMILIES == {"NTERM", "NTERM_GLY", "NTERM_PRO", "CTERM", "CTERM_GLY", "CTERM_PRO"}
    assert set(pka) == SUPPORTED | TERMINAL_FAMILIES


def test_pka_and_reference_energies_share_identical_keys():
    # the shipped reference energies cover the side chains amber10-constph.xml titrates; it has no termini
    amber10 = CpHForceField(str(DATA_DIR / "amber10-constph.xml"))
    assert SUPPORTED <= set(amber10.listTitratableResidues()) and not amber10.protonationFamilies
    pka = _load("pKa.json")["residues"]
    acc = _load("reference_energies", "amber10_tip3p", "charge_accumulation.json")["residues"]
    assert _channels({k: v for k, v in pka.items() if k in SUPPORTED}) == _channels(acc)


def test_the_ff19sb_reference_energies_cover_every_channel_it_titrates():
    # ff19SB-constph.xml titrates the side chains and the termini, so its set covers the whole pKa table
    acc = _load("reference_energies", "ff19sb_opc", "charge_accumulation.json")["residues"]
    assert _channels(acc) == _channels(_load("pKa.json")["residues"])


def test_the_ff19sb_reference_energies_belong_to_the_shipped_force_field_file():
    # A reference energy belongs to the parameters it was sampled with. Changing ff19SB-constph.xml
    # (a charge, a CMAP map) invalidates the set: calibrate and validate again, then release anew.
    meta = _load("reference_energies", "ff19sb_opc", "charge_accumulation.json")["metadata"]
    record = meta["calibration"]["forcefield_file"]
    assert hashlib.sha256((DATA_DIR / record["name"]).read_bytes()).hexdigest() == record["sha256"]


@pytest.mark.parametrize("folder", ["amber10_tip3p", "ff19sb_opc"])
def test_every_reference_energy_is_the_combination_of_its_recorded_microstates(folder):
    # The file keeps every microstate's own free energy, so a value edited, exchanged with another
    # channel's or given the wrong sign no longer follows from them.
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


def test_histidine_pka_values_are_keyed_by_the_proton_that_leaves():
    # NMR finds the blocked amino acid's neutral form mostly in the N-epsilon2-H tautomer, HIE:
    # Tanokura (Biochim. Biophys. Acta 742, 576, 1983) has the cation dissociate to it with a pK of
    # 6.53 and to the N-delta1-H tautomer, HID, with 6.92, and the table's 6.5 and 7.1 stand in that
    # order. Reaching HIE removes HD1 and reaching HID removes HE2, so each value sits under the
    # OTHER tautomer's proton.
    # Regression: Amber's cpin attaches the two values to the tautomer names instead (PKA_CORR 7.1,
    # 0.6 and 0.0 for HIP, HID and HIE, i.e. 6.5 for HIP -> HID and 7.1 for HIP -> HIE). Copying it
    # exchanges the tautomers' populations and moves the pKa of every histidine whose environment
    # tells them apart.
    pka = _load("pKa.json")["residues"]["HIP"]
    assert pka["HD1"] == pytest.approx(6.5)      # HIP -> HIE
    assert pka["HE2"] == pytest.approx(7.1)      # HIP -> HID


def test_histidine_tautomers_titrate_at_their_experimental_channel_pka():
    # The same assignment through the acceptance bias, on the HIP states of the shipped force field,
    # each tautomer identified by the proton it still carries rather than by its state index. With
    # the reference energy zeroed, a deprotonation's bias is -RT ln10 (pH - pKa).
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
    # ...so the model compound's neutral forms split four to one in favour of HIE, as in experiment.
    assert math.exp(-bias(hid, hie)) == pytest.approx(10.0 ** 0.6)


# Every bundled constant-pH force field: the label its tables of reference energies declare, and
# the SHA-256 of the file. A state records the bundled file it was read from by the file's name,
# and the label is that name's, so it cannot tell two versions of one file apart. A bundled file
# that is changed is pinned here again on purpose, together with the tables calibrated for it.
BUNDLED_FORCE_FIELDS = {
    "amber10-constph.xml": ("amber10", "66db5ca30ffbb098b9a37c7bf8bf91d84a265be9d655b251bd54144a087907eb"),
    "ff19SB-constph.xml": ("ff19sb", "ddc420be128b990ecd1e0dc4914258308892acbeb76082978e2ea2af7dfe73f9"),
}


def test_every_bundled_force_field_is_pinned_by_its_content_beside_its_label():
    from protonica.cphforcefield import _bundledDigests
    from protonica.titration_data import bundledForceFieldLabel
    found = {name: (bundledForceFieldLabel(name), digest) for digest, name in _bundledDigests().items()}
    assert found == BUNDLED_FORCE_FIELDS
    assert sorted(path.name for path in DATA_DIR.glob("*-constph.xml")) == sorted(BUNDLED_FORCE_FIELDS)


def test_unsupported_residues_are_not_titratable():
    # ARG/NTER/CTER are titratable in principle, but Protonica ships no model compound or calibrated
    # reference energy for them. The modeller is the upstream gate: it must not recognize them as
    # titratable, so an uncalibrated residue can never reach the acceptance criterion.
    for name in ("ARG", "NTER", "CTER"):
        assert name not in TITRATABLE_NAME_MAP


def test_every_reference_energy_file_says_of_itself_what_its_name_says():
    # A simulation finds its table by the label of its sites' force field, by its water model and
    # by the model of its engine, <forcefield>_<water_model>/<model>.json, and uses it only if the
    # table says the same of itself. The label is that of a bundled constant-pH force field.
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


def test_every_bundled_hybrid_table_records_the_settings_a_simulation_compares():
    # A simulation says nothing of a setting that the table it finds does not record, and the GB
    # energies depend on all of these.
    from protonica.hybrid import HybridGBEngine
    tables = [json.loads(path.read_text(encoding="utf-8"))["metadata"]
              for path in (DATA_DIR / "reference_energies").glob("*/hybrid_*.json")]
    assert tables
    for meta in tables:
        gb = meta["gb"]
        assert {"model", "saltcon_M", "carboxylate_radius_nm", "solute_dielectric", "solvent_dielectric"} <= set(gb)
        assert meta["conditions"]["ionic_strength"] == gb["saltcon_M"]        # the one that is compared
        engine = HybridGBEngine(gbModel=gb["model"])
        assert engine.referenceModel == meta["model"]
        # ...and each is what the engine has by default, so that its table is found for it
        assert (gb["saltcon_M"], gb["carboxylate_radius_nm"], gb["solute_dielectric"], gb["solvent_dielectric"]) == (
            engine.saltConcentration, engine.carboxylateRadius, engine.soluteDielectric, engine.solventDielectric)


#: The keys of each bundled force field that its tables hold no reference energy for: a
#: simulation that titrates one of them is not made with a bundled table (the nucleic acid
#: residues of Amber's constant-pH set, which are not calibrated).
LEFT_OUT = {"amber10": {"AP", "CP", "DAP", "DCP", "DG", "DT", "G", "U"}}


def test_every_bundled_table_covers_its_force_field_or_the_keys_it_leaves_out_are_named():
    # What the simulation checks of the table it finds, for every site the file can make: each
    # titratable proton has a value of its own or the default of its key.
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
    # A combination that is not calibrated has no table, and a simulation of it is not made; it is
    # not shipped as a data file of zeros. Every file under data/reference_energies must carry only
    # real, finite, non-zero values and no PLACEHOLDER status marker.
    for path in (DATA_DIR / "reference_energies").glob("*/*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        status = data.get("metadata", {}).get("quantity", {}).get("status", "")
        assert not str(status).upper().startswith("PLACEHOLDER"), f"{path} carries a PLACEHOLDER status"
        for res, channels in data["residues"].items():
            for ch, dg in channels.items():
                assert math.isfinite(dg) and dg != 0.0, f"{path} {res}:{ch} = {dg}"
