"""
Residues that only the force field of the user knows.
"""
import io
import re
import warnings

import numpy as np
import pytest
from openmm import Platform, app
from openmm import unit as u

from protonica.calibration import CalibrationCampaign, buildSolvatedModelCompound, discoverModelCompounds
from protonica.cphforcefield import CpHForceField
from protonica.modeller import CpHModeller
from protonica.referenceenergies import ReferenceEnergies

_REFERENCE = Platform.getPlatformByName("Reference")


@pytest.fixture(scope="module")
def own(tmp_path_factory):
    """Two force fields with the residue XYZ, which is a cysteine by another name; the second calls its hydrogens otherwise."""
    folder = tmp_path_factory.mktemp("own")
    with open(CpHForceField._resolveXmlPath("amber10-constph.xml"), encoding="utf-8") as file:
        text = file.read()
    cysteine = re.search(r'<Residue name="CYS".*?</Residue>', text, re.S)[0]
    xyz = cysteine.replace('name="CYS"', 'name="XYZ"', 1)
    (folder / "my_ff.xml").write_text(text.replace(cysteine, cysteine + xyz))
    (folder / "other_ff.xml").write_text(text.replace(cysteine, cysteine + xyz.replace('"HB2"', '"HX2"').replace('"HB3"', '"HX3"')))
    return folder


def _capped():
    """ACE-XYZ-NME without hydrogens."""
    source = app.PDBFile(discoverModelCompounds()["CYS"])
    modeller = CpHModeller(source.topology, source.positions)
    modeller.delete([atom for atom in modeller.topology.atoms() if atom.element.symbol == "H"])
    list(modeller.topology.residues())[1].name = "XYZ"
    return modeller


@pytest.mark.parametrize("chosen", [None, ["XYZ"], "object"])
def test_a_residue_that_only_the_force_field_knows_titrates(own, chosen):
    forcefield, modeller = CpHForceField(str(own / "my_ff.xml")), _capped()
    modeller.addTitratableHydrogens(forcefield, residues=[list(modeller.topology.residues())[1]] if chosen == "object" else chosen, pH=None,
                                    platform=_REFERENCE)
    site, = modeller.getTitrationSites()
    assert (site.referenceKey, site.residueIndex, [state.protonCount for state in site.protonationStates]) == ("XYZ", 1, [1, 0])
    # Its hydrogens are those of the template, the titratable one among them, and the force field takes the residue as it is.
    assert {atom.name for atom in list(modeller.topology.residues())[1].atoms() if atom.element.symbol == "H"} == {"H", "HA", "HB2", "HB3", "HG"}
    places = np.array(modeller.positions.value_in_unit(u.nanometer))
    for first, second in modeller.topology.bonds():
        assert np.linalg.norm(places[first.index] - places[second.index]) < 0.2
    forcefield.createSystem(modeller.topology)


def test_a_residue_without_a_model_pka_is_prepared_for_no_ph(own):
    forcefield = CpHForceField(str(own / "my_ff.xml"))
    with pytest.raises(ValueError, match="No model pKa is known for the proton HG of XYZ.*With pH=None"):
        _capped().addTitratableHydrogens(forcefield, platform=_REFERENCE)


def test_it_is_simulated_with_the_pka_that_it_is_given(own):
    topology = _capped()
    simulation = buildSolvatedModelCompound(topology, CpHForceField(str(own / "my_ff.xml")), extraForcefieldFiles=["tip3p.xml"], padding=0.8,
                                            nonbondedCutoff=0.7, minimize=False, platform=_REFERENCE, referenceEnergies=ReferenceEnergies())
    simulation.setReferencePKa("XYZ", 4.5)
    simulation.setReferenceEnergy("XYZ", -380.0)
    assert simulation.getReferencePKas()["XYZ"] == {"default": 4.5} and simulation.getReferenceEnergy("XYZ") == -380.0


def test_the_hydrogens_of_a_residue_are_those_of_the_force_field_in_use(own):
    # Modeller keeps its definitions for all: those of one force field are not taken for another that calls them otherwise.
    for file, names in (("my_ff.xml", {"HB2", "HB3"}), ("other_ff.xml", {"HX2", "HX3"}), ("my_ff.xml", {"HB2", "HB3"})):
        forcefield, modeller = CpHForceField(str(own / file)), _capped()
        modeller.addTitratableHydrogens(forcefield, pH=None, platform=_REFERENCE)
        assert names <= {atom.name for atom in list(modeller.topology.residues())[1].atoms()}


def test_definitions_of_the_hydrogens_that_were_loaded_are_used(own, monkeypatch):
    import protonica.modeller as modeller
    monkeypatch.setattr(app.Modeller, "_residueHydrogens", dict(app.Modeller._residueHydrogens))
    monkeypatch.setattr(modeller, "_KNOWN_FROM_TEMPLATES", {})
    app.Modeller._residueHydrogens.pop("XYZ", None)
    _capped().addTitratableHydrogens(CpHForceField(str(own / "my_ff.xml")), pH=None, platform=_REFERENCE)      # (from the template, until they are loaded)
    app.Modeller.loadHydrogenDefinitions(io.StringIO('<Residues><Residue name="XYZ"><H name="H" parent="N"/><H name="HA" parent="CA"/></Residue></Residues>'))
    with pytest.raises(ValueError, match="XYZ"):                     # (they lack three of the residue's)
        _capped().addTitratableHydrogens(CpHForceField(str(own / "my_ff.xml")), pH=None, platform=_REFERENCE)
    assert len(app.Modeller._residueHydrogens["XYZ"].hydrogens) == 2


def test_the_hydrogens_that_openmm_knows_are_left_to_it():
    # amber10 has states for four of OpenMM's nucleotides. Its definitions have the hydrogens of the ends of a strand, and those of a template not:
    # taken from there, the second structure with DNA could not be prepared any more, nor any by OpenMM's own Modeller.
    import protonica.modeller as modeller
    names = {name for name in modeller._titratableNames(CpHForceField("amber10-constph.xml")) if name in modeller._knownToOpenMM()}
    assert {"DG", "DT", "G", "U", "CYS", "LYS"} <= names and "XYZ" not in modeller._knownToOpenMM()
    before = {name: app.Modeller._residueHydrogens.get(name) for name in names}
    modeller._defineHydrogens(CpHForceField("amber10-constph.xml"), names)
    assert {name: app.Modeller._residueHydrogens.get(name) for name in names} == before and not names & set(modeller._KNOWN_FROM_TEMPLATES)


def test_a_name_that_no_one_knows_is_refused_with_those_that_are_known(own):
    with pytest.raises(ValueError, match="residues= names 'ABC', which is no residue that titrates: the names are .*'XYZ'"):
        _capped().addTitratableHydrogens(CpHForceField(str(own / "my_ff.xml")), residues=["ABC"], pH=None)
    with pytest.raises(ValueError, match="which is no residue that titrates"):
        _capped().addTitratableHydrogens(CpHForceField("amber10-constph.xml"), residues=["XYZ"], pH=None)


def test_nucleotides_titrate_only_if_they_are_named():
    # amber10 has states for some, and nobody a pKa: a protein with DNA would not be prepared any more.
    forcefield = CpHForceField("amber10-constph.xml")
    topology = app.Topology()
    base = topology.addResidue("DG", topology.addChain())
    atoms = [topology.addAtom(atom.name, atom.element, base) for atom in forcefield._templates["DG"].atoms]
    for first, second in forcefield._templates["DG"].bonds:
        topology.addBond(atoms[first], atoms[second])
    places = 0.15 * np.stack(np.unravel_index(np.arange(len(atoms)), (4, 4, 4)), axis=1)
    modeller = CpHModeller(topology, places * u.nanometer)
    for residues, indices in ((None, []), (["DG"], [0]), ([base], [0])):
        found, _, notes = modeller._selection(modeller.topology, places, forcefield, residues, False)
        assert found == indices and (indices or "it has none of those that the force field titrates (ASP, CYS, GLU, HIS, LYS, TYR)" in notes[0])


def test_it_is_calibrated_in_a_campaign(own, tmp_path):
    compound = _capped()
    with open(tmp_path / "ACE-XYZ-NME.pdb", "w") as file:
        app.PDBFile.writeFile(compound.topology, compound.positions, file, keepIds=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        campaign = CalibrationCampaign(tmp_path / "c", {"XYZ": str(tmp_path / "ACE-XYZ-NME.pdb")}, [str(own / "my_ff.xml"), "tip3p.xml"],
                                       pKas={"XYZ": 4.5}, solvation={"padding": 0.8, "nonbondedCutoff": 0.7}, protocol="quick", forcefield="my_ff")
    assert [(task.residue, task.channel, task.protonatedState, task.deprotonatedState) for task in campaign.tasks] == [("XYZ", "default", 0, 1)]
    assert campaign._simulation("XYZ", start=False).getReferencePKas()["XYZ"] == {"default": 4.5}


def test_the_templates_of_chain_ends_are_no_residues_of_ones_own():
    from protonica.modeller import TITRATABLE_NAME_MAP, _titratableNames
    assert _titratableNames(CpHForceField("ff19SB-constph.xml")) == TITRATABLE_NAME_MAP
