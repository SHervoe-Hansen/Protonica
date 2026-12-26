"""
Peptides from their sequence, to calibrate and validate residues in, those of one's own among them.
"""
import os
import re
import warnings

import numpy as np
import pytest
from openmm import Platform, app
from openmm import unit as u

from protonica.calibration import CalibrationCampaign, buildPeptide, buildSolvatedModelCompound, discoverModelCompounds
from protonica.calibration._compounds import _BUNDLED_COMPOUNDS, _TERMINAL_COMPOUNDS
from protonica.calibration._peptides import _onto
from protonica.cphforcefield import CpHForceField
from protonica.referenceenergies import ReferenceEnergies

_REFERENCE = Platform.getPlatformByName("Reference")
_TWENTY = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()


@pytest.fixture(scope="module")
def own(tmp_path_factory):
    """A force field with the residue XYZ, which is a cysteine by another name, and a crystal structure that has one, without hydrogens or bonds."""
    folder = tmp_path_factory.mktemp("own")
    with open(CpHForceField._resolveXmlPath("amber10-constph.xml"), encoding="utf-8") as file:
        text = file.read()
    cysteine = re.search(r'<Residue name="CYS".*?</Residue>', text, re.S)[0]
    (folder / "my_ff.xml").write_text(text.replace(cysteine, cysteine + cysteine.replace('name="CYS"', 'name="XYZ"', 1)))
    atoms = [line for line in open(discoverModelCompounds()["CYS"]) if line[17:20] == "CYS" and line[76:78].strip() != "H"]
    (folder / "crystal.pdb").write_text("".join("HETATM" + line[6:17] + "XYZ" + line[20:] for line in atoms))
    return folder


def _peptide(own, forcefield):
    return buildPeptide(["ACE", "XYZ", "NME"], residueFiles={"XYZ": own / "crystal.pdb"}, forcefield=forcefield)


def _heavy(topology, positions):
    places = np.array(positions.value_in_unit(u.nanometer))
    return {(atom.residue.index, atom.name): places[atom.index] for atom in topology.atoms() if atom.element.symbol != "H"}


@pytest.mark.parametrize("file", sorted(_TERMINAL_COMPOUNDS.values()))
def test_the_compounds_of_the_chain_ends_come_out_as_they_were_built(file):
    letters = {"A": "ALA", "G": "GLY", "P": "PRO"}
    start, middle, end = file[:-4].split("-")
    peptide = buildPeptide((["ACE"] if start == "Ac" else []) + [letters[one] for one in middle] + (["NHE"] if end == "NH2" else []))
    there = app.PDBFile(os.path.join(_BUNDLED_COMPOUNDS, file))
    mine, theirs = _heavy(peptide.topology, peptide.positions), _heavy(there.topology, there.positions)
    assert set(mine) == set(theirs)
    first, second = (np.array([own[key] for key in sorted(mine)]) for own in (mine, theirs))
    rotation, shift = _onto(first, second)
    assert _rmsd(first @ rotation.T + shift, second) < 0.015      # (nm; those were minimized)


def _rmsd(first, second):
    return float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=1))))


def test_all_residues_of_proteins_can_be_in_a_peptide():
    forcefield = app.ForceField("amber19/protein.ff19SB.xml")
    peptide = buildPeptide(["ACE", *_TWENTY, "NHE"])
    assert [residue.name for residue in peptide.topology.residues()] == ["ACE", *_TWENTY, "NHE"]
    assert [residue.id for residue in peptide.topology.residues()] == [str(k + 1) for k in range(22)]
    peptide.addHydrogens(forcefield, platform=_REFERENCE)
    forcefield.createSystem(peptide.topology)
    places = np.array(peptide.positions.value_in_unit(u.nanometer))
    distances = np.linalg.norm(places[:, None] - places[None], axis=-1) + np.eye(len(places))
    assert distances.min() > 0.09                                    # (no two atoms lie on one another)
    # L-amino acids, but for glycine: the side chain is where the backbone says it is.
    atoms = {(atom.residue.name, atom.name): places[atom.index] for atom in peptide.topology.atoms()}
    for name in _TWENTY:
        if name != "GLY":
            n, ca, c, cb = (atoms[name, atom] for atom in ("N", "CA", "C", "CB"))
            assert np.dot(np.cross(n - ca, c - ca), cb - ca) > 0.0


def test_an_end_without_a_cap_is_free():
    forcefield = app.ForceField("amber19/protein.ff19SB.xml")
    peptide = buildPeptide(["ala", "ser"])                           # (names in small letters are names as well)
    peptide.addHydrogens(forcefield, platform=_REFERENCE)
    assert [template.name for template in forcefield.getMatchingTemplates(peptide.topology)] == ["NALA", "CSER"]


@pytest.mark.parametrize("sequence, files, said", [
    (["ALA", "ACE"], {}, "ACE is a cap of the first residue, and here it is residue 2 of 2"), (["NME", "ALA"], {}, "NME is a cap of the last residue"),
    (["ACE", "NME"], {}, "at least one amino acid"), ([], {}, "at least one amino acid"),
    (["ACE", "SEP", "NME"], {}, "SEP is none of the twenty residues of proteins. Name a structure file that has it"),
    (["ACE", "SEP", "NME"], {"SEP": "crystal.pdb"}, "There is no residue SEP in .*crystal.pdb"),
    (["ACE", "XYZ", "NME"], {"XYZ": "crystal.pdb"}, "XYZ: the bonds of N, CA, CB, SG, C, O are not known. .* give the force field"),
    (["ACE", "XYZ", "NME"], {"XYZ": "half.pdb"}, "XYZ in .*half.pdb has no atom C, by which its side chain is put onto the peptide")])
def test_a_peptide_that_cannot_be_built_is_refused(own, sequence, files, said):
    lines = (own / "crystal.pdb").read_text().splitlines(keepends=True)
    (own / "half.pdb").write_text("".join(line for line in lines if line[12:16].strip() != "C"))
    with pytest.raises(ValueError, match=said):
        buildPeptide(sequence, residueFiles={name: str(own / file) for name, file in files.items()})


def test_the_bonds_of_a_residue_are_taken_from_its_file_if_it_has_them(own):
    atoms = (own / "crystal.pdb").read_text().splitlines()
    numbers = {line[12:16].strip(): line[6:11] for line in atoms}
    pairs = [("N", "CA"), ("CA", "C"), ("C", "O"), ("CA", "CB"), ("CB", "SG")]
    (own / "bonded.pdb").write_text("\n".join([*atoms, *(f"CONECT{numbers[first]}{numbers[second]}" for first, second in pairs)]) + "\nEND\n")
    peptide = buildPeptide(["ACE", "XYZ", "NME"], residueFiles={"XYZ": str(own / "bonded.pdb")})
    bonds = {frozenset((first.name, second.name)) for first, second in list(peptide.topology.residues())[1].internal_bonds()}
    assert bonds == {frozenset(pair) for pair in pairs}
    forcefield = CpHForceField(str(own / "my_ff.xml"))
    other = _peptide(own, forcefield)
    assert {frozenset((first.name, second.name)) for first, second in list(other.topology.residues())[1].internal_bonds()} == bonds


def test_a_residue_of_ones_own_goes_from_its_crystal_structure_to_a_campaign(own, tmp_path):
    forcefield = CpHForceField(str(own / "my_ff.xml"))
    peptide = _peptide(own, forcefield)
    with open(tmp_path / "ACE-XYZ-NME.pdb", "w") as file:
        app.PDBFile.writeFile(peptide.topology, peptide.positions, file, keepIds=True)
    simulation = buildSolvatedModelCompound(app.PDBFile(str(tmp_path / "ACE-XYZ-NME.pdb")), forcefield, extraForcefieldFiles=["tip3p.xml"], padding=0.8,
                                            nonbondedCutoff=0.7, minimize=False, platform=_REFERENCE, referenceEnergies=ReferenceEnergies())
    simulation.setReferencePKa("XYZ", 4.5)
    assert simulation.getReferencePKas()["XYZ"] == {"default": 4.5}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        campaign = CalibrationCampaign(tmp_path / "c", {"XYZ": str(tmp_path / "ACE-XYZ-NME.pdb")}, [str(own / "my_ff.xml"), "tip3p.xml"], pKas={"XYZ": 4.5},
                                       solvation={"padding": 0.8, "nonbondedCutoff": 0.7}, protocol="quick", forcefield="my_ff")
    assert [(task.residue, task.channel, task.protonatedState, task.deprotonatedState) for task in campaign.tasks] == [("XYZ", "default", 0, 1)]
