"""
Tests of peptides built from their sequence, for calibrating and validating residues, including
user-defined ones.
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
    """Return a force field with the residue XYZ, a cysteine under another name, and a crystal
    structure that contains it.

    The structure has no hydrogens or bonds."""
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
def test_built_terminal_peptides_match_bundled_files(file):
    letters = {"A": "ALA", "G": "GLY", "P": "PRO"}
    start, middle, end = file[:-4].split("-")
    peptide = buildPeptide((["ACE"] if start == "Ac" else []) + [letters[one] for one in middle] + (["NHE"] if end == "NH2" else []))
    there = app.PDBFile(os.path.join(_BUNDLED_COMPOUNDS, file))
    mine, theirs = _heavy(peptide.topology, peptide.positions), _heavy(there.topology, there.positions)
    assert set(mine) == set(theirs)
    first, second = (np.array([own[key] for key in sorted(mine)]) for own in (mine, theirs))
    rotation, shift = _onto(first, second)
    assert _rmsd(first @ rotation.T + shift, second) < 0.015      # nm, both were minimized


def _rmsd(first, second):
    return float(np.sqrt(np.mean(np.sum((first - second) ** 2, axis=1))))


def test_peptide_can_contain_all_twenty_amino_acids():
    forcefield = app.ForceField("amber19/protein.ff19SB.xml")
    peptide = buildPeptide(["ACE", *_TWENTY, "NHE"])
    assert [residue.name for residue in peptide.topology.residues()] == ["ACE", *_TWENTY, "NHE"]
    assert [residue.id for residue in peptide.topology.residues()] == [str(k + 1) for k in range(22)]
    peptide.addHydrogens(forcefield, platform=_REFERENCE)
    forcefield.createSystem(peptide.topology)
    places = np.array(peptide.positions.value_in_unit(u.nanometer))
    distances = np.linalg.norm(places[:, None] - places[None], axis=-1) + np.eye(len(places))
    assert distances.min() > 0.09                                    # no two atoms overlap
    # All amino acids except glycine must be L. The side chain position is determined by the
    # backbone.
    atoms = {(atom.residue.name, atom.name): places[atom.index] for atom in peptide.topology.atoms()}
    for name in _TWENTY:
        if name != "GLY":
            n, ca, c, cb = (atoms[name, atom] for atom in ("N", "CA", "C", "CB"))
            assert np.dot(np.cross(n - ca, c - ca), cb - ca) > 0.0


def test_uncapped_end_is_a_free_terminus():
    forcefield = app.ForceField("amber19/protein.ff19SB.xml")
    peptide = buildPeptide(["ala", "ser"])                           # lowercase names are accepted too
    peptide.addHydrogens(forcefield, platform=_REFERENCE)
    assert [template.name for template in forcefield.getMatchingTemplates(peptide.topology)] == ["NALA", "CSER"]


@pytest.mark.parametrize("sequence, files, said", [
    (["ALA", "ACE"], {}, "ACE is a cap and can only be the first residue, but here it is residue 2 of 2"), (["NME", "ALA"], {}, "NME is a cap and can only be the last residue"),
    (["ACE", "NME"], {}, "at least one amino acid"), ([], {}, "at least one amino acid"),
    (["ACE", "SEP", "NME"], {}, r"SEP is not one of the twenty standard amino acids\. Give a structure file that contains it"),
    (["ACE", "SEP", "NME"], {"SEP": "crystal.pdb"}, "There is no residue SEP in .*crystal.pdb"),
    (["ACE", "XYZ", "NME"], {"XYZ": "crystal.pdb"}, r"XYZ: the bonds of N, CA, CB, SG, C, O are not known\..*Give the force field"),
    (["ACE", "XYZ", "NME"], {"XYZ": "half.pdb"}, r"XYZ in.*half\.pdb has no atom C, which is needed to attach its side chain to the peptide")])
def test_a_peptide_that_cannot_be_built_is_refused(own, sequence, files, said):
    lines = (own / "crystal.pdb").read_text().splitlines(keepends=True)
    (own / "half.pdb").write_text("".join(line for line in lines if line[12:16].strip() != "C"))
    with pytest.raises(ValueError, match=said):
        buildPeptide(sequence, residueFiles={name: str(own / file) for name, file in files.items()})


def test_residue_bonds_are_read_from_its_file(own):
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


def test_custom_residue_goes_from_crystal_to_campaign(own, tmp_path):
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
