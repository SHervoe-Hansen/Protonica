"""
Build peptides from their sequence, for model compounds that are not part of Protonica
(:func:`buildPeptide`).
"""
import math
import os
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import openmm as mm
from openmm import app
from openmm import unit as u

from ..modeller import CpHModeller
from ._compounds import _BUNDLED_COMPOUNDS, _structureIn

# The backbone, with bond lengths in Angstrom and angles in degrees (Engh and Huber, Acta Cryst. A
# 1991, 47, 392). The torsions are those of the polyproline-II conformation, which short peptides
# favor in water.
_N_CA, _CA_C, _C_N, _C_O, _C_OXT, _N_H = 1.458, 1.525, 1.329, 1.231, 1.25, 1.01
_N_CA_C, _CA_C_N, _C_N_CA, _CA_C_O, _CA_C_OXT = 111.2, 116.2, 121.7, 120.5, 117.0
_PHI, _PHI_PROLINE, _PSI = -75.0, -65.0, 145.0

# The files that contain the side chains. The residues of the model compounds are taken from these
# compounds, and the others from a crystal structure.
_SIDE_CHAINS = {
    **{name: f"ACE-{name}-NME.pdb" for name in ("ASP", "CYS", "GLU", "HIS", "LYS", "TYR")}, "ALA": "ALA-NME.pdb", "PRO": "PRO-NME.pdb",
    **dict.fromkeys(("ARG", "ASN", "GLN", "ILE", "LEU", "MET", "PHE", "SER", "THR", "TRP", "VAL"), "side_chains.pdb"),
}

_BACKBONE = ("N", "CA", "C", "O", "OXT")


def buildPeptide(sequence: Sequence[str], *, residueFiles: Optional[Mapping[str, str]] = None, forcefield: Any = None) -> CpHModeller:
    """
    Build a peptide from its sequence, to calibrate or validate a residue in it.

    The backbone is extended, in the polyproline-II conformation that short peptides favor in water.
    The side chains are taken from crystal structures. The peptide contains only heavy atoms, apart
    from the two hydrogens of an NHE cap. The other hydrogens are added by
    :meth:`~protonica.modeller.CpHModeller.addTitratableHydrogens`, which is the first step of every
    calibration, and the minimization in water relaxes the rest. A residue that Protonica does not
    know needs a structure file that contains it, for example an entry of the Protein Data Bank. Its
    bonds are taken from the force field or from the structure file. For example::

        peptide = buildPeptide(["ACE", "SEP", "NME"], residueFiles={"SEP": "1abc.pdb"},
                               forcefield=CpHForceField("my_ff.xml"))
        with open("ACE-SEP-NME.pdb", "w") as file:
            PDBFile.writeFile(peptide.topology, peptide.positions, file, keepIds=True)

    Parameters
    ----------
    sequence : sequence of str
        The three-letter names of the residues, starting at the N terminus. ``"ACE"`` caps the first
        residue, and ``"NME"`` or ``"NHE"`` (an amide, -NH2) caps the last one. An end without a cap
        is free.
    residueFiles : dict of {str: str}, optional
        A structure file (PDB or mmCIF) for each residue that is not one of the twenty residues of
        proteins, or that should have another side chain. The first residue with this name in the
        file is used.
    forcefield : CpHForceField or openmm.app.ForceField, optional
        The force field with a template for a residue that Protonica does not know. If there is such
        a template, the bonds of the residue are taken from it and not from the file.

    Returns
    -------
    CpHModeller
        The peptide, with ``topology`` and ``positions``. Its residues are numbered from 1.

    Raises
    ------
    ValueError
        If a residue is not known, if it is not in the file that was given for it, or if it lacks a
        backbone atom there. The error is also raised if the bonds of a residue are not known, or if
        a cap is not at its end of the chain.
    """
    names = [str(name).upper() for name in sequence]
    for k, name in enumerate(names):
        if (name == "ACE" and k > 0) or (name in ("NME", "NHE") and k < len(names) - 1):
            raise ValueError(f"{name} is a cap and can only be the {'first' if name == 'ACE' else 'last'} "
                             f"residue, but here it is residue {k + 1} of {len(names)}.")
    if not [name for name in names if name not in ("ACE", "NME", "NHE")]:
        raise ValueError("A peptide needs at least one amino acid.")
    sideChains = {name: _sideChain(name, (residueFiles or {}).get(name), forcefield)
                  for name in dict.fromkeys(names) if name not in ("ACE", "NME", "NHE", "GLY")}

    topology, positions = app.Topology(), []
    chain, there = topology.addChain("A"), []                        # there: the atoms of each residue, by name
    before: Tuple[np.ndarray, ...] = ()                              # the three atoms from which the next one is placed
    for k, name in enumerate(names):
        residue, atoms = topology.addResidue(name, chain, str(k + 1)), {}

        def add(atom: str, element: str, place: np.ndarray) -> np.ndarray:
            atoms[atom] = topology.addAtom(atom, app.Element.getBySymbol(element), residue)
            positions.append(place)
            return place
        there.append(atoms)
        if name == "ACE":
            aside, methyl = np.array([0.0, 1.0, 0.0]), add("CH3", "C", np.zeros(3))
            carbonyl = add("C", "C", np.array([1.52, 0.0, 0.0]))
            add("O", "O", _placed(aside, methyl, carbonyl, _C_O, 121.0, 0.0))
            before = aside, methyl, carbonyl
            continue
        psi = 180.0 if names[k - 1] == "ACE" else _PSI
        if name in ("NME", "NHE"):
            nitrogen = add("N", "N", _placed(*before, _C_N, _CA_C_N, psi))
            if name == "NME":
                add("C", "C", _placed(before[1], before[2], nitrogen, _N_CA, _C_N_CA, 180.0))
            else:                                                    # OpenMM has no hydrogens for NHE
                for hydrogen, torsion in (("HN1", 0.0), ("HN2", 180.0)):
                    add(hydrogen, "H", _placed(before[1], before[2], nitrogen, _N_H, 120.0, torsion))
            continue
        if before:
            nitrogen = _placed(*before, _C_N, _CA_C_N, psi)
            alpha = _placed(before[1], before[2], nitrogen, _N_CA, _C_N_CA, 180.0)
            carbon = _placed(before[2], nitrogen, alpha, _CA_C, _N_CA_C, _PHI_PROLINE if name == "PRO" else _PHI)
        else:
            nitrogen, alpha = np.zeros(3), np.array([_N_CA, 0.0, 0.0])
            carbon = _placed(np.array([0.0, 1.0, 0.0]), nitrogen, alpha, _CA_C, _N_CA_C, 0.0)
        for atom, element, place in (("N", "N", nitrogen), ("CA", "C", alpha), ("C", "C", carbon)):
            add(atom, element, place)
        add("O", "O", _placed(nitrogen, alpha, carbon, _C_O, _CA_C_O, _PSI + 180.0))
        if k == len(names) - 1:
            add("OXT", "O", _placed(nitrogen, alpha, carbon, _C_OXT, _CA_C_OXT, _PSI))
        if name in sideChains:
            frame, own, _ = sideChains[name]
            rotation, shift = _onto(frame, np.array([nitrogen, alpha, carbon]))
            for atom, element, place in own:
                add(atom, element, rotation @ place + shift)
        before = nitrogen, alpha, carbon

    topology.createStandardBonds()
    bonded = {frozenset((first.index, second.index)) for first, second in topology.bonds()}
    pairs = [(there[k]["C"], there[k + 1]["N"]) for k in range(len(names) - 1)]
    for name, atoms in zip(names, there):
        pairs += [(atoms[first], atoms[second]) for first, second in (sideChains[name][2] if name in sideChains else ()) if first in atoms and second in atoms]
        pairs += [(atoms["C"], atoms["OXT"])] if "OXT" in atoms else []
        pairs += [(atoms["N"], atoms[hydrogen]) for hydrogen in ("HN1", "HN2") if hydrogen in atoms]
    for first, second in pairs:
        if frozenset((first.index, second.index)) not in bonded:
            topology.addBond(first, second)
            bonded.add(frozenset((first.index, second.index)))
    return CpHModeller(topology, [mm.Vec3(*(0.1 * place)) for place in positions] * u.nanometer)


def _placed(a: np.ndarray, b: np.ndarray, c: np.ndarray, bond: float, angle: float, torsion: float) -> np.ndarray:
    """Return the position of an atom at the distance ``bond`` from ``c``, with this angle to ``b``
    and this torsion to ``a``."""
    angle, torsion = math.radians(angle), math.radians(torsion)
    along = (c - b) / np.linalg.norm(c - b)
    normal = np.cross(b - a, along)
    normal /= np.linalg.norm(normal)
    return c + bond * (-math.cos(angle) * along + math.sin(angle) * math.cos(torsion) * np.cross(normal, along)
                       + math.sin(angle) * math.sin(torsion) * normal)


def _onto(these: np.ndarray, those: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return the rotation and the shift that superimpose one set of points on another as closely as
    possible (Kabsch)."""
    left, _, right = np.linalg.svd((these - these.mean(axis=0)).T @ (those - those.mean(axis=0)))
    rotation = right.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(right.T @ left.T))]) @ left.T
    return rotation, those.mean(axis=0) - rotation @ these.mean(axis=0)


def _sideChain(name: str, path: Optional[str], forcefield: Any) -> Tuple[np.ndarray, List[Tuple[str, str, np.ndarray]], List[Tuple[str, str]]]:
    """Read the side chain of a residue from a structure file.

    Returns the positions of N, CA and C (in Angstrom), the other heavy atoms of the residue and its
    bonds, by atom name."""
    if path is None:
        if name not in _SIDE_CHAINS:
            raise ValueError(f"{name} is not one of the twenty standard amino acids. Give a structure file that "
                             f'contains it, as in residueFiles={{{name!r}: "1abc.pdb"}}.')
        path = os.path.join(_BUNDLED_COMPOUNDS, _SIDE_CHAINS[name])
    structure = _structureIn(path)
    places = np.array(structure.getPositions(asNumpy=True).value_in_unit(u.angstrom))
    residue = next((residue for residue in structure.topology.residues() if residue.name == name), None)
    if residue is None:
        raise ValueError(f"There is no residue {name} in {path}.")
    atoms = {atom.name: atom for atom in residue.atoms() if atom.element is not None and atom.element.symbol != "H"}
    missing = [atom for atom in ("N", "CA", "C") if atom not in atoms]
    if missing:
        raise ValueError(f"{name} in {path} has no atom {', '.join(missing)}, which is needed to attach its side "
                         "chain to the peptide.")
    own = [(atom.name, atom.element.symbol, places[atom.index]) for atom in atoms.values() if atom.name not in _BACKBONE]
    bonds: List[Tuple[str, str]] = []
    if name not in _SIDE_CHAINS and name != "GLY":
        bonds = [(first.name, second.name) for first, second in residue.internal_bonds()]
        template: Dict[str, Any] = getattr(forcefield, "_templates", {})
        if name in template:
            bonds = [(template[name].atoms[first].name, template[name].atoms[second].name) for first, second in template[name].bonds]
        bound = {atom for bond in bonds for atom in bond}
        loose = [atom for atom in atoms if atom not in bound]
        if loose:
            raise ValueError(f"{name}: the bonds of {', '.join(loose)} are not known. The file {path} does not "
                             "contain them"
                             + (", and the force field has no template with this name and these atoms." if forcefield is not None else
                                ". Give the force field that has the residue (forcefield=)."))
    return np.array([places[atoms[atom].index] for atom in ("N", "CA", "C")]), own, bonds
