"""
Test input structures made from the Amber reference files in ``tests/amber``.

Every input that a test needs is produced by transforming the Amber ``parm7``/``rst7`` reference of
the residue, whether it is fully protonated, without protons or with a standard name. The Amber
files are the only source. An input without hydrogens is the reference with its titratable protons
deleted and optionally renamed to a standard residue name.

``amber_input(..., as_pdb=...)`` selects between two kinds of input:

* The default (``as_pdb=False``) is an OpenMM ``Modeller`` with the bonds of the Amber prmtop. This
  is required for constant-pH residue names (AS4, GL4, ...), for which OpenMM's ``PDBFile`` has no
  template and creates no bonds. It is also required for round trips with exact coordinates.

* With ``as_pdb=True`` the structure is written to and read from ``PDBFile``, so its bonds come from
  OpenMM's standard residue templates, as for a plain PDB file of a user. This starts from a PDB
  file and the XML force field, and requires a standard residue name (use ``rename_to``).
"""
import io
import os
from typing import Iterable, Optional, Union

from openmm.app import Modeller, AmberPrmtopFile, AmberInpcrdFile, PDBFile

_HERE = os.path.dirname(os.path.abspath(__file__))
AMBER_DIR = os.path.join(_HERE, "amber")

# Titratable protons of each constant-pH residue. These atoms change their charge between
# protonation states and are missing in a plain input structure from a PDB file. Deleting them from
# the Amber reference gives an input without hydrogens.
TITRATABLE_PROTONS = {
    "AS4": ("HD11", "HD12", "HD21", "HD22"),
    "GL4": ("HE11", "HE12", "HE21", "HE22"),
    "CYS": ("HG",),
    "LYS": ("HZ1",),
    "TYR": ("HH",),
    # The two titratable ring protons of histidine (HD1 on ND1, HE2 on NE2). The modeller rebuilds
    # both to form HIP, also from a neutral tautomer or an input without hydrogens. It forces the
    # HIP variant of addHydrogens (see CpHModeller.addTitratableHydrogens). HIP therefore takes the
    # same path of removing and rebuilding as the other residues.
    "HIP": ("HD1", "HE2"),
}

# Standard residue names that a PDB file of a user may contain, each with the constant-pH residue
# that the modeller must select through ``modeller.TITRATABLE_NAME_MAP``. Only names that the map
# recognizes and that have an Amber reference in ``tests/amber`` are listed. The whole path from PDB
# and XML to agreement with Amber can then be run.
STANDARD_NAME_CASES = [
    ("ASP", "AS4"),   # deprotonated aspartate, carboxyl syn/anti dummy-proton model
    ("GLU", "GL4"),   # deprotonated glutamate
    ("LYN", "LYS"),   # neutral lysine name, protonated LYS template
    ("CYS", "CYS"),   # cysteine (the constant-pH template has the standard name)
    ("LYS", "LYS"),   # lysine
    ("TYR", "TYR"),   # tyrosine
    ("HIS", "HIP"),   # histidine, doubly protonated HIP (the modeller forces the HIP variant)
]


def amber_input(res: str, *, strip: Iterable[str] = (), rename_to: Optional[str] = None,
                as_pdb: bool = False) -> Union[Modeller, PDBFile]:
    """
    Load ``ACE-{res}-NME`` from the Amber reference files as a structure for ``CpHModeller``.

    Parameters
    ----------
    res : str
        Constant-pH residue name whose reference files are loaded (e.g. ``"AS4"``, ``"GL4"``).
    strip : iterable of str, optional
        Atom names to delete from the loaded structure. With the titratable protons of a residue
        (see :data:`TITRATABLE_PROTONS`), the result is the structure without protons that a real
        preparation starts from. By default nothing is deleted, which gives the fully protonated
        reference.
    rename_to : str, optional
        Rename the titratable residue to this name (e.g. ``"ASP"``), so that the input has its
        *standard* residue name. This tests the name mapping of the modeller (ASP to AS4). The
        ACE/NME caps are never renamed. By default the Amber (constant-pH) name is kept.
    as_pdb : bool, optional
        If ``True``, write the structure to and read it from ``PDBFile``, so that its bonds come
        from OpenMM's standard residue templates, as for a PDB file from a user. This requires a
        standard residue name (pass ``rename_to``). Constant-pH names such as AS4/GL4 have no PDB
        template and would have no bonds. With the default ``False``, a Modeller with the bonds of
        the Amber prmtop is returned.

    Returns
    -------
    openmm.app.Modeller or openmm.app.PDBFile
        An object with ``.topology`` and ``.positions``, from which a ``CpHModeller`` can be made.
        It is a Modeller with Amber prmtop bonds by default, or a PDBFile with standard-template
        bonds when ``as_pdb=True``. Each call creates a new object, so the caller may change it
        without affecting others.
    """
    inp = AmberInpcrdFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.rst7"))
    prm = AmberPrmtopFile(os.path.join(AMBER_DIR, f"ACE-{res}-NME.parm7"),
                          periodicBoxVectors=inp.boxVectors)
    modeller = Modeller(prm.topology, inp.positions)

    strip = set(strip)
    if strip:
        modeller.delete([a for a in modeller.topology.atoms() if a.name in strip])

    if rename_to is not None:
        for residue in modeller.topology.residues():
            if residue.name == res:
                residue.name = rename_to

    if as_pdb:
        # Round trip through the PDB format. PDBFile discards the input bonds and rebuilds them by
        # name from OpenMM's standard residue templates, as for a plain PDB file of a user. An
        # in-memory buffer is used, so no temporary file is written.
        buffer = io.StringIO()
        PDBFile.writeFile(modeller.topology, modeller.positions, buffer)
        buffer.seek(0)
        return PDBFile(buffer)

    return modeller
