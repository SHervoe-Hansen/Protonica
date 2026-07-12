"""
Test-input structures derived on the fly from the AMBER golden files in ``tests/amber``.

The suite no longer ships separate no-hydrogen PDB fixtures. Every input a test needs --
fully protonated, proton-stripped, standard-named -- is produced by transforming the
AMBER ``parm7``/``rst7`` reference for that residue. The AMBER files are the single source
of truth; a "no-hydrogen" input is simply that reference with its titratable protons
deleted (and, optionally, relabeled to a standard residue name).

Two input flavors, selected by ``amber_input(..., as_pdb=...)``:

* Default (``as_pdb=False``) -- an OpenMM ``Modeller`` carrying the AMBER prmtop bond
  graph. Required for constant-pH residue names (AS4, GL4, ...), which OpenMM's ``PDBFile``
  cannot bond (it has no template for them), and for exact-coordinate round-trips.

* ``as_pdb=True`` -- the structure round-tripped through ``PDBFile`` so its connectivity is
  rebuilt from OpenMM's *standard residue templates*, exactly as a user's plain PDB is
  bonded on load. This is the genuine "start from a PDB + the XML force field" entry point
  and requires a standard residue name (use ``rename_to``).
"""
import io
import os
from typing import Iterable, Optional, Union

from openmm.app import Modeller, AmberPrmtopFile, AmberInpcrdFile, PDBFile

_HERE = os.path.dirname(os.path.abspath(__file__))
AMBER_DIR = os.path.join(_HERE, "amber")

# Titratable protons per constant-pH residue: the atoms whose charge toggles between
# protonation states and that a plain input structure (fresh from a PDB) would be missing.
# Deleting these from the AMBER reference reproduces a "no-hydrogen" preparation input.
TITRATABLE_PROTONS = {
    "AS4": ("HD11", "HD12", "HD21", "HD22"),
    "GL4": ("HE11", "HE12", "HE21", "HE22"),
    "CYS": ("HG",),
    "LYS": ("HZ1",),
    "TYR": ("HH",),
    # Histidine's two titratable ring protons (HD1 on ND1, HE2 on NE2). The builder rebuilds
    # both to form HIP even from a neutral tautomer or a hydrogen-free input -- it forces the
    # HIP addHydrogens variant (see ProtonationBuilder.initializeTitrationSites) -- so HIP goes
    # through the same strip-and-rebuild paths as the other residues.
    "HIP": ("HD1", "HE2"),
}

# Non-constant-pH residue names a user's PDB may legitimately carry, paired with the
# constant-pH residue the builder must resolve each to via
# ``protonationbuilder.TITRATABLE_NAME_MAP``. Restricted to names that (a) the map
# recognizes and (b) have an AMBER reference in ``tests/amber``, so the full genuine
# "PDB + XML -> matches AMBER" pipeline can run.
STANDARD_NAME_CASES = [
    ("ASP", "AS4"),   # deprotonated aspartate -> carboxyl syn/anti dummy-proton model
    ("GLU", "GL4"),   # deprotonated glutamate
    ("LYN", "LYS"),   # neutral-lysine name    -> protonated LYS template
    ("CYS", "CYS"),   # cysteine  (constant-pH template shares the standard name)
    ("LYS", "LYS"),   # lysine
    ("TYR", "TYR"),   # tyrosine
    ("HIS", "HIP"),   # histidine -> doubly-protonated HIP (builder forces the HIP variant)
]


def amber_input(res: str, *, strip: Iterable[str] = (), rename_to: Optional[str] = None,
                as_pdb: bool = False) -> Union[Modeller, PDBFile]:
    """
    Load ``ACE-{res}-NME`` from the AMBER golden files as a ``ProtonationBuilder`` input.

    Parameters
    ----------
    res : str
        Constant-pH residue name whose golden files to load (e.g. ``"AS4"``, ``"GL4"``).
    strip : iterable of str, optional
        Atom names to delete from the loaded structure. Passing a residue's titratable
        protons (see :data:`TITRATABLE_PROTONS`) yields the proton-less structure a real
        preparation starts from. Default: delete nothing (the fully protonated reference).
    rename_to : str, optional
        If given, rename the titratable residue to this name (e.g. ``"ASP"``) so the input
        arrives under its *standard* residue name, exercising the builder's name-mapping
        path (``ASP -> AS4``). The ACE/NME caps are never renamed. Default: keep the AMBER
        (constant-pH) name.
    as_pdb : bool, optional
        If ``True``, round-trip the structure through ``PDBFile`` so its connectivity is
        rebuilt from OpenMM's standard residue templates -- the genuine "user supplies a
        PDB" entry point. Requires a standard residue name (pass ``rename_to``); constant-pH
        names such as AS4/GL4 have no PDB template and would come back unbonded. Default:
        ``False`` (return a Modeller carrying the AMBER prmtop bonds).

    Returns
    -------
    openmm.app.Modeller or openmm.app.PDBFile
        An object exposing ``.topology`` and ``.positions``, ready to hand to
        ``ProtonationBuilder``: a Modeller (AMBER prmtop bonds) by default, or a PDBFile
        (standard-template bonds) when ``as_pdb=True``. Freshly constructed on each call, so
        callers may mutate it without affecting one another.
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
        # Round-trip through PDB: PDBFile discards the input bonds and rebuilds them from
        # OpenMM's standard residue templates by name -- exactly how a user's plain PDB is
        # bonded on load. Uses an in-memory buffer, so no temporary file touches disk.
        buffer = io.StringIO()
        PDBFile.writeFile(modeller.topology, modeller.positions, buffer)
        buffer.seek(0)
        return PDBFile(buffer)

    return modeller
