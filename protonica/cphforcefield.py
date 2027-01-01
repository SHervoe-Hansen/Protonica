"""
cphforcefield.py: Provides the CpHForceField class extending OpenMM ForceField to
support titratable residues with multiple protonation states.

This software is part of the Protonica project, which provides a Python-based
implementation of constant-pH molecular dynamics (CpHMD) simulations using OpenMM.

Authors:
    Stefan Hervø-Hansen
Contributors:
    Nobuyuki Matubayasi

Institution: The University of Osaka

Copyright (c) 2025 Stefan Hervø-Hansen, Nobuyuki Matubayasi.
All rights reserved.

License: MIT License
See the LICENSE file for details.

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

For citation details, see the `CITATION` file in the root directory.
"""
__author__ = "Stefan Hervø-Hansen"

import copy
import hashlib
import io
import os
import re
import warnings
import xml.etree.ElementTree as ET
from dataclasses import replace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
import openmm as mm
from openmm import app
from openmm import unit as _unit
from openmm.app import ForceField
from openmm.app import forcefield as _openmm_forcefield
from protonica.titration_data import (ProtonationState, Atom, NonBondedParams, BondTerm, AngleTerm,
                                      TorsionTerm, CMAPTerm, BUNDLED_FORCE_FIELD_SUFFIX)


def _require_attr(element: ET.Element, attribute: str) -> str:
    """
    Return a required XML attribute value, or raise a clear error if it is absent.

    Parameters
    ----------
    element : xml.etree.ElementTree.Element
        The element to read from.
    attribute : str
        Name of the required attribute.

    Returns
    -------
    str
        The attribute's value.

    Raises
    ------
    ValueError
        If the attribute is missing.
    """
    value = element.get(attribute)
    if value is None:
        raise ValueError(
            f"Required attribute '{attribute}' is missing from a <{element.tag}> element "
            f"in the constant-pH force-field XML."
        )
    return value


def _require_float(element: ET.Element, attribute: str) -> float:
    """
    Return a required XML attribute as a float, or raise a clear error if this fails.

    Parameters
    ----------
    element : xml.etree.ElementTree.Element
        The element to read from.
    attribute : str
        Name of the required attribute.

    Returns
    -------
    float
        The attribute's value as a float.

    Raises
    ------
    ValueError
        If the attribute is missing, or if it is not a valid floating-point number.
    """
    raw = _require_attr(element, attribute)
    try:
        return float(raw)
    except ValueError:
        raise ValueError(
            f"Attribute '{attribute}={raw!r}' on a <{element.tag}> element in the "
            f"constant-pH force-field XML is not a valid number."
        ) from None


def _require_int(element: ET.Element, attribute: str) -> int:
    """
    Return a required XML attribute as an int, or raise a clear error if this fails.

    Parameters
    ----------
    element : xml.etree.ElementTree.Element
        The element to read from.
    attribute : str
        Name of the required attribute.

    Returns
    -------
    int
        The attribute's value as an int.

    Raises
    ------
    ValueError
        If the attribute is missing, or if it is not a valid integer.
    """
    raw = _require_attr(element, attribute)
    try:
        return int(raw)
    except ValueError:
        raise ValueError(
            f"Attribute '{attribute}={raw!r}' on a <{element.tag}> element in the "
            f"constant-pH force-field XML is not a valid integer."
        ) from None


#: The data directory of Protonica, which contains the bundled force fields.
_DATA_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# The file names of the bundled constant-pH force fields, by the SHA-256 of their content. The table
# is filled when it is needed for the first time.
_BUNDLED_DIGESTS: Dict[str, str] = {}


def _digest(path: str) -> str:
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def _bundledDigests() -> Dict[str, str]:
    """
    Return the bundled constant-pH force fields as ``{digest: file name}``.

    The digest is the SHA-256 of the file. All files ``*-constph.xml`` in Protonica's data directory
    are included. The result is empty if there are none.
    """
    if not _BUNDLED_DIGESTS and os.path.isdir(_DATA_DIRECTORY):
        for name in sorted(os.listdir(_DATA_DIRECTORY)):
            if name.endswith(BUNDLED_FORCE_FIELD_SUFFIX):
                _BUNDLED_DIGESTS[_digest(os.path.join(_DATA_DIRECTORY, name))] = name
    return _BUNDLED_DIGESTS


def _state_source(path: str) -> str:
    """
    Return the source that is recorded for a state read from ``path``.

    For a bundled constant-pH force field this is the file name (``"amber10-constph.xml"``,
    ``"ff19SB-constph.xml"``). These files are recognized by their content, wherever they are
    stored. For any other file it is the absolute path. A modified file therefore does not get the
    reference energies of a bundled one only because it has the same name.
    """
    return _bundledDigests().get(_digest(path)) or os.path.abspath(path)


def _contentSource(content, label: Optional[str]) -> str:
    """
    Return the source that is recorded for a state read from an open file.

    If the content is that of a bundled constant-pH force field, this is the name of the bundled
    file. Otherwise it is a label and not a path. The label contains the name of the open file, if
    it has one, and no reference energies belong to it.
    """
    raw = content.encode("utf-8") if isinstance(content, str) else content
    bundled = _bundledDigests().get(hashlib.sha256(raw).hexdigest())
    if bundled is not None:
        return bundled
    return f"<open file {label}>" if label else "<open file>"


def _dataDirectories() -> List[str]:
    """
    Return the directories in which a force-field file is looked up by its name, in this order.

    The first ones are OpenMM's data directory and the directories that are registered with it (the
    ``openmm.forcefielddir`` entry points). OpenMM itself looks in the same places. The last one is
    Protonica's data directory. A bundled force field is then found by its name, but it never hides
    a file of OpenMM.
    """
    try:
        directories = list(_openmm_forcefield._getDataDirectories())
    except Exception:                                    # a private function of OpenMM
        directories = [os.path.join(os.path.dirname(app.__file__), "data")]
    return directories + [_DATA_DIRECTORY]


#: The residue templates of the carboxylic acids that are protonated, do not titrate and are inside
#: a chain, with the name of the acidic proton (see CpHForceField._matchAllResiduesToTemplates).
_ACID_PROTONS: Dict[str, str] = {"ASH": "HD2", "GLH": "HE2"}


class CpHForceField(ForceField):
    """
    An OpenMM ``ForceField`` with protonation states for constant-pH molecular dynamics (CpHMD).

    The protonation states are read from custom XML blocks of this form::

        <Residue name="AS4">
            ...
            <Protons number_of_states="2">
                <State index="0" g_k="0.0" proton_count="0">
                    ...
                    <Atom name="OD1" type="OH" charge="-0.8"/>
                    <Atom name="OD2" type="OH" charge="-0.8"/>
                    ...
                </State>
                <State index="1" g_k="4.0" proton_count="1">
                    ...
                    <Atom name="OD1" type="OH" charge="-0.2"/>
                    <Atom name="OD2" type="OH" charge="-0.5"/>
                    ...
                </State>
            </Protons>
        </Residue>

    A block declares *all protonation microstates* of a titratable residue. Each state names every
    atom of the residue template, with the charge that the atom has in this state. The example
    leaves some atoms out. The states are stored in :attr:`protonationStates`, where the other parts
    of the CpHMD code can read them (the modeller, the titration sites and the NCMC kernels).

    All methods of the standard ``ForceField``, such as ``createSystem``, are inherited. The parser
    of OpenMM ignores the ``<Protons>`` blocks.

    This class refuses one case that OpenMM would accept. This is an aspartic or glutamic acid that
    is protonated and does not titrate, if its residue template in the force field (ASH, GLH) gives
    the proton no charge. The templates of ``amber10-constph.xml`` are of this kind. They are the
    deprotonated residues with an additional proton of charge zero, so such a residue would be
    simulated with the charge -1. The templates of ``ff19SB-constph.xml`` are the real acids.

    The atoms of a state can have a ``type``. If the atom types of a residue differ between its
    states, the bonded terms of each state are derived from the force field. For this purpose, each
    state is built as a residue template (see :meth:`getResidueStates`). The bonds, angles, torsions
    and the CMAP map then switch together with the charges and the Lennard-Jones parameters.

    A ``<Protons>`` block can also name a ``family``, as in ``<Protons number_of_states="2"
    family="NTERM">``. The pKa and the reference free energies of the residue are then looked up
    under this name, and all residue templates of the family share them. The titratable termini of
    ``ff19SB-constph.xml`` have such families (see :meth:`getResidueFamily`).

    Parameters
    ----------
    *xmlFiles : str, path-like or file
        OpenMM XML force-field files, in any form that :class:`openmm.app.ForceField` accepts. The
        bundled files are found by their name, which can be a ``str`` or a path object
        (``CpHForceField("ff19SB-constph.xml", "amber19/opc.xml")``). This does not work for a name
        in the ``<Include>`` of another file, because OpenMM looks up these names by itself.

        ``<Protons>`` blocks are read from all of these files, and from every file that is loaded
        later with :meth:`loadFile`. The protonation states can therefore be part of the force field
        itself, as in the bundled files ``amber10-constph.xml`` and ``ff19SB-constph.xml``. They can
        also be in a separate file that is loaded together with a plain force field. The residue
        templates of this file then override the plain ones with ``override="1"``.

    Attributes
    ----------
    protonationStates : dict of {str: tuple of ProtonationState}
        Mapping ``residueName -> (ProtonationState, ...)``. Each
        :class:`~protonica.titration_data.ProtonationState` contains its atoms, its reference energy
        ``g_k`` and its proton count. Each atom has its
        :class:`~protonica.titration_data.NonBondedParams` and its atom type. If the states of a
        residue change atom types, their bonds, angles, torsions and CMAP map are added at the first
        call of :meth:`getResidueStates` for this residue.
    protonationFamilies : dict of {str: str}
        ``residueName -> family`` for the residues whose ``<Protons>`` block names a family.
    """

    # The states of each residue, by the residue name. The attribute is declared at class level so
    # that its type is clear to static analysis.
    protonationStates: Dict[str, Tuple[ProtonationState, ...]]

    def __init__(self, *xmlFiles) -> None:
        if not xmlFiles:
            raise TypeError("CpHForceField needs at least one XML file.")
        # These attributes are set first, because the base constructor loads the files with
        # self.loadFile().
        self.protonationStates = {}
        self.protonationFamilies: Dict[str, str] = {}
        # For each residue name, the <Residue> element from which its states are read, and the
        # origin of this element. The origin consists of the source of its file, its override level,
        # the Lennard-Jones defaults of its file, and whether it is inside <Residues>, where OpenMM
        # reads the templates.
        self._residue_elements: Dict[str, ET.Element] = {}
        self._residue_origins: Dict[str, Tuple[str, int, Dict[str, Dict[str, float]], bool]] = {}
        self._bonded_terms_derived: set = set()
        # True while loadFile() runs, because it registers templates and reads their states itself.
        self._loading = False
        # noinspection PyTypeChecker
        super().__init__(*xmlFiles)

    def loadFile(self, files, resname_prefix: str = '') -> None:
        """
        Load XML files into the force field, together with the protonation states that they declare.

        This method does everything that :meth:`openmm.app.ForceField.loadFile` does, and it accepts
        the same arguments. It takes one file or a tuple of files, each given as a path, as a name
        in the data directories or as an open file. It then reads the ``<Protons>`` blocks of these
        files and of the files that they ``<Include>``. The constructor also loads its files with
        this method, so it makes no difference whether a file is given to the constructor or loaded
        later::

            forcefield = CpHForceField('amber10-constph.xml')
            forcefield.loadFile('tip3p.xml')

        The states of a residue are those of the ``<Residue>`` element whose template the force
        field keeps. If two files define a residue, the one with the higher ``override`` is used,
        for the template and for the states. The order in which the files are loaded does not
        matter. If the template of a titratable residue is overridden by one without a ``<Protons>``
        block, the residue loses its states and a warning is given.

        All derived values are calculated again after each load. These are the Lennard-Jones
        parameters that come from atom types, and the bonded terms of each state. If a later file
        changes a parameter of a titratable residue, the states of the residue therefore change as
        well. Sites that already exist contain their own copies and are not changed, like a
        ``System`` that was created earlier.

        Parameters
        ----------
        files : str, path-like, file or tuple
            The same as for the base method. If a name (a ``str`` or a path object) is neither a
            path nor found in OpenMM's data directories, it is looked up in Protonica's data
            directory. The bundled force fields can therefore be loaded by name. A file that is
            named in an ``<Include>`` is found in the same way as in OpenMM, next to the including
            file or in OpenMM's directories.
        resname_prefix : str, optional
            A prefix for every residue name in the files, as in the base method. The protonation
            states are stored under the names with the prefix, like the templates.

        Raises
        ------
        ValueError
            If a ``<Protons>`` block cannot be read (see the class description for the format). The
            error is also raised if a state names an atom that the template of its residue does not
            have, or if it does not name every atom of this template. It is also raised if a
            ``<Residue>`` element outside ``<Residues>`` contains the states of a residue for which
            the force field has a template. OpenMM does not read templates from such an element.

        Notes
        -----
        If a load fails, in the base method or in a ``<Protons>`` block, the force field is the same
        as before the call, including its templates and parameters. A file that is only half loaded
        would otherwise leave templates that do not match the protonation states. For this purpose,
        the force field is copied before the load. Template generators and matchers belong to the
        caller and are not copied.

        Some force fields cannot be copied, for example those with the AMOEBA parameters of OpenMM.
        The files are then loaded without a copy. If such a load fails, the message says that the
        force field has to be built again.
        """
        entries = list(files) if isinstance(files, tuple) else [files]
        handed: List[Any] = []
        loaded: List[Tuple[Any, Any]] = []               # (path or name, None) or (label, content)

        def substitute(content, name):
            # Some inputs can be read only once. They are read here, and the base method gets a copy
            # with the name of the original, because it uses this name in its error messages.
            stream = io.StringIO(content) if isinstance(content, str) else io.BytesIO(content)
            if name is not None:
                stream.name = name
            return stream

        for entry in entries:
            if hasattr(entry, "read"):                   # an open file
                content = entry.read()
                handed.append(substitute(content, getattr(entry, "name", None)))
                loaded.append((getattr(entry, "name", None), content))
                continue
            try:
                path = self._resolveXmlPath(entry)
            except FileNotFoundError:
                if (isinstance(entry, (str, os.PathLike)) and os.path.exists(entry)
                        and not os.path.isdir(entry)):
                    # This path is not a regular file. It can be a pipe or a /dev/fd/N of the shell.
                    # If the base method read it, there would be nothing left to read here.
                    with open(entry, "rb") as handle:
                        content = handle.read()
                    handed.append(substitute(content, os.fspath(entry)))
                    loaded.append((os.fspath(entry), content))
                else:
                    handed.append(entry)                 # the base method reports the error
                continue
            # A name is passed on as the caller gave it, so that the base method resolves it as
            # usual. The exception is a file that exists only in Protonica's data directory. A path
            # object is passed on as a str with the path that was found. The base method would not
            # look up a path object in the data directories, and it would not search next to it for
            # the files that it includes.
            if isinstance(path, os.PathLike) and isinstance(os.fspath(path), str):
                path = os.fspath(path)
            handed.append(path if self._onlyBundled(entry) or not isinstance(entry, str) else entry)
            loaded.append((path, None))

        # The base method registers the templates while it reads the files, and the states are read
        # afterwards. A failure in between would leave templates that do not match the states. The
        # force field is therefore copied first, and the copy is restored if the load fails.
        before, uncopied = self._copyOfEverything()
        self._loading = True
        try:
            super().loadFile(tuple(handed), resname_prefix)
            elements, origins = dict(self._residue_elements), dict(self._residue_origins)
            passed_over: List[str] = []
            for root, source in self._loadedRoots(loaded):
                self._collectProtons(root, source, resname_prefix, elements, origins, passed_over)
            for resName in passed_over:
                if resName not in elements:
                    warnings.warn(
                        f"Residue '{resName}' has no protonation states. Its <Protons> block belongs to a "
                        "template that is replaced by another one, which has a higher override level and no "
                        "<Protons> block.", UserWarning)
            states, families = self._buildStates(elements, origins)
        except BaseException as failure:
            notes = [self._whereTwice(str(failure), loaded, resname_prefix)]
            if before is not None:
                self.__dict__.clear()
                self.__dict__.update(before)
            else:
                self._loading = False
                notes.append("The force field could not be copied before this file was loaded "
                             f"({type(uncopied).__name__}: {uncopied}), so the failed load could not be undone. "
                             "Its templates and its protonation states may no longer agree. Create the force "
                             "field again.")
            for note in filter(None, notes):
                if hasattr(failure, "add_note"):
                    failure.add_note(note)
                else:                                    # before Python 3.11
                    warnings.warn(note, UserWarning)
            raise
        self._residue_elements, self._residue_origins = elements, origins
        self.protonationStates, self.protonationFamilies = states, families
        self._bonded_terms_derived = set()
        self._loading = False

    def _copyOfEverything(self):
        """
        Copy the whole state of this force field, so that :meth:`loadFile` can restore it.

        Returns the copy and ``None``, or ``None`` and the exception if the force field cannot be
        copied.

        References to the force field itself, which are stored in the parameter generators, are kept
        as they are. The same applies to the template generators and matchers that the caller
        registered. They are callables and often belong to an object of the caller that has its own
        caches and locks. A load does not change them, and the caller continues to use them. Only
        the lists that contain them are copied.
        """
        kept = {id(self): self}
        for registry in ("_templateGenerators", "_templateMatchers"):
            for registered in getattr(self, registry, ()):
                kept[id(registered)] = registered
                owner = getattr(registered, "__self__", None)
                if owner is not None:
                    kept[id(owner)] = owner
        try:
            return copy.deepcopy(self.__dict__, kept), None
        except Exception as error:                   # a part of it cannot be copied
            return None, error

    def registerResidueTemplate(self, template):
        """
        Register a residue template, as :meth:`openmm.app.ForceField.registerResidueTemplate` does.

        If a template that is registered directly replaces the template of a titratable residue, the
        residue loses its protonation states and a warning is given, because the states described
        the old template. This does not apply to the templates that :meth:`loadFile` reads from a
        file.

        A residue can also have states that were read before it had a template. It keeps them only
        if each state names every atom of the new template and no other atoms. To give a new
        template its states, load it from a file with a ``<Protons>`` block instead.
        """
        replaced = self._templates.get(template.name)
        super().registerResidueTemplate(template)
        name = template.name
        if (self._loading or name not in self.protonationStates or replaced is template
                or self._templates.get(name) is not template):
            return
        if replaced is None:
            atoms = {atom.name for atom in template.atoms}
            named = [{atom.name for atom in state.atoms} for state in self.protonationStates[name]]
            if all(state == atoms for state in named):
                return                               # the states came first and match this template
            reason = (("has atoms that are not in its protonation states" if any(atoms - state for state in named) else
                         "lacks atoms of its protonation states"))
        else:
            reason = "replaces the one that they belong to"
        warnings.warn(
            f"Residue '{name}' loses its protonation states, because a template that was registered directly "
            f"(override level {template.overrideLevel}) {reason}.", UserWarning)
        for table in (self.protonationStates, self.protonationFamilies,
                      self._residue_elements, self._residue_origins):
            table.pop(name, None)
        self._bonded_terms_derived.discard(name)

    def _matchAllResiduesToTemplates(self, *args, **kwargs):
        """
        Choose a residue template for each residue of a topology, as OpenMM does, and check the
        result.

        ``createSystem`` begins with this step, and so does every method of ``Modeller`` that builds
        a System.

        Raises
        ------
        ValueError
            If the template chosen for a residue is that of a carboxylic acid whose proton has no
            charge.
        """
        chosen = super()._matchAllResiduesToTemplates(*args, **kwargs)
        # The latest versions of OpenMM return a dictionary here. Earlier versions return a list in
        # the order of the residues.
        topology = kwargs["topology"] if "topology" in kwargs else args[1]
        matched = chosen.items() if isinstance(chosen, dict) else zip(topology.residues(), chosen)
        uncharged = {name for name, proton in _ACID_PROTONS.items() if name in self._templates
                     and any(a.name == proton and a.parameters.get("charge") == 0.0
                             for a in self._templates[name].atoms)}
        wrong = [residue for residue, template in matched if template.name in uncharged]
        if wrong:
            named = ", ".join(f"{r.name} {r.id}" + (f" of chain {r.chain.id}" if str(r.chain.id).strip() else "")
                              for r in wrong[:5]) + (f" and {len(wrong) - 5} more" if len(wrong) > 5 else "")
            raise ValueError(
                f"These residues have the proton of their carboxylic acid but do not titrate: {named}. The "
                f"residue templates of this force field for them ({' and '.join(sorted(uncharged))}) give this "
                "proton no charge. Each residue would be simulated with the charge -1, as if it were "
                "deprotonated. There are three solutions. Let the residues titrate with residues= of "
                "CpHModeller.addTitratableHydrogens, which also adds the other hydrogens, so do not call "
                'addHydrogens before it. Or prepare them without the proton. For this, use "ASP" and "GLU" in '
                "variants= of the same method, after renaming an ASH or a GLH. A residue without the proton in "
                "the structure gets none at a pH above 4.4. Or use a force field with templates for the acids "
                "(ff19SB-constph.xml).")
        return chosen

    # -----------------------
    # Public API (camelCase)
    # -----------------------
    def getResidueStates(self, resName: str) -> List[ProtonationState]:
        """
        Return the protonation states of a residue type.

        These are the states of the force field itself. A state is immutable, so the caller cannot
        change the force field or another site with it. A titration site has separate states, which
        also contain the indices of its atoms.

        Parameters
        ----------
        resName : str
            Name of the titratable residue (e.g. ``"AS4"``, ``"GL4"``, ``"HIP"``).

        Returns
        -------
        list of ProtonationState
            The protonation states of the residue. The list is empty if the residue is not
            titratable, which means that it has no ``<Protons>`` block.
        """
        if resName in self.protonationStates:
            self._ensureBondedTerms(resName)
        return list(self.protonationStates.get(resName, ()))

    def getResidueFamily(self, resName: str) -> Optional[str]:
        """
        Return the family that the ``<Protons>`` block of a residue names, or ``None``.

        A site of this residue looks up its pKa and its reference free energies under the family
        (see :attr:`~protonica.titration_data.TitrationSite.referenceKey`). All residue templates of
        the family therefore share these values. ``ff19SB-constph.xml`` assigns each titratable
        terminus to one of six families, ``NTERM``, ``NTERM_GLY``, ``NTERM_PRO``, ``CTERM``,
        ``CTERM_GLY`` and ``CTERM_PRO``.
        """
        return self.protonationFamilies.get(resName)

    def listTitratableResidues(self) -> List[str]:
        """
        Return the names of all residues for which protonation states are defined.

        Returns
        -------
        list of str
            The names of the residues with a ``<Protons>`` block, in the order in which they were
            added.
        """
        return list(self.protonationStates.keys())

    # -----------------------
    # Internal API (_camelCase)
    # -----------------------
    def _whereTwice(self, refusal: str, loaded: Sequence[Tuple[Any, Any]], prefix: str) -> Optional[str]:
        """
        Describe which files contain a residue template that OpenMM refused to register twice.

        The files are those of the current load, under the names by which OpenMM finds them. The
        result is ``None`` if the load was refused for another reason.
        """
        template = re.match("Residue template (.+) with the same override level", refusal)
        if template is None:
            return None
        name, files = template.group(1), []
        try:
            for root, source in self._loadedRoots(loaded):
                if any(prefix + residue.get("name", "") == name for residue in root.iterfind("Residues/Residue")):
                    files.append(next((os.path.relpath(source, directory) for directory in _dataDirectories()
                                       if source.startswith(os.path.join(directory, ""))), source))
        except Exception:                                # one of the files cannot be read
            return None
        if not files:
            return None
        if len(files) == 1:
            files.append("a file loaded before")
        advice = ((" With amber10-constph.xml, use the water files in the top folder of OpenMM, such as "
                     "tip3p.xml, and ions_jc_tip3p.xml for the ions." if name == "CE" else
                     ""))
        return f"{name} is a residue template of {' and of '.join(files)}.{advice}"

    def _loadedRoots(self, loaded: Sequence[Tuple[Any, Any]]) -> Iterator[Tuple[ET.Element, str]]:
        """
        Yield the root element and the source of every document that a :meth:`loadFile` call loaded.

        They have the same order as in the base method. The files that were given come first,
        followed by the files that they ``<Include>``. An included file is also found in the same
        way as in the base method, either next to the including file or by its name.
        """
        queue = list(loaded)
        seen = {os.path.realpath(label) for label, content in loaded if content is None}
        position = 0
        while position < len(queue):
            label, content = queue[position]
            position += 1
            if content is not None:
                root, parent = ET.fromstring(content), ''
                source = _contentSource(content, label)
            else:
                root = ET.parse(label).getroot()
                parent = (os.path.dirname(os.fspath(label))
                          if isinstance(label, (str, os.PathLike)) else '')
                source = _state_source(os.fspath(label))
            yield root, source
            for included in root.findall('Include'):
                name = included.attrib['file']
                joined = os.path.join(parent, name)
                path = self._resolveXmlPath(joined if os.path.isfile(joined) else name)
                if os.path.realpath(path) not in seen:
                    seen.add(os.path.realpath(path))
                    queue.append((path, None))

    def _collectProtons(self, root: ET.Element, source: str, prefix: str,
                        elements: Dict[str, ET.Element], origins: Dict[str, Tuple],
                        passed_over: List[str]) -> None:
        """
        Find the ``<Residue>`` elements of one document from which the protonation states are read.

        The elements are stored in ``elements`` and their origins in ``origins``.

        The states of a residue belong to the element whose template the force field keeps. If
        OpenMM skips the template of an element, because there is one with a higher ``override``,
        the element is skipped here as well. If such an element has a ``<Protons>`` block, its name
        is added to ``passed_over``, so that the caller can report a residue that is left without
        states. An element that replaces a known one with a lower ``override`` takes its place. If
        the new element has no ``<Protons>`` block, the residue loses its states.

        OpenMM reads templates only from the ``<Residue>`` elements inside ``<Residues>``. An
        element in any other place registers no template. Its states are therefore read only if they
        cannot contradict a template, which means that the force field has no template for this
        residue. This is the case for a file that contains only states. If there is a template with
        this name, the element is refused. An element without a ``<Protons>`` block is ignored.

        If there are two such elements for one residue, the residue is defined twice and the last
        definition is used. An element inside ``<Residues>`` that is read later replaces one
        outside, whatever their override levels are.
        """
        file_defaults: Dict[str, Dict[str, float]] = {}
        for nb_force in root.iter('NonbondedForce'):
            for nb_atom in nb_force.findall('Atom'):
                atomType = nb_atom.get('type')
                sigma = nb_atom.get('sigma')
                epsilon = nb_atom.get('epsilon')
                if atomType and sigma is not None and epsilon is not None:
                    file_defaults[atomType] = {'sigma': float(sigma), 'epsilon': float(epsilon)}

        section = root.find('Residues')              # the first one, as in OpenMM
        registered = ({id(residue) for residue in section.findall('Residue')}
                      if section is not None else set())
        for residue in root.iter('Residue'):
            protons = residue.find('Protons')
            inside = id(residue) in registered
            if not inside and protons is None:
                continue                                 # neither a template nor states
            if residue.get('name') is None:
                if protons is not None:
                    _require_attr(residue, 'name')           # raises an error with the name of the attribute
                continue
            resName = prefix + residue.get('name')
            level = int(residue.get('override', 0))
            template = self._templates.get(resName)
            if not inside:
                if template is not None:
                    raise ValueError(
                        f"Residue '{resName}' has a <Protons> block in a <Residue> element outside <Residues>, "
                        "where OpenMM does not read templates. The force field has another template with this "
                        "name, and the states do not belong to it. Move the element into <Residues>, with "
                        'override="1" if it should replace the template.')
            elif template is not None and level < template.overrideLevel:
                if protons is not None:
                    passed_over.append(resName)
                continue
            known = resName in elements
            replaces = known and (level > origins[resName][1] or (inside and not origins[resName][3]))
            if protons is None or not protons.findall('State'):
                if replaces:
                    warnings.warn(
                        f"Residue '{resName}' loses its protonation states, because its template was overridden "
                        f"(override level {level}) by one without a <Protons> block.",
                        UserWarning)
                    del elements[resName], origins[resName]
                continue
            if known and not replaces:
                warnings.warn(
                    f"Duplicate <Protons> definition for residue '{resName}' in the constant-pH force-field XML. "
                    "The later definition overrides the earlier one.",
                    UserWarning,
                )
            elements[resName] = residue
            origins[resName] = (source, level, file_defaults, inside)

    def _buildStates(self, elements: Dict[str, ET.Element], origins: Dict[str, Tuple]
                     ) -> Tuple[Dict[str, Tuple[ProtonationState, ...]], Dict[str, str]]:
        """
        Read the protonation states and families of every residue in ``elements``.

        The Lennard-Jones parameters of each ``<Atom>`` in a ``<State>`` come from the first of
        these sources that has them:

        - the explicit attributes ``sigma`` and ``epsilon`` of the atom
        - the parameters of the atom type in the force field as it is now
        - the ``<NonbondedForce>`` section in the file of the residue, for a type that the force
          field did not register

        The second source contains the values that ``createSystem`` uses. A file that was loaded
        later may have redefined them, and they are then different from those in the file of the
        residue. The ``source`` of the states records this. They are no longer the states of that
        file alone, and reference energies that were calibrated for the file do not apply to them.

        Raises
        ------
        ValueError
            If an atom has neither explicit ``sigma``/``epsilon`` nor a default for its type, or if
            it has only one of the two. The error is also raised if the states are not indexed in
            document order. The same applies if a state names an atom that the template of the
            residue does not have, omits one that it has, or names one twice.
        """
        table = self._typeLennardJonesDefaults()
        protonationStates: Dict[str, Tuple[ProtonationState, ...]] = {}
        protonationFamilies: Dict[str, str] = {}
        for resName, residue in elements.items():
            source, _level, file_defaults, _inside = origins[resName]
            default_params = {**file_defaults, **table}
            redefined: set = set()
            protons = residue.find('Protons')
            template_types = {a.get('name'): a.get('type') for a in residue.findall('Atom')}
            residue_states: List[ProtonationState] = []

            for expected_index, state in enumerate(protons.findall('State')):
                # The states are read in document order, and the rest of the code identifies them by
                # their position. If a state has an index attribute, it must match this position. A
                # different order or a gap would otherwise assign the wrong g_k and proton_count
                # without any error.
                index_attr = state.get('index')
                if index_attr is not None and int(index_attr) != expected_index:
                    raise ValueError(
                        f"Residue '{resName}' has a <State> at position {expected_index} declaring "
                        f"index='{index_attr}'. State indices must match document order (or be omitted)."
                    )
                atoms_list: List[Atom] = []
                for atom_elem in state.findall('Atom'):
                    name = _require_attr(atom_elem, 'name')
                    if any(atom.name == name for atom in atoms_list):
                        # Without this check, the second entry would be used without a warning.
                        raise ValueError(
                            f"State {expected_index} of residue '{resName}' contains the atom '{name}' twice. A "
                            "state must give one charge for each atom of its residue.")
                    atomType = atom_elem.get('type') or template_types.get(name)
                    charge = _require_float(atom_elem, 'charge')

                    # Explicit values of sigma and epsilon are used first, and then the defaults of
                    # the type.
                    sigma_str = atom_elem.get('sigma')
                    epsilon_str = atom_elem.get('epsilon')

                    if sigma_str is not None and epsilon_str is not None:
                        sigma = _require_float(atom_elem, 'sigma')
                        epsilon = _require_float(atom_elem, 'epsilon')
                    elif sigma_str is not None or epsilon_str is not None:
                        # Only one of sigma and epsilon was given, which is almost always a mistake.
                        # It is refused here. Otherwise it would be replaced by the default of the
                        # type without a warning, or the misleading error "no explicit values" would
                        # be raised below.
                        given, missing = (('sigma', 'epsilon') if sigma_str is not None
                                          else ('epsilon', 'sigma'))
                        raise ValueError(
                            f"Atom '{name}' in residue '{resName}' specifies {given} without {missing}. Give both "
                            "sigma and epsilon, or neither of them."
                        )
                    elif atomType and atomType in default_params:
                        sigma = default_params[atomType]['sigma']
                        epsilon = default_params[atomType]['epsilon']
                        if file_defaults.get(atomType, default_params[atomType]) != default_params[atomType]:
                            redefined.add(atomType)
                    else:
                        raise ValueError(
                            f"Missing sigma/epsilon for atom '{name}' (type: '{atomType}') "
                            f"in residue '{resName}'. No explicit values and no default in <NonbondedForce>."
                        )

                    nb_params = NonBondedParams(charge=charge, sigma=sigma, epsilon=epsilon)
                    atoms_list.append(Atom(name=name, nonbondedParams=nb_params, atomType=atomType))

                # The attribute g_k is the reference energy.
                p_state = ProtonationState(
                    atoms=atoms_list,
                    referenceEnergy=_require_float(state, 'g_k'),
                    protonCount=_require_int(state, 'proton_count'),
                    source=source,
                )
                residue_states.append(p_state)

            if redefined:
                changed = f"{source} (Lennard-Jones parameters of {', '.join(sorted(redefined))} from another file)"
                residue_states = [replace(p_state, source=changed) for p_state in residue_states]

            # The states must match the template that the force field uses for the residue. Each
            # state has to name every atom of the template and no other atoms.
            template = self._templates.get(resName)
            if template is not None:
                template_atoms = {atom.name for atom in template.atoms}
                for stateIndex, p_state in enumerate(residue_states):
                    named = {atom.name for atom in p_state.atoms}
                    unknown = sorted(named - template_atoms)
                    if unknown:
                        raise ValueError(
                            f"State {stateIndex} of residue '{resName}' contains the atoms {unknown}, which the "
                            f"template of the residue (override level {template.overrideLevel}) does not have.")
                    unnamed = sorted(template_atoms - named)
                    if unnamed:
                        raise ValueError(
                            f"State {stateIndex} of residue '{resName}' does not contain the atoms {unnamed} of "
                            f"its template (override level {template.overrideLevel}). Every state must list all "
                            "atoms of the residue with their charges, even if a charge is the same in all states.")

            protonationStates[resName] = tuple(residue_states)
            family = protons.get('family')
            if family is not None:
                if not family.strip():
                    raise ValueError(f"Residue '{resName}' has an empty family name in its <Protons> block.")
                protonationFamilies[resName] = family
        return protonationStates, protonationFamilies

    @staticmethod
    def _resolveXmlPath(xmlFile):
        """
        Return the path of a force-field file that is given by its path or by its name.

        A file that exists is returned as it was given. Otherwise the data directories are searched
        for a file with this name, first those of OpenMM and then the one of Protonica
        (:func:`_dataDirectories`). An argument that is neither a ``str`` nor a path object, such as
        bytes, is returned unchanged, and OpenMM has to handle it.
        """
        if not isinstance(xmlFile, (str, os.PathLike)):
            return xmlFile
        name = os.fspath(xmlFile)
        if not isinstance(name, str):
            return xmlFile
        if os.path.isfile(name):
            return xmlFile
        for directory in _dataDirectories():
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate):
                return candidate
        raise FileNotFoundError(
            f"force-field file {xmlFile!r} not found. It is not an existing path, and the data directories of "
            f"OpenMM and Protonica ({_DATA_DIRECTORY}) contain no file with this name")

    @staticmethod
    def _onlyBundled(xmlFile) -> bool:
        """Return whether a name is found only in Protonica's data directory, and not where OpenMM
        looks."""
        if not isinstance(xmlFile, (str, os.PathLike)) or not isinstance(os.fspath(xmlFile), str):
            return False
        name = os.fspath(xmlFile)
        return (not os.path.isfile(name)
                and not any(os.path.isfile(os.path.join(directory, name))
                            for directory in _dataDirectories()[:-1])
                and os.path.isfile(os.path.join(_DATA_DIRECTORY, name)))

    # -----------------------
    # Bonded terms of each state
    # -----------------------

    def _typeLennardJonesDefaults(self) -> Dict[str, Dict[str, float]]:
        """Return ``{atom type: {"sigma", "epsilon"}}`` from the nonbonded generator of the force
        field."""
        defaults: Dict[str, Dict[str, float]] = {}
        for generator in getattr(self, "_forces", []):
            params = getattr(generator, "params", None)
            table = getattr(params, "paramsForType", None)
            if table is None:
                continue
            for atomType, values in table.items():
                if "sigma" in values and "epsilon" in values:
                    defaults[atomType] = {"sigma": float(values["sigma"]),
                                           "epsilon": float(values["epsilon"])}
        return defaults

    def statesChangeAtomTypes(self, resName: str) -> bool:
        """Return whether any atom of the residue has different types in different protonation
        states."""
        types: Dict[str, set] = {}
        for state in self.protonationStates.get(resName, []):
            for atom in state.atoms:
                types.setdefault(atom.name, set()).add(atom.atomType)
        return any(len(t) > 1 for t in types.values())

    def _ensureBondedTerms(self, resName: str) -> None:
        """Derive the bonded terms of each state, once for each residue whose states change atom
        types."""
        if resName in self._bonded_terms_derived:
            return
        if self.statesChangeAtomTypes(resName):
            self._deriveBondedTerms(resName)
        # The residue is marked only after its terms are complete. If the derivation fails, the next
        # request tries it again. Otherwise that request would return states without bonded terms.
        self._bonded_terms_derived.add(resName)

    def _plainView(self) -> "CpHForceField":
        """
        Return a temporary force field that shares everything with this one except the template
        registry.

        The derivation of the bonded terms registers temporary templates. They are added to the
        temporary force field and never reach this one. The temporary force field contains all atom
        types, parameters and templates that this one has now. It does not matter whether they come
        from a file that was given by name, from an open file, from a file that was loaded later or
        from a template generator. A second force field that is read again from the names of the
        files would not have all of them.
        """
        view = copy.copy(self)
        view._loading = True                 # temporary templates must not change the states
        view._templates = dict(self._templates)
        view._templateSignatures = {signature: list(templates)
                                    for signature, templates in self._templateSignatures.items()}
        return view

    def _deriveBondedTerms(self, resName: str) -> None:
        """
        Fill ``bonds``, ``angles``, ``torsions`` and ``cmap`` of every state of ``resName``.

        Each state is registered as a separate residue template with the atom types of the state, in
        a temporary copy of the force field. The residue gets a cap at each of its external bonds.
        This gives ACE-X-NME for a residue inside a chain, ACE-X for a C-terminal residue and X-NME
        for an N-terminal one. A System is built for the capped residue with this template, and
        every bonded term that contains an atom of the residue is read from it.

        A proton that is a dummy in a state keeps its type, and its terms are the same in every
        state. The terms that reach the caps are checked. They must be the same in every state,
        because the atom classes of the backbone do not change with the protonation. The CMAP map is
        an exception. It is assigned per residue type and may differ.
        """
        element = self._residue_elements[resName]
        atom_elems = element.findall('Atom')
        names = [a.get('name') for a in atom_elems]
        template_types = {a.get('name'): a.get('type') for a in atom_elems}
        # In the older files of OpenMM, the atoms of a bond are given by their numbers.
        bonds = [(b.get('atomName1') or names[int(b.get('from'))], b.get('atomName2') or names[int(b.get('to'))])
                 for b in element.findall('Bond')]
        external = [b.get('atomName') or names[int(b.get('from'))] for b in element.findall('ExternalBond')]
        if not external or not set(external) <= {"C", "N"} or len(set(external)) != len(external):
            raise NotImplementedError(
                f"{resName}: the bonded terms of the states are derived in a compound with peptide caps, so the "
                f"external bonds of the residue must be N, C or both (found {external}).")
        caps = (["ACE"] if "N" in external else []) + (["NME"] if "C" in external else [])
        # Each residue gets a new copy. Otherwise the temporary templates that are registered below
        # would make the template matching of the copy ambiguous for the next residue.
        plain = self._plainView()
        for cap in caps:
            if cap not in plain._templates:
                raise NotImplementedError(
                    f"{resName}: a template with the name {cap} is needed to derive the bonded terms of the "
                    "states. A force field that was loaded with resname_prefix has it under another name, which "
                    "is not supported.")
        index_of = {name: i for i, name in enumerate(names)}
        # The new states are stored at the end. If the derivation fails before that, the residue
        # keeps its states without bonded terms and they are derived again later. It never has only
        # a part of them.
        states = list(self.protonationStates[resName])
        for stateIndex, state in enumerate(states):
            state_types = {a.name: a.atomType for a in state.atoms}
            state_charges = {a.name: a.nonbondedParams.charge for a in state.atoms}
            missing = [n for n in names if n not in state_types]
            if missing:
                raise ValueError(f"{resName} state {stateIndex} lacks atoms {missing} of the template")
            template_name = f"{resName}-protonica-state-{stateIndex}"
            template = ForceField._TemplateData(template_name)
            for name in names:
                atomType = state_types[name] or template_types[name]
                # The charge is set on the template atom for force fields that take it from the
                # residue (UseAttributeFromResidue). The bonded terms do not depend on it.
                template.addAtom(ForceField._TemplateAtomData(name, atomType,
                                                              plain._atomTypes[atomType].element,
                                                              {"charge": state_charges[name]}))
            for a, b in bonds:
                template.addBond(index_of[a], index_of[b])
            for name in external:
                template.addExternalBond(index_of[name])
            plain._templates.pop(template_name, None)
            plain.registerResidueTemplate(template)
            topology, residue = self._cappedTopology(plain, resName, names, template_types, bonds, caps)
            system = plain.createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=None,
                                        rigidWater=False, removeCMMotion=False,
                                        residueTemplates={residue: template_name})
            bonded = (mm.RBTorsionForce, mm.CustomTorsionForce, mm.CustomBondForce, mm.CustomAngleForce,
                      mm.CustomCompoundBondForce, mm.CustomCentroidBondForce)
            others = [type(f).__name__ for f in system.getForces() if isinstance(f, bonded)]
            if others or sum(isinstance(f, mm.HarmonicBondForce) for f in system.getForces()) > 1:
                raise NotImplementedError(
                    f"{resName}: the force field contains {others or ['a second HarmonicBondForce']}, whose terms "
                    "cannot be derived for each state. Only harmonic bonds, harmonic angles, periodic torsions "
                    "and CMAP terms can change with the state.")
            states[stateIndex] = self._withBondedTerms(state, system, topology, residue)
        states = self._giveDummiesTheirRealTerms(resName, states)
        from .titration_data import bondedTermTables
        tables = [bondedTermTables(s) for s in states]
        for kind in ("bonds", "angles", "torsions"):
            for key in sorted({k for t in tables for k in t[kind]}):
                if any(n.startswith(("-", "+")) for n in key):
                    values = [t[kind].get(key) for t in tables]
                    if any(v != values[0] for v in values[1:]):
                        raise ValueError(
                            f"{resName}: the term {key}, which includes atoms of a neighboring residue, differs "
                            "between the states")
        self.protonationStates[resName] = tuple(states)

    @staticmethod
    def _giveDummiesTheirRealTerms(resName: str, states: Sequence[ProtonationState]) -> List[ProtonationState]:
        """
        Return the states with the bonded terms of their dummy protons.

        A dummy proton is a hydrogen that has zero charge in this state and a charge in another one.
        It gets the bonded terms of a state in which it is real, so its terms are the same in every
        state. If they were derived from the atom types of the state itself, they would depend on
        the types that its neighbors have in this state. For some combinations the force field has
        no parameters at all, and the dummy could then drift away.

        Some terms couple two such protons that are never real in the same state, for example the
        two placements on one carboxyl oxygen. Such a term belongs to no state. It is removed from
        every state, and the System keeps it as the residue template builds it. It is a property of
        the representation and not of a state.
        """
        from .titration_data import orientedKey

        def is_hydrogen(name):
            return name.lstrip("0123456789").startswith("H")

        charge = [{a.name: a.nonbondedParams.charge for a in st.atoms} for st in states]
        names = list(charge[0])
        titratable = {n for n in names if is_hydrogen(n)
                      and any(q[n] == 0.0 for q in charge) and any(q[n] != 0.0 for q in charge)}
        dummies = [{n for n in titratable if q[n] == 0.0} for q in charge]
        found = []
        for i, state in enumerate(states):
            terms: Dict[str, list] = {}
            for kind in ("bonds", "angles", "torsions") if dummies[i] else ():
                kept = [t for t in getattr(state, kind) if not (set(t.atoms) & dummies[i])]
                donor_of_key: Dict[tuple, int] = {}
                for j, donor in enumerate(states):
                    if j == i:
                        continue
                    for t in getattr(donor, kind):
                        involved = set(t.atoms) & dummies[i]
                        if not involved or (set(t.atoms) & titratable & dummies[j]):
                            continue                  # no dummy of this state, or also one of the other
                        key = orientedKey(t.atoms)
                        if donor_of_key.setdefault(key, j) != j:
                            continue                       # already given by an earlier state
                        kept.append(t)
                missing = [n for n in sorted(dummies[i])
                           if not any(n in t.atoms for t in kept) and kind == "bonds"]
                if missing:
                    raise ValueError(f"{resName} state {i}: no state has bonded terms for the dummy protons "
                                     f"{missing}")
                terms[kind] = kept
            found.append(replace(state, **terms))
        return found

    @staticmethod
    def _cappedTopology(plain: ForceField, resName: str, names, template_types, bonds, caps=("ACE", "NME")):
        """
        Return the topology of a residue X that is capped by ``caps``, and the residue X in it.

        ACE is placed before the residue and NME after it. The result is ACE-X-NME, ACE-X or X-NME.
        The atoms of X are those of its ``<Residue>`` element.
        """
        topology = app.Topology()
        chain = topology.addChain("A")
        by_residue = []
        residue_x = None
        labels = (["ACE"] if "ACE" in caps else []) + [resName] + (["NME"] if "NME" in caps else [])
        for label in labels:
            residue = topology.addResidue(label, chain)
            atoms = {}
            if label == resName:
                for name in names:
                    atoms[name] = topology.addAtom(name, plain._atomTypes[template_types[name]].element,
                                                   residue)
                for a, b in bonds:
                    topology.addBond(atoms[a], atoms[b])
                residue_x = residue
            else:
                template = plain._templates[label]
                added = []
                for ta in template.atoms:
                    added.append(topology.addAtom(ta.name, plain._atomTypes[ta.type].element, residue))
                    atoms[ta.name] = added[-1]
                for i, j in template.bonds:
                    topology.addBond(added[i], added[j])
            by_residue.append(atoms)
        for before, after in zip(by_residue, by_residue[1:]):
            topology.addBond(before["C"], after["N"])
        return topology, residue_x

    @staticmethod
    def _withBondedTerms(state: ProtonationState, system: mm.System, topology: app.Topology, residue) -> ProtonationState:
        """Return the state with every bonded and CMAP term of ``system`` that contains an atom of
        ``residue``."""
        tags: Dict[int, str] = {}
        own = set()
        for atom in topology.atoms():
            if atom.residue is residue:
                tags[atom.index] = atom.name
                own.add(atom.index)
            elif atom.residue.index < residue.index:
                tags[atom.index] = "-" + atom.name
            else:
                tags[atom.index] = "+" + atom.name
        bonds, angles, torsions, cmap = [], [], [], None
        for force in system.getForces():
            if isinstance(force, mm.HarmonicBondForce):
                for b in range(force.getNumBonds()):
                    p1, p2, r0, k = force.getBondParameters(b)
                    if p1 in own or p2 in own:
                        bonds.append(BondTerm((tags[p1], tags[p2]), r0._value, k._value))
            elif isinstance(force, mm.HarmonicAngleForce):
                for a in range(force.getNumAngles()):
                    p1, p2, p3, t0, k = force.getAngleParameters(a)
                    if p1 in own or p2 in own or p3 in own:
                        angles.append(AngleTerm((tags[p1], tags[p2], tags[p3]), t0._value, k._value))
            elif isinstance(force, mm.PeriodicTorsionForce):
                for t in range(force.getNumTorsions()):
                    p1, p2, p3, p4, n, phase, k = force.getTorsionParameters(t)
                    if any(p in own for p in (p1, p2, p3, p4)):
                        torsions.append(TorsionTerm((tags[p1], tags[p2], tags[p3], tags[p4]), int(n), phase._value, k._value))
            elif isinstance(force, mm.CMAPTorsionForce):
                for t in range(force.getNumTorsions()):
                    m, *atoms = force.getTorsionParameters(t)
                    if any(p in own for p in atoms):
                        if cmap is not None:
                            raise ValueError(f"{residue.name}: more than one CMAP term touches the residue")
                        size, values = force.getMapParameters(m)
                        if isinstance(values, _unit.Quantity):
                            values = values.value_in_unit(_unit.kilojoule_per_mole)
                        cmap = CMAPTerm(tuple(tags[p] for p in atoms), int(size), tuple(float(v) for v in values))
        return replace(state, bonds=bonds, angles=angles, torsions=torsions, cmap=cmap)

