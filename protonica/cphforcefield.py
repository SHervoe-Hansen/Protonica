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
    Return a required XML attribute parsed as a float, with a clear error on failure.

    Parameters
    ----------
    element : xml.etree.ElementTree.Element
        The element to read from.
    attribute : str
        Name of the required attribute.

    Returns
    -------
    float
        The attribute's value parsed as a float.

    Raises
    ------
    ValueError
        If the attribute is missing, or is present but not a valid floating-point number.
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
    Return a required XML attribute parsed as an int, with a clear error on failure.

    Parameters
    ----------
    element : xml.etree.ElementTree.Element
        The element to read from.
    attribute : str
        Name of the required attribute.

    Returns
    -------
    int
        The attribute's value parsed as an int.

    Raises
    ------
    ValueError
        If the attribute is missing, or is present but not a valid integer.
    """
    raw = _require_attr(element, attribute)
    try:
        return int(raw)
    except ValueError:
        raise ValueError(
            f"Attribute '{attribute}={raw!r}' on a <{element.tag}> element in the "
            f"constant-pH force-field XML is not a valid integer."
        ) from None


#: Protonica's own data directory, where the bundled force fields live.
_DATA_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# The bundled constant-pH force fields by the SHA-256 of their files, read when first asked for.
_BUNDLED_DIGESTS: Dict[str, str] = {}


def _digest(path: str) -> str:
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def _bundledDigests() -> Dict[str, str]:
    """
    The bundled constant-pH force fields, every ``*-constph.xml`` of Protonica's data directory,
    by the SHA-256 of their files: ``{digest: file name}``. Empty if none is there.
    """
    if not _BUNDLED_DIGESTS and os.path.isdir(_DATA_DIRECTORY):
        for name in sorted(os.listdir(_DATA_DIRECTORY)):
            if name.endswith(BUNDLED_FORCE_FIELD_SUFFIX):
                _BUNDLED_DIGESTS[_digest(os.path.join(_DATA_DIRECTORY, name))] = name
    return _BUNDLED_DIGESTS


def _state_source(path: str) -> str:
    """
    What a state read from ``path`` records as its source: the file name of a bundled constant-pH
    force field (``"amber10-constph.xml"``, ``"ff19SB-constph.xml"``), which is recognized by its
    content wherever the file lives, and the file's absolute path for any other, so that a
    modified file keeps no claim to the reference energies of a bundled one by its name alone.
    """
    return _bundledDigests().get(_digest(path)) or os.path.abspath(path)


def _contentSource(content, label: Optional[str]) -> str:
    """
    What a state read from an open file records as its source: the file name of a bundled
    constant-pH force field if the content is that file's, and otherwise a label that names no
    path (the file's name where it has one), which claims nothing.
    """
    raw = content.encode("utf-8") if isinstance(content, str) else content
    bundled = _bundledDigests().get(hashlib.sha256(raw).hexdigest())
    if bundled is not None:
        return bundled
    return f"<open file {label}>" if label else "<open file>"


def _dataDirectories() -> List[str]:
    """
    Where a force-field file given by name is looked for, in order: OpenMM's data directory and
    those registered with it (the ``openmm.forcefielddir`` entry points), which is where OpenMM
    itself looks, and then Protonica's own. Protonica's comes last so that a bundled force field is
    found by its name while no file of OpenMM's is shadowed.
    """
    try:
        directories = list(_openmm_forcefield._getDataDirectories())
    except Exception:                                    # a private function of OpenMM's
        directories = [os.path.join(os.path.dirname(app.__file__), "data")]
    return directories + [_DATA_DIRECTORY]


#: The residue templates of a carboxylic acid that holds its proton inside a chain and does not
#: titrate, with the atom that is that proton (see CpHForceField._matchAllResiduesToTemplates).
_ACID_PROTONS: Dict[str, str] = {"ASH": "HD2", "GLH": "HE2"}


class CpHForceField(ForceField):
    """
    Extension of OpenMM's ``ForceField`` to support constant-pH molecular dynamics (CpHMD).

    This class parses additional protonation-state information encoded in
    custom XML blocks of the form::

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

    These blocks declare *all protonation microstates* for a titratable residue, and each state
    names every atom of the residue's template with the charge it has in that state (the example
    leaves atoms out). The parsed data are stored in :attr:`protonationStates` and can be queried
    by other parts of the CpHMD machinery (the modeller, titration sites, NCMC kernels).

    All standard ``ForceField`` behavior (``createSystem`` etc.) is inherited; the ``<Protons>``
    blocks are additional metadata that OpenMM's own parser ignores. One thing is refused that
    OpenMM's class would let pass: an aspartic or glutamic acid that holds its proton and does not
    titrate, when the force field's own residue template of it (ASH, GLH) gives the proton no
    charge. The templates of ``amber10-constph.xml`` do: they are the deprotonated residues with a
    proton of charge zero added, so that such a residue would be simulated with the charge -1.
    Those of ``ff19SB-constph.xml`` are the acids.

    A state's atoms may name a ``type``. When the types of a residue's atoms differ between its
    states, the bonded terms of every state are derived from the force field by building each
    state as a residue template (see :meth:`getResidueStates`), so that bonds, angles, torsions
    and the CMAP map switch along with the charges and Lennard-Jones parameters.

    A ``<Protons>`` block may name a ``family`` (``<Protons number_of_states="2" family="NTERM">``):
    the key under which the residue's pKa and reference free energies are looked up, shared by every
    residue template of the family, as the titratable termini of ``ff19SB-constph.xml`` share one per
    family (see :meth:`getResidueFamily`).

    Parameters
    ----------
    *xmlFiles : str, path-like or file
        OpenMM XML force-field files, in any form :class:`openmm.app.ForceField` takes them; the
        bundled ones are found by name (``CpHForceField("ff19SB-constph.xml", "amber19/opc.xml")``),
        given as a ``str`` or a path object, though not where another file names one in an
        ``<Include>``, which OpenMM resolves by itself.
        ``<Protons>`` blocks are read from every one of them, and from every file loaded later with
        :meth:`loadFile`, so the protonation states may live in the force field itself (the shipped
        ``amber10-constph.xml`` and ``ff19SB-constph.xml``) or in a separate file loaded next to
        a plain force field, whose residue templates override the plain ones with
        ``override="1"``.

    Attributes
    ----------
    protonationStates : dict of {str: list of ProtonationState}
        Mapping ``residueName -> [ProtonationState, ...]``. Each
        :class:`~protonica.titration_data.ProtonationState` holds its atoms (with
        per-atom :class:`~protonica.titration_data.NonBondedParams` and atom types), its
        reference energy ``g_k``, and its proton count; its bonds, angles, torsions and CMAP
        map are filled on the first :meth:`getResidueStates` call for the residue, when its
        states change atom types.
    protonationFamilies : dict of {str: str}
        ``residueName -> family`` for the residues whose ``<Protons>`` block names one.
    """

    # residueName -> list of ProtonationState (declared at class level so the type is
    # unambiguous to static analysis).
    protonationStates: Dict[str, List[ProtonationState]]

    def __init__(self, *xmlFiles) -> None:
        if not xmlFiles:
            raise TypeError("CpHForceField needs at least one XML file.")
        # Own state first: the base constructor loads the files through self.loadFile().
        self.protonationStates = {}
        self.protonationFamilies: Dict[str, str] = {}
        # residue name -> the <Residue> element its states are read from, and what belongs to it:
        # (source of its file, override level of the element, Lennard-Jones defaults of its file,
        # whether the element stands in <Residues>, where OpenMM reads the template from).
        self._residue_elements: Dict[str, ET.Element] = {}
        self._residue_origins: Dict[str, Tuple[str, int, Dict[str, Dict[str, float]], bool]] = {}
        self._bonded_terms_derived: set = set()
        # True while loadFile is at work, which registers templates and reads their states itself.
        self._loading = False
        # noinspection PyTypeChecker
        super().__init__(*xmlFiles)

    def loadFile(self, files, resname_prefix: str = '') -> None:
        """
        Load XML files into the force field, with the protonation states they declare.

        Everything :meth:`openmm.app.ForceField.loadFile` does, for every form of argument it takes
        (one file or a tuple of them; a path, a name to be found in the data directories, or an open
        file), and then the ``<Protons>`` blocks of those files and of the files they
        ``<Include>``. The constructor loads its files through here, so a file given to it and a
        file loaded afterwards are treated alike::

            forcefield = CpHForceField('amber10-constph.xml')
            forcefield.loadFile('tip3p.xml')

        The states of a residue are those of the ``<Residue>`` element whose template the force
        field keeps: where two files define a residue, the one with the higher ``override`` wins,
        as for the template itself, in whatever order they are loaded. A template that overrides a
        titratable one without a ``<Protons>`` block of its own takes the residue's states away
        (with a warning). Everything derived is worked out again after each load: Lennard-Jones
        parameters taken from atom types, and the per-state bonded terms, so that a file loaded
        later that changes a parameter of a titratable residue reaches its states. Sites already
        built hold their own copies and are not changed, like a ``System`` built earlier.

        Parameters
        ----------
        files : str, path-like, file or tuple
            As for the base method. A name (a ``str`` or a path object) that is neither a path nor
            found in OpenMM's data directories is looked for in Protonica's, so the bundled force
            fields load by name. A file named in an ``<Include>`` is found as OpenMM finds it, next
            to the including file or in OpenMM's directories.
        resname_prefix : str, optional
            Prepended to every residue name of the files, as by the base method; the protonation
            states are stored under the prefixed names, like the templates.

        Raises
        ------
        ValueError
            If a ``<Protons>`` block cannot be read (see the class description for the format), if
            a state names an atom its residue's template does not have, or does not name one that
            it has (each state names every atom of its residue), or if a ``<Residue>``
            element outside ``<Residues>``, where OpenMM reads no template, carries the states of a
            residue the force field has a template for.

        Notes
        -----
        A load that fails, in the base method or in a ``<Protons>`` block, leaves the force field
        as it was before the call, templates and parameters included: a file half loaded would
        leave templates in force that the protonation states do not describe. The way back is a
        copy of the force field taken before the load. Template generators and matchers are the
        caller's objects and are not copied. Where no copy can be taken (OpenMM's AMOEBA
        parameters cannot be copied, for one), the files are loaded without one, and a load that
        fails then says that the force field is to be built again.
        """
        entries = list(files) if isinstance(files, tuple) else [files]
        handed: List[Any] = []
        loaded: List[Tuple[Any, Any]] = []               # (path or name, None) or (label, content)

        def substitute(content, name):
            # What can be read only once is read here and handed on as a copy, under the name of
            # the original, which is what the base method's error messages go by.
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
                    # A path that is no regular file (a pipe, a /dev/fd/N of the shell): the base
                    # method would read it, and then there would be nothing left to read here.
                    with open(entry, "rb") as handle:
                        content = handle.read()
                    handed.append(substitute(content, os.fspath(entry)))
                    loaded.append((os.fspath(entry), content))
                else:
                    handed.append(entry)                 # the base says what it could not locate
                continue
            # The base gets a name as the caller gave it, and resolves it as it always has,
            # unless only Protonica's own data directory has the file. A path object it would
            # neither look up nor look next to for the files it includes, so that goes on as the
            # path it resolves to, a str.
            if isinstance(path, os.PathLike) and isinstance(os.fspath(path), str):
                path = os.fspath(path)
            handed.append(path if self._onlyBundled(entry) or not isinstance(entry, str) else entry)
            loaded.append((path, None))

        # The base method registers what it reads as it goes, and the states are read after it, so
        # a failure anywhere would leave templates in force that the states do not describe. Hence
        # a copy of everything first, put back if the load does not go through.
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
                        f"Residue '{resName}' has no protonation states: its <Protons> block belongs "
                        f"to a template that another of higher override level, without a <Protons> "
                        f"block, replaces.", UserWarning)
            states, families = self._buildStates(elements, origins)
        except BaseException as failure:
            notes = [self._whereTwice(str(failure), loaded, resname_prefix)]
            if before is not None:
                self.__dict__.clear()
                self.__dict__.update(before)
            else:
                self._loading = False
                notes.append("The force field could not be copied before this load "
                             f"({type(uncopied).__name__}: {uncopied}), so the load could not be undone: "
                             "its templates and its protonation states may no longer agree. Build the "
                             "force field again.")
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
        A copy of this force field's whole state, for :meth:`loadFile` to put back, and ``None``;
        or ``None`` and the reason, if no copy can be taken.

        References to the force field itself, which the parameter generators hold, stay what they
        are. So do the template generators and matchers a caller registered: they are callables,
        often bound to an object of the caller's with caches and locks of its own, which a load
        does not change and which the caller goes on using. Only the lists that hold them are
        copied.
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
        except Exception as error:                   # something in it that cannot be copied
            return None, error

    def registerResidueTemplate(self, template):
        """
        Register a residue template, as :meth:`openmm.app.ForceField.registerResidueTemplate` does.

        A template registered directly (not read from a file by :meth:`loadFile`) that takes the
        place of a titratable residue's template takes the residue's protonation states away, with
        a warning: they described the template it replaces. So does one registered for a residue
        whose states were read without a template, unless each state names every atom of it and no
        other. Give a new template its states by loading it from a file with a ``<Protons>`` block
        instead.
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
                return                               # the states were waiting for this template
            reason = ("names atoms its protonation states do not describe" if any(atoms - state for state in named)
                      else "lacks atoms that its protonation states name")
        else:
            reason = "replaces the one they described"
        warnings.warn(
            f"Residue '{name}' loses its protonation states: a template registered directly "
            f"(override level {template.overrideLevel}) {reason}.", UserWarning)
        for table in (self.protonationStates, self.protonationFamilies,
                      self._residue_elements, self._residue_origins):
            table.pop(name, None)
        self._bonded_terms_derived.discard(name)

    def _matchAllResiduesToTemplates(self, *args, **kwargs):
        """
        OpenMM's choice of a residue template for each residue of a topology, with which
        ``createSystem`` begins, and with it every method of ``Modeller`` that builds a System.

        Raises
        ------
        ValueError
            If a residue takes the template of a carboxylic acid whose proton has no charge.
        """
        chosen = super()._matchAllResiduesToTemplates(*args, **kwargs)
        # (A dictionary in the latest versions of OpenMM. Before, a list in the order of the residues.)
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
                f"These residues hold the proton of their carboxylic acid and do not titrate: {named}. This force "
                f"field's residue templates of them ({' and '.join(sorted(uncharged))}) give that proton no charge, so "
                f"that each would be simulated with the charge -1, as if it were deprotonated. Let them titrate "
                f"(residues= of CpHModeller.addTitratableHydrogens, which adds the other hydrogens as well, so do not "
                f"call addHydrogens before it), or prepare them deprotonated: \"ASP\" and \"GLU\" in its variants= take "
                f"the proton off a residue of that name (rename an ASH or a GLH first), and a residue that came without "
                f"the proton gets none at a pH above 4.4. Or take a force field whose templates are the acids "
                f"(ff19SB-constph.xml).")
        return chosen

    # -----------------------
    # Public API (camelCase)
    # -----------------------
    def getResidueStates(self, resName: str) -> List[ProtonationState]:
        """
        Retrieve the protonation states for a given residue type.

        Every call returns a fresh deep copy, so the caller owns what it gets and may
        bind topology indices, assign macrostate labels, or attach exceptions to it
        without disturbing the force field or any site built earlier. This matters
        because a :class:`~protonica.titration_data.ProtonationState` is mutable and
        several of those writes happen in place: ``assignMacrostates`` sets
        :attr:`~protonica.titration_data.ProtonationState.macrostate`, and
        ``bindNonbondedExceptions`` fills
        :attr:`~protonica.titration_data.ProtonationState.exceptions` with indices that
        belong to one specific ``System``. Handing out the stored objects would alias
        every site of a given residue type onto one another.

        The copy costs roughly a millisecond per residue and is taken a handful of times
        per site, which is immaterial against the rest of a build.

        Parameters
        ----------
        resName : str
            Name of the titratable residue (e.g. ``"AS4"``, ``"GL4"``, ``"HIP"``).

        Returns
        -------
        list of ProtonationState
            A fresh deep copy of the residue's protonation states, or an empty list if
            the residue is not titratable (has no ``<Protons>`` block).
        """
        if resName in self.protonationStates:
            self._ensureBondedTerms(resName)
        return copy.deepcopy(self.protonationStates.get(resName, []))

    def getResidueFamily(self, resName: str) -> Optional[str]:
        """
        The family a residue's ``<Protons>`` block names, or ``None``.

        A site of the residue looks its pKa and reference free energies up under the family (see
        :attr:`~protonica.titration_data.TitrationSite.referenceKey`), so that every residue template
        of the family shares them: ``ff19SB-constph.xml`` gives each titratable terminus one of six
        families, ``NTERM``, ``NTERM_GLY``, ``NTERM_PRO``, ``CTERM``, ``CTERM_GLY`` and ``CTERM_PRO``.
        """
        return self.protonationFamilies.get(resName)

    def listTitratableResidues(self) -> List[str]:
        """
        List all residue names for which protonation states are defined.

        Returns
        -------
        list of str
            Residue identifiers that contain a ``<Protons>`` block, in insertion order.
        """
        return list(self.protonationStates.keys())

    # -----------------------
    # Internal API (_camelCase)
    # -----------------------
    def _whereTwice(self, refusal: str, loaded: Sequence[Tuple[Any, Any]], prefix: str) -> Optional[str]:
        """
        Where the residue template is that OpenMM has just refused to register a second time: in which
        of the files of the load, by the names OpenMM finds them under. ``None`` for any other refusal.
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
        except Exception:                                # a file that cannot be read says nothing of it
            return None
        if not files:
            return None
        if len(files) == 1:
            files.append("a file loaded before")
        advice = (" With amber10-constph.xml go the water files of OpenMM's top folder, such as tip3p.xml, and "
                  "ions_jc_tip3p.xml for the ions." if name == "CE" else "")
        return f"{name} is a residue template of {' and of '.join(files)}.{advice}"

    def _loadedRoots(self, loaded: Sequence[Tuple[Any, Any]]) -> Iterator[Tuple[ET.Element, str]]:
        """
        The root element and the source of every document a :meth:`loadFile` call loaded, in the
        order the base method loads them: the files given, then the files they ``<Include>``, found
        as the base finds them (next to the including file, else by name).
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
        Note, in ``elements`` and ``origins``, the ``<Residue>`` elements of one document that the
        protonation states are to be read from.

        A residue's states belong to the element whose template the force field keeps. An element
        that lost to a template of higher ``override`` is passed over, as OpenMM passes its template
        over (its name goes into ``passed_over`` if it had a ``<Protons>`` block, for the caller to
        report a residue left without states); one that replaces a known element of lower
        ``override`` takes its place, and takes the residue's states away if it has no ``<Protons>``
        block.

        OpenMM reads templates from the ``<Residue>`` elements of ``<Residues>`` only. An element
        anywhere else registers nothing, so it is read for its states only where it cannot
        contradict a template: for a residue the force field has no template for (a file that holds
        states and nothing else). With a template of that name in force it is refused, and without
        a ``<Protons>`` block it is not looked at. Two such elements for one residue are the
        duplicate definition the last of which wins, and an element in ``<Residues>`` that arrives
        later takes the place of one outside whatever their levels.
        """
        file_defaults: Dict[str, Dict[str, float]] = {}
        for nb_force in root.iter('NonbondedForce'):
            for nb_atom in nb_force.findall('Atom'):
                atomType = nb_atom.get('type')
                sigma = nb_atom.get('sigma')
                epsilon = nb_atom.get('epsilon')
                if atomType and sigma is not None and epsilon is not None:
                    file_defaults[atomType] = {'sigma': float(sigma), 'epsilon': float(epsilon)}

        section = root.find('Residues')              # the first one, as OpenMM takes it
        registered = ({id(residue) for residue in section.findall('Residue')}
                      if section is not None else set())
        for residue in root.iter('Residue'):
            protons = residue.find('Protons')
            inside = id(residue) in registered
            if not inside and protons is None:
                continue                                 # no template and no states: nothing to read
            if residue.get('name') is None:
                if protons is not None:
                    _require_attr(residue, 'name')           # raises, naming the attribute
                continue
            resName = prefix + residue.get('name')
            level = int(residue.get('override', 0))
            template = self._templates.get(resName)
            if not inside:
                if template is not None:
                    raise ValueError(
                        f"Residue '{resName}' has a <Protons> block on a <Residue> element outside "
                        f"<Residues>, where OpenMM reads no template, and the force field has a "
                        f"template of that name: the states would describe an element that is not "
                        f"the template in force. Move the element into <Residues> (with "
                        f"override=\"1\" if it is to replace the template).")
            elif template is not None and level < template.overrideLevel:
                if protons is not None:
                    passed_over.append(resName)
                continue
            known = resName in elements
            replaces = known and (level > origins[resName][1] or (inside and not origins[resName][3]))
            if protons is None or not protons.findall('State'):
                if replaces:
                    warnings.warn(
                        f"Residue '{resName}' loses its protonation states: its template was "
                        f"overridden (override level {level}) by one without a <Protons> block.",
                        UserWarning)
                    del elements[resName], origins[resName]
                continue
            if known and not replaces:
                warnings.warn(
                    f"Duplicate <Protons> definition for residue '{resName}' in the "
                    f"constant-pH force-field XML; the later definition overrides the "
                    f"earlier one.",
                    UserWarning,
                )
            elements[resName] = residue
            origins[resName] = (source, level, file_defaults, inside)

    def _buildStates(self, elements: Dict[str, ET.Element], origins: Dict[str, Tuple]
                     ) -> Tuple[Dict[str, List[ProtonationState]], Dict[str, str]]:
        """
        Read the protonation states and families of every residue in ``elements``.

        For each ``<Atom>`` of each ``<State>``, Lennard-Jones parameters are resolved with the
        following precedence: explicit ``sigma``/``epsilon`` attributes on the atom; otherwise the
        parameters of the atom's type in the force field as it now stands (which are the ones
        ``createSystem`` uses, and which a file loaded later may have redefined); otherwise those of
        the ``<NonbondedForce>`` section of the residue's own file, for a type the force field did
        not register. Where the force field's parameters for a type are not the ones the residue's
        own file gives it (another file redefined the type), the states say so in their ``source``:
        they are no longer the states of that file alone, and reference energies calibrated for it
        do not apply to them.

        Raises
        ------
        ValueError
            If an atom has neither explicit ``sigma``/``epsilon`` nor a default for its type, gives
            one without the other, if the states are not indexed in document order, or if a state
            names an atom the residue's template does not have, does not name one that it has, or
            names one twice.
        """
        table = self._typeLennardJonesDefaults()
        protonationStates: Dict[str, List[ProtonationState]] = {}
        protonationFamilies: Dict[str, str] = {}
        for resName, residue in elements.items():
            source, _level, file_defaults, _inside = origins[resName]
            default_params = {**file_defaults, **table}
            redefined: set = set()
            protons = residue.find('Protons')
            template_types = {a.get('name'): a.get('type') for a in residue.findall('Atom')}
            residue_states: List[ProtonationState] = []

            for expected_index, state in enumerate(protons.findall('State')):
                # States are consumed in document order and indexed positionally downstream, so an
                # explicit index attribute (when present) must match that position -- otherwise a
                # reordered or gapped index would silently bind the wrong g_k / proton_count.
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
                        # The second entry would win where the parameters are written, without a word.
                        raise ValueError(
                            f"Residue '{resName}' state {expected_index} names the atom '{name}' twice. "
                            f"A state gives each atom of its residue one charge.")
                    atomType = atom_elem.get('type') or template_types.get(name)
                    charge = _require_float(atom_elem, 'charge')

                    # Resolve sigma & epsilon: explicit values first, then type defaults.
                    sigma_str = atom_elem.get('sigma')
                    epsilon_str = atom_elem.get('epsilon')

                    if sigma_str is not None and epsilon_str is not None:
                        sigma = _require_float(atom_elem, 'sigma')
                        epsilon = _require_float(atom_elem, 'epsilon')
                    elif sigma_str is not None or epsilon_str is not None:
                        # Exactly one of sigma/epsilon was given. Refuse rather than silently
                        # discarding it for a type default (or falling through to the misleading
                        # "no explicit values" error below): half a pair is almost always a slip.
                        given, missing = (('sigma', 'epsilon') if sigma_str is not None
                                          else ('epsilon', 'sigma'))
                        raise ValueError(
                            f"Atom '{name}' in residue '{resName}' specifies {given} without "
                            f"{missing}; give both sigma and epsilon explicitly, or neither."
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

                # g_k -> referenceEnergy mapping.
                p_state = ProtonationState(
                    atoms=atoms_list,
                    referenceEnergy=_require_float(state, 'g_k'),
                    protonCount=_require_int(state, 'proton_count'),
                    source=source,
                )
                residue_states.append(p_state)

            if redefined:
                for p_state in residue_states:
                    p_state.source = (f"{source} (Lennard-Jones parameters of "
                                      f"{', '.join(sorted(redefined))} from another file)")

            # The states have to describe the template that is in force for the residue: each of
            # them every atom of it, and no other.
            template = self._templates.get(resName)
            if template is not None:
                template_atoms = {atom.name for atom in template.atoms}
                for stateIndex, p_state in enumerate(residue_states):
                    named = {atom.name for atom in p_state.atoms}
                    unknown = sorted(named - template_atoms)
                    if unknown:
                        raise ValueError(
                            f"Residue '{resName}' state {stateIndex} names atoms {unknown} that the "
                            f"residue's template (override level {template.overrideLevel}) does not have.")
                    unnamed = sorted(template_atoms - named)
                    if unnamed:
                        raise ValueError(
                            f"Residue '{resName}' state {stateIndex} does not name the atoms {unnamed} of the "
                            f"residue's template (override level {template.overrideLevel}). Every state "
                            f"names every atom of its residue, with the charge the atom has in that state, "
                            f"also where the charge is the same in each.")

            protonationStates[resName] = residue_states
            family = protons.get('family')
            if family is not None:
                if not family.strip():
                    raise ValueError(f"Residue '{resName}' names an empty family in its <Protons> block.")
                protonationFamilies[resName] = family
        return protonationStates, protonationFamilies

    @staticmethod
    def _resolveXmlPath(xmlFile):
        """
        A force-field file given by path or by name, as a path: the file itself if it exists, else
        the file of that name in the data directories (:func:`_dataDirectories`: OpenMM's, then
        Protonica's own). Anything that is neither a ``str`` nor a path object (bytes, say) is
        returned as it is, for OpenMM to take.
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
            f"force-field file {xmlFile!r} not found: it is not a path, and neither OpenMM's data "
            f"directories nor Protonica's ({_DATA_DIRECTORY}) hold a file of that name")

    @staticmethod
    def _onlyBundled(xmlFile) -> bool:
        """Whether a name resolves in Protonica's data directory and nowhere OpenMM looks."""
        if not isinstance(xmlFile, (str, os.PathLike)) or not isinstance(os.fspath(xmlFile), str):
            return False
        name = os.fspath(xmlFile)
        return (not os.path.isfile(name)
                and not any(os.path.isfile(os.path.join(directory, name))
                            for directory in _dataDirectories()[:-1])
                and os.path.isfile(os.path.join(_DATA_DIRECTORY, name)))

    # -----------------------
    # Per-state bonded terms
    # -----------------------

    def _typeLennardJonesDefaults(self) -> Dict[str, Dict[str, float]]:
        """``{atom type: {"sigma", "epsilon"}}`` from the force field's parsed nonbonded generator."""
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
        """Whether any atom of the residue has different types in different protonation states."""
        types: Dict[str, set] = {}
        for state in self.protonationStates.get(resName, []):
            for atom in state.atoms:
                types.setdefault(atom.name, set()).add(atom.atomType)
        return any(len(t) > 1 for t in types.values())

    def _ensureBondedTerms(self, resName: str) -> None:
        """Derive the per-state bonded terms once, for a residue whose states change atom types."""
        if resName in self._bonded_terms_derived:
            return
        if self.statesChangeAtomTypes(resName):
            self._deriveBondedTerms(resName)
        # Marked only once the terms are there: a derivation that failed is tried again, where it
        # used to leave the residue's states without their terms for every later request.
        self._bonded_terms_derived.add(resName)

    def _plainView(self) -> "CpHForceField":
        """
        A throwaway force field that shares everything with this one except its template registry.

        The per-state derivation registers temporary templates; on the view they never reach this
        force field, and the view sees every atom type, parameter and template this one holds now,
        however it came to hold them (files given by name or as open files, files loaded later,
        templates registered by a generator). It replaces a second force field read again from the
        files' names, which saw only what the constructor was given.
        """
        view = copy.copy(self)
        view._loading = True                 # its registrations are temporary and say nothing of states
        view._templates = dict(self._templates)
        view._templateSignatures = {signature: list(templates)
                                    for signature, templates in self._templateSignatures.items()}
        return view

    def _deriveBondedTerms(self, resName: str) -> None:
        """
        Fill ``bonds``, ``angles``, ``torsions`` and ``cmap`` of every state of ``resName``.

        Each state is registered as a residue template of its own, with the state's atom types,
        on a throwaway copy of the force field; the residue is capped on the side of each external
        bond (ACE-X-NME; a C-terminal residue ACE-X, an N-terminal one X-NME), built with it, and
        every bonded term that touches the residue is read off the System. A proton that is
        a dummy in a state keeps its type, so its terms come out the same in every state. Terms
        that reach the caps are checked to be the same in every state (the backbone classes do
        not change with the protonation), except the CMAP map, which is assigned per residue
        type and may differ.
        """
        element = self._residue_elements[resName]
        atom_elems = element.findall('Atom')
        names = [a.get('name') for a in atom_elems]
        template_types = {a.get('name'): a.get('type') for a in atom_elems}
        # The older files of OpenMM name the atoms of a bond by their numbers.
        bonds = [(b.get('atomName1') or names[int(b.get('from'))], b.get('atomName2') or names[int(b.get('to'))])
                 for b in element.findall('Bond')]
        external = [b.get('atomName') or names[int(b.get('from'))] for b in element.findall('ExternalBond')]
        if not external or not set(external) <= {"C", "N"} or len(set(external)) != len(external):
            raise NotImplementedError(
                f"{resName}: per-state bonded terms are derived in a peptide-capped compound, which "
                f"needs the residue's external bonds to be N, C or both (found {external}).")
        caps = (["ACE"] if "N" in external else []) + (["NME"] if "C" in external else [])
        # a fresh copy per residue: the temporary templates registered below would otherwise
        # make the copy's own template matching ambiguous for the next residue
        plain = self._plainView()
        for cap in caps:
            if cap not in plain._templates:
                raise NotImplementedError(
                    f"{resName}: deriving per-state bonded terms needs the {cap} template, by that "
                    f"name (a force field loaded with resname_prefix has it under another, which "
                    f"the derivation does not follow).")
        index_of = {name: i for i, name in enumerate(names)}
        # Derived on copies and stored at the end: a derivation that fails part way leaves the
        # stored states without terms, to be derived again, and not with half of them.
        states = copy.deepcopy(self.protonationStates[resName])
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
                # the charge rides on the template atom for force fields that take it from the
                # residue (UseAttributeFromResidue); the bonded terms do not depend on it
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
                    f"{resName}: the force field builds {others or ['a second HarmonicBondForce']}, "
                    "whose terms the per-state derivation does not read; only harmonic bonds and "
                    "angles, periodic torsions and the CMAP map switch with the state.")
            self._readBondedTerms(system, topology, residue, state)
        self._giveDummiesTheirRealTerms(resName, states)
        from .titration_data import bondedTermTables
        tables = [bondedTermTables(s) for s in states]
        for kind in ("bonds", "angles", "torsions"):
            for key in sorted({k for t in tables for k in t[kind]}):
                if any(n.startswith(("-", "+")) for n in key):
                    values = [t[kind].get(key) for t in tables]
                    if any(v != values[0] for v in values[1:]):
                        raise ValueError(
                            f"{resName}: term {key} reaching a neighbour differs between states")
        self.protonationStates[resName] = states

    @staticmethod
    def _giveDummiesTheirRealTerms(resName: str, states: List[ProtonationState]) -> None:
        """
        A proton that is a dummy in a state (a hydrogen with zero charge there and a charge in
        another state) keeps the bonded terms of a state in which it is real, the same in every
        state. Derived from the state's own types, its terms would depend on the types its
        neighbours take in that state, and for some combinations the force field has no
        parameter at all, which would let the dummy drift away. A term that couples two such
        protons that are never real together (the two placements on one carboxyl oxygen) belongs
        to no state: it is dropped from every state and left to the System as the residue
        template builds it, a property of the representation rather than of a state.
        """
        from .titration_data import orientedKey

        def is_hydrogen(name):
            return name.lstrip("0123456789").startswith("H")

        charge = [{a.name: a.nonbondedParams.charge for a in st.atoms} for st in states]
        names = list(charge[0])
        titratable = {n for n in names if is_hydrogen(n)
                      and any(q[n] == 0.0 for q in charge) and any(q[n] != 0.0 for q in charge)}
        dummies = [{n for n in titratable if q[n] == 0.0} for q in charge]
        for i, state in enumerate(states):
            if not dummies[i]:
                continue
            for kind in ("bonds", "angles", "torsions"):
                kept = [t for t in getattr(state, kind) if not (set(t.atoms) & dummies[i])]
                donor_of_key: Dict[tuple, int] = {}
                for j, donor in enumerate(states):
                    if j == i:
                        continue
                    for t in getattr(donor, kind):
                        involved = set(t.atoms) & dummies[i]
                        if not involved or (set(t.atoms) & titratable & dummies[j]):
                            continue                  # not a dummy term here, or not fully real there
                        key = orientedKey(t.atoms)
                        if donor_of_key.setdefault(key, j) != j:
                            continue                       # an earlier state already supplied this term
                        kept.append(copy.deepcopy(t))
                missing = [n for n in dummies[i]
                           if not any(n in t.atoms for t in kept) and kind == "bonds"]
                if missing:
                    raise ValueError(f"{resName} state {i}: no state has bonded terms for the dummy "
                                     f"proton(s) {missing}")
                setattr(state, kind, kept)

    @staticmethod
    def _cappedTopology(plain: ForceField, resName: str, names, template_types, bonds, caps=("ACE", "NME")):
        """
        X capped by ``caps`` (ACE before it, NME after it: ACE-X-NME, ACE-X or X-NME) with X's atoms
        from the residue element; returns the topology and X.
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
    def _readBondedTerms(system: mm.System, topology: app.Topology, residue,
                         state: ProtonationState) -> None:
        """Every bonded and CMAP term of ``system`` that touches ``residue``, written onto ``state``."""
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
        state.bonds, state.angles, state.torsions, state.cmap = [], [], [], None
        for force in system.getForces():
            if isinstance(force, mm.HarmonicBondForce):
                for b in range(force.getNumBonds()):
                    p1, p2, r0, k = force.getBondParameters(b)
                    if p1 in own or p2 in own:
                        state.bonds.append(BondTerm((tags[p1], tags[p2]), r0._value, k._value))
            elif isinstance(force, mm.HarmonicAngleForce):
                for a in range(force.getNumAngles()):
                    p1, p2, p3, t0, k = force.getAngleParameters(a)
                    if p1 in own or p2 in own or p3 in own:
                        state.angles.append(AngleTerm((tags[p1], tags[p2], tags[p3]), t0._value, k._value))
            elif isinstance(force, mm.PeriodicTorsionForce):
                for t in range(force.getNumTorsions()):
                    p1, p2, p3, p4, n, phase, k = force.getTorsionParameters(t)
                    if any(p in own for p in (p1, p2, p3, p4)):
                        state.torsions.append(TorsionTerm((tags[p1], tags[p2], tags[p3], tags[p4]),
                                                          int(n), phase._value, k._value))
            elif isinstance(force, mm.CMAPTorsionForce):
                for t in range(force.getNumTorsions()):
                    m, *atoms = force.getTorsionParameters(t)
                    if any(p in own for p in atoms):
                        if state.cmap is not None:
                            raise ValueError(f"{residue.name}: more than one CMAP term touches the residue")
                        size, values = force.getMapParameters(m)
                        if isinstance(values, _unit.Quantity):
                            values = values.value_in_unit(_unit.kilojoule_per_mole)
                        state.cmap = CMAPTerm(tuple(tags[p] for p in atoms), int(size),
                                              [float(v) for v in values])

