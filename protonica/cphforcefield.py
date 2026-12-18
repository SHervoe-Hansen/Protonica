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
import os
import warnings
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional
import openmm as mm
from openmm import app
from openmm import unit as _unit
from openmm.app import ForceField
from protonica.titration_data import (ProtonationState, Atom, NonBondedParams, BondTerm, AngleTerm,
                                      TorsionTerm, CMAPTerm, SHIPPED_FORCE_FIELD)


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


_SHIPPED_DIGEST: List[str] = []


def _digest(path: str) -> str:
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def _state_source(path: str) -> str:
    """
    What a state read from ``path`` records as its source: :data:`SHIPPED_FORCE_FIELD` for the
    shipped force field, recognized by its content wherever it lives, and the file's absolute path
    for any other, so that a modified file keeps no claim to the shipped reference energies by its
    name alone.
    """
    if not _SHIPPED_DIGEST:
        shipped = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", SHIPPED_FORCE_FIELD)
        _SHIPPED_DIGEST.append(_digest(shipped) if os.path.exists(shipped) else "")
    if _SHIPPED_DIGEST[0] and _digest(path) == _SHIPPED_DIGEST[0]:
        return SHIPPED_FORCE_FIELD
    return os.path.abspath(path)


class CpHForceField(ForceField):
    """
    Extension of OpenMM's ``ForceField`` to support constant-pH molecular dynamics (CpHMD).

    This class parses additional protonation-state information encoded in
    custom XML blocks of the form::

        <Residue name="AS4">
            <Protons number_of_states="2">
                <State index="0" g_k="0.0" proton_count="0">
                    <Atom name="OD1" type="OH" charge="-0.8"/>
                    <Atom name="OD2" type="OH" charge="-0.8"/>
                </State>
                <State index="1" g_k="4.0" proton_count="1">
                    <Atom name="OD1" type="OH" charge="-0.2"/>
                    <Atom name="OD2" type="OH" charge="-0.5"/>
                </State>
            </Protons>
        </Residue>

    These blocks declare *all protonation microstates* for a titratable residue.
    The parsed data are stored in :attr:`protonation_states` and can be queried by
    other parts of the CpHMD machinery (builders, titration sites, NCMC kernels).

    All standard ``ForceField`` behavior (``createSystem`` etc.) is inherited
    unchanged; the ``<Protons>`` blocks are additional metadata that OpenMM's own
    parser ignores.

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
    *xml_files : str
        OpenMM XML force-field files. ``<Protons>`` blocks are read from every one of them, so
        the protonation states may live in the force field itself (the shipped
        ``amber10-constph.xml`` and ``ff19SB-constph.xml``) or in a separate file loaded next to
        a plain force field, whose residue templates override the plain ones with
        ``override="1"``.

    Attributes
    ----------
    protonation_states : dict of {str: list of ProtonationState}
        Mapping ``residue_name -> [ProtonationState, ...]``. Each
        :class:`~protonica.titration_data.ProtonationState` holds its atoms (with
        per-atom :class:`~protonica.titration_data.NonBondedParams` and atom types), its
        reference energy ``g_k``, and its proton count; its bonds, angles, torsions and CMAP
        map are filled on the first :meth:`getResidueStates` call for the residue, when its
        states change atom types.
    protonation_families : dict of {str: str}
        ``residue_name -> family`` for the residues whose ``<Protons>`` block names one.
    """

    # residue_name -> list of ProtonationState (declared at class level so the type is
    # unambiguous to static analysis).
    protonation_states: Dict[str, List[ProtonationState]]

    def __init__(self, *xml_files: str) -> None:
        if not xml_files:
            raise TypeError("CpHForceField needs at least one XML file.")
        # noinspection PyTypeChecker
        super().__init__(*xml_files)
        self._xml_files = list(xml_files)
        self.protonation_states = {}
        self.protonation_families: Dict[str, str] = {}
        self._residue_elements: Dict[str, ET.Element] = {}
        self._bonded_terms_derived: set = set()
        for xml_file in xml_files:
            self._parseProtons(xml_file)

    # -----------------------
    # Public API (camelCase)
    # -----------------------
    def getResidueStates(self, res_name: str) -> List[ProtonationState]:
        """
        Retrieve the protonation states for a given residue type.

        Every call returns a fresh deep copy, so the caller owns what it gets and may
        bind topology indices, assign macrostate labels, or attach exceptions to it
        without disturbing the force field or any site built earlier. This matters
        because a :class:`~protonica.titration_data.ProtonationState` is mutable and
        several of those writes happen in place: ``assign_macrostates`` sets
        :attr:`~protonica.titration_data.ProtonationState.macrostate`, and
        ``bindNonbondedExceptions`` fills
        :attr:`~protonica.titration_data.ProtonationState.exceptions` with indices that
        belong to one specific ``System``. Handing out the stored objects would alias
        every site of a given residue type onto one another.

        The copy costs roughly a millisecond per residue and is taken a handful of times
        per site, which is immaterial against the rest of a build.

        Parameters
        ----------
        res_name : str
            Name of the titratable residue (e.g. ``"AS4"``, ``"GL4"``, ``"HIP"``).

        Returns
        -------
        list of ProtonationState
            A fresh deep copy of the residue's protonation states, or an empty list if
            the residue is not titratable (has no ``<Protons>`` block).
        """
        if res_name in self.protonation_states:
            self._ensureBondedTerms(res_name)
        return copy.deepcopy(self.protonation_states.get(res_name, []))

    def getResidueFamily(self, res_name: str) -> Optional[str]:
        """
        The family a residue's ``<Protons>`` block names, or ``None``.

        A site of the residue looks its pKa and reference free energies up under the family (see
        :attr:`~protonica.titration_data.TitrationSite.reference_key`), so that every residue template
        of the family shares them: ``ff19SB-constph.xml`` gives each titratable terminus one of six
        families, ``NTERM``, ``NTERM_GLY``, ``NTERM_PRO``, ``CTERM``, ``CTERM_GLY`` and ``CTERM_PRO``.
        """
        return self.protonation_families.get(res_name)

    def listTitratableResidues(self) -> List[str]:
        """
        List all residue names for which protonation states are defined.

        Returns
        -------
        list of str
            Residue identifiers that contain a ``<Protons>`` block, in insertion order.
        """
        return list(self.protonation_states.keys())

    # -----------------------
    # Internal API (_camelCase)
    # -----------------------
    def _parseProtons(self, xml_file: str) -> None:
        """
        Parse the ``<Protons>`` blocks of the XML file into :attr:`protonation_states`.

        For each ``<Atom>`` of each ``<State>``, Lennard-Jones parameters are resolved
        with the following precedence: explicit ``sigma``/``epsilon`` attributes on the
        atom, otherwise the per-type defaults taken from ``<NonbondedForce><Atom .../>``.

        Parameters
        ----------
        xml_file : str
            Path to the XML force-field file being parsed.

        Raises
        ------
        ValueError
            If an atom has neither explicit ``sigma``/``epsilon`` nor a matching default
            in ``<NonbondedForce>``.
        """
        path = self._resolveXmlPath(xml_file)
        source = _state_source(path)
        tree = ET.parse(path)
        root = tree.getroot()

        # Default sigma/epsilon per atom type: the force field's parsed nonbonded tables (which
        # cover types defined in any loaded file), then this file's own <NonbondedForce> section.
        default_params: Dict[str, Dict[str, float]] = self._typeLennardJonesDefaults()
        for nb_force in root.iter('NonbondedForce'):
            for nb_atom in nb_force.findall('Atom'):
                atom_type = nb_atom.get('type')
                sigma = nb_atom.get('sigma')
                epsilon = nb_atom.get('epsilon')
                if atom_type and sigma is not None and epsilon is not None:
                    default_params[atom_type] = {
                        'sigma': float(sigma),
                        'epsilon': float(epsilon),
                    }

        # Parse <Protons> blocks for each residue.
        for residue in root.iter('Residue'):
            protons = residue.find('Protons')
            if protons is None:
                continue  # Skip non-titratable residues.

            res_name = _require_attr(residue, 'name')
            self._residue_elements[res_name] = residue
            template_types = {a.get('name'): a.get('type') for a in residue.findall('Atom')}
            residue_states: List[ProtonationState] = []

            for expected_index, state in enumerate(protons.findall('State')):
                # States are consumed in document order and indexed positionally downstream, so an
                # explicit index attribute (when present) must match that position -- otherwise a
                # reordered or gapped index would silently bind the wrong g_k / proton_count.
                index_attr = state.get('index')
                if index_attr is not None and int(index_attr) != expected_index:
                    raise ValueError(
                        f"Residue '{res_name}' has a <State> at position {expected_index} declaring "
                        f"index='{index_attr}'. State indices must match document order (or be omitted)."
                    )
                atoms_list: List[Atom] = []
                for atom_elem in state.findall('Atom'):
                    name = _require_attr(atom_elem, 'name')
                    atom_type = atom_elem.get('type') or template_types.get(name)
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
                            f"Atom '{name}' in residue '{res_name}' specifies {given} without "
                            f"{missing}; give both sigma and epsilon explicitly, or neither."
                        )
                    elif atom_type and atom_type in default_params:
                        sigma = default_params[atom_type]['sigma']
                        epsilon = default_params[atom_type]['epsilon']
                    else:
                        raise ValueError(
                            f"Missing sigma/epsilon for atom '{name}' (type: '{atom_type}') "
                            f"in residue '{res_name}'. No explicit values and no default in <NonbondedForce>."
                        )

                    nb_params = NonBondedParams(charge=charge, sigma=sigma, epsilon=epsilon)
                    atoms_list.append(Atom(name=name, nonbonded_params=nb_params, atom_type=atom_type))

                # g_k -> reference_energy mapping.
                p_state = ProtonationState(
                    atoms=atoms_list,
                    reference_energy=_require_float(state, 'g_k'),
                    proton_count=_require_int(state, 'proton_count'),
                    source=source,
                )
                residue_states.append(p_state)

            if not residue_states:
                continue

            if res_name in self.protonation_states:
                warnings.warn(
                    f"Duplicate <Protons> definition for residue '{res_name}' in the "
                    f"constant-pH force-field XML; the later definition overrides the "
                    f"earlier one.",
                    UserWarning,
                )
            self.protonation_states[res_name] = residue_states
            family = protons.get('family')
            if family is not None:
                if not family.strip():
                    raise ValueError(f"Residue '{res_name}' names an empty family in its <Protons> block.")
                self.protonation_families[res_name] = family
            else:
                self.protonation_families.pop(res_name, None)

    @staticmethod
    def _resolveXmlPath(xml_file: str) -> str:
        """A file given by path, or by the name OpenMM resolves in its own data directory."""
        import os
        if os.path.isfile(xml_file):
            return xml_file
        candidate = os.path.join(os.path.dirname(app.__file__), "data", xml_file)
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(f"force-field file {xml_file!r} not found, neither as a path nor in OpenMM's data directory")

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
            for atom_type, values in table.items():
                if "sigma" in values and "epsilon" in values:
                    defaults[atom_type] = {"sigma": float(values["sigma"]),
                                           "epsilon": float(values["epsilon"])}
        return defaults

    def statesChangeAtomTypes(self, res_name: str) -> bool:
        """Whether any atom of the residue has different types in different protonation states."""
        types: Dict[str, set] = {}
        for state in self.protonation_states.get(res_name, []):
            for atom in state.atoms:
                types.setdefault(atom.name, set()).add(atom.atom_type)
        return any(len(t) > 1 for t in types.values())

    def _ensureBondedTerms(self, res_name: str) -> None:
        """Derive the per-state bonded terms once, for a residue whose states change atom types."""
        if res_name in self._bonded_terms_derived:
            return
        self._bonded_terms_derived.add(res_name)
        if self.statesChangeAtomTypes(res_name):
            self._deriveBondedTerms(res_name)

    def _deriveBondedTerms(self, res_name: str) -> None:
        """
        Fill ``bonds``, ``angles``, ``torsions`` and ``cmap`` of every state of ``res_name``.

        Each state is registered as a residue template of its own, with the state's atom types,
        on a throwaway copy of the force field; the residue is capped on the side of each external
        bond (ACE-X-NME; a C-terminal residue ACE-X, an N-terminal one X-NME), built with it, and
        every bonded term that touches the residue is read off the System. A proton that is
        a dummy in a state keeps its type, so its terms come out the same in every state. Terms
        that reach the caps are checked to be the same in every state (the backbone classes do
        not change with the protonation), except the CMAP map, which is assigned per residue
        type and may differ.
        """
        element = self._residue_elements[res_name]
        atom_elems = element.findall('Atom')
        names = [a.get('name') for a in atom_elems]
        template_types = {a.get('name'): a.get('type') for a in atom_elems}
        bonds = [(b.get('atomName1'), b.get('atomName2')) for b in element.findall('Bond')]
        external = [b.get('atomName') for b in element.findall('ExternalBond')]
        if not external or not set(external) <= {"C", "N"} or len(set(external)) != len(external):
            raise NotImplementedError(
                f"{res_name}: per-state bonded terms are derived in a peptide-capped compound, which "
                f"needs the residue's external bonds to be N, C or both (found {external}).")
        caps = (["ACE"] if "N" in external else []) + (["NME"] if "C" in external else [])
        # a fresh copy per residue: the temporary templates registered below would otherwise
        # make the copy's own template matching ambiguous for the next residue
        plain = ForceField(*self._xml_files)
        for cap in caps:
            if cap not in plain._templates:
                raise NotImplementedError(
                    f"{res_name}: deriving per-state bonded terms needs the {cap} template.")
        index_of = {name: i for i, name in enumerate(names)}
        states = self.protonation_states[res_name]
        for state_index, state in enumerate(states):
            state_types = {a.name: a.atom_type for a in state.atoms}
            state_charges = {a.name: a.nonbonded_params.charge for a in state.atoms}
            missing = [n for n in names if n not in state_types]
            if missing:
                raise ValueError(f"{res_name} state {state_index} lacks atoms {missing} of the template")
            template_name = f"{res_name}-protonica-state-{state_index}"
            template = ForceField._TemplateData(template_name)
            for name in names:
                atom_type = state_types[name] or template_types[name]
                # the charge rides on the template atom for force fields that take it from the
                # residue (UseAttributeFromResidue); the bonded terms do not depend on it
                template.addAtom(ForceField._TemplateAtomData(name, atom_type,
                                                              plain._atomTypes[atom_type].element,
                                                              {"charge": state_charges[name]}))
            for a, b in bonds:
                template.addBond(index_of[a], index_of[b])
            for name in external:
                template.addExternalBond(index_of[name])
            plain._templates.pop(template_name, None)
            plain.registerResidueTemplate(template)
            topology, residue = self._cappedTopology(plain, res_name, names, template_types, bonds, caps)
            system = plain.createSystem(topology, nonbondedMethod=app.NoCutoff, constraints=None,
                                        rigidWater=False, removeCMMotion=False,
                                        residueTemplates={residue: template_name})
            bonded = (mm.RBTorsionForce, mm.CustomTorsionForce, mm.CustomBondForce, mm.CustomAngleForce,
                      mm.CustomCompoundBondForce, mm.CustomCentroidBondForce)
            others = [type(f).__name__ for f in system.getForces() if isinstance(f, bonded)]
            if others or sum(isinstance(f, mm.HarmonicBondForce) for f in system.getForces()) > 1:
                raise NotImplementedError(
                    f"{res_name}: the force field builds {others or ['a second HarmonicBondForce']}, "
                    "whose terms the per-state derivation does not read; only harmonic bonds and "
                    "angles, periodic torsions and the CMAP map switch with the state.")
            self._readBondedTerms(system, topology, residue, state)
        self._giveDummiesTheirRealTerms(res_name, states)
        from .titration_data import bonded_term_tables
        tables = [bonded_term_tables(s) for s in states]
        for kind in ("bonds", "angles", "torsions"):
            for key in sorted({k for t in tables for k in t[kind]}):
                if any(n.startswith(("-", "+")) for n in key):
                    values = [t[kind].get(key) for t in tables]
                    if any(v != values[0] for v in values[1:]):
                        raise ValueError(
                            f"{res_name}: term {key} reaching a neighbour differs between states")

    @staticmethod
    def _giveDummiesTheirRealTerms(res_name: str, states: List[ProtonationState]) -> None:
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
        from .titration_data import oriented_key

        def is_hydrogen(name):
            return name.lstrip("0123456789").startswith("H")

        charge = [{a.name: a.nonbonded_params.charge for a in st.atoms} for st in states]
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
                        key = oriented_key(t.atoms)
                        if donor_of_key.setdefault(key, j) != j:
                            continue                       # an earlier state already supplied this term
                        kept.append(copy.deepcopy(t))
                missing = [n for n in dummies[i]
                           if not any(n in t.atoms for t in kept) and kind == "bonds"]
                if missing:
                    raise ValueError(f"{res_name} state {i}: no state has bonded terms for the dummy "
                                     f"proton(s) {missing}")
                setattr(state, kind, kept)

    @staticmethod
    def _cappedTopology(plain: ForceField, res_name: str, names, template_types, bonds, caps=("ACE", "NME")):
        """
        X capped by ``caps`` (ACE before it, NME after it: ACE-X-NME, ACE-X or X-NME) with X's atoms
        from the residue element; returns the topology and X.
        """
        topology = app.Topology()
        chain = topology.addChain("A")
        by_residue = []
        residue_x = None
        labels = (["ACE"] if "ACE" in caps else []) + [res_name] + (["NME"] if "NME" in caps else [])
        for label in labels:
            residue = topology.addResidue(label, chain)
            atoms = {}
            if label == res_name:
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

