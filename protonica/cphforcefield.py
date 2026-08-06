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
import warnings
import xml.etree.ElementTree as ET
from typing import Dict, List
from openmm.app import ForceField
from protonica.titration_data import ProtonationState, Atom, NonBondedParams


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

    Parameters
    ----------
    xml_file : str
        Path to an OpenMM XML force-field file containing one or more ``<Protons>`` blocks.

    Attributes
    ----------
    protonation_states : dict of {str: list of ProtonationState}
        Mapping ``residue_name -> [ProtonationState, ...]``. Each
        :class:`~protonica.titration_data.ProtonationState` holds its atoms (with
        per-atom :class:`~protonica.titration_data.NonBondedParams`), its reference
        energy ``g_k``, and its proton count.
    """

    # residue_name -> list of ProtonationState (declared at class level so the type is
    # unambiguous to static analysis).
    protonation_states: Dict[str, List[ProtonationState]]

    def __init__(self, xml_file: str) -> None:
        # Initialize the parent ForceField (standard OpenMM parsing). ForceField takes
        # *files (varargs); the noinspection silences a false positive from OpenMM's
        # docstring typing that argument as a list.
        # noinspection PyTypeChecker
        super().__init__(xml_file)

        self.protonation_states = {}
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
        return copy.deepcopy(self.protonation_states.get(res_name, []))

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
        tree = ET.parse(xml_file)
        root = tree.getroot()

        # Extract default sigma/epsilon (per atom type) from <NonbondedForce>.
        default_params: Dict[str, Dict[str, float]] = {}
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
                    atom_type = atom_elem.get('type')  # optional; may fall back to defaults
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
                    atoms_list.append(Atom(name=name, nonbonded_params=nb_params))

                # g_k -> reference_energy mapping.
                p_state = ProtonationState(
                    atoms=atoms_list,
                    reference_energy=_require_float(state, 'g_k'),
                    proton_count=_require_int(state, 'proton_count'),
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
