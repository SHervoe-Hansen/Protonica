"""
hybrid.py: The hybrid explicit/implicit-solvent titration move of discrete constant-pH MD. It
follows the scheme of Swails, York and Roitberg (J. Chem. Theory Comput. 2014, 10, 1341-1352) as
implemented in Amber.

The structures are sampled in explicit solvent, but a protonation move is decided in a Generalized
Born (GB) model of the solute alone. The waters and the monatomic ions are removed, and the energy
change of the proposed swap of charges is calculated in GB. The move is accepted or rejected
instantaneously on this energy. GB solvent responds to a new charge distribution at once. No
switching protocol is therefore needed, and an attempt costs two GB energy evaluations of the
solute.

Only an accepted move changes the explicit system. The charges are switched, and the solvent is
relaxed around them in a short stretch of dynamics with the solute held fixed. In this way, the
waters can reorganize before the sampling of the structures continues.

The move is used by :class:`~protonica.titration.TitrationManager` in the same way as the NCMC move.
Both have the same interface, with ``run(proposal) -> (work, cached)``, ``reject(cached)`` and
``accept(proposal, cached)``. The move set, the acceptance criterion, the bookkeeping and the
logging are therefore the same for both engines, and only the meaning of the "work" is different.
The relaxation after an acceptance uses the NCMC code without changes. It is an instantaneous switch
with one segment, followed by ``relaxationSteps`` of propagation with a frozen solute, and its work
is discarded.

This is the scheme of Amber. As in Amber, the move is a model and not an exact sampler of the
semi-grand ensemble in explicit solvent. The protonation energies come from GB, while the
conformations come from explicit solvent. The relaxation that follows an acceptance is not part of
the acceptance test. The reference energies must therefore be calibrated with the same hybrid
protocol (see :func:`protonica.calibration.hybridChargingFreeEnergy`). Those of the explicit NCMC
calibration must not be used.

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

import hashlib
import heapq
import itertools
import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit as u
from openmm.app.internal import customgbforces

from ._platforms import inMixedPrecision
from ._quantities import checkedCount, checkedNumber, inUnit
from .integrator import FREEZE_SELECTIONS, WATER_RESIDUE_NAMES
from .ncmc import NCMCDriver, NCMCMove, PropagationKernel, SEGMENT_ORDER_PERTURB_FIRST
from .offsets import GLOBAL_PREFIX, ProtonationLambdas


# ============================================================
# GB models
# ============================================================

# The OpenMM force class and the Amber igb number of each GB model. The classes are those that the
# implicit/*.xml files of OpenMM use. Their getStandardParameters assigns the standard radii of the
# model from the topology alone (element and bonded partner). These are mbondi for HCT, mbondi2 for
# OBC1/OBC2, bondi for GBn and mbondi3 for GBn2. The constant-pH residues (AS4, GL4, HIP, ...)
# therefore do not need a table of their radii. Their dummy protons are hydrogens that are bonded to
# a heavy atom like any other hydrogen, and they get the same radius as from tleap in Amber.
GB_MODELS: Dict[str, Tuple[type, int]] = {
    "HCT": (customgbforces.GBSAHCTForce, 1),
    "OBC1": (customgbforces.GBSAOBC1Force, 2),
    "OBC2": (customgbforces.GBSAOBC2Force, 5),
    "GBn": (customgbforces.GBSAGBnForce, 7),
    "GBn2": (customgbforces.GBSAGBn2Force, 8),
}

# The names of the residues and atoms whose intrinsic GB radius is changed by cpinutil.py of Amber
# for constant pH in explicit solvent (``change RADII :AS4,GL4,PRN@OD=,OE=,O1=,O2= 1.3`` after
# ``changeRadii mbondi2``). These are the carboxylate oxygens of the titratable carboxylic acids.
# Each of them has two dummy protons, which would otherwise increase its effective Born radius.
CARBOXYLATE_RESIDUES = frozenset({"AS4", "GL4", "PRN"})
CARBOXYLATE_OXYGEN_PREFIXES = ("OD", "OE", "O1", "O2")

#: The force group of the nonbonded interactions in the System of the GB solute, so that their
#: energy can be read separately.
NONBONDED_GROUP = 0
#: The force group of the GB energy in the System of the GB solute.
GB_GROUP = 1


def resolveGBModel(name: str) -> str:
    """
    Return the standard spelling of the name of a GB model. The case of the letters does not matter.

    Parameters
    ----------
    name : str
        One of ``"HCT"``, ``"OBC1"``, ``"OBC2"``, ``"GBn"``, ``"GBn2"`` in any case.

    Returns
    -------
    str
        The key of this model in ``GB_MODELS``.

    Raises
    ------
    ValueError
        If there is no GB model with this name.
    """
    for key in GB_MODELS:
        if key.lower() == str(name).lower():
            return key
    raise ValueError(f"Unknown GB model {name!r}. The models are {sorted(GB_MODELS)}.")


def debyeKappa(saltConcentration: float, solventDielectric: float,
               temperature: u.Quantity) -> float:
    """
    Return the Debye screening parameter for the GB salt term in 1/nm, as Amber calculates it from
    ``saltcon``.

    The expression is the same as in ``AmberPrmtopFile.createSystem`` of OpenMM, which reproduces
    sander. It is ``kappa = 50.33355 sqrt(I / (eps T))`` per angstrom, scaled by 0.73 to account for
    ion exclusion.

    Parameters
    ----------
    saltConcentration : openmm.unit.Quantity or float
        Concentration of the monovalent salt. A number without a unit is in mol/L. It must not be
        negative.
    solventDielectric : float
        Dielectric constant of the solvent.
    temperature : openmm.unit.Quantity or float
        Temperature. A number without a unit is in K.

    Returns
    -------
    float
        ``kappa`` in 1/nm. It is ``0.0`` without salt.
    """
    saltConcentration = inUnit(saltConcentration, "molar", "saltConcentration")
    if saltConcentration < 0.0:
        raise ValueError(f"saltConcentration must not be negative, got {saltConcentration}.")
    if saltConcentration == 0.0:
        return 0.0
    kelvin = inUnit(temperature, "kelvin", "temperature")
    # 50.33355 sqrt(I/(eps T)) is in 1/angstrom. The factor 7.3 is the product of 0.73 for the ion
    # exclusion and 10 for the conversion to 1/nm.
    return 50.33355 * math.sqrt(saltConcentration / solventDielectric / kelvin) * 7.3


@dataclass(frozen=True)
class HybridGBEngine:
    """
    The settings of the hybrid explicit/implicit-solvent engine.

    The engine decides a titration move in a Generalized Born (GB) model and applies an accepted
    move to the explicit system. It is passed to :class:`~protonica.cphsimulation.CpHSimulation` as
    ``engine=``. It is a legacy engine that is kept in working order alongside the NCMC engine
    (:class:`~protonica.ncmc.NCMCEngine`).

    Like the NCMC engine, the object is only a description. It contains no ``Context`` and can be
    passed to several simulations. It cannot be changed after it was created, but
    ``dataclasses.replace`` makes a changed copy.

    The defaults reproduce the constant-pH setup of Amber for explicit solvent. This is ``igb=2``
    (OBC1 with mbondi2 radii), ``saltcon=0.1``, ``intdiel=1`` and ``extdiel=78.5``. The titratable
    carboxylate oxygens have a radius of 1.3 A, as ``cpinutil.py -op`` writes them. There is no GB
    cutoff and no surface-area term. The surface-area term depends only on the radii, so it would
    cancel from every protonation energy.

    Attributes
    ----------
    gbModel : str, default="OBC1"
        The GB model in which the protonation energies are calculated: ``"HCT"`` (igb=1), ``"OBC1"``
        (igb=2), ``"OBC2"`` (igb=5), ``"GBn"`` (igb=7) or ``"GBn2"`` (igb=8).
    saltConcentration : openmm.unit.Quantity or float, default=0.1 mol/L
        Concentration of the monovalent salt for the Debye screening in GB (``saltcon`` in Amber). A
        number without a unit is in mol/L, and the attribute contains a number in mol/L. The setting
        affects only the GB evaluation. Explicit ions in the box are removed from the GB solute
        together with the water.

        The default is the ionic strength of the reference pKa values (``protonica/data/pKa.json``)
        and of the bundled hybrid reference energies, which were calibrated at this value. If a
        simulation finds its table of reference energies itself, a table that records another value
        is refused.
    soluteDielectric : float, default=1.0
        Dielectric constant inside the solute (``intdiel`` in Amber). Every GB energy scales with
        this constant and with ``solventDielectric``. Reference energies are therefore valid for
        only one value of each. If a simulation finds its table itself, a table that records another
        value is refused.
    solventDielectric : float, default=78.5
        Dielectric constant of the solvent (``extdiel`` in Amber).
    relaxationSteps : int, default=200
        Number of steps for which the solvent is relaxed after an accepted move, with the solute
        frozen (``ntrelax`` in Amber). They are run by the NCMC propagator. With ``0`` the charges
        are switched without a relaxation. The atoms that stay fixed are selected by ``freeze``.
    carboxylateRadius : openmm.unit.Quantity, float or None, default=0.13 nm
        Intrinsic GB radius of the carboxylate oxygens (atoms named ``OD*``, ``OE*``, ``O1*``,
        ``O2*``) of the titratable carboxylic acids (residues named AS4, GL4, PRN). A number without
        a unit is in nm, and the attribute contains a number in nm. This radius replaces the
        standard radius of the model, as ``cpinutil.py`` of Amber does for constant pH in explicit
        solvent. Each of these oxygens has two dummy protons, which would otherwise increase its
        effective Born radius. ``None`` keeps the standard radius (mbondi2 for OBC, 1.5 A).

        Only these residues change, so the reference energies of the other model compounds do not
        depend on this radius. If a simulation finds its table of reference energies itself, a table
        that records another value is refused.
    relaxationThermostat : bool, default=True
        Relax with the Langevin thermostat of the structural dynamics, as Amber relaxes with its own
        thermostat. The temperature and the friction are the same (LFMiddle), and only the mobile
        atoms are affected. With ``False`` the relaxation uses velocity Verlet at constant energy,
        which is the normal dynamics of the NCMC propagator. The setting has an effect if
        :class:`~protonica.cphsimulation.CpHSimulation` builds the propagator. This is the case for
        a ``LangevinMiddleIntegrator`` and for a compound integrator from
        :func:`~protonica.integrator.createCpHMDIntegrator`. A propagator from the caller is used as
        it is.
    platform : openmm.Platform, optional
        Platform of the Context for the GB solute. The default is the platform of the simulation.
        This gives a second, small Context on the same device and in the same precision (see
        :func:`defaultGBPlatform`).
    platformProperties : dict, optional
        Properties for this platform (e.g. ``{"Threads": "4"}`` on the CPU), given together with it.
        A GPU that is selected here computes in mixed precision, unless the properties set another
        one.
    freeze : {"solute", "titratable", None}, default="solute"
        The atoms that are held fixed while the solvent relaxes after an accepted move (see
        :func:`~protonica.integrator.selectFrozenAtoms`). These are all atoms that are not water,
        only the titratable residues, or none. The NCMC engine uses the same names for the atoms
        that it holds fixed during a switch. Amber holds the solute fixed and lets the ions move
        with the water.
    """

    gbModel: str = "OBC1"
    saltConcentration: float = 0.1
    soluteDielectric: float = 1.0
    solventDielectric: float = 78.5
    relaxationSteps: int = 200
    carboxylateRadius: Optional[float] = 0.13
    relaxationThermostat: bool = True
    platform: Optional[mm.Platform] = None
    platformProperties: Optional[Dict[str, str]] = None
    freeze: Optional[str] = "solute"

    def __post_init__(self):
        if not (self.freeze is None or isinstance(self.freeze, str)) or self.freeze not in FREEZE_SELECTIONS:
            raise ValueError(
                f"Unknown freeze selection {self.freeze!r}. Use 'solute', 'titratable' or None.")
        # The engine cannot be changed later, so the values that are checked here stay valid. Each
        # value is set once, as it was given.
        put = object.__setattr__
        put(self, "gbModel", resolveGBModel(self.gbModel))
        # The user can give quantities or numbers without a unit (in mol/L and nm). The fields
        # contain plain numbers.
        put(self, "saltConcentration", inUnit(self.saltConcentration, "molar", "saltConcentration"))
        put(self, "carboxylateRadius", inUnit(self.carboxylateRadius, "nanometer", "carboxylateRadius",
                                              optional=True))
        put(self, "relaxationSteps", checkedCount(self.relaxationSteps, "relaxationSteps"))
        # A string such as "no" counts as true. The relaxation would then use the thermostat,
        # although the user wants to switch it off.
        if not isinstance(self.relaxationThermostat, (bool, np.bool_)):
            raise TypeError(f"relaxationThermostat must be True or False, not {self.relaxationThermostat!r}.")
        put(self, "relaxationThermostat", bool(self.relaxationThermostat))
        # A copy is stored, so that the engine does not change when the dictionary of the caller
        # changes.
        if self.platformProperties is not None:
            put(self, "platformProperties", dict(self.platformProperties))
        if self.saltConcentration < 0.0:
            raise ValueError(
                f"saltConcentration must not be negative, got {self.saltConcentration}.")
        if self.carboxylateRadius is not None and not 0.05 < self.carboxylateRadius < 0.3:
            raise ValueError(
                f"carboxylateRadius is in nm (the 1.3 A of Amber is 0.13), got {self.carboxylateRadius}.")
        # These two are also converted to plain numbers, whatever type of number was given. A table
        # of reference energies records both of them and is written as JSON.
        put(self, "soluteDielectric", checkedNumber(self.soluteDielectric, "soluteDielectric"))
        put(self, "solventDielectric", checkedNumber(self.solventDielectric, "solventDielectric"))
        if self.soluteDielectric <= 0.0 or self.solventDielectric <= 0.0:
            raise ValueError("soluteDielectric and solventDielectric must be positive.")

    @property
    def referenceModel(self) -> str:
        """
        The model of the reference energies that belong to these settings, e.g. ``"hybrid_obc1"``.

        The reference energies of a hybrid run are GB charging free energies, so they belong to one
        GB model. A simulation finds the bundled table for this engine by this name. The table is
        stored beside the explicit calibrations:

        ``protonica/data/reference_energies/<force field>_<water>/<referenceModel>.json``
        """
        return f"hybrid_{self.gbModel.lower()}"

    def relaxationDriver(self) -> NCMCDriver:
        """
        Return the NCMC protocol that carries out an accepted move in the explicit system.

        It is one instantaneous segment, followed by ``relaxationSteps`` of propagation with the
        freeze mask. The work of this protocol is discarded.
        """
        # The segment changes the charges first and then propagates. The move is the instantaneous
        # jump, and the relaxation follows it. The work is discarded, so the protocol does not have
        # to be symmetric in time.
        return NCMCDriver(
            propagationKernel=PropagationKernel(stepsPerSegment=int(self.relaxationSteps),
                                                 segmentOrder=SEGMENT_ORDER_PERTURB_FIRST),
            numSegments=1,
        )


def defaultGBPlatform(context: mm.Context) -> Tuple[mm.Platform, Dict[str, str]]:
    """
    Return the default platform and properties for the GB Context, which are those of the
    simulation.

    If the simulation runs on a GPU, the GB Context uses the same device and the same precision. The
    GB evaluation includes all pairs of atoms in the solute, and this is where a GPU is an
    advantage. The properties that are copied select the device and the precision, as far as the
    platform has them.

    Parameters
    ----------
    context : openmm.Context
        The explicit-solvent simulation Context.

    Returns
    -------
    platform : openmm.Platform
    properties : dict of {str: str}
    """
    platform = context.getPlatform()
    properties: Dict[str, str] = {}
    names = set(platform.getPropertyNames())
    for name in ("DeviceIndex", "Precision", "Threads"):
        if name in names:
            properties[name] = platform.getPropertyValue(context, name)
    return platform, properties


# ============================================================
# Solute selection and periodic imaging
# ============================================================

def selectGBSoluteAtoms(topology: app.Topology) -> List[int]:
    """
    Return the atoms of the GB solute, which are all atoms except water and monatomic ions.

    Amber removes the same atoms before the GB evaluation. A residue is water if its name is in
    :data:`protonica.integrator.WATER_RESIDUE_NAMES`. This also removes the virtual site of a
    four-point water. A residue is a monatomic ion if it is a single atom without bonds. All other
    residues are kept, such as the protein, ligands and polyatomic ions.

    Parameters
    ----------
    topology : openmm.app.Topology
        The explicit-solvent topology.

    Returns
    -------
    list of int
        The indices of the atoms that are kept, in ascending order.
    """
    bonded = set()
    for bond in topology.bonds():
        bonded.add(bond[0].index)
        bonded.add(bond[1].index)

    solute: List[int] = []
    for residue in topology.residues():
        if residue.name in WATER_RESIDUE_NAMES:
            continue
        atoms = list(residue.atoms())
        if len(atoms) == 1 and atoms[0].index not in bonded:
            continue                                   # a monatomic ion
        solute.extend(atom.index for atom in atoms)
    return sorted(solute)


def _minimumImage(delta: np.ndarray, box: np.ndarray) -> np.ndarray:
    """
    Wrap displacement vectors by the vectors of an OpenMM box in reduced form, one after another.

    The kernels of OpenMM do the same. This gives the shortest image of a displacement that is short
    compared with the box, such as a bond. In a box that is not rectangular, it can miss the
    shortest image of a longer displacement, from a third of the box length on. Use
    :func:`_nearestImage` for such displacements.
    """
    a, b, c = box
    delta = delta - np.outer(np.round(delta[:, 2] / c[2]), c)
    delta = delta - np.outer(np.round(delta[:, 1] / b[1]), b)
    delta = delta - np.outer(np.round(delta[:, 0] / a[0]), a)
    return delta


# A cell of the lattice and all cells around it, in units of the box vectors.
_CELLS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)


def _nearestImage(delta: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Return the shortest periodic image of each displacement vector, whatever its length is.

    The box must not be very flat."""
    images = _minimumImage(delta, box)[:, None, :] + _CELLS @ box
    return images[np.arange(len(images)), np.argmin((images ** 2).sum(axis=2), axis=1)]


#: The largest number of distances that are calculated between two molecules.
_DISTANCES = 22_500


def _closestApproach(one: np.ndarray, other: np.ndarray, box: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    Return the smallest distance between two molecules and the shift to the closest image of
    ``other``.

    The distance is taken over all periodic images of ``other``. If the molecules are large, only
    every second, third, ... atom is compared, first in the larger molecule. A result that is short
    compared with the box is the smallest distance. For longer distances :func:`_minimumImage` can
    miss it.
    """
    nth, otherNth = 1, 1
    while math.ceil(len(one) / nth) * math.ceil(len(other) / otherNth) > _DISTANCES:
        if len(one) / nth >= len(other) / otherNth:
            nth += 1
        else:
            otherNth += 1
    one, other = one[::nth], other[::otherNth]
    apart = (other[None, :, :] - one[:, None, :]).reshape(-1, 3)
    wrapped = _minimumImage(apart, box)
    squares = np.einsum("ij,ij->i", wrapped, wrapped)
    nearest = int(np.argmin(squares))
    return math.sqrt(squares[nearest]), wrapped[nearest] - apart[nearest]


def _digest(*arrays: np.ndarray) -> bytes:
    """Return a short key for the contents of the arrays."""
    return hashlib.blake2b(b"".join(np.ascontiguousarray(array).tobytes() for array in arrays), digest_size=16).digest()


class _SoluteImager:
    """
    Reassemble a solute that periodic wrapping may have split, before it is used in the GB model.

    A molecule is a connected component of the bond graph. To make it whole, the bonds are followed
    from a root atom outwards (breadth-first), and every atom is placed at the minimum image of its
    parent. The molecules are then gathered, starting from the largest one. The molecule whose atoms
    come closest to a molecule already in place is moved beside it, to this periodic image. This is
    repeated until all molecules are placed. The centroids of the molecules are not used for this.
    The centroid of a ligand can be closer to the image of another chain than to the chain to which
    the ligand is bound.

    This restores a complex in a box that leaves water around it. The complex can consist of any
    number of chains in a row that are in contact, and of bound ligands. Molecules that do not stay
    together have no unique image without periodicity. Such a solute should not be used with a
    nonperiodic GB model at all.
    """

    def __init__(self, n_atoms: int, bonds: Sequence[Tuple[int, int]]) -> None:
        adjacency: List[List[int]] = [[] for _ in range(n_atoms)]
        for i, j in bonds:
            adjacency[i].append(j)
            adjacency[j].append(i)

        seen = np.zeros(n_atoms, dtype=bool)
        molecules: List[np.ndarray] = []
        # The (child, parent) pairs of all molecules, ordered by level. The parent of every atom is
        # in an earlier level and is therefore already placed. All atoms of a level can be placed in
        # one vectorized step.
        levels: Dict[int, List[Tuple[int, int]]] = {}
        for root in range(n_atoms):
            if seen[root]:
                continue
            seen[root] = True
            members = [root]
            queue = deque([(root, 0)])
            while queue:
                atom, depth = queue.popleft()
                for neighbor in adjacency[atom]:
                    if not seen[neighbor]:
                        seen[neighbor] = True
                        members.append(neighbor)
                        levels.setdefault(depth + 1, []).append((neighbor, atom))
                        queue.append((neighbor, depth + 1))
            molecules.append(np.sort(np.asarray(members, dtype=int)))

        self._levels = [(np.asarray([c for c, _ in pairs], dtype=int),
                         np.asarray([p for _, p in pairs], dtype=int))
                        for _, pairs in sorted(levels.items())]
        self._molecules = sorted(molecules, key=len, reverse=True)

    def __call__(self, positions: np.ndarray, box: np.ndarray) -> np.ndarray:
        x = np.array(positions, dtype=float, copy=True)
        for children, parents in self._levels:
            x[children] = x[parents] + _minimumImage(x[children] - x[parents], box)
        if len(self._molecules) > 1:
            self._gather(x, box)
        return x

    def _gather(self, x: np.ndarray, box: np.ndarray) -> None:
        """Move each molecule as a whole to its image beside the closest molecule that is already
        placed.

        The positions in ``x`` are changed in place."""
        centers = np.array([x[molecule].mean(axis=0) for molecule in self._molecules])
        radii = np.array([np.linalg.norm(x[molecule] - center, axis=1).max()
                          for molecule, center in zip(self._molecules, centers)])
        # A queue of pairs, each with one placed and one waiting molecule. The closest pair comes
        # first. A new pair is added with the distance between the spheres around the two molecules,
        # because their atoms cannot be closer than that. The atoms are compared only when the pair
        # reaches the top of the queue. The pair is then put back with the distance of the atoms and
        # with the shift to the image that has this distance.
        pairs: List[Tuple[float, int, int, Optional[np.ndarray]]] = []
        placed, waiting = 0, set(range(1, len(centers)))
        while waiting:
            others = sorted(waiting)
            apart = np.linalg.norm(_nearestImage(centers[others] - centers[placed], box), axis=1)
            for other, distance in zip(others, apart - radii[others] - radii[placed]):
                heapq.heappush(pairs, (float(distance), other, placed, None))
            while True:
                distance, other, beside, shift = heapq.heappop(pairs)
                if other not in waiting:
                    continue
                if shift is not None:
                    break
                distance, shift = _closestApproach(x[self._molecules[beside]], x[self._molecules[other]], box)
                heapq.heappush(pairs, (distance, other, beside, shift))
            x[self._molecules[other]] += shift
            centers[other] += shift
            waiting.remove(other)
            placed = other


# ============================================================
# GB solute model
# ============================================================

class GBSoluteModel:
    """
    The solute of an explicit-solvent system in a GB model, without its solvent.

    The model is built once from the explicit ``System`` and its titration sites. Its charges,
    Lennard-Jones parameters and 1-4 exceptions are therefore exactly those of the explicit
    simulation. Only the solvent is replaced, by the chosen GB model without a cutoff and without
    periodicity. Bonded terms are left out. They do not depend on the protonation state, so they
    would cancel from every energy difference that is calculated with this model.

    The protonation states are set in two ways. The ``NonbondedForce`` works as in the explicit
    system. It has its own :class:`~protonica.offsets.ProtonationLambdas`, which is registered on a
    copy of the sites whose atom and exception indices refer to the solute. A change of state then
    needs only a few ``Context.setParameter`` calls. The GB force has its own copy of every charge,
    which the parameter offsets cannot reach. The changed charges are therefore written into this
    force and passed to the Context with ``updateParametersInContext``. This is cheap for a force
    that contains only the solute.

    Parameters
    ----------
    system : openmm.System
        The explicit-solvent system. Its ``NonbondedForce`` provides the parameters of the solute.
        If :class:`~protonica.cphsimulation.CpHSimulation` has already registered parameter offsets
        on it, only the base parameters are read. The parameters of the titratable atoms are then
        written again from the states of the sites.
    topology : openmm.app.Topology
        The explicit-solvent topology. It is needed to remove the solvent, for the bond graph and
        for the GB radii.
    titrationSites : sequence of TitrationSite
        The sites. They must belong to ``topology``, with their atom indices set. If the system has
        1-4 exceptions, they must be bound to the sites as well. Every atom of a site must be in the
        solute.
    options : HybridGBEngine, optional
        The GB model, the dielectric constants and the salt. The default is :class:`HybridGBEngine`
        with its default settings.
    temperature : openmm.unit.Quantity, default=298.15 K
        The temperature for the Debye screening. It is not used without salt.
    platform : openmm.Platform, optional
        The platform of the GB Context. The default is ``options.platform``, then CPU, then
        Reference.
    platformProperties : dict, optional
        The properties for this platform. The default is ``options.platformProperties``.

    Raises
    ------
    ValueError
        If the system has no ``NonbondedForce``, if an atom of a titration site is not in the
        solute, or if the solute contains a virtual site.
    NotImplementedError
        If the states of a site differ in bonded terms or in Lennard-Jones parameters.
    """

    def __init__(self, system: mm.System, topology: app.Topology, titrationSites: Sequence[Any],
                 options: Optional[HybridGBEngine] = None, *,
                 temperature: u.Quantity = 298.15 * u.kelvin,
                 platform: Optional[mm.Platform] = None,
                 platformProperties: Optional[Dict[str, str]] = None) -> None:
        self.options = options or HybridGBEngine()
        self.titrationSites = list(titrationSites)

        explicit_nb = None
        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce):
                explicit_nb = force
                break
        if explicit_nb is None:
            raise ValueError("The system has no NonbondedForce from which the solute parameters could be read.")
        # The move is decided on the nonbonded energy of the solute alone. If the bonded or CMAP
        # terms of a protonation state change as well (protonica.stateterms), they are in other
        # forces that read the global lambda parameters. This model would ignore them and accept
        # moves wrongly.
        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce) or not hasattr(force, "getNumGlobalParameters"):
                continue                        # the globals of the offsets belong to a NonbondedForce
            names = [force.getGlobalParameterName(i) for i in range(force.getNumGlobalParameters())]
            if any(name.startswith(GLOBAL_PREFIX) for name in names):
                raise NotImplementedError(
                    "The hybrid engine only uses the nonbonded energy of the solute, but "
                    f"{force.getName() or type(force).__name__} contains terms that depend on the protonation "
                    "state. The hybrid engine does not support states that change bonded terms "
                    "(protonica.stateterms).")
        for site in self.titrationSites:
            for atom_index in {a.index for s in site.protonationStates for a in s.atoms
                               if a.index is not None}:
                lj = {(a.nonbondedParams.sigma, a.nonbondedParams.epsilon)
                      for s in site.protonationStates for a in s.atoms if a.index == atom_index}
                if len(lj) > 1:
                    raise NotImplementedError(
                        f"The Lennard-Jones parameters of the site {site.label} change with its state. The hybrid "
                        "engine only supports states that differ in their charges.")

        self.soluteAtoms = np.asarray(selectGBSoluteAtoms(topology), dtype=int)
        local = {int(atom): k for k, atom in enumerate(self.soluteAtoms)}
        for siteIndex, site in enumerate(self.titrationSites):
            for state in site.protonationStates:
                for atom in state.atoms:
                    if atom.index not in local:
                        raise ValueError(
                            f"Atom {atom.name!r} (index {atom.index}) of titration site {siteIndex} "
                            f"({site.residueName}) is not in the GB solute. A titratable residue cannot have the "
                            "name of water or be a single ion.")
        for atom in self.soluteAtoms:
            if system.isVirtualSite(int(atom)):
                raise ValueError(
                    f"Solute atom {int(atom)} is a virtual site, which the GB solute model does "
                    f"not support.")

        # ---- solute topology (for the radii) and bond graph (for the imaging) ----------------
        n_explicit = topology.getNumAtoms()
        keep = set(local)
        modeller = app.Modeller(topology, [mm.Vec3(0.0, 0.0, 0.0)] * n_explicit)
        modeller.delete([atom for atom in topology.atoms() if atom.index not in keep])
        self.topology = modeller.topology
        solute_names = [atom.name for atom in self.topology.atoms()]
        explicit_atoms = list(topology.atoms())
        if solute_names != [explicit_atoms[int(i)].name for i in self.soluteAtoms]:
            raise RuntimeError("Removing the solvent changed the order of the solute atoms.")  # Modeller keeps the order
        bonds = [(b[0].index, b[1].index) for b in self.topology.bonds()]
        self._imager = _SoluteImager(len(self.soluteAtoms), bonds)
        self.periodic = bool(system.usesPeriodicBoundaryConditions())

        # ---- the GB solute system ------------------------------------------------------------
        gb_system = mm.System()
        for atom in self.soluteAtoms:
            gb_system.addParticle(system.getParticleMass(int(atom)))

        nonbonded = mm.NonbondedForce()
        nonbonded.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
        nonbonded.setForceGroup(NONBONDED_GROUP)
        for atom in self.soluteAtoms:
            nonbonded.addParticle(*explicit_nb.getParticleParameters(int(atom)))
        exception_map: Dict[int, int] = {}
        for k in range(explicit_nb.getNumExceptions()):
            p1, p2, chargeProduct, sigma, epsilon = explicit_nb.getExceptionParameters(k)
            if p1 in local and p2 in local:
                exception_map[k] = nonbonded.addException(
                    local[p1], local[p2], chargeProduct, sigma, epsilon)

        # A copy of the sites in which every index refers to the solute. Its own ProtonationLambdas
        # then controls this force in exactly the same way as the explicit one controls the explicit
        # force.
        self._sites = [replace(site, protonationStates=[
            replace(state,
                    atoms=[replace(atom, index=local[atom.index]) for atom in state.atoms],
                    exceptions=[replace(one, exceptionIndex=exception_map[one.exceptionIndex], particle1=local[one.particle1],
                                        particle2=local[one.particle2]) for one in state.exceptions])
            for state in site.protonationStates]) for site in self.titrationSites]
        self._lambdas = ProtonationLambdas(self._sites)
        self._lambdas.register(nonbonded)
        gb_system.addForce(nonbonded)

        # The charges of all solute atoms in the current state of each site. They are first read
        # from the force, which contains the base charges after the call of register(). The charges
        # of the site atoms are then replaced by those of their state.
        self._charges = np.array(
            [nonbonded.getParticleParameters(k)[0].value_in_unit(u.elementary_charge)
             for k in range(len(self.soluteAtoms))], dtype=float)
        self._states: List[int] = [int(site.currentState) for site in self._sites]
        for siteIndex, site in enumerate(self._sites):
            for atom in site.protonationStates[self._states[siteIndex]].atoms:
                self._charges[atom.index] = atom.nonbondedParams.charge

        force_class, _igb = GB_MODELS[self.options.gbModel]
        kappa = debyeKappa(self.options.saltConcentration, self.options.solventDielectric,
                           temperature)
        gb = force_class(solventDielectric=self.options.solventDielectric,
                         soluteDielectric=self.options.soluteDielectric,
                         SA=None, cutoff=None, kappa=kappa)
        standard = force_class.getStandardParameters(self.topology)
        self.radii_nm = np.array([float(p[0]) for p in standard])
        for atom in self.topology.atoms():
            if (self.options.carboxylateRadius is not None
                    and atom.residue.name in CARBOXYLATE_RESIDUES
                    and atom.name.startswith(CARBOXYLATE_OXYGEN_PREFIXES)):
                self.radii_nm[atom.index] = self.options.carboxylateRadius
        for k, params in enumerate(standard):
            # The first parameter is the radius for every GB model of Amber. The others (the
            # screening, and alpha, beta and gamma in GBn2) belong to the element and stay the same.
            # addParticle calculates the offset radius and the scaled radius from the first
            # parameter.
            gb.addParticle([self._charges[k], self.radii_nm[k]] + [float(p) for p in params[1:]])
        gb.finalize()
        gb.setNonbondedMethod(mm.CustomGBForce.NoCutoff)
        gb.setForceGroup(GB_GROUP)
        gb_system.addForce(gb)
        self._gb_force = gb
        self.system = gb_system

        platform = platform or self.options.platform
        properties = platformProperties if platformProperties is not None \
            else self.options.platformProperties
        if platform is None:
            try:
                platform = mm.Platform.getPlatformByName("CPU")
            except Exception:
                platform = mm.Platform.getPlatformByName("Reference")
        integrator = mm.VerletIntegrator(1.0 * u.femtoseconds)   # never makes a step
        self.context = mm.Context(gb_system, integrator, *inMixedPrecision(platform, properties))
        self._lambdas.setStateVector(self.context, self._states)

        # The energies at the current positions, by the state vector. They are deleted whenever the
        # solute moves. Within a sweep, the solute does not move while the moves are evaluated. If
        # the solute is frozen, it does not move in the relaxation after an acceptance either. The
        # starting energy of an attempt is therefore usually the starting or the final energy of the
        # previous one.
        self._given_key: Optional[bytes] = None              # key of the given coordinates and box
        self._positions_key: Optional[bytes] = None          # key of the solute that was built from them
        self._energy_cache: Dict[Tuple[int, ...], float] = {}

    # ------------------------------------------------------------------ state

    @property
    def states(self) -> List[int]:
        """The protonation-state vector that the GB Context has now."""
        return list(self._states)

    def setStates(self, stateVector: Sequence[int]) -> None:
        """
        Set the protonation states of the GB Context. Only the sites that change are written.

        Parameters
        ----------
        stateVector : sequence of int
            One state index for each site, in the order of the sites.
        """
        if len(stateVector) != len(self._sites):
            raise ValueError(
                f"stateVector has {len(stateVector)} entries but there are {len(self._sites)} "
                f"sites.")
        changed: Dict[int, int] = {}
        for siteIndex, stateIndex in enumerate(stateVector):
            stateIndex = int(stateIndex)
            if stateIndex == self._states[siteIndex]:
                continue
            site = self._sites[siteIndex]
            if not 0 <= stateIndex < len(site.protonationStates):
                raise ValueError(
                    f"state {stateIndex} out of range for site {siteIndex} "
                    f"({len(site.protonationStates)} states).")
            self._states[siteIndex] = -1                        # until the Context is updated (can be interrupted)
            self._lambdas.setState(self.context, siteIndex, stateIndex)
            for atom in site.protonationStates[stateIndex].atoms:
                self._charges[atom.index] = atom.nonbondedParams.charge
                params = list(self._gb_force.getParticleParameters(atom.index))
                params[0] = atom.nonbondedParams.charge
                self._gb_force.setParticleParameters(atom.index, params)
            changed[siteIndex] = stateIndex
        if changed:
            self._gb_force.updateParametersInContext(self.context)
            for siteIndex, stateIndex in changed.items():
                self._states[siteIndex] = stateIndex

    # ------------------------------------------------------------------ positions and energy

    def setPositions(self, positions: Any, box: Any = None) -> None:
        """
        Set the coordinates of the solute from the positions of the whole explicit system.

        Parameters
        ----------
        positions : array-like or openmm.unit.Quantity
            Positions of every atom of the explicit system, with shape ``(N, 3)``. Numbers without a
            unit are in nm.
        box : array-like or openmm.unit.Quantity, optional
            The periodic box vectors. Numbers without a unit are in nm. If the explicit system is
            periodic, the solute is reassembled across the boundary of the box before it is used.
            Without a box, the coordinates are used as they are.
        """
        if isinstance(positions, u.Quantity):
            positions = positions.value_in_unit(u.nanometer)
        x = np.asarray(positions, dtype=float)[self.soluteAtoms]
        if isinstance(box, u.Quantity):
            box = box.value_in_unit(u.nanometer)
        box = np.zeros((3, 3)) if box is None or not self.periodic else np.asarray(box, dtype=float).reshape(3, 3)
        # All attempts of a sweep have the same coordinates, and it takes some time to reassemble a
        # complex.
        given = _digest(x, box)
        if given == self._given_key:
            return
        self._given_key = None                                  # until they are set (can be interrupted)
        if box.any():
            x = self._imager(x, box)
        key = _digest(x)
        if key != self._positions_key:
            self._positions_key = None
            self._energy_cache.clear()
            self.context.setPositions(x)
            self._positions_key = key
        self._given_key = given

    def energy(self, groups: Optional[set] = None) -> float:
        """
        Return the potential energy of the solute at the current positions and states, in kJ/mol.

        Parameters
        ----------
        groups : set of int, optional
            The force groups to include (:data:`NONBONDED_GROUP`, :data:`GB_GROUP`). The default is
            all of them.
        """
        if groups is not None:
            state = self.context.getState(getEnergy=True, groups=set(groups))
            return state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        key = tuple(self._states)
        if key not in self._energy_cache:
            state = self.context.getState(getEnergy=True)
            self._energy_cache[key] = state.getPotentialEnergy().value_in_unit(
                u.kilojoule_per_mole)
        return self._energy_cache[key]

    def switchEnergy(self, positions: Any, box: Any, stateVector: Sequence[int],
                     changes: Sequence[Tuple[int, int]]) -> float:
        """
        Return the GB energy change of a protonation move at fixed coordinates, in kJ/mol.

        Parameters
        ----------
        positions, box
            The coordinates and the box of the explicit system (see :meth:`setPositions`).
        stateVector : sequence of int
            The protonation state of every site before the move.
        changes : sequence of (int, int)
            ``(siteIndex, new_state)`` for every site that the move changes.

        Returns
        -------
        float
            ``E_GB(after) - E_GB(before)``. The GB Context stays in the ``after`` states. The next
            call sets it to its own ``stateVector`` first.
        """
        self.setPositions(positions, box)
        self.setStates(stateVector)
        before = self.energy()
        after_vector = list(stateVector)
        for siteIndex, new_state in changes:
            after_vector[siteIndex] = int(new_state)
        self.setStates(after_vector)
        return self.energy() - before


# ============================================================
# Hybrid move
# ============================================================

class HybridGBMove:
    """
    Run a protonation-state proposal with the hybrid explicit/implicit-solvent scheme.

    This class takes the place of :class:`~protonica.ncmc.NCMCMove` in
    :class:`~protonica.titration.TitrationManager`. The method :meth:`run` returns the "work" for
    the acceptance criterion, which is here the instantaneous GB energy change of the solute. It
    does not change the explicit Context, so :meth:`reject` has nothing to undo. No coordinates have
    moved, and no momenta have to be reversed. The method :meth:`accept` applies an accepted move to
    the explicit system. It switches the charges, and the solvent then relaxes around the fixed
    solute.

    Parameters
    ----------
    context : openmm.Context
        The explicit-solvent Context.
    gbModel : GBSoluteModel
        The GB solute that is used to calculate the energies.
    titrationSites : sequence of TitrationSite
        The sites. Their ``currentState`` is the state before each move.
    relaxation : NCMCMove
        The move that switches the explicit charges and relaxes the solvent. It is built with
        :meth:`HybridGBEngine.relaxationDriver`, and its work is discarded.
    """

    def __init__(self, context: mm.Context, gbModel: GBSoluteModel,
                 titrationSites: Sequence[Any], relaxation: NCMCMove) -> None:
        self.context = context
        self.gbModel = gbModel
        self.titrationSites = titrationSites
        self.relaxation = relaxation

    @property
    def driver(self) -> NCMCDriver:
        """The protocol of the relaxation after an acceptance (one instantaneous segment and the
        relaxation)."""
        return self.relaxation.driver

    def run(self, proposal) -> Tuple[u.Quantity, None]:
        """
        Return the GB energy change of a proposal at the current coordinates of the explicit system.

        Parameters
        ----------
        proposal : Proposal
            The protonation-state change.

        Returns
        -------
        work : openmm.unit.Quantity
            ``E_GB(new) - E_GB(old)`` of the solute, in kJ/mol.
        cachedState : None
            There is nothing to restore after a rejection.
        """
        state = self.context.getState(getPositions=True)
        positions = state.getPositions(asNumpy=True)
        box = state.getPeriodicBoxVectors(asNumpy=True)
        before = [int(site.currentState) for site in self.titrationSites]
        changes = list(zip(proposal.sites, proposal.newStates))
        work = self.gbModel.switchEnergy(positions, box, before, changes)
        return work * u.kilojoule_per_mole, None

    def reject(self, cachedState) -> None:
        """
        Do nothing, because a rejected move has not changed the explicit system.

        The method :meth:`run` has moved no coordinates and changed no explicit charges. The next
        :meth:`run` sets the GB Context to the correct states again. The velocities stay as they
        are, because the move is instantaneous and there is no trajectory that would have to be
        reversed in time.
        """

    def accept(self, proposal, cachedState) -> None:
        """
        Apply an accepted move to the explicit system by switching the charges and relaxing the
        solvent.

        The relaxation is run by an :class:`~protonica.ncmc.NCMCMove`. It makes one instantaneous
        segment to the new state, followed by the relaxation steps with the freeze mask, at fixed
        volume. Its work is not part of the acceptance and is discarded. The Context then has the
        new state and the relaxed solvent.
        """
        _, cached = self.relaxation.run(proposal)
        try:
            self.relaxation.accept(proposal, cached)
        except BaseException:
            self.relaxation.abandon(cached)         # restore the solvent from before the relaxation
            raise

    def abandon(self, cachedState) -> None:
        """
        Clean up after an error or an interrupt that came before the move was decided.

        This move has nothing to restore, because :meth:`run` has moved no coordinates. If an
        accepted move is interrupted while :meth:`accept` applies it to the explicit system, the
        relaxation switch undoes it there. The caller sets the global parameters back to the old
        states.
        """
        self.relaxation.abandon(None)
