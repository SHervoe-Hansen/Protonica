"""
hybrid.py: The hybrid explicit/implicit-solvent titration move of discrete constant-pH MD, after
the scheme of Swails, York and Roitberg (J. Chem. Theory Comput. 2014, 10, 1341-1352) as
implemented in Amber.

Structural sampling stays in explicit solvent. A protonation move is decided in a Generalized
Born (GB) model of the solute alone: the waters and monatomic ions are stripped, the energy change
of the proposed charge swap is evaluated in GB, and the move is accepted or rejected
instantaneously on that energy. GB solvent responds to a new charge distribution at once, so no
switching protocol is needed and an attempt costs two GB energy evaluations of the solute. Only
an ACCEPTED move touches the explicit system: the new charges are switched in, and the solvent
is relaxed around them for a short stretch of dynamics with the solute held fixed, so the waters
reorganize before structural sampling resumes.

The move plugs into :class:`~protonica.titration.TitrationManager` beside the NCMC move and
shares its interface -- ``run(proposal) -> (work, cached)``, ``reject(cached)``,
``accept(proposal, cached)`` -- so the move set, the acceptance criterion, the bookkeeping and
the logging are the same for both engines; only what the "work" is changes. The post-acceptance
relaxation reuses the NCMC machinery unchanged: it is an instantaneous one-segment switch
followed by ``relaxationSteps`` of frozen-solute propagation, whose work is discarded.

This is the Amber scheme, and like it the move is a model rather than an exact sampler of the
explicit-solvent semi-grand ensemble: the protonation energetics come from GB while the
conformations come from explicit solvent, and the relaxation that follows an acceptance lies
outside the acceptance test. Its reference energies must therefore be calibrated under the same
hybrid protocol (see :func:`protonica.calibration.hybridChargingFreeEnergy`), never borrowed
from the explicit NCMC calibration.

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

# name -> (OpenMM force class, Amber igb). The classes are the ones OpenMM's own implicit/*.xml
# files use, and their getStandardParameters assigns each model's standard radii from the
# topology alone (element and bonded partner): mbondi for HCT, mbondi2 for OBC1/OBC2, bondi for
# GBn, mbondi3 for GBn2. That is what lets the constant-pH residues (AS4, GL4, HIP, ...) be
# parameterized without any per-residue table: the dummy protons are hydrogens bonded to their
# heavy atom like any other, and get the same radius Amber's tleap gives them.
GB_MODELS: Dict[str, Tuple[type, int]] = {
    "HCT": (customgbforces.GBSAHCTForce, 1),
    "OBC1": (customgbforces.GBSAOBC1Force, 2),
    "OBC2": (customgbforces.GBSAOBC2Force, 5),
    "GBn": (customgbforces.GBSAGBnForce, 7),
    "GBn2": (customgbforces.GBSAGBn2Force, 8),
}

# Residue and atom names whose intrinsic GB radius Amber's cpinutil.py resets for explicit-solvent
# constant pH (``change RADII :AS4,GL4,PRN@OD=,OE=,O1=,O2= 1.3`` after ``changeRadii mbondi2``): the
# carboxylate oxygens of the titratable carboxylic acids, whose two dummy protons each would
# otherwise inflate the effective Born radius.
CARBOXYLATE_RESIDUES = frozenset({"AS4", "GL4", "PRN"})
CARBOXYLATE_OXYGEN_PREFIXES = ("OD", "OE", "O1", "O2")

#: The force group of the nonbonded interactions in the System of the GB solute, so that they can be read separately.
NONBONDED_GROUP = 0
#: The force group of the GB energy in the System of the GB solute.
GB_GROUP = 1


def resolveGBModel(name: str) -> str:
    """
    Return the canonical spelling of a GB model name (case-insensitive).

    Parameters
    ----------
    name : str
        One of ``"HCT"``, ``"OBC1"``, ``"OBC2"``, ``"GBn"``, ``"GBn2"`` in any case.

    Returns
    -------
    str
        The key of ``GB_MODELS`` it names.

    Raises
    ------
    ValueError
        If the name is not a known GB model.
    """
    for key in GB_MODELS:
        if key.lower() == str(name).lower():
            return key
    raise ValueError(f"Unknown GB model {name!r}; expected one of {sorted(GB_MODELS)}.")


def debyeKappa(saltConcentration: float, solventDielectric: float,
               temperature: u.Quantity) -> float:
    """
    Debye screening parameter for the GB salt term, in 1/nm, as Amber's ``saltcon`` computes it.

    Uses the same expression as OpenMM's ``AmberPrmtopFile.createSystem``, which reproduces
    sander: ``kappa = 50.33355 sqrt(I / (eps T))`` per angstrom, scaled by 0.73 to account for
    ion exclusion.

    Parameters
    ----------
    saltConcentration : openmm.unit.Quantity or float
        Monovalent salt concentration; a bare number is in mol/L. Must be non-negative.
    solventDielectric : float
        Solvent dielectric constant.
    temperature : openmm.unit.Quantity or float
        Temperature; a bare number is in K.

    Returns
    -------
    float
        ``kappa`` in 1/nm (``0.0`` for no salt).
    """
    saltConcentration = inUnit(saltConcentration, "molar", "saltConcentration")
    if saltConcentration < 0.0:
        raise ValueError(f"saltConcentration must be >= 0, got {saltConcentration}.")
    if saltConcentration == 0.0:
        return 0.0
    kelvin = inUnit(temperature, "kelvin", "temperature")
    # 50.33355 sqrt(I/(eps T)) is in 1/angstrom; x 0.73 (ion exclusion) x 10 (-> 1/nm) = x 7.3.
    return 50.33355 * math.sqrt(saltConcentration / solventDielectric / kelvin) * 7.3


@dataclass(frozen=True)
class HybridGBEngine:
    """
    The hybrid explicit/implicit-solvent engine: how a titration move is decided in Generalized
    Born and carried into the explicit system, as :class:`~protonica.cphsimulation.CpHSimulation`
    takes it for ``engine=``. A legacy engine, kept working beside the NCMC engine
    (:class:`~protonica.ncmc.NCMCEngine`).

    Like that one it is a description: it holds no ``Context``, it can be given to several
    simulations, and it cannot be changed once it is built (``dataclasses.replace`` makes another
    from it).

    The defaults reproduce Amber's explicit-solvent constant-pH setup: ``igb=2`` (OBC1 with
    mbondi2 radii, the titratable carboxylate oxygens at 1.3 A as ``cpinutil.py -op`` writes them),
    ``saltcon=0.1``, ``intdiel=1``, ``extdiel=78.5``, no GB cutoff and no surface-area term (it
    depends on the radii alone, so it would cancel from every protonation energy anyway).

    Attributes
    ----------
    gbModel : str, default="OBC1"
        The GB model the protonation energies are evaluated in: ``"HCT"`` (igb=1), ``"OBC1"``
        (igb=2), ``"OBC2"`` (igb=5), ``"GBn"`` (igb=7) or ``"GBn2"`` (igb=8).
    saltConcentration : openmm.unit.Quantity or float, default=0.1 mol/L
        (Given as a quantity or a number in mol/L; the attribute holds the number, in mol/L.)
        Monovalent salt concentration of the GB Debye screening (Amber ``saltcon``), applied to
        the GB evaluation only. The default is the ionic strength of the reference pKa values
        (``protonica/data/pKa.json``) and of the shipped hybrid reference energies, which were
        calibrated at it; a table of reference energies that a simulation finds and that records
        another is refused.
        Explicit ions in the box are stripped from the GB solute along with the water.
    soluteDielectric : float, default=1.0
        Interior dielectric (Amber ``intdiel``). Every GB energy scales with it, and with the next,
        so the reference energies hold for one value of each: a table that a simulation finds and
        that records another is refused.
    solventDielectric : float, default=78.5
        Solvent dielectric (Amber ``extdiel``).
    relaxationSteps : int, default=200
        Steps of solvent relaxation after an ACCEPTED move, with the solute frozen (Amber
        ``ntrelax``), run by the NCMC propagator. ``0`` switches the charges without relaxing.
        Which atoms stay fixed is ``freeze``.
    carboxylateRadius : openmm.unit.Quantity, float or None, default=0.13 nm
        (Given as a quantity or a number in nm; the attribute holds the number, in nm.)
        Intrinsic GB radius of the carboxylate oxygens (atoms named ``OD*``, ``OE*``, ``O1*``,
        ``O2*``) of the titratable carboxylic acids (residues named AS4, GL4, PRN), replacing the
        model's standard radius, as Amber's ``cpinutil.py`` does for explicit-solvent constant pH:
        each such oxygen carries two dummy protons, which would otherwise inflate its effective
        Born radius. ``None`` keeps the standard radius (mbondi2 for OBC: 1.5 A). Only those
        residues change, so the reference energies of the other model compounds do not depend
        on it; a reference-energy file recording another value is refused.
    relaxationThermostat : bool, default=True
        Relax under the structural-MD integrator's Langevin thermostat (same temperature and
        friction, LFMiddle, mobile atoms only), as Amber relaxes under its own. ``False`` relaxes
        by constant-energy velocity Verlet, the NCMC propagator's own dynamics. Takes effect for a
        compound integrator from :func:`~protonica.integrator.createCpHMDIntegrator`, which
        :class:`~protonica.cphsimulation.CpHSimulation` rebuilds; a caller's own propagator is
        used as it is.
    platform : openmm.Platform, optional
        Platform of the GB solute Context. Defaults to the simulation Context's own platform: a
        second, small Context on the same device and at the same precision (see
        :func:`defaultGBPlatform`).
    platformProperties : dict, optional
        Properties for that platform (e.g. ``{"Threads": "4"}`` on CPU), given together with it. A GPU
        that is named here computes in mixed precision unless they name another.
    freeze : {"solute", "titratable", None}, default="solute"
        What is held fixed while the solvent relaxes after an accepted move (see
        :func:`~protonica.integrator.selectFrozenAtoms`), under the name the NCMC engine has for
        what it holds fixed during a switch: every atom that is not water, the titratable residues
        alone, or nothing. (Amber holds the solute and lets the ions move with the water.)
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
                f"Unknown freeze selection {self.freeze!r}; expected 'solute', 'titratable', or None.")
        # The engine is frozen, so what is checked here cannot be made invalid afterwards; the
        # values are put in place once, as they were given.
        put = object.__setattr__
        put(self, "gbModel", resolveGBModel(self.gbModel))
        # Quantities or bare numbers at the door (mol/L, nm); the fields hold plain numbers.
        put(self, "saltConcentration", inUnit(self.saltConcentration, "molar", "saltConcentration"))
        put(self, "carboxylateRadius", inUnit(self.carboxylateRadius, "nanometer", "carboxylateRadius",
                                              optional=True))
        put(self, "relaxationSteps", checkedCount(self.relaxationSteps, "relaxationSteps"))
        # A truthy "no" would relax under the thermostat it was meant to switch off.
        if not isinstance(self.relaxationThermostat, (bool, np.bool_)):
            raise TypeError(f"relaxationThermostat is True or False, not {self.relaxationThermostat!r}.")
        put(self, "relaxationThermostat", bool(self.relaxationThermostat))
        # A copy: the caller's dictionary changing afterwards does not change the engine.
        if self.platformProperties is not None:
            put(self, "platformProperties", dict(self.platformProperties))
        if self.saltConcentration < 0.0:
            raise ValueError(
                f"saltConcentration must be >= 0, got {self.saltConcentration}.")
        if self.carboxylateRadius is not None and not 0.05 < self.carboxylateRadius < 0.3:
            raise ValueError(
                f"carboxylateRadius is in nm (Amber's 1.3 A is 0.13); got "
                f"{self.carboxylateRadius}.")
        # Plain numbers too, whatever kind of number was given: a table of reference energies
        # records both, and is written as JSON.
        put(self, "soluteDielectric", checkedNumber(self.soluteDielectric, "soluteDielectric"))
        put(self, "solventDielectric", checkedNumber(self.solventDielectric, "solventDielectric"))
        if self.soluteDielectric <= 0.0 or self.solventDielectric <= 0.0:
            raise ValueError("soluteDielectric and solventDielectric must be positive.")

    @property
    def referenceModel(self) -> str:
        """
        The model of the reference energies that belong to these settings, e.g. ``"hybrid_obc1"``.

        The reference energies of a hybrid run are GB charging free energies, so they are
        specific to the GB model. It is the name of the bundled table a simulation finds for
        itself, next to the explicit calibrations:
        ``protonica/data/reference_energies/<force field>_<water>/<referenceModel>.json``.
        """
        return f"hybrid_{self.gbModel.lower()}"

    def relaxationDriver(self) -> NCMCDriver:
        """
        The NCMC protocol that carries out an accepted move: one instantaneous segment followed by
        ``relaxationSteps`` of propagation (with the freeze mask), whose work is discarded.
        """
        # Perturb-first by construction: the move is the instantaneous jump and the relaxation
        # follows it, so there is nothing to make time-symmetric (the work is discarded).
        return NCMCDriver(
            propagationKernel=PropagationKernel(stepsPerSegment=int(self.relaxationSteps),
                                                 segmentOrder=SEGMENT_ORDER_PERTURB_FIRST),
            numSegments=1,
        )


def defaultGBPlatform(context: mm.Context) -> Tuple[mm.Platform, Dict[str, str]]:
    """
    The platform and properties the GB solute Context defaults to: those of the simulation.

    A GPU simulation gets its GB Context on the same device and at the same precision; the GB
    evaluation is all-pairs over the solute, which is where a GPU pays. The properties copied are
    the ones that pick the device and the precision, where the platform defines them.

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
    The atoms kept in the GB solute: everything except water and monatomic ions.

    This is the stripping Amber performs before the GB evaluation. A residue is water if its
    name is in :data:`protonica.integrator.WATER_RESIDUE_NAMES` (which also takes any virtual
    site of a four-point water with it), and a monatomic ion if it is a single atom with no
    bonds. Everything else -- the protein, ligands, polyatomic ions -- stays.

    Parameters
    ----------
    topology : openmm.app.Topology
        The explicit-solvent topology.

    Returns
    -------
    list of int
        The kept atom indices, in ascending order.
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
    Wrap displacement vectors by the vectors of an OpenMM (reduced-form) box, one after another.

    This is what OpenMM's own kernels do. It gives the shortest image of a displacement that is short
    beside the box, such as a bond. In a box that is not rectangular it can miss the shortest image of
    a longer one, from a third of the box length on: that is what :func:`_nearestImage` is for.
    """
    a, b, c = box
    delta = delta - np.outer(np.round(delta[:, 2] / c[2]), c)
    delta = delta - np.outer(np.round(delta[:, 1] / b[1]), b)
    delta = delta - np.outer(np.round(delta[:, 0] / a[0]), a)
    return delta


# The cells around one cell of the lattice, itself included, in box vectors.
_CELLS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=float)


def _nearestImage(delta: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The shortest periodic image of each displacement vector, however long it is, in a box that is not very flat."""
    images = _minimumImage(delta, box)[:, None, :] + _CELLS @ box
    return images[np.arange(len(images)), np.argmin((images ** 2).sum(axis=2), axis=1)]


#: Between two molecules no more distances than this are looked at.
_DISTANCES = 22_500


def _closestApproach(one: np.ndarray, other: np.ndarray, box: np.ndarray) -> Tuple[float, np.ndarray]:
    """
    How near two molecules come, over the periodic images of the ``other``, and the shift to the image that does.

    Of large molecules only every second, third, ... atom is compared, of the larger one first.
    A distance that is short beside the box is the shortest. (Of longer ones :func:`_minimumImage` can miss that.)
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
    """A short key of the contents of arrays."""
    return hashlib.blake2b(b"".join(np.ascontiguousarray(array).tobytes() for array in arrays), digest_size=16).digest()


class _SoluteImager:
    """
    Reassemble a solute that periodic wrapping may have split, before it leaves the box for GB.

    Each molecule (a connected component of the bond graph) is made whole by walking its bonds
    breadth-first from a root and placing every atom at the minimum image of its parent. The
    molecules are then gathered, starting from the largest: the one whose atoms come closest to a
    molecule already in place goes beside it, at that periodic image, then the next, until all are
    placed. (Centroids do not tell: that of a ligand can be nearer to the image of another chain
    than to the chain that it is bound to.)

    That restores a complex (chains in contact, however many in a row, and bound ligands) in a box
    that leaves water around it. Molecules that do not stay together have no unique non-periodic
    image; such a solute should not be sent to a non-periodic GB model at all.
    """

    def __init__(self, n_atoms: int, bonds: Sequence[Tuple[int, int]]) -> None:
        adjacency: List[List[int]] = [[] for _ in range(n_atoms)]
        for i, j in bonds:
            adjacency[i].append(j)
            adjacency[j].append(i)

        seen = np.zeros(n_atoms, dtype=bool)
        molecules: List[np.ndarray] = []
        # Level-by-level (child, parent) pairs across all molecules: every atom of one level has
        # its parent placed in an earlier level, so a level is placed in one vectorized step.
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
        """Move each molecule, whole, to its image beside the placed one that it comes closest to (in place)."""
        centers = np.array([x[molecule].mean(axis=0) for molecule in self._molecules])
        radii = np.array([np.linalg.norm(x[molecule] - center, axis=1).max()
                          for molecule, center in zip(self._molecules, centers)])
        # Pairs of a placed and a waiting molecule, the closest first. A pair comes in with the distance between
        # the spheres around the two, which their atoms do not come below, and is looked at only if it gets to
        # the top. It goes back with the distance of the atoms and the shift to the image that has it.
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
    The solute of an explicit-solvent system, stripped of its solvent, in a GB model.

    Built once from the explicit ``System`` and its titration sites, so the charges, Lennard-Jones
    parameters and 1-4 exceptions are exactly those of the explicit simulation; only the
    solvent is replaced, by the chosen GB model with no cutoff and no periodicity. Bonded terms
    are left out: they do not depend on the protonation state, so they would cancel from every
    energy difference this model exists to compute.

    Protonation states are delivered the same two ways they are in the explicit system. The
    ``NonbondedForce`` carries its own :class:`~protonica.offsets.ProtonationLambdas`, registered
    on a copy of the sites whose atom and exception indices are remapped to the solute, so a state
    change there is a handful of ``Context.setParameter`` calls. The GB force keeps its own copy of
    every charge, which offsets cannot reach, so the changed charges are written into it and
    pushed with ``updateParametersInContext`` -- cheap for a solute-only force.

    Parameters
    ----------
    system : openmm.System
        The explicit-solvent system. Its ``NonbondedForce`` supplies the solute's parameters; if
        :class:`~protonica.cphsimulation.CpHSimulation` has already registered parameter offsets
        on it, only the base parameters are read and the titratable atoms are rewritten from the
        sites' state data.
    topology : openmm.app.Topology
        The explicit-solvent topology (for the solvent stripping, the bond graph and the GB
        radii).
    titrationSites : sequence of TitrationSite
        The sites, bound to ``topology`` (atom indices set, and 1-4 exceptions bound when the
        system has any). Every site atom must be in the solute.
    options : HybridGBEngine, optional
        GB model, dielectrics and salt; defaults to :class:`HybridGBEngine`.
    temperature : openmm.unit.Quantity, default=298.15 K
        Temperature of the Debye screening (unused without salt).
    platform : openmm.Platform, optional
        Platform of the GB Context; defaults to ``options.platform``, then CPU, then Reference.
    platformProperties : dict, optional
        Properties for that platform; defaults to ``options.platformProperties``.

    Raises
    ------
    ValueError
        If the system has no ``NonbondedForce``, if a titration site's atom is not in the solute,
        or if the solute contains a virtual site.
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
            raise ValueError("The system has no NonbondedForce to take the solute parameters from.")
        # The move is decided on the solute's nonbonded energy alone. Protonation states whose
        # bonded or CMAP terms also change (protonica.stateterms) carry those terms in other forces
        # that read the lambda globals; this model would ignore them and accept moves wrongly.
        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce) or not hasattr(force, "getNumGlobalParameters"):
                continue                        # the offsets' own globals live on NonbondedForces
            names = [force.getGlobalParameterName(i) for i in range(force.getNumGlobalParameters())]
            if any(name.startswith(GLOBAL_PREFIX) for name in names):
                raise NotImplementedError(
                    "The hybrid engine decides its moves on the solute's nonbonded energy, but "
                    f"{force.getName() or type(force).__name__} carries state-dependent terms of "
                    "the protonation states; states that switch bonded terms (protonica.stateterms) are not "
                    "supported by the hybrid engine.")
        for site in self.titrationSites:
            for atom_index in {a.index for s in site.protonationStates for a in s.atoms
                               if a.index is not None}:
                lj = {(a.nonbondedParams.sigma, a.nonbondedParams.epsilon)
                      for s in site.protonationStates for a in s.atoms if a.index == atom_index}
                if len(lj) > 1:
                    raise NotImplementedError(
                        f"The site {site.label} changes Lennard-Jones "
                        "parameters between its states; the hybrid engine supports charge-only "
                        "protonation states.")

        self.soluteAtoms = np.asarray(selectGBSoluteAtoms(topology), dtype=int)
        local = {int(atom): k for k, atom in enumerate(self.soluteAtoms)}
        for siteIndex, site in enumerate(self.titrationSites):
            for state in site.protonationStates:
                for atom in state.atoms:
                    if atom.index not in local:
                        raise ValueError(
                            f"Atom {atom.name!r} (index {atom.index}) of titration site {siteIndex} "
                            f"({site.residueName}) is not in the GB solute; a titratable residue "
                            f"cannot be named as water or be a lone ion.")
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
            raise RuntimeError("Stripping the solvent reordered the solute atoms.")  # Modeller keeps order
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

        # The sites again, with every index remapped into the solute, so a ProtonationLambdas of
        # their own drives this force exactly as the explicit one drives the explicit force.
        self._sites = [replace(site, protonationStates=[
            replace(state,
                    atoms=[replace(atom, index=local[atom.index]) for atom in state.atoms],
                    exceptions=[replace(one, exceptionIndex=exception_map[one.exceptionIndex], particle1=local[one.particle1],
                                        particle2=local[one.particle2]) for one in state.exceptions])
            for state in site.protonationStates]) for site in self.titrationSites]
        self._lambdas = ProtonationLambdas(self._sites)
        self._lambdas.register(nonbonded)
        gb_system.addForce(nonbonded)

        # Effective charges of every solute atom in each site's current state: the base charges
        # the register call left in the force, overwritten on the site atoms by their state.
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
            # Radius first for every Amber GB model; the rest (screening, GBn2's alpha/beta/gamma)
            # are per element and stay. addParticle derives the offset and scaled radii from it.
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
        integrator = mm.VerletIntegrator(1.0 * u.femtoseconds)   # never stepped
        self.context = mm.Context(gb_system, integrator, *inMixedPrecision(platform, properties))
        self._lambdas.setStateVector(self.context, self._states)

        # Energies of the current positions, keyed by state vector; cleared whenever the solute
        # moves. Within a sweep the solute stands still while the moves are evaluated (and, with
        # a frozen solute, through the relaxation after an acceptance too), so each attempt's
        # starting energy is usually the previous attempt's starting or final one.
        self._given_key: Optional[bytes] = None              # of the coordinates and the box, as they were given
        self._positions_key: Optional[bytes] = None          # of the solute that was made of them
        self._energy_cache: Dict[Tuple[int, ...], float] = {}

    # ------------------------------------------------------------------ state

    @property
    def states(self) -> List[int]:
        """The protonation-state vector the GB Context currently holds."""
        return list(self._states)

    def setStates(self, stateVector: Sequence[int]) -> None:
        """
        Put the GB Context in the given protonation states, writing only the sites that change.

        Parameters
        ----------
        stateVector : sequence of int
            One state index per site, in site order.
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
            self._states[siteIndex] = -1                        # (until the Context has it: that can be interrupted)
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
        Load the solute's coordinates from a full explicit-solvent position array.

        Parameters
        ----------
        positions : array-like or openmm.unit.Quantity
            Positions of every atom of the explicit system (nm if unitless), shape ``(N, 3)``.
        box : array-like or openmm.unit.Quantity, optional
            The periodic box vectors (nm if unitless). When the explicit system is periodic, the
            solute is reassembled across the box boundary before it is loaded; without a box it
            is loaded as it is.
        """
        if isinstance(positions, u.Quantity):
            positions = positions.value_in_unit(u.nanometer)
        x = np.asarray(positions, dtype=float)[self.soluteAtoms]
        if isinstance(box, u.Quantity):
            box = box.value_in_unit(u.nanometer)
        box = np.zeros((3, 3)) if box is None or not self.periodic else np.asarray(box, dtype=float).reshape(3, 3)
        # (The attempts of a sweep all come with the same coordinates, and a complex takes a while to put together.)
        given = _digest(x, box)
        if given == self._given_key:
            return
        self._given_key = None                                  # (until they are loaded: that can be interrupted)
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
        Potential energy of the solute at the loaded positions and states, in kJ/mol.

        Parameters
        ----------
        groups : set of int, optional
            Force groups to include (:data:`NONBONDED_GROUP`, :data:`GB_GROUP`); all by default.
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
        GB energy change of a protonation move at fixed coordinates, in kJ/mol.

        Parameters
        ----------
        positions, box
            The explicit system's coordinates and box (see :meth:`setPositions`).
        stateVector : sequence of int
            The protonation state of every site before the move.
        changes : sequence of (int, int)
            ``(siteIndex, new_state)`` for every site the move changes.

        Returns
        -------
        float
            ``E_GB(after) - E_GB(before)``. The GB Context is left in the ``after`` states; the
            next call puts it back wherever its ``stateVector`` says.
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
    Execute a protonation-state proposal by the hybrid explicit/implicit-solvent scheme.

    Drop-in for :class:`~protonica.ncmc.NCMCMove` in
    :class:`~protonica.titration.TitrationManager`: :meth:`run` returns the "work" the acceptance
    criterion consumes -- here the instantaneous GB energy change of the solute -- and leaves the
    explicit Context untouched, :meth:`reject` therefore has nothing to undo (no coordinates
    moved and no momenta need flipping), and :meth:`accept` carries the accepted move into the
    explicit system: the charges switch and the solvent relaxes around the fixed solute.

    Parameters
    ----------
    context : openmm.Context
        The explicit-solvent Context.
    gbModel : GBSoluteModel
        The GB solute the energies are evaluated in.
    titrationSites : sequence of TitrationSite
        The sites whose ``currentState`` is the state before each move.
    relaxation : NCMCMove
        The move that switches the explicit charges and relaxes the solvent, built with
        :meth:`HybridGBEngine.relaxationDriver`. Its work is discarded.
    """

    def __init__(self, context: mm.Context, gbModel: GBSoluteModel,
                 titrationSites: Sequence[Any], relaxation: NCMCMove) -> None:
        self.context = context
        self.gbModel = gbModel
        self.titrationSites = titrationSites
        self.relaxation = relaxation

    @property
    def driver(self) -> NCMCDriver:
        """The post-acceptance relaxation protocol (one instantaneous segment + relaxation)."""
        return self.relaxation.driver

    def run(self, proposal) -> Tuple[u.Quantity, None]:
        """
        GB energy change of a proposal, evaluated at the current explicit-solvent coordinates.

        Parameters
        ----------
        proposal : Proposal
            The protonation-state change.

        Returns
        -------
        work : openmm.unit.Quantity
            ``E_GB(new) - E_GB(old)`` of the solute, in kJ/mol.
        cachedState : None
            Nothing to restore on rejection.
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
        Nothing to undo: :meth:`run` moved no coordinates and changed no explicit charges, and the
        GB Context is resynchronized lazily by the next :meth:`run`. Velocities are kept as they
        are -- the move is instantaneous, so there is no trajectory to time-reverse.
        """

    def accept(self, proposal, cachedState) -> None:
        """
        Carry an accepted move into the explicit system: switch the charges, then relax the solvent.

        Runs the relaxation :class:`~protonica.ncmc.NCMCMove`: one instantaneous segment to the new
        state followed by the relaxation steps with the freeze mask in force, at fixed volume. Its
        work is not part of the acceptance and is discarded; the Context is left in the new state
        with the relaxed solvent.
        """
        _, cached = self.relaxation.run(proposal)
        try:
            self.relaxation.accept(proposal, cached)
        except BaseException:
            self.relaxation.abandon(cached)         # the solvent as it was before the relaxation
            raise

    def abandon(self, cachedState) -> None:
        """
        Nothing of this move's to put back when an error or an interrupt arrives before its
        decision: :meth:`run` moved no coordinates. An accepted move that is interrupted while
        :meth:`accept` carries it into the explicit system is undone there, by the relaxation switch,
        and the caller puts the globals back on the old states.
        """
        self.relaxation.abandon(None)
