"""
How much of a box is water, and what that does to the pKa: :func:`boxOffset`.
"""
import math
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Tuple

from openmm import unit as u

from .._quantities import inUnit
from ..integrator import WATER_RESIDUE_NAMES
from ..referenceenergies import WATER_DENSITIES, WATER_POTENTIALS, _methodWithoutLatticeSum, waterModelOf
from ._charging import _isHybrid
from ._windows import fixedVolumeOf

if TYPE_CHECKING:  # avoid a runtime import cycle; only for type hints
    from ..cphsimulation import CpHSimulation


_GAS_CONSTANT = 8.31446261815324e-3                      # kJ/mol/K

#: Up to this share of the mass of a box may be molecules whose own part in the potential is not known.
_OTHERS = 0.01

#: The volume that a gram takes up in water, in cm^3: of proteins (and, for want of a better number, of the few other
#: molecules there may be), of nucleic acids, and of single ions.
_PROTEIN, _NUCLEIC, _ION = 0.73, 0.55, 0.30

#: By what share the volume of water grows with each kelvin, and by how much the water models differ in that: OPC grows by
#: 3e-4, TIP3P by 9e-4.
_EXPANSION, _EXPANSIONS_DIFFER = 6e-4, 3e-4

#: The mean volume of a box at 1 bar is that of its contents, to better than 2 % at room temperature. (As addSolvent packs it, a box
#: of lysozyme with 1 nm of padding is 9 % larger, and a larger one less so. What passes unrelaxed is worth up to 0.3 pH units.)
_LIKE_1_BAR = 0.02

#: From moment to moment the volume fluctuates with a variance of kT times the compressibility times the volume: for water, this
#: many nm^3 times the volume.
_FLUCTUATION = 0.0024


class _Box(NamedTuple):
    """
    What the offset of a box comes from: its water molecules, how many for each nm^3 the boxes of the calibration held, and by how much
    each raises the potential (kJ/mol nm^3).
    """
    waters: int
    density: float
    potential: float

    def offset(self, volume: float, temperature: float) -> float:
        """By how many pH units a run comes out too high at this volume (nm^3) and temperature (K)."""
        return (self.potential * (self.density - self.waters / volume)
                / (_GAS_CONSTANT * temperature * math.log(10.0)))


class _Contents(NamedTuple):
    """
    What a box holds: the number of its waters, the volume (nm^3) that all else takes up in water, and the share of its mass that is
    neither water, single ions, protein nor nucleic acid.
    """
    waters: int
    volume: float
    others: float


#: The residues that end a chain without being amino acids.
_CAPS = frozenset({"ACE", "NME", "NMA", "NHE", "NH2"})


def _contentsOf(topology: Any) -> _Contents:
    """Read off a topology what its box holds."""
    waters, volume, others, total = 0, 0.0, 0.0, 0.0
    for residue in topology.residues():
        atoms = list(residue.atoms())
        mass = sum(atom.element.mass.value_in_unit(u.dalton) for atom in atoms if atom.element is not None)
        names = {atom.name for atom in atoms}
        total += mass
        if residue.name in WATER_RESIDUE_NAMES:
            waters += 1
        elif len(atoms) == 1:
            volume += _ION * mass / 602.214
        elif "C4'" in names:                                                         # (a nucleotide)
            volume += _NUCLEIC * mass / 602.214
        else:
            volume += _PROTEIN * mass / 602.214
            others += 0.0 if residue.name in _CAPS or names >= {"N", "CA", "C"} else mass
    return _Contents(waters, volume, others / total if total else 0.0)


def _boxOfRun(simulation: "CpHSimulation") -> Tuple[Optional[_Box], str]:
    """:func:`_boxOf` for a run that begins now. A barostat lets the box relax, and one that has none is judged as it is."""
    volume = fixedVolumeOf(simulation)
    return _boxOf(simulation) if volume is None else _boxOf(simulation, volume, ofOneMoment=True)


def _boxOf(simulation: "CpHSimulation", volume: Optional[float] = None, ofOneMoment: bool = False,
           compound: bool = False) -> Tuple[Optional[_Box], str]:
    """
    What the offset of a simulation's box comes from. Or ``None``, and why it is not known.

    A ``volume`` (nm^3) that is given has to be the one at 1 bar: the mean of a run, or ``ofOneMoment`` of it. What a model
    ``compound`` is made of does not matter, since the boxes of the calibration held it as well.
    """
    topology, system = simulation.topology, simulation.system
    if _isHybrid(simulation):
        return _Box(0, 0.0, 0.0), ""                                    # (its energies do not come from the box)
    if topology is None:
        return None, "it has no topology, so its water is not known"
    density = simulation.getReferenceEnergies().waterDensity
    if density is None:
        return None, ("its reference energies do not say how much water the boxes of their calibration held "
                      "(ReferenceEnergies(waterDensity=))")
    method = _methodWithoutLatticeSum(system)
    if method is not None:
        return None, f"its electrostatics are no lattice sum ({method}), and the reference energies are for one"
    water, found = waterModelOf(topology, system)
    if water is None:
        return None, f"its water model is not known ({found})"
    contents = _contentsOf(topology)
    if contents.others > _OTHERS and not compound:
        return None, (f"{100 * contents.others:.0f} % of its mass is neither water, ions, protein nor nucleic acid, and the part of "
                      f"such molecules in the potential is not known (a membrane, a cosolvent)")
    if volume is not None:
        unlike = _unlike1Bar(contents, water, volume, simulation.temperature, ofOneMoment)
        if unlike:
            return None, (f"{unlike}. The offset is that of "
                          f"water that is missing, and not of water that is thin, as in a box that addSolvent has just packed: let the "
                          f"box relax at constant pressure"
                          + (", or give the mean volume of a run in which it did (volume=)" if ofOneMoment else ""))
    return _Box(contents.waters, density, WATER_POTENTIALS[water]), ""


def _unlike1Bar(contents: _Contents, water: str, volume: float, temperature: float, ofOneMoment: bool) -> str:
    """What is to be said of a volume (nm^3) that is not the one which the contents of the box have at 1 bar, and nothing of one that is."""
    warmer = temperature - 298.15
    expected = contents.waters / WATER_DENSITIES[water] * (1.0 + _EXPANSION * warmer) + contents.volume
    allowed = _LIKE_1_BAR + _EXPANSIONS_DIFFER * abs(warmer)
    if ofOneMoment:                                         # (three standard deviations of it, beside what the mean may be off)
        allowed = math.hypot(allowed, 3.0 * math.sqrt(_FLUCTUATION / expected))
    if abs(volume / expected - 1.0) <= allowed:
        return ""
    return f"at 1 bar its contents take up about {expected:.4g} nm^3, and not {volume:.4g} nm^3"


def _packedLoosely(simulation: "CpHSimulation") -> str:
    """What is to be said of a box that stays at another volume than the one at 1 bar. Nothing where that is not known, or with a barostat at work."""
    volume = fixedVolumeOf(simulation)
    if volume is None or simulation.topology is None:
        return ""
    (water, _), contents = waterModelOf(simulation.topology, simulation.system), _contentsOf(simulation.topology)
    # (The volume of a membrane or a cosolvent is not known to better than a tenth.)
    return "" if water is None or contents.others > _OTHERS else _unlike1Bar(contents, water, volume, simulation.temperature, True)


def boxOffset(simulation: "CpHSimulation", volume: Any = None) -> float:
    """
    By how many pH units every pKa of a simulation comes out too high, for the water that its box lacks.

    Under a lattice sum the electrostatic potential depends on how much of the box is water. The reference energies come
    from small boxes that are almost all water. A protein takes the place of many water molecules, so in its box every
    proton costs more to remove, by the same amount for each site: the run that is given pH 7 shows the protein as it
    is at 7 less this offset. "Net-charge treatment" in the guide has the formula and its limits.

    :class:`~protonica.analysis.TitrationCurves` takes the offset off by itself: a
    :class:`~protonica.reporters.ProtonationReporter` records it with every record. This function is for choosing the pH of a
    run (add the offset to it), and for the logs of a run that recorded none (``TitrationCurves.fromLogs(..., boxOffset=)``).

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation, with its positions set, in a box that has relaxed at constant pressure.
    volume : openmm.unit.Quantity or float, optional
        The volume of the box: its mean over the run, at constant pressure (a bare number is in nm^3). Left out, it is the
        volume at this moment, which fluctuates: by some tenths of a percent in the box of a protein, worth some hundredths of a pH unit,
        and by 1.3 % in that of a compound, worth 0.16.

    Returns
    -------
    float
        The offset in pH units. It is below zero where the box holds more water than those of the calibration, as a small
        compound with much water around it does, and 0 with the hybrid engine, whose energies do not come from the box.

    Raises
    ------
    ValueError
        If the offset is not known. The message says why: reference energies that do not record the water density of
        their calibration (:attr:`~protonica.referenceenergies.ReferenceEnergies.waterDensity`), electrostatics that are no
        lattice sum, a water model that is none of :data:`~protonica.referenceenergies.WATER_POTENTIALS`, a membrane or a
        cosolvent (more than 1 % of the mass of the box), or a volume that is not the one at 1 bar, as that of a box that
        ``addSolvent`` has just packed.
    """
    ofOneMoment = volume is None
    if volume is None:
        volume = simulation.context.getState().getPeriodicBoxVolume()
    volume = inUnit(volume, "nanometer**3", "volume")
    box, reason = _boxOf(simulation, volume, ofOneMoment)
    if box is None:
        raise ValueError(f"The offset of this simulation's box is not known: {reason}.")
    return box.offset(volume, simulation.temperature)
