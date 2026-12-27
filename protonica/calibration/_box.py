"""
Calculate the shift of the pKa values that is caused by the amount of water in the box
(:func:`boxOffset`).
"""
import math
from typing import TYPE_CHECKING, Any, NamedTuple, Optional, Tuple

from openmm import unit as u

from .._quantities import inUnit
from ..integrator import WATER_RESIDUE_NAMES
from ..referenceenergies import WATER_DENSITIES, WATER_POTENTIALS, _methodWithoutLatticeSum, waterModelOf
from ._charging import _isHybrid
from ._windows import fixedVolumeOf

if TYPE_CHECKING:  # only for type hints, because a runtime import would be circular
    from ..cphsimulation import CpHSimulation


_GAS_CONSTANT = 8.31446261815324e-3                      # kJ/mol/K

#: The largest fraction of the mass of a box that may consist of molecules whose contribution to the
#: potential is not known.
_OTHERS = 0.01

#: The volume that one gram takes up in water, in cm^3, for proteins, nucleic acids and single ions.
#: The value for proteins is also used for the few other molecules in a box, because there is no
#: better one.
_PROTEIN, _NUCLEIC, _ION = 0.73, 0.55, 0.30

#: The relative increase of the volume of water per kelvin, and how much the water models differ in
#: it. The increase is 3e-4 for OPC and 9e-4 for TIP3P.
_EXPANSION, _EXPANSIONS_DIFFER = 6e-4, 3e-4

#: At 1 bar and room temperature, the mean volume of a box agrees with that of its contents to
#: better than 2 %. After addSolvent, a box of lysozyme with 1 nm of padding is 9 % larger. For a
#: larger box the difference is smaller. A box that is not relaxed but still passes this test can
#: shift the result by up to 0.3 pH units.
_LIKE_1_BAR = 0.02

#: The volume fluctuates with a variance of kT times the compressibility times the volume. For
#: water, the variance is this number (in nm^3) times the volume.
_FLUCTUATION = 0.0024


class _Box(NamedTuple):
    """
    The values from which the offset of a box is calculated.

    * ``waters`` is the number of water molecules in the box.
    * ``density`` is the number of water molecules per nm^3 in the boxes of the calibration.
    * ``potential`` is the amount by which each water molecule raises the potential (kJ/mol nm^3).
    """
    waters: int
    density: float
    potential: float

    def offset(self, volume: float, temperature: float) -> float:
        """Return the number of pH units by which the pKa values of a run are too high at this
        volume (nm^3) and temperature (K)."""
        return (self.potential * (self.density - self.waters / volume)
                / (_GAS_CONSTANT * temperature * math.log(10.0)))


class _Contents(NamedTuple):
    """
    The contents of a box.

    * ``waters`` is the number of water molecules.
    * ``volume`` is the volume (nm^3) that everything else takes up in water.
    * ``others`` is the fraction of the mass that is neither water, single ions, protein nor nucleic
      acid.
    """
    waters: int
    volume: float
    others: float


#: The residues at the end of a chain that are not amino acids.
_CAPS = frozenset({"ACE", "NME", "NMA", "NHE", "NH2"})


def _contentsOf(topology: Any) -> _Contents:
    """Determine the contents of a box from its topology."""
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
        elif "C4'" in names:                                                         # a nucleotide
            volume += _NUCLEIC * mass / 602.214
        else:
            volume += _PROTEIN * mass / 602.214
            others += 0.0 if residue.name in _CAPS or names >= {"N", "CA", "C"} else mass
    return _Contents(waters, volume, others / total if total else 0.0)


def _boxOfRun(simulation: "CpHSimulation") -> Tuple[Optional[_Box], str]:
    """Return the result of :func:`_boxOf` for a run that starts now. A barostat lets the box relax,
    so its volume is not checked. Without a barostat, the current volume is checked."""
    volume = fixedVolumeOf(simulation)
    return _boxOf(simulation) if volume is None else _boxOf(simulation, volume, ofOneMoment=True)


def _boxOf(simulation: "CpHSimulation", volume: Optional[float] = None, ofOneMoment: bool = False,
           compound: bool = False) -> Tuple[Optional[_Box], str]:
    """
    Return the values from which the offset of the box of a simulation is calculated. If the offset
    is not known, return ``None`` and the reason.

    If a ``volume`` (nm^3) is given, it has to be the volume at 1 bar. This is the mean of a run or,
    with ``ofOneMoment``, the volume at one moment of the run. With ``compound``, the simulation is
    that of a model compound. The composition of the compound does not matter, because the boxes of
    the calibration also contained it.
    """
    topology, system = simulation.topology, simulation.system
    if _isHybrid(simulation):
        return _Box(0, 0.0, 0.0), ""                                    # the energies of the hybrid engine do not come from the box
    if topology is None:
        return None, "it has no topology, so its water is not known"
    density = simulation.getReferenceEnergies().waterDensity
    if density is None:
        return None, ("its reference energies do not contain the water density of their calibration boxes "
                      "(ReferenceEnergies(waterDensity=))")
    method = _methodWithoutLatticeSum(system)
    if method is not None:
        return None, (f"its electrostatics are not a lattice sum ({method}), but the reference energies are only "
                      "valid for one")
    water, found = waterModelOf(topology, system)
    if water is None:
        return None, f"its water model is not known ({found})"
    contents = _contentsOf(topology)
    if contents.others > _OTHERS and not compound:
        return None, (f"{100 * contents.others:.0f} % of its mass is not water, ions, protein or nucleic acid, "
                      "but for example a membrane or a cosolvent. The contribution of such molecules to the "
                      "potential is not known")
    if volume is not None:
        unlike = _unlike1Bar(contents, water, volume, simulation.temperature, ofOneMoment)
        if unlike:
            return None, (f"{unlike}. The offset describes a box in which the solute replaces water, and not one "
                          "with a low density, as directly after addSolvent. Relax the box at constant pressure"
                          + (", or give the mean volume of a run that did this (volume=)" if ofOneMoment else ""))
    return _Box(contents.waters, density, WATER_POTENTIALS[water]), ""


def _unlike1Bar(contents: _Contents, water: str, volume: float, temperature: float, ofOneMoment: bool) -> str:
    """Compare a volume (nm^3) with the one that the contents of the box have at 1 bar. The result
    is a description of the difference, or an empty string if the two volumes agree."""
    warmer = temperature - 298.15
    expected = contents.waters / WATER_DENSITIES[water] * (1.0 + _EXPANSION * warmer) + contents.volume
    allowed = _LIKE_1_BAR + _EXPANSIONS_DIFFER * abs(warmer)
    if ofOneMoment:                                         # the tolerance of the mean, combined with three standard deviations of the fluctuation
        allowed = math.hypot(allowed, 3.0 * math.sqrt(_FLUCTUATION / expected))
    if abs(volume / expected - 1.0) <= allowed:
        return ""
    return (f"the contents of the box have a volume of about {expected:.4g} nm^3 at 1 bar, but the box has "
            f"{volume:.4g} nm^3")


def _packedLoosely(simulation: "CpHSimulation") -> str:
    """Describe the difference if the volume of a box stays different from the one at 1 bar. The
    result is an empty string if the difference is not known, or if a barostat is active."""
    volume = fixedVolumeOf(simulation)
    if volume is None or simulation.topology is None:
        return ""
    (water, _), contents = waterModelOf(simulation.topology, simulation.system), _contentsOf(simulation.topology)
    # The volume of a membrane or a cosolvent is not known to better than a tenth, so it is not
    # compared.
    return "" if water is None or contents.others > _OTHERS else _unlike1Bar(contents, water, volume, simulation.temperature, True)


def boxOffset(simulation: "CpHSimulation", volume: Any = None) -> float:
    """
    Return the number of pH units by which the pKa values of a simulation are too high because of
    its box.

    With a lattice sum, the electrostatic potential depends on how much of the box is water. The
    reference energies come from small boxes that are almost all water. A protein takes the place of
    many water molecules, so removing a proton costs more in its box. The additional cost is the
    same for every site. A run at pH 7 therefore shows the protein as it is at a pH that is lower by
    this offset. The page "Net-charge treatment" of the guide contains the formula and its limits.

    The class :class:`~protonica.analysis.TitrationCurves` corrects for the offset automatically,
    because a :class:`~protonica.reporters.ProtonationReporter` writes it into every record. This
    function is needed to choose the pH of a run, by adding the offset to the pH of interest. It is
    also needed to analyze logs that do not contain the offset (``TitrationCurves.fromLogs(...,
    boxOffset=)``).

    Parameters
    ----------
    simulation : CpHSimulation
        The simulation, with its positions set, in a box that has relaxed at constant pressure.
    volume : openmm.unit.Quantity or float, optional
        The mean volume of the box during the run, at constant pressure (a bare number is in nm^3).
        By default, the current volume is used. It fluctuates by some tenths of a percent in the box
        of a protein, which corresponds to some hundredths of a pH unit. In the box of a compound it
        fluctuates by 1.3 %, which corresponds to 0.16 pH units.

    Returns
    -------
    float
        The offset in pH units. It is negative if the box contains more water than those of the
        calibration, for example if there is much water around a small compound. It is 0 with the
        hybrid engine, because the energies of this engine do not come from the box.

    Raises
    ------
    ValueError
        If the offset is not known. The message contains the reason, which can be one of the
        following:

        * The reference energies do not record the water density of their calibration
          (:attr:`~protonica.referenceenergies.ReferenceEnergies.waterDensity`).
        * The electrostatics are not calculated with a lattice sum.
        * The water model is not in :data:`~protonica.referenceenergies.WATER_POTENTIALS`.
        * The box contains a membrane or a cosolvent that makes up more than 1 % of its mass.
        * The volume is not the one at 1 bar, as in a box that ``addSolvent`` has just packed.
    """
    ofOneMoment = volume is None
    if volume is None:
        volume = simulation.context.getState().getPeriodicBoxVolume()
    volume = inUnit(volume, "nanometer**3", "volume")
    box, reason = _boxOf(simulation, volume, ofOneMoment)
    if box is None:
        raise ValueError(f"The offset of the simulation box is not known, because {reason}.")
    return box.offset(volume, simulation.temperature)
