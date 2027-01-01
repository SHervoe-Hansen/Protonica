"""
Add one water molecule to a system that was built without solvent.

A simulation without a given table of reference energies finds the bundled one from the force field
of its sites, its water model and its engine (``protonica.referenceenergies``). The water model is
read from a water molecule of the System. Tests of this lookup build their compounds in vacuum,
which is fast, and add one water molecule to define the water model.
"""
import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.referenceenergies import WATER_MODELS, ReferenceEnergies

# Geometry of a three-site water (TIP3P). Only the constraints use it.
_OH = 0.09572
_HH = 0.15139


def underALatticeSum(system):
    """Give ``system`` a 5 nm box and the lattice sum of the bundled NCMC tables, and return it.

    The tables were calibrated with Ewald, which is the fastest of the three for a few atoms."""
    system.setDefaultPeriodicBoxVectors(mm.Vec3(5, 0, 0), mm.Vec3(0, 5, 0), mm.Vec3(0, 0, 5))
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setNonbondedMethod(mm.NonbondedForce.Ewald)
            force.setCutoffDistance(1.0)
    return system


def bundledEnergies():
    """Return the energies of the bundled amber10 TIP3P table without its metadata.

    This is for a System that the table was not calibrated for, such as one in vacuum, where the
    simulation would otherwise warn about the difference."""
    return ReferenceEnergies(ReferenceEnergies.load("amber10_tip3p/charge_accumulation.json").asDict()["residues"])


def addOneWater(topology, system, positions, model="tip3p", name="HOH", hydrogenCharge=None):
    """
    Add one rigid three-site water to ``topology`` and ``system``.

    ``model`` is a name from ``WATER_MODELS``. The water is placed three nanometers beyond the
    existing atoms. The positions with its three atoms appended are returned as a numpy Quantity in
    nm.

    The residue is named ``name`` and is in a chain of its own. Its particles get the parameters of
    the model in the ``NonbondedForce`` of the System. ``hydrogenCharge`` gives the hydrogens
    another charge, which makes a water that matches none of the tables. The three pairs are
    excluded and the three distances are constrained.
    """
    particles, charge, sigma, epsilon = WATER_MODELS[model]
    assert particles == 3, f"{model} is not a three-site water"
    if hydrogenCharge is not None:
        charge = hydrogenCharge
    chain = topology.addChain()
    residue = topology.addResidue(name, chain)
    oxygen = topology.addAtom("O", app.element.oxygen, residue)
    first = topology.addAtom("H1", app.element.hydrogen, residue)
    second = topology.addAtom("H2", app.element.hydrogen, residue)
    topology.addBond(oxygen, first)
    topology.addBond(oxygen, second)

    nonbonded = next(force for force in system.getForces() if isinstance(force, mm.NonbondedForce))
    o = system.addParticle(15.999)
    h1 = system.addParticle(1.008)
    h2 = system.addParticle(1.008)
    assert nonbonded.addParticle(-2 * charge, sigma, epsilon) == o
    nonbonded.addParticle(charge, 1.0, 0.0)
    nonbonded.addParticle(charge, 1.0, 0.0)
    for i, j in ((o, h1), (o, h2), (h1, h2)):
        nonbonded.addException(i, j, 0.0, 1.0, 0.0)
    system.addConstraint(o, h1, _OH)
    system.addConstraint(o, h2, _OH)
    system.addConstraint(h1, h2, _HH)

    there = np.array(positions.value_in_unit(u.nanometer), dtype=float).reshape(-1, 3)
    corner = there.max(axis=0) + 3.0
    height = (_OH ** 2 - (_HH / 2) ** 2) ** 0.5
    water = corner + np.array([[0.0, 0.0, 0.0], [_HH / 2, height, 0.0], [-_HH / 2, height, 0.0]])
    return np.vstack([there, water]) * u.nanometer
