"""
One water molecule put beside a system that was built without solvent.

A simulation that is given no table of reference energies finds the bundled one from the force
field of its sites, its water model and its engine (``protonica.referenceenergies``), and the
water model is read from a water molecule of the System. The tests that are about what is found
build their compounds in vacuum, which is quick, and add the one molecule that answers the
question.
"""
import numpy as np
import openmm as mm
import openmm.app as app
from openmm import unit as u

from protonica.referenceenergies import WATER_MODELS

# The geometry of a three-site water (TIP3P's; nothing reads it but the constraints).
_OH = 0.09572
_HH = 0.15139


def addOneWater(topology, system, positions, model="tip3p", name="HOH", hydrogenCharge=None):
    """
    Add one rigid three-site water of ``model`` (a name of ``WATER_MODELS``) to ``topology`` and
    ``system``, three nanometres beyond the atoms that are there, and return the positions with
    its three atoms appended (a numpy Quantity in nm).

    The residue goes by ``name`` in a chain of its own. Its particles get the model's parameters
    in the System's ``NonbondedForce`` (``hydrogenCharge`` gives the hydrogens another charge, for
    a water that is none of the table's), its three pairs are excluded and its three distances
    constrained.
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
