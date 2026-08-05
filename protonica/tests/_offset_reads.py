"""
Read a ``NonbondedForce``'s *effective* parameters under Protonica's parameter-offset scheme.

After the offset migration a protonation state lives in ``base + sum(global * scale)`` rather than
in the force's base parameters, so ``getParticleParameters`` / ``getExceptionParameters`` return the
reference state, not the switched-to one. These helpers reconstruct the value OpenMM computes
internally, giving tests a way to read the live per-atom charge / 1-4 exception across a switch --
the role those getters played before offsets. They are test-only conveniences (the production code
never needs to read effective parameters back; it only writes global parameters).
"""
from openmm import unit

_E = unit.elementary_charge
_E2 = unit.elementary_charge ** 2


def effective_charge(nonbonded_force, context, index):
    """The charge atom ``index`` effectively carries in ``context`` now: base + sum(global * scale)."""
    total = nonbonded_force.getParticleParameters(index)[0].value_in_unit(_E)
    for j in range(nonbonded_force.getNumParticleParameterOffsets()):
        param, particle, d_charge, _d_sigma, _d_eps = nonbonded_force.getParticleParameterOffset(j)
        if particle == index:
            total += context.getParameter(param) * d_charge
    return total


def effective_exception_chargeprod(nonbonded_force, context, exception_index):
    """The effective 1-4 exception chargeProd at ``exception_index`` (base + offsets), in e**2."""
    total = nonbonded_force.getExceptionParameters(exception_index)[2].value_in_unit(_E2)
    for j in range(nonbonded_force.getNumExceptionParameterOffsets()):
        param, exc, d_cp, _d_sigma, _d_eps = nonbonded_force.getExceptionParameterOffset(j)
        if exc == exception_index:
            total += context.getParameter(param) * d_cp
    return total
