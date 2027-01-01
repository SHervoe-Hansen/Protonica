"""
Read the *effective* parameters of a ``NonbondedForce`` with Protonica's parameter offsets.

A protonation state is stored in ``base + sum(global * scale)`` and not in the base parameters of
the force. ``getParticleParameters`` and ``getExceptionParameters`` therefore return the reference
state, not the current one. These helpers compute the value that OpenMM uses internally. Tests use
them to read the current charge of an atom or a 1-4 exception across a switch. They are only for
tests, because the package itself never reads effective parameters and only writes global
parameters.
"""
from openmm import unit

_E = unit.elementary_charge
_E2 = unit.elementary_charge ** 2


def effective_charge(nonbondedForce, context, index):
    """Return the effective charge of atom ``index`` in ``context``: base + sum(global * scale)."""
    total = nonbondedForce.getParticleParameters(index)[0].value_in_unit(_E)
    for j in range(nonbondedForce.getNumParticleParameterOffsets()):
        param, particle, d_charge, _d_sigma, _d_eps = nonbondedForce.getParticleParameterOffset(j)
        if particle == index:
            total += context.getParameter(param) * d_charge
    return total


def effective_exception_chargeprod(nonbondedForce, context, exceptionIndex):
    """Return the effective chargeProd of the 1-4 exception ``exceptionIndex`` (base + offsets) in
    e**2."""
    total = nonbondedForce.getExceptionParameters(exceptionIndex)[2].value_in_unit(_E2)
    for j in range(nonbondedForce.getNumExceptionParameterOffsets()):
        param, exc, d_cp, _d_sigma, _d_eps = nonbondedForce.getExceptionParameterOffset(j)
        if exc == exceptionIndex:
            total += context.getParameter(param) * d_cp
    return total
