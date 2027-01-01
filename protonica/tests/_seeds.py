"""Set one random number seed on a compound integrator that a test assembles itself."""


def seedIntegrators(compound, seed):
    """
    Set ``seed`` on every integrator of ``compound`` that accepts one.

    On the Reference platform all integrators draw from one generator. Each seeds it when the
    Context is made, so the last one decides, and a seed on the first one alone has no effect.
    CpHSimulation handles this by itself.
    """
    for index in range(compound.getNumIntegrators()):
        integrator = compound.getIntegrator(index)
        if hasattr(integrator, "setRandomNumberSeed"):
            integrator.setRandomNumberSeed(seed)
