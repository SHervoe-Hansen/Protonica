"""One random number seed for a compound integrator that a test puts together itself."""


def seedIntegrators(compound, seed):
    """
    Give ``seed`` to every integrator of ``compound`` that takes one.

    On the Reference platform all of them draw from one generator, and each seeds it when the Context is made,
    so the last one decides: a seed on the first alone seeds nothing. (CpHSimulation sees to it by itself.)
    """
    for index in range(compound.getNumIntegrators()):
        integrator = compound.getIntegrator(index)
        if hasattr(integrator, "setRandomNumberSeed"):
            integrator.setRandomNumberSeed(seed)
