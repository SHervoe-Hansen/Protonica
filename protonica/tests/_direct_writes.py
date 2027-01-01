"""
Write the parameters of a switch directly into the ``NonbondedForce``.

This is a second way to reach the parameters that a switch sets with parameter offsets. The tests
compare the two. They also use this one for behavior that does not depend on how a switch is done.
"""


def writeInterpolated(nonbonded, atomsFrom, atomsTo, lam, exceptionsFrom=(), exceptionsTo=()):
    """
    Set the base parameters to ``(1 - lam) * from + lam * to``.

    The caller updates the Context. In a force with offsets these parameters only apply while every
    global is zero.
    """
    def between(first, second):
        return (1 - lam) * first + lam * second

    for a, b in zip(atomsFrom, atomsTo, strict=True):
        assert a.index is not None and a.index == b.index
        p, q = a.nonbondedParams, b.nonbondedParams
        nonbonded.setParticleParameters(a.index, between(p.charge, q.charge), between(p.sigma, q.sigma),
                                        between(p.epsilon, q.epsilon))
    for a, b in zip(exceptionsFrom, exceptionsTo, strict=True):
        assert a.exceptionIndex == b.exceptionIndex
        nonbonded.setExceptionParameters(a.exceptionIndex, a.particle1, a.particle2,
                                         between(a.chargeProduct, b.chargeProduct), between(a.sigma, b.sigma),
                                         between(a.epsilon, b.epsilon))
