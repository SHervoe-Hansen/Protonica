"""
Tests for the handling of non-bonded 1-4 exceptions that is consistent with lambda.

The particle parameters of a titratable atom change when it (de)protonates. The scaled 1-4
exceptions of that atom must change with them. Otherwise the 1-4 electrostatics and LJ stay frozen
at the build state, and the Hamiltonian is inconsistent with the particle parameters. These tests
cover the two parts that are responsible:

- ``bindNonbondedExceptions`` rebuilds the 1-4 exceptions of each state from its particle
  parameters. It skips the 1-2 and 1-3 exclusions and refuses force fields that it cannot model.
- Parameter offsets with ``CpHSimulation`` register an offset on every 1-4 exception that can
  switch. It then stays non-excluded across the partition that the Context freezes (the dummy proton
  problem), even if its value in the reference state is zero. The exception is switched through the
  global parameter, and the force is not rewritten.

The synthetic chain of four atoms gives exact values that can be checked by hand. The real Amber AS4
site tests the whole path with real dummy protons.
"""
import math
import os

import pytest
import openmm as mm
import openmm.app as app
from openmm import unit

from protonica.titration_data import (
    Atom, NonBondedParams, ProtonationState, TitrationSite,
)
from protonica.modeller import CpHModeller
from protonica.nonbondedexceptions import bindNonbondedExceptions
from protonica.cphforcefield import CpHForceField
from protonica.integrator import createCpHMDIntegrator
from protonica.cphsimulation import CpHSimulation
from protonica.tests._amber_inputs import amber_input, TITRATABLE_PROTONS
from protonica.tests._offset_reads import effective_charge, effective_exception_chargeprod
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests._one_water import bundledEnergies

# the global 1-4 scale factors of Amber (coulomb14scale, lj14scale)
SCEE = 1.0 / 1.2
SCNB = 1.0 / 2.0

_E2 = unit.elementary_charge ** 2


# ---------------------------------------------------------------------------
# Synthetic chain of four atoms, A-B-C-D, with 1-2 and 1-3 exclusions and a scaled A-D 1-4 pair.
# Atom A (index 0) titrates, and D (index 3) is its fixed 1-4 partner.
# ---------------------------------------------------------------------------

_CHARGES = (0.5, -0.4, 0.3, 0.2)
_EPS = (0.6, 0.5, 0.4, 0.5)
_SIGMA = 0.30


def _chain_force(qA=_CHARGES[0], epsA=_EPS[0]):
    """Return (system, nonbondedForce, index_of_the_1_4) for the chain."""
    system = mm.System()
    nb = mm.NonbondedForce()
    charges = (qA,) + _CHARGES[1:]
    epsilons = (epsA,) + _EPS[1:]
    for q, e in zip(charges, epsilons):
        system.addParticle(12.0)
        nb.addParticle(q, _SIGMA, e)
    # The 1-2 and 1-3 pairs are pure exclusions, with chargeProd == epsilon == 0 in every state.
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]:
        nb.addException(i, j, 0.0, _SIGMA, 0.0)
    # The A-D pair is a scaled 1-4 interaction.
    k14 = nb.addException(
        0, 3,
        SCEE * charges[0] * charges[3], _SIGMA, SCNB * math.sqrt(epsilons[0] * epsilons[3]),
    )
    system.addForce(nb)
    return system, nb, k14


def _chain_topology():
    # The residue of the site contains A, the atom that its states name, and the chain continues in
    # the next residue. The states of a site name every atom of its residue.
    top = app.Topology()
    chain = top.addChain()
    site, rest = top.addResidue("LIG", chain), top.addResidue("REST", chain)
    atoms = [top.addAtom(name, app.element.carbon, site if name == "A" else rest) for name in ("A", "B", "C", "D")]
    for i in range(3):
        top.addBond(atoms[i], atoms[i + 1])
    return top


def _chain_site(currentState=0, epsA=_EPS[0]):
    """Return a site where atom A toggles between charge 0.5 (protonated) and 0.0 (deprotonated)."""
    def atom_a(charge):
        return Atom("A", 0, NonBondedParams(charge=charge, sigma=_SIGMA, epsilon=epsA))
    protonated = ProtonationState(atoms=[atom_a(0.5)], protonCount=1)
    deprotonated = ProtonationState(atoms=[atom_a(0.0)], protonCount=0)
    return TitrationSite(
        residueIndex=0, residueName="LIG",
        protonationStates=[protonated, deprotonated], currentState=currentState,
    )


def _cp(nonbonded, k):
    """Return the charge product of exception ``k`` in elementary charge squared."""
    return nonbonded.getExceptionParameters(k)[2].value_in_unit(_E2)


# ===========================================================================
# bindNonbondedExceptions: rebuilding the exceptions
# ===========================================================================

def test_bind_captures_only_the_scaled_14_exception():
    system, nb, k14 = _chain_force()
    site = _chain_site()

    bindNonbondedExceptions(nb, _chain_topology(), [site])

    # Every state has exactly the one 1-4 exception, and the five exclusions are skipped.
    for state in site.protonationStates:
        assert [e.exceptionIndex for e in state.exceptions] == [k14]
        exc = state.exceptions[0]
        assert (exc.particle1, exc.particle2) == (0, 3)


def test_bind_charge_product_tracks_the_titrating_charge():
    system, nb, k14 = _chain_force()
    site = _chain_site()

    bindNonbondedExceptions(nb, _chain_topology(), [site])

    protonated, deprotonated = site.protonationStates
    # chargeProd = coulomb14scale * q_A(state) * q_D
    assert protonated.exceptions[0].chargeProduct == pytest.approx(SCEE * 0.5 * 0.2)
    assert deprotonated.exceptions[0].chargeProduct == pytest.approx(0.0)
    # The sigma of the pair is the arithmetic mean. A and D have the same sigma, so it does not
    # change.
    assert protonated.exceptions[0].sigma == pytest.approx(_SIGMA)


def test_bind_is_idempotent():
    system, nb, k14 = _chain_force()
    site = _chain_site()
    top = _chain_topology()

    bindNonbondedExceptions(nb, top, [site])
    bindNonbondedExceptions(nb, top, [site])   # a second call must not add the exceptions twice

    assert all(len(state.exceptions) == 1 for state in site.protonationStates)


def test_bind_is_noop_without_exceptions():
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(4):
        system.addParticle(12.0)
        nb.addParticle(0.1, _SIGMA, 0.5)
    system.addForce(nb)
    site = _chain_site()

    bindNonbondedExceptions(nb, _chain_topology(), [site])

    assert all(state.exceptions == () for state in site.protonationStates)
    # A site also does not keep the exceptions of a force that it was bound to before.
    itsSystem, chain, _k14 = _chain_force()                   # a force lives only as long as its System
    bindNonbondedExceptions(chain, _chain_topology(), [site])
    assert all(len(state.exceptions) == 1 for state in site.protonationStates)
    bindNonbondedExceptions(nb, _chain_topology(), [site])
    assert all(state.exceptions == () for state in site.protonationStates)


def test_bind_skips_sites_that_never_change():
    # The only atom of this site has the same parameters in both states. No exception depends on the
    # state, so nothing is captured although there is a 1-4 pair.
    system, nb, k14 = _chain_force()
    fixed = Atom("A", 0, NonBondedParams(charge=0.5, sigma=_SIGMA, epsilon=_EPS[0]))
    site = TitrationSite(
        residueIndex=0, residueName="LIG",
        protonationStates=[ProtonationState(atoms=[fixed], protonCount=1),
                            ProtonationState(atoms=[fixed], protonCount=1)],
        currentState=0,
    )

    bindNonbondedExceptions(nb, _chain_topology(), [site])

    assert all(state.exceptions == () for state in site.protonationStates)


def _shared_site(charge=0.35):
    """Return a site where atom A has the same charge in both states, but not the one the force was
    built with."""
    shared = Atom("A", 0, NonBondedParams(charge=charge, sigma=_SIGMA, epsilon=_EPS[0]))
    return TitrationSite(residueIndex=0, residueName="LIG", currentState=0,
                         protonationStates=[ProtonationState(atoms=[shared], protonCount=1),
                                             ProtonationState(atoms=[shared], protonCount=0)])


def test_bind_rebases_an_atom_every_state_shares_onto_that_value():
    # The force was built with q_A = 0.5 and every state has 0.35. The particle and its 1-4 pair are
    # set to 0.35 once. No state has an exception of its own, because nothing changes between the
    # states.
    system, nb, k14 = _chain_force()
    site = _shared_site()
    bindNonbondedExceptions(nb, _chain_topology(), [site])
    assert nb.getParticleParameters(0)[0].value_in_unit(unit.elementary_charge) == pytest.approx(0.35)
    assert _cp(nb, k14) == pytest.approx(SCEE * 0.35 * 0.2)
    assert all(state.exceptions == () for state in site.protonationStates)
    # exclusions untouched
    assert all(nb.getExceptionParameters(k)[2].value_in_unit(_E2) == 0.0 for k in range(nb.getNumExceptions()) if k != k14)


def test_a_rebased_atom_enters_the_states_of_a_changing_partner():
    # A and D are in two residues and form two sites. A is shared at 0.35 (built with 0.5), and D
    # switches between 0.2 and -0.2. The A-D pair is bound for each state of the site of D, with the
    # rebased charge of A.
    system, nb, k14 = _chain_force()
    top = app.Topology()
    chain = top.addChain()
    first, second = top.addResidue("LIG", chain), top.addResidue("LIG", chain)
    atoms = [top.addAtom(n, app.element.carbon, r) for n, r in (("A", first), ("B", first), ("C", second), ("D", second))]
    for i in range(3):
        top.addBond(atoms[i], atoms[i + 1])
    shared = _shared_site()
    def atom_d(q):
        return Atom("D", 3, NonBondedParams(charge=q, sigma=_SIGMA, epsilon=_EPS[3]))
    switching = TitrationSite(residueIndex=1, residueName="LIG", currentState=0, protonationStates=[
        ProtonationState(atoms=[atom_d(0.2)], protonCount=1), ProtonationState(atoms=[atom_d(-0.2)], protonCount=0)])
    bindNonbondedExceptions(nb, top, [shared, switching])
    assert [e.chargeProduct for e in (s.exceptions[0] for s in switching.protonationStates)] == \
        [pytest.approx(SCEE * 0.35 * 0.2), pytest.approx(SCEE * 0.35 * -0.2)]


def test_bind_after_a_rebase_is_idempotent():
    system, nb, k14 = _chain_force()
    site = _shared_site()
    bindNonbondedExceptions(nb, _chain_topology(), [site])
    before = (nb.getParticleParameters(0), nb.getExceptionParameters(k14))
    bindNonbondedExceptions(nb, _chain_topology(), [site])
    assert (nb.getParticleParameters(0), nb.getExceptionParameters(k14)) == before


def test_rebase_refuses_exception_outside_14_model():
    # A is shared by every state and is rebased from 0.5 to 0.35. The A-D 1-4 pair of the force has
    # a sigma that the combining rule does not give. Rewriting it would replace the choice of the
    # force field without a message.
    system, nb, k14 = _chain_force()
    p1, p2, cp, sigma, eps = nb.getExceptionParameters(k14)
    nb.setExceptionParameters(k14, p1, p2, cp, 0.45, eps)
    with pytest.raises(ValueError, match="are the same in all states, but it does not follow the uniform 1-4 scale"):
        bindNonbondedExceptions(nb, _chain_topology(), [_shared_site()])


def test_refused_binding_leaves_sites_unchanged():
    system, nb, k14 = _chain_force()
    site = _chain_site()
    bindNonbondedExceptions(nb, _chain_topology(), [site])
    states = list(site.protonationStates)
    p1, p2, cp, sigma, eps = nb.getExceptionParameters(k14)
    nb.setExceptionParameters(k14, p1, p2, 2 * cp, 0.45, eps)
    with pytest.raises(ValueError, match="uniform 1-4 scale"):
        bindNonbondedExceptions(nb, _chain_topology(), [site])
    assert all(len(state.exceptions) == 1 for state in states)
    assert all(a is b for a, b in zip(site.protonationStates, states))


def test_bind_rejects_nonuniform_14_scale():
    # Two clean exceptions imply different Coulomb 1-4 scales, so the force field is not supported.
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(4):
        system.addParticle(12.0)
        nb.addParticle(0.5, _SIGMA, 0.5)
    nb.addException(0, 1, 0.8333 * 0.5 * 0.5, _SIGMA, 0.0)   # implies a scale of 0.833
    nb.addException(2, 3, 0.5000 * 0.5 * 0.5, _SIGMA, 0.0)   # implies a scale of 0.500
    system.addForce(nb)

    with pytest.raises(ValueError, match="uniform"):
        bindNonbondedExceptions(nb, _chain_topology(), [_chain_site()])


def test_bind_rejects_exception_violating_combining_rule():
    # The uniform Coulomb scale can be found from a clean E-F reference 1-4 pair. The titratable A-D
    # pair has a chargeProd that was tuned by hand and is not related to scale * q_A * q_D. The
    # model of a uniform scale and Lorentz-Berthelot rules cannot reproduce it, so bind must refuse.
    system = mm.System()
    nb = mm.NonbondedForce()
    # 0:A titrates (epsilon 0). 3:D has a very small charge, so A-D is not used to determine the
    # scale.
    for q, e in [(0.5, 0.0), (-0.4, 0.5), (0.3, 0.4), (0.01, 0.5), (0.6, 0.5), (0.5, 0.5)]:
        system.addParticle(12.0)
        nb.addParticle(q, _SIGMA, e)
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]:
        nb.addException(i, j, 0.0, _SIGMA, 0.0)
    nb.addException(0, 3, 0.05, _SIGMA, 0.0)                # not consistent with any scale
    nb.addException(4, 5, SCEE * 0.6 * 0.5, _SIGMA, 0.0)    # a clean reference pair, which gives scale = SCEE
    system.addForce(nb)

    top = app.Topology()
    chain = top.addChain()
    res = top.addResidue("LIG", chain)
    atoms = [top.addAtom(n, app.element.carbon, res) for n in ("A", "B", "C", "D", "E", "F")]
    for i in range(3):
        top.addBond(atoms[i], atoms[i + 1])

    with pytest.raises(ValueError, match="does not follow the uniform"):
        bindNonbondedExceptions(nb, top, [_chain_site(epsA=0.0)])


def test_bind_rejects_cross_site_14_coupling():
    # Atoms 0 and 3 form the A-D 1-4 pair and titrate in different sites. The exception would depend
    # on the states of both sites, which is not modeled.
    system, nb, k14 = _chain_force()
    site_a = TitrationSite(
        residueIndex=0, residueName="LIG",
        protonationStates=[ProtonationState(atoms=[Atom("A", 0, NonBondedParams(0.5, _SIGMA, 0.6))], protonCount=1),
                            ProtonationState(atoms=[Atom("A", 0, NonBondedParams(0.0, _SIGMA, 0.6))], protonCount=0)],
        currentState=0,
    )
    site_d = TitrationSite(
        residueIndex=1, residueName="LIG",
        protonationStates=[ProtonationState(atoms=[Atom("D", 3, NonBondedParams(0.2, _SIGMA, 0.5))], protonCount=1),
                            ProtonationState(atoms=[Atom("D", 3, NonBondedParams(0.0, _SIGMA, 0.5))], protonCount=0)],
        currentState=0,
    )

    with pytest.raises(NotImplementedError, match="two different"):
        bindNonbondedExceptions(nb, _chain_topology(), [site_a, site_d])
    # A charge product of zero does not mean that another force computes the pair. The caller must
    # state this.
    a, d, _, sigma, epsilon = nb.getExceptionParameters(k14)
    nb.setExceptionParameters(k14, a, d, 0.0, sigma, epsilon)
    with pytest.raises(NotImplementedError, match="two different"):
        bindNonbondedExceptions(nb, _chain_topology(), [site_a, site_d])
    bindNonbondedExceptions(nb, _chain_topology(), [site_a, site_d], moved=[k14])
    assert all(not state.exceptions for site in (site_a, site_d) for state in site.protonationStates)


# ===========================================================================
# CpHSimulation integration: synthetic chain
# ===========================================================================

def test_cphsimulation_switch_updates_live_14_exception():
    system, nb, k14 = _chain_force()
    site = _chain_site()
    sim = CpHSimulation(_chain_topology(), system, createCpHMDIntegrator(), [site],
                        platform=mm.Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    nbf, ctx = sim.nonbondedForce, sim.context

    # State 0 (the reference) is protonated. The global parameter of the exception drives the
    # switch. The current value is therefore the effective chargeProd (base + offset), not the base
    # that getExceptionParameters returns.
    assert effective_exception_chargeprod(nbf, ctx, k14) == pytest.approx(SCEE * 0.5 * 0.2)  # protonated
    sim.protonation.setState(0, 1)
    assert effective_exception_chargeprod(nbf, ctx, k14) == pytest.approx(0.0)               # deprotonated
    sim.protonation.setState(0, 0)
    assert effective_exception_chargeprod(nbf, ctx, k14) == pytest.approx(SCEE * 0.5 * 0.2)  # back on
    # An exclusion (exception 0, the 0-1 pair) never gets an offset and stays zero.
    assert effective_exception_chargeprod(nbf, ctx, 0) == pytest.approx(0.0)


# ===========================================================================
# CpHSimulation integration: real Amber residues with dummy and titratable protons
# ===========================================================================

# Every constant-pH residue with an ACE-<res>-NME Amber reference, with the ``amber_input``
# arguments used to build it. All of them follow the path of a user who supplies a PDB file. The
# titratable protons are removed, the residue gets a standard name, and the bonds are rebuilt from
# the PDB templates. The modeller then adds the hydrogens again. This includes HIP, because the
# modeller uses the doubly protonated HIP variant when it adds histidine hydrogens.
_RESIDUES = [
    ("AS4", dict(strip=TITRATABLE_PROTONS["AS4"], rename_to="ASP", as_pdb=True)),
    ("GL4", dict(strip=TITRATABLE_PROTONS["GL4"], rename_to="GLU", as_pdb=True)),
    ("CYS", dict(strip=TITRATABLE_PROTONS["CYS"], rename_to="CYS", as_pdb=True)),
    ("LYS", dict(strip=TITRATABLE_PROTONS["LYS"], rename_to="LYS", as_pdb=True)),
    ("TYR", dict(strip=TITRATABLE_PROTONS["TYR"], rename_to="TYR", as_pdb=True)),
    ("HIP", dict(strip=TITRATABLE_PROTONS["HIP"], rename_to="HIS", as_pdb=True)),
]
_RESIDUE_IDS = [name for name, _ in _RESIDUES]


def _build_residue_sim(cph_name, amber_kwargs):
    """
    Build a CpHSimulation for ``ACE-<cph_name>-NME`` from the Amber reference.

    ``amber_kwargs`` selects the kind of input (see :data:`_RESIDUES`). It either takes the path of
    a user, with stripping, renaming and ``as_pdb``, or it is empty for the input with Amber bonds.
    """
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cphFF = CpHForceField(os.path.join(root, "protonica", "data", "amber10-constph.xml"))
    source = amber_input(cph_name, **amber_kwargs)
    modeller = CpHModeller(source.topology, source.positions)
    modeller.addTitratableHydrogens(cphFF, residues=[list(modeller.topology.residues())[1]])
    sites = modeller.getTitrationSites()
    topology = modeller.topology
    positions = modeller.positions
    system = cphFF.createSystem(topology)
    sim = CpHSimulation(topology, system, createCpHMDIntegrator(), sites,
                        platform=mm.Platform.getPlatformByName("Reference"),
                        referenceEnergies=bundledEnergies())
    sim.context.setPositions(positions)
    return sim, sites[0], sim.nonbondedForce


def _extract_coulomb14scale(nonbonded):
    """Return the global Coulomb 1-4 scale of the force from its well-conditioned exceptions."""
    ratios = []
    for k in range(nonbonded.getNumExceptions()):
        p1, p2, charge_prod, _sigma, _eps = nonbonded.getExceptionParameters(k)
        charge_prod = charge_prod.value_in_unit(_E2)
        q1 = nonbonded.getParticleParameters(p1)[0].value_in_unit(unit.elementary_charge)
        q2 = nonbonded.getParticleParameters(p2)[0].value_in_unit(unit.elementary_charge)
        if abs(charge_prod) > 1e-6 and abs(q1 * q2) > 1e-2:
            ratios.append(charge_prod / (q1 * q2))
    assert ratios, "no well-conditioned 1-4 exception to extract the scale from"
    return sum(ratios) / len(ratios)


@pytest.fixture
def as4_sim():
    return _build_residue_sim(*_RESIDUES[0])       # AS4


def test_as4_binds_state_dependent_exceptions(as4_sim):
    _sim, site, _nb = as4_sim

    # Every state has the same, non-empty set of switchable 1-4 exceptions.
    counts = {len(state.exceptions) for state in site.protonationStates}
    assert counts == {len(site.protonationStates[0].exceptions)}
    assert 0 not in counts

    # At least one 1-4 interaction turns on between the deprotonated state and a protonated
    # microstate. This is a syn or anti dummy proton without charge that becomes a real proton.
    deprotonated = next(s for s in site.protonationStates if s.protonCount == 0)
    dep = {e.exceptionIndex: e.chargeProduct for e in deprotonated.exceptions}
    turned_on = [
        e.exceptionIndex
        for state in site.protonationStates if state.protonCount == 1
        for e in state.exceptions
        if abs(dep.get(e.exceptionIndex, 0.0)) < 1e-9 and abs(e.chargeProduct) > 1e-3
    ]
    assert turned_on, "expected a dummy-proton 1-4 to switch on upon protonation"


@pytest.mark.parametrize("cph_name,amber_kwargs", _RESIDUES, ids=_RESIDUE_IDS)
def test_titratable_residue_14_exceptions_track_charges(cph_name, amber_kwargs):
    # Check the 1-4 exceptions of every residue in every protonation state.
    #
    # The six titratable residues are AS4, GL4, CYS, LYS, TYR and HIP. The effective chargeProd of
    # each captured scaled 1-4 exception must equal scee * q_p1 * q_p2. The charges are the
    # effective particle charges of the force. The 1-4 electrostatics then stay consistent with the
    # particles when the residue (de)protonates. Parameter offsets drive the switch, so both values
    # are read as base + sum(global * scale). At each pure state they satisfy cp == scee * q1 * q2
    # exactly. Going through all states also tests the switch once for each residue.
    sim, site, nb = _build_residue_sim(cph_name, amber_kwargs)
    ctx = sim.context

    counts = {len(state.exceptions) for state in site.protonationStates}
    assert counts == {len(site.protonationStates[0].exceptions)}
    assert 0 not in counts, f"{cph_name}: no switchable 1-4 exceptions were captured"

    scee = _extract_coulomb14scale(nb)
    products_per_exc = {}
    for target in range(site.getNumStates()):
        if sim.protonation.getState(0) != target:      # avoid a switch to the same state
            sim.protonation.setState(0, target)
        for exc in site.getCurrentState().exceptions:
            k = exc.exceptionIndex
            p1, p2 = nb.getExceptionParameters(k)[:2]
            charge_prod = effective_exception_chargeprod(nb, ctx, k)
            q1 = effective_charge(nb, ctx, p1)
            q2 = effective_charge(nb, ctx, p2)
            assert charge_prod == pytest.approx(scee * q1 * q2, abs=1e-6)
            products_per_exc.setdefault(k, set()).add(round(charge_prod, 6))

    # At least one exception must really change between the states.
    assert any(len(products) > 1 for products in products_per_exc.values()), \
        f"{cph_name}: expected at least one state-dependent 1-4 exception"


@pytest.mark.parametrize("cph_name,amber_kwargs", _RESIDUES, ids=_RESIDUE_IDS)
def test_switchable_exceptions_are_never_exclusions(cph_name, amber_kwargs):
    # Check that every captured exception is non-excluded in every state.
    #
    # This matters for other OpenMM versions, 8.2 in particular. OpenMM freezes which exceptions are
    # excluded when the Context is created. Version 8.2.x does not allow updateParametersInContext
    # to move an exception across this partition ("The number of non-excluded exceptions has
    # changed"). Every captured 1-4 exception must therefore have chargeProd != 0 or epsilon != 0 in
    # every state, so that the partition never changes. The epsilon floor in bindNonbondedExceptions
    # guarantees this. Without it, the 1-4 pair of a dummy proton in its off state (chargeProd ==
    # epsilon == 0) is a pure exclusion, and building the CpHSimulation raises an error on OpenMM
    # 8.2. OpenMM 8.5 tolerates an exception of zeros, so only this test enforces the rule on every
    # version.
    _sim, site, _nb = _build_residue_sim(cph_name, amber_kwargs)
    for stateIndex, state in enumerate(site.protonationStates):
        for exc in state.exceptions:
            assert not (exc.chargeProduct == 0.0 and exc.epsilon == 0.0), (
                f"Exception {exc.exceptionIndex} of {cph_name} in state {stateIndex} is a pure exclusion, with a "
                f"charge product and an epsilon of 0. It would change the exclusions of the Context, and "
                f"updateParametersInContext would fail with OpenMM 8.2."
            )
