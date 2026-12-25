"""
Tests for lambda-consistent non-bonded 1-4 exception handling.

A titratable atom's particle parameters change as it (de)protonates, and the scaled 1-4
exceptions that involve it must change in lock-step -- otherwise the 1-4 electrostatics/LJ
stay frozen at the build state, giving a Hamiltonian inconsistent with the particle
parameters. These tests cover the three moving parts of that fix:

- ``bindNonbondedExceptions`` -- reconstructs each state's 1-4 exceptions from its particle
  parameters, skips 1-2/1-3 exclusions, and rejects force fields it cannot model.
- parameter offsets + ``CpHSimulation`` -- register an offset on every switchable 1-4 exception
  so it stays non-excluded across the Context's frozen partition (the dummy-proton problem) even
  when its reference-state value is zero, and switch it by driving the global parameter rather
  than rewriting the force.
- ``LinearPerturbation.apply`` -- still interpolates the exceptions along a lambda schedule (no
  longer used by the production switch or the calibration windows, which drive the globals).

The synthetic four-atom chain gives exact, hand-checkable values; the real AMBER AS4 site
exercises the end-to-end path with genuine dummy protons.
"""
import math
import os

import pytest
import openmm as mm
import openmm.app as app
from openmm import unit

from protonica.titration_data import (
    Atom, NonBondedParams, ProtonationState, TitrationSite, ExceptionParams,
)
from protonica.modeller import CpHModeller
from protonica.nonbondedexceptions import bindNonbondedExceptions
from protonica.cphforcefield import CpHForceField
from protonica.ncmc import LinearPerturbation
from protonica.integrator import createCpHMDIntegrator
from protonica.cphsimulation import CpHSimulation
from protonica.tests._amber_inputs import amber_input, TITRATABLE_PROTONS
from protonica.tests._offset_reads import effective_charge, effective_exception_chargeprod
from protonica.referenceenergies import ReferenceEnergies
from protonica.tests._one_water import bundledEnergies

# AMBER's global 1-4 scale factors (coulomb14scale, lj14scale).
SCEE = 1.0 / 1.2
SCNB = 1.0 / 2.0

_E2 = unit.elementary_charge ** 2


# ---------------------------------------------------------------------------
# Synthetic four-atom chain: A-B-C-D with 1-2/1-3 exclusions and a scaled A-D 1-4.
# Atom A (index 0) titrates; D (index 3) is its fixed 1-4 partner.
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
    # 1-2 and 1-3 pairs are pure exclusions (chargeProd == epsilon == 0 in every state).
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
    # The site's residue holds the atom that its states name, A, and the chain goes on in the next
    # residue: the states of a site name every atom of its residue.
    top = app.Topology()
    chain = top.addChain()
    site, rest = top.addResidue("LIG", chain), top.addResidue("REST", chain)
    atoms = [top.addAtom(name, app.element.carbon, site if name == "A" else rest) for name in ("A", "B", "C", "D")]
    for i in range(3):
        top.addBond(atoms[i], atoms[i + 1])
    return top


def _chain_site(currentState=0, epsA=_EPS[0]):
    """Site where atom A toggles between charge 0.5 (protonated) and 0.0 (deprotonated)."""
    def atom_a(charge):
        return Atom("A", 0, NonBondedParams(charge=charge, sigma=_SIGMA, epsilon=epsA))
    protonated = ProtonationState(atoms=[atom_a(0.5)], protonCount=1)
    deprotonated = ProtonationState(atoms=[atom_a(0.0)], protonCount=0)
    return TitrationSite(
        residueIndex=0, residueName="LIG",
        protonationStates=[protonated, deprotonated], currentState=currentState,
    )


def _cp(nonbonded, k):
    """Charge product of exception ``k`` in elementary-charge squared."""
    return nonbonded.getExceptionParameters(k)[2].value_in_unit(_E2)


# ===========================================================================
# bindNonbondedExceptions -- reconstruction
# ===========================================================================

def test_bind_captures_only_the_scaled_14_exception():
    system, nb, k14 = _chain_force()
    site = _chain_site()

    bindNonbondedExceptions(nb, _chain_topology(), [site])

    # Every state carries exactly the one 1-4 exception; the five exclusions are skipped.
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
    # The pair's sigma is the arithmetic mean; A/D share sigma so it is unchanged.
    assert protonated.exceptions[0].sigma == pytest.approx(_SIGMA)


def test_bind_is_idempotent():
    system, nb, k14 = _chain_force()
    site = _chain_site()
    top = _chain_topology()

    bindNonbondedExceptions(nb, top, [site])
    bindNonbondedExceptions(nb, top, [site])   # a second pass must not accumulate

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

    assert all(state.exceptions == [] for state in site.protonationStates)


def test_bind_skips_sites_that_never_change():
    # A site whose only atom keeps identical parameters in both states has no state-dependent
    # exception, so nothing is captured even though a 1-4 exists.
    system, nb, k14 = _chain_force()
    fixed = Atom("A", 0, NonBondedParams(charge=0.5, sigma=_SIGMA, epsilon=_EPS[0]))
    site = TitrationSite(
        residueIndex=0, residueName="LIG",
        protonationStates=[ProtonationState(atoms=[fixed], protonCount=1),
                            ProtonationState(atoms=[fixed], protonCount=1)],
        currentState=0,
    )

    bindNonbondedExceptions(nb, _chain_topology(), [site])

    assert all(state.exceptions == [] for state in site.protonationStates)


def _shared_site(charge=0.35):
    """Site whose atom A carries the same charge in both states, a charge the force was not built with."""
    shared = Atom("A", 0, NonBondedParams(charge=charge, sigma=_SIGMA, epsilon=_EPS[0]))
    return TitrationSite(residueIndex=0, residueName="LIG", currentState=0,
                         protonationStates=[ProtonationState(atoms=[shared], protonCount=1),
                                             ProtonationState(atoms=[shared], protonCount=0)])


def test_bind_rebases_an_atom_every_state_shares_onto_that_value():
    # the force was built with q_A = 0.5, every state says 0.35: the particle and its 1-4 move there,
    # once, and no state carries an exception of its own (nothing changes between them)
    system, nb, k14 = _chain_force()
    site = _shared_site()
    bindNonbondedExceptions(nb, _chain_topology(), [site])
    assert nb.getParticleParameters(0)[0].value_in_unit(unit.elementary_charge) == pytest.approx(0.35)
    assert _cp(nb, k14) == pytest.approx(SCEE * 0.35 * 0.2)
    assert all(state.exceptions == [] for state in site.protonationStates)
    # exclusions untouched
    assert all(nb.getExceptionParameters(k)[2].value_in_unit(_E2) == 0.0 for k in range(nb.getNumExceptions()) if k != k14)


def test_a_rebased_atom_enters_the_states_of_a_changing_partner():
    # A and D in two residues, two sites: A shared at 0.35 (built 0.5), D switching 0.2 / -0.2. The
    # A-D pair is bound per state of D's site with A's rebased charge.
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


def test_the_rebase_refuses_an_exception_outside_the_14_model():
    # A is shared by every state (rebased from 0.5 to 0.35), and the force's A-D 1-4 carries a sigma
    # the combining rule does not give: rewriting it would silently replace the force field's choice
    system, nb, k14 = _chain_force()
    p1, p2, cp, sigma, eps = nb.getExceptionParameters(k14)
    nb.setExceptionParameters(k14, p1, p2, cp, 0.45, eps)
    with pytest.raises(ValueError, match="shares does not follow the uniform 1-4 scale"):
        bindNonbondedExceptions(nb, _chain_topology(), [_shared_site()])


def test_bind_rejects_nonuniform_14_scale():
    # Two clean exceptions implying different Coulomb 1-4 scales -> unsupported force field.
    system = mm.System()
    nb = mm.NonbondedForce()
    for _ in range(4):
        system.addParticle(12.0)
        nb.addParticle(0.5, _SIGMA, 0.5)
    nb.addException(0, 1, 0.8333 * 0.5 * 0.5, _SIGMA, 0.0)   # implies scale 0.833
    nb.addException(2, 3, 0.5000 * 0.5 * 0.5, _SIGMA, 0.0)   # implies scale 0.500
    system.addForce(nb)

    with pytest.raises(ValueError, match="uniform"):
        bindNonbondedExceptions(nb, _chain_topology(), [_chain_site()])


def test_bind_rejects_exception_violating_combining_rule():
    # A uniform Coulomb scale is recoverable (from a clean E-F reference 1-4), but the
    # titratable A-D 1-4 has a hand-tuned chargeProd unrelated to scale * q_A * q_D -- the
    # uniform-scale + Lorentz-Berthelot model cannot reproduce it, so bind must refuse.
    system = mm.System()
    nb = mm.NonbondedForce()
    # 0:A titrates (epsilon 0); 3:D carries a tiny charge so A-D is not itself a scale sample.
    for q, e in [(0.5, 0.0), (-0.4, 0.5), (0.3, 0.4), (0.01, 0.5), (0.6, 0.5), (0.5, 0.5)]:
        system.addParticle(12.0)
        nb.addParticle(q, _SIGMA, e)
    for i, j in [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]:
        nb.addException(i, j, 0.0, _SIGMA, 0.0)
    nb.addException(0, 3, 0.05, _SIGMA, 0.0)                # inconsistent with any scale
    nb.addException(4, 5, SCEE * 0.6 * 0.5, _SIGMA, 0.0)    # clean reference -> scale = SCEE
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
    # Atoms 0 and 3 form the A-D 1-4 and each titrates in a *different* site: the exception
    # would depend on both sites' states, which is not modeled.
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


# ===========================================================================
# LinearPerturbation.apply -- NCMC interpolation
# ===========================================================================

def _bare_exception_force():
    nb = mm.NonbondedForce()
    for _ in range(2):
        nb.addParticle(0.0, _SIGMA, 0.0)
    k = nb.addException(0, 1, 1.0, 0.30, 0.4)
    return nb, k


def test_apply_interpolates_exceptions_at_endpoints_and_midpoint():
    nb, k = _bare_exception_force()
    exc_from = [ExceptionParams(k, 0, 1, chargeProduct=1.0, sigma=0.30, epsilon=0.4)]
    exc_to = [ExceptionParams(k, 0, 1, chargeProduct=0.0, sigma=0.20, epsilon=0.0)]
    pert = LinearPerturbation()

    pert.apply(nb, [], [], lam=0.0, exceptionsFrom=exc_from, exceptionsTo=exc_to)
    assert _cp(nb, k) == pytest.approx(1.0)

    pert.apply(nb, [], [], lam=1.0, exceptionsFrom=exc_from, exceptionsTo=exc_to)
    assert _cp(nb, k) == pytest.approx(0.0)

    pert.apply(nb, [], [], lam=0.5, exceptionsFrom=exc_from, exceptionsTo=exc_to)
    p1, p2, cp, sigma, eps = nb.getExceptionParameters(k)
    assert cp.value_in_unit(_E2) == pytest.approx(0.5)
    assert sigma.value_in_unit(unit.nanometer) == pytest.approx(0.25)
    assert eps.value_in_unit(unit.kilojoule_per_mole) == pytest.approx(0.2)


def test_apply_without_exceptions_leaves_them_untouched():
    nb, k = _bare_exception_force()
    LinearPerturbation().apply(nb, [], [], lam=0.5)      # no exception args
    assert _cp(nb, k) == pytest.approx(1.0)


def test_apply_raises_on_exception_index_mismatch():
    nb, k = _bare_exception_force()
    exc_from = [ExceptionParams(k, 0, 1, 1.0, 0.30, 0.4)]
    exc_to = [ExceptionParams(k + 1, 0, 1, 0.0, 0.30, 0.0)]
    with pytest.raises(ValueError, match="[Ee]xception index mismatch"):
        LinearPerturbation().apply(nb, [], [], 0.5, exc_from, exc_to)


def test_apply_raises_on_exception_length_mismatch():
    nb, k = _bare_exception_force()
    exc_from = [ExceptionParams(k, 0, 1, 1.0, 0.30, 0.4)]
    with pytest.raises(ValueError, match="size mismatch"):
        LinearPerturbation().apply(nb, [], [], 0.5, exc_from, [])


# ===========================================================================
# CpHSimulation integration -- synthetic chain
# ===========================================================================

def test_cphsimulation_switch_updates_live_14_exception():
    system, nb, k14 = _chain_force()
    site = _chain_site()
    sim = CpHSimulation(_chain_topology(), system, createCpHMDIntegrator(), [site],
                        platform=mm.Platform.getPlatformByName("Reference"), referenceEnergies=ReferenceEnergies())
    nbf, ctx = sim.nonbondedForce, sim.context

    # State 0 (the reference) is protonated. The switch is driven by the exception's global
    # parameter, so the live value is the *effective* chargeProd (base + offset), not the base
    # that getExceptionParameters returns.
    assert effective_exception_chargeprod(nbf, ctx, k14) == pytest.approx(SCEE * 0.5 * 0.2)  # protonated
    sim.protonation.setState(0, 1)
    assert effective_exception_chargeprod(nbf, ctx, k14) == pytest.approx(0.0)               # deprotonated
    sim.protonation.setState(0, 0)
    assert effective_exception_chargeprod(nbf, ctx, k14) == pytest.approx(SCEE * 0.5 * 0.2)  # back on
    # An exclusion (exception 0 == the 0-1 pair) is never given an offset and stays fully zero.
    assert effective_exception_chargeprod(nbf, ctx, 0) == pytest.approx(0.0)


# ===========================================================================
# CpHSimulation integration -- real AMBER residues (genuine dummy/titratable protons)
# ===========================================================================

# Every constant-pH residue with an ACE-<res>-NME AMBER reference, paired with the
# ``amber_input`` kwargs used to build it: all go through the genuine "user supplies a PDB"
# path (strip the titratable protons, relabel to a standard name, rebuild connectivity from
# PDB templates, let the modeller re-add hydrogens -- HIP included, since the modeller forces
# the doubly-protonated HIP variant when adding histidine hydrogens).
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
    Build a CpHSimulation for ``ACE-<cph_name>-NME`` from the AMBER reference.

    ``amber_kwargs`` selects the input flavor (see :data:`_RESIDUES`): the strip + rename +
    ``as_pdb`` path for the genuine user pipeline, or empty for the AMBER-bonded input.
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
    """Recover the force's global Coulomb 1-4 scale from its well-conditioned exceptions."""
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

    # Every state carries the same, non-empty set of switchable 1-4 exceptions.
    counts = {len(state.exceptions) for state in site.protonationStates}
    assert counts == {len(site.protonationStates[0].exceptions)}
    assert 0 not in counts

    # At least one 1-4 turns on from the deprotonated state to a protonated microstate --
    # this is a charge-free syn/anti dummy proton becoming a real proton.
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
    # Exhaustive per-residue check across all six titratable residues (AS4/GL4/CYS/LYS/TYR
    # and HIP): in EVERY protonation state, each captured scaled 1-4 exception's live (effective)
    # chargeProd must equal scee * q_p1 * q_p2 from the force's CURRENT (effective) particle
    # charges -- i.e. the 1-4 electrostatics stay consistent with the particles as the residue
    # (de)protonates. Because the switch is driven by parameter offsets, both are read as
    # base + sum(global * scale); at each pure state they satisfy cp == scee * q1 * q2 exactly.
    # Cycling every state also exercises the offset-driven switch once per residue.
    sim, site, nb = _build_residue_sim(cph_name, amber_kwargs)
    ctx = sim.context

    counts = {len(state.exceptions) for state in site.protonationStates}
    assert counts == {len(site.protonationStates[0].exceptions)}
    assert 0 not in counts, f"{cph_name}: no switchable 1-4 exceptions were captured"

    scee = _extract_coulomb14scale(nb)
    products_per_exc = {}
    for target in range(site.getNumStates()):
        if sim.protonation.getState(0) != target:      # avoid a no-op same-state switch
            sim.protonation.setState(0, target)
        for exc in site.getCurrentState().exceptions:
            k = exc.exceptionIndex
            p1, p2 = nb.getExceptionParameters(k)[:2]
            charge_prod = effective_exception_chargeprod(nb, ctx, k)
            q1 = effective_charge(nb, ctx, p1)
            q2 = effective_charge(nb, ctx, p2)
            assert charge_prod == pytest.approx(scee * q1 * q2, abs=1e-6)
            products_per_exc.setdefault(k, set()).add(round(charge_prod, 6))

    # At least one exception genuinely varied across the states (real state dependence).
    assert any(len(products) > 1 for products in products_per_exc.values()), \
        f"{cph_name}: expected at least one state-dependent 1-4 exception"


@pytest.mark.parametrize("cph_name,amber_kwargs", _RESIDUES, ids=_RESIDUE_IDS)
def test_no_switchable_exception_is_ever_a_pure_exclusion(cph_name, amber_kwargs):
    # Cross-OpenMM-version safety (8.2 in particular): OpenMM freezes the excluded/non-excluded
    # exception partition at Context creation, and 8.2.x forbids updateParametersInContext from
    # moving an exception across it ("The number of non-excluded exceptions has changed"). Every
    # captured 1-4 exception must therefore be non-excluded (chargeProd != 0 OR epsilon != 0) in
    # EVERY state, so the partition is invariant as the residue (de)protonates. The epsilon floor
    # in bindNonbondedExceptions guarantees this; without it a dummy proton's off-state 1-4
    # (chargeProd == epsilon == 0) is a pure exclusion and CpHSimulation construction raises on
    # OpenMM 8.2. (On the lenient 8.5 the raw exception is all-zero but tolerated, so this test
    # is what actually pins the invariant on any version.)
    _sim, site, _nb = _build_residue_sim(cph_name, amber_kwargs)
    for stateIndex, state in enumerate(site.protonationStates):
        for exc in state.exceptions:
            assert not (exc.chargeProduct == 0.0 and exc.epsilon == 0.0), (
                f"{cph_name} state {stateIndex} exception {exc.exceptionIndex} is a pure "
                f"exclusion (chargeProd == epsilon == 0) -- it would flip the Context exclusion "
                f"partition and break updateParametersInContext on OpenMM 8.2."
            )
