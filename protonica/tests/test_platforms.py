"""
Which platform and precision a Context uses (protonica/_platforms.py).

The GPUs are replaced by stand-in platforms that report the same things as OpenMM's platforms and
their devices. See test_cuda_platform.py for tests on a real GPU.
"""
import types
import warnings

import openmm as mm
import openmm.unit as u
import pytest

from protonica import CpHSimulation, NCMCEngine, ReferenceEnergies, _platforms, cphsimulation, hybrid
from protonica._platforms import inMixedPrecision
from protonica.hybrid import HybridGBEngine
from protonica.integrator import createCpHMDIntegrator
from protonica.moves import MoveSet
from protonica.tests.test_cphsimulation import _as4_pieces


class _Platform:
    """A platform whose device computes in ``precisions``, where an empty tuple means there is no
    device.

    Without ``precisions`` the platform has no choice of precision. It cannot compute the forces of
    the class ``lacks``."""

    def __init__(self, name, speed, precisions=None, default="single", lacks=()):
        self.name, self.speed, self.precisions, self.default, self.lacks = name, speed, precisions, default, lacks

    def getName(self):
        return self.name

    def getSpeed(self):
        return self.speed

    def getPropertyNames(self):
        return ("Threads",) if self.precisions is None else ("DeviceIndex", "Precision")

    def getPropertyDefaultValue(self, name):
        assert name in self.getPropertyNames()              # here OpenMM raises its own error
        return self.default


@pytest.fixture
def installed(monkeypatch):
    """Replace the available platforms with the given ones.

    ``installed(platform, ...)`` returns the list of platforms that are tried."""
    monkeypatch.delenv("OPENMM_DEFAULT_PLATFORM", raising=False)

    def install(*platforms):
        tried = []

        def refusal(platform, properties, system=None):
            tried.append((platform.getName(), dict(properties)))
            if system is not None and any(isinstance(force, platform.lacks) for force in system.getForces()):
                return mm.OpenMMException(f"{platform.getName()} does not support all required kernels")
            asked = properties.get("Precision", platform.default)
            if platform.precisions is None or asked in platform.precisions:
                return None
            return mm.OpenMMException("No compatible device is available")

        registry = types.SimpleNamespace(
            getNumPlatforms=lambda: len(platforms), getPlatform=lambda index: platforms[index],
            getPlatformByName=lambda name: {platform.getName(): platform for platform in platforms}[name])
        monkeypatch.setattr(_platforms, "mm", types.SimpleNamespace(Platform=registry))
        monkeypatch.setattr(_platforms, "_refusal", refusal)
        return tried
    return install


ALL = ("single", "mixed", "double")
CPU = _Platform("CPU", 10.0)


@pytest.mark.parametrize("given, chosen", [
    (None, {"Precision": "mixed"}),
    ({}, {"Precision": "mixed"}),
    ({"DeviceIndex": "1"}, {"DeviceIndex": "1", "Precision": "mixed"}),
    ({"Precision": "single"}, {"Precision": "single"}),
    ({"Precision": "double"}, {"Precision": "double"}),
    ({"DeviceIndex": "1", "CudaPrecision": "double"}, {"DeviceIndex": "1", "CudaPrecision": "double"}),
])
def test_gpu_defaults_to_mixed_precision(installed, given, chosen):
    cuda = _Platform("CUDA", 100.0, ALL)
    tried = installed(cuda, CPU)
    before = None if given is None else dict(given)
    assert inMixedPrecision(cuda, given) == (cuda, chosen)
    assert given == before                                  # the dictionary of the caller is not changed
    assert tried == [("CUDA", chosen)]                      # here the missing device is found, whatever the request is


def test_default_precision_setting_is_kept(installed):
    cuda = _Platform("CUDA", 100.0, ALL, default="double")
    installed(cuda, CPU)
    assert inMixedPrecision(cuda) == (cuda, {})
    assert inMixedPrecision(None) == (cuda, {})


def test_platform_without_precision_gets_no_property(installed):
    tried = installed(CPU)
    assert inMixedPrecision(CPU, {"Threads": "2"}) == (CPU, {"Threads": "2"})
    assert inMixedPrecision(CPU) == (CPU, {}) and tried == [("CPU", {"Threads": "2"}), ("CPU", {})]


@pytest.mark.parametrize("devices, taken", [
    ({"CUDA": ALL, "OpenCL": ALL}, "CUDA"),
    ({"CUDA": (), "OpenCL": ALL}, "OpenCL"),
    ({"CUDA": (), "OpenCL": ()}, "CPU"),
])
def test_fastest_working_platform_is_chosen(installed, devices, taken):
    # The order in which OpenMM lists the platforms does not matter. A platform can be installed
    # although its device is missing, as on the login node of a cluster.
    gpus = [_Platform(name, speed, devices[name]) for name, speed in (("OpenCL", 50.0), ("CUDA", 100.0))]
    installed(_Platform("Reference", 1.0), *gpus, CPU)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        platform, properties = inMixedPrecision(None)
    assert platform.getName() == taken
    assert properties == ({} if taken == "CPU" else {"Precision": "mixed"})


def test_broken_default_platform_is_skipped(installed):
    installed(_Platform("CUDA", 100.0, (), default="double"), CPU)
    assert inMixedPrecision(None) == (CPU, {})


def test_platform_lacking_a_force_is_skipped(installed):
    # The force may be one from a plugin. The fastest platform is chosen that can compute the whole
    # System, not just a single particle.
    system = mm.System()
    system.addForce(mm.CustomExternalForce("0"))
    cuda = _Platform("CUDA", 100.0, ALL, lacks=mm.CustomExternalForce)
    tried = installed(cuda, CPU, _Platform("Reference", 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                      # the precision is not the problem here
        assert inMixedPrecision(None, system=system) == (CPU, {})
    assert tried == [("CUDA", {"Precision": "mixed"}), ("CUDA", {"Precision": "single"}), ("CPU", {})]
    assert inMixedPrecision(None, system=mm.System()) == (cuda, {"Precision": "mixed"})


def test_openmm_error_is_raised_if_no_platform_works(installed):
    installed(_Platform("CUDA", 100.0, ()), _Platform("CPU", 10.0, lacks=mm.CustomExternalForce))
    system = mm.System()
    system.addForce(mm.CustomExternalForce("0"))
    with pytest.raises(mm.OpenMMException, match="CPU does not support all required kernels"):
        inMixedPrecision(None, system=system)


def test_single_precision_gpu_is_skipped_with_warning(installed):
    apple = _Platform("OpenCL", 50.0, ("single",))
    installed(CPU, apple)
    with pytest.warns(UserWarning, match="GPU of the OpenCL platform only supports single precision") as caught:
        assert inMixedPrecision(None) == (CPU, {})
    warning, = caught
    assert warning.filename == __file__ and "The CPU platform is used instead" in str(warning.message)


def test_named_single_precision_gpu_is_refused(installed, monkeypatch):
    # Only this platform was requested, so no other one is used. The message says how to proceed,
    # and that way works.
    apple = _Platform("OpenCL", 50.0, ("single",))
    installed(CPU, apple)
    message = 'The device of the OpenCL platform only supports single precision.*getPlatformByName."CPU".' \
              '.*platform=Platform.getPlatformByName."OpenCL"., platformProperties={"Precision": "single"}'
    with pytest.raises(ValueError, match=message):
        inMixedPrecision(apple)
    monkeypatch.setenv("OPENMM_DEFAULT_PLATFORM", "OpenCL")
    with pytest.raises(ValueError, match=message):
        inMixedPrecision(None)
    assert inMixedPrecision(apple, {"Precision": "single"}) == (apple, {"Precision": "single"})
    assert inMixedPrecision(CPU) == (CPU, {})


def test_broken_named_platform_raises_openmm_error(installed):
    cuda = _Platform("CUDA", 100.0, ())
    installed(cuda, CPU)
    with pytest.raises(mm.OpenMMException, match="No compatible device is available"):
        inMixedPrecision(cuda)


def test_environment_default_platform_counts_as_named(installed, monkeypatch):
    opencl = _Platform("OpenCL", 50.0, ALL)
    installed(_Platform("CUDA", 100.0, ALL), opencl, CPU)
    monkeypatch.setenv("OPENMM_DEFAULT_PLATFORM", "OpenCL")
    assert inMixedPrecision(None) == (opencl, {"Precision": "mixed"})
    monkeypatch.setenv("OPENMM_DEFAULT_PLATFORM", "")       # an empty value names no platform
    assert inMixedPrecision(None)[0].getName() == "CUDA"


def test_platform_properties_without_platform_are_refused():
    with pytest.raises(ValueError, match="platformProperties= belongs to a specific platform"):
        inMixedPrecision(None, {"DeviceIndex": "1"})


def test_chosen_platform_matches_openmm_default(monkeypatch):
    # With the real OpenMM and whatever is installed, both without a named platform and with one
    # from the environment.
    def taken():
        system = mm.System()
        system.addParticle(1.0)
        return mm.Context(system, mm.VerletIntegrator(0.001)).getPlatform().getName()

    platform, properties = inMixedPrecision(None)
    assert platform.getName() == taken()
    assert properties == ({"Precision": "mixed"} if "Precision" in platform.getPropertyNames() else {})
    monkeypatch.setenv("OPENMM_DEFAULT_PLATFORM", "Reference")
    assert inMixedPrecision(None)[0].getName() == taken() == "Reference"


def test_refusal_probe_uses_one_particle_or_system():
    reference = mm.Platform.getPlatformByName("Reference")
    assert _platforms._refusal(reference, {}) is None
    with pytest.raises(mm.OpenMMException, match="Illegal property name"):
        inMixedPrecision(reference, {"Precision": "mixed"})
    system = mm.System()
    system.addParticle(1.0)
    assert _platforms._refusal(reference, {}, system) is None
    system.addForce(mm.CustomExternalForce("no_such_parameter*x"))
    system.getForce(0).addParticle(0, [])
    assert "no_such_parameter" in str(_platforms._refusal(reference, {}, system))


# ---------------------------------------------------------------------------
# Platform choice in the simulation and the hybrid engine
# ---------------------------------------------------------------------------

def _simulation(pieces=None, integrator=None, **settings):
    system, topology, site = pieces or _as4_pieces()
    return CpHSimulation(topology, system, integrator or createCpHMDIntegrator(), [site], pH=4.0,
                         engine=settings.pop("engine", NCMCEngine(perturbationSteps=2, propagationSteps=2)),
                         moveSet=MoveSet(pairProbability=0.0), referenceEnergies=ReferenceEnergies({"AS4": 0.0}), **settings)


def test_simulation_uses_chosen_platform_and_properties(monkeypatch):
    cpu, asked = mm.Platform.getPlatformByName("CPU"), []

    def settled(platform, properties, system, stacklevel):
        asked.append((platform, properties, system))
        warnings.warn("a GPU is passed over", UserWarning, stacklevel=stacklevel)
        return cpu, {"Threads": "1"}

    programs = []
    needed = cphsimulation.steppedSwitchNeeded
    monkeypatch.setattr(cphsimulation, "inMixedPrecision", settled)
    monkeypatch.setattr(cphsimulation, "steppedSwitchNeeded",
                        lambda system, platform: programs.append(platform.getName()) or needed(system, platform))
    pieces = _as4_pieces()
    with pytest.warns(UserWarning, match="a GPU is passed over") as caught:
        simulation = _simulation(pieces)
    assert caught[0].filename == __file__ and asked == [(None, None, pieces[0])]
    platform = simulation.context.getPlatform()
    assert platform.getName() == "CPU" and platform.getPropertyValue(simulation.context, "Threads") == "1"
    assert programs == ["CPU"]                              # the switch program is built for that platform


@pytest.mark.parametrize("ofTheHybridEngine", [False, True])
@pytest.mark.parametrize("wrong, error, message", [
    ({"platformProperties": {"DeviceIndex": "0"}}, ValueError, "belongs to a specific platform"),
    ({"platform": "Reference", "platformProperties": {"Precision": "mixed"}}, mm.OpenMMException, "Illegal property"),
])
def test_refused_platform_leaves_system_unchanged(ofTheHybridEngine, wrong, error, message):
    # The same call can then be made again with the same System, integrator and sites.
    from protonica.tests.test_hybrid import _vacuum_compound
    reference = mm.Platform.getPlatformByName("Reference")
    if "platform" in wrong:
        wrong = {**wrong, "platform": reference}
    system, topology, _, sites = _vacuum_compound("AS4")
    integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1.0 / u.picosecond, 1.0 * u.femtosecond)

    def simulation(engine, **settings):
        return CpHSimulation(topology, system, integrator, sites, pH=4.0, engine=engine,
                             referenceEnergies=ReferenceEnergies({"AS4": 0.0}), **settings)

    before = mm.XmlSerializer.serialize(system)
    with pytest.raises(error, match=message):
        if ofTheHybridEngine:                               # the GB model is built after the System has been changed
            simulation(HybridGBEngine(**wrong), platform=reference)
        else:
            simulation(NCMCEngine(), **wrong)
    assert mm.XmlSerializer.serialize(system) == before
    assert simulation(HybridGBEngine(), platform=reference).integrator is integrator


@pytest.mark.parametrize("own, asked", [
    ({}, ("Reference", {})),
    ({"platformProperties": {"Threads": "1"}, "platform": "CPU"}, ("CPU", {"Threads": "1"})),
])
def test_gb_context_platform_is_chosen_the_same_way(monkeypatch, own, asked):
    # The GB model decides every move of the hybrid engine. It runs on its own platform or device if
    # one is named.
    from protonica.tests.test_hybrid import _vacuum_compound
    if "platform" in own:
        own = {**own, "platform": mm.Platform.getPlatformByName(own["platform"])}
    seen = []
    monkeypatch.setattr(hybrid, "inMixedPrecision", lambda platform, properties: seen.append(
        (platform.getName(), dict(properties or {}))) or (mm.Platform.getPlatformByName("CPU"), {"Threads": "2"}))
    system, topology, _, sites = _vacuum_compound("AS4")
    simulation = CpHSimulation(topology, system, createCpHMDIntegrator(), sites, pH=4.0, engine=HybridGBEngine(**own),
                               platform=mm.Platform.getPlatformByName("Reference"),
                               referenceEnergies=ReferenceEnergies({"AS4": 0.0}))
    context = simulation.titration.move.gbModel.context
    assert seen == [asked]                                  # (called once, when the GB model is made)
    assert context.getPlatform().getPropertyValue(context, "Threads") == "2"
