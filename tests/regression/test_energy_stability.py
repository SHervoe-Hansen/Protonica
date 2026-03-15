from openmm import app
import openmm as mm
from OpenCpH.protonationbuilder import ProtonationBuilder
from OpenCpH.cphforcefield import CpHForceField
from OpenCpH.cphsimulation import CpHSimulation

def test_energy_stability_repeated_h_addition():
    cph_ff = CpHForceField("data/amber10-constph.xml")
    pdb = app.PDBFile("tests/pdbs/ACE-ASP-NME_noH_testing.pdb")
    ref_energies = []

    for _ in range(20):  # repeat builder 20x
        builder = ProtonationBuilder(pdb, cph_ff, hydrodef_xml="data/carboxylprotons.xml")
        sites = builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True)

        topology = builder.getTopology()
        positions = builder.getPositions()

        system = cph_ff.createSystem(topology)
        integrator = mm.LangevinMiddleIntegrator(298, 1, 2)
        sim = CpHSimulation(topology, system, integrator, sites)

        sim.context.setPositions(positions)
        sim.setProtonationStateVector([0])  # protonation state 0

        E = sim.context.getState(getEnergy=True).getPotentialEnergy()._value
        ref_energies.append(E)

    # All energies must be numerically identical within tolerance
    assert np.std(ref_energies) < 1e-6
