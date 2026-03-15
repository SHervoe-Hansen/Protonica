from openmm import app
import openmm as mm
from OpenCpH.protonationbuilder import ProtonationBuilder
from OpenCpH.cphforcefield import CpHForceField
from OpenCpH.cphsimulation import CpHSimulation

def test_protonation_state_switching_energy_runs():
    pdb = app.PDBFile("tests/pdbs/ACE-ASP-NME_noH_testing.pdb")
    cph_ff = CpHForceField("data/amber10-constph.xml")

    builder = ProtonationBuilder(pdb, cph_ff, hydrodef_xml="data/carboxylprotons.xml")
    sites = builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True)

    topology = builder.getTopology()
    positions = builder.getPositions()

    system = cph_ff.createSystem(topology)
    integrator = mm.LangevinMiddleIntegrator(298, 1, 2)
    sim = CpHSimulation(topology, system, integrator, sites)

    sim.context.setPositions(positions)
    sim.setpH(7.0)

    # Ensure each protonation state produces *some energy* and doesn't crash
    for state_index in range(len(sites[0].states)):
        sim.setProtonationStateVector([state_index])
        energy = sim.context.getState(getEnergy=True).getPotentialEnergy()
        assert energy._value is not None
