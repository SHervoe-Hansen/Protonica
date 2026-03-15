from openmm import app
import openmm as mm
from OpenCpH.protonationbuilder import ProtonationBuilder
from OpenCpH.cphforcefield import CpHForceField

def test_initialize_titration_sites_full_pipeline():
    pdb = app.PDBFile("tests/pdbs/ACE-ASP-NME_noH_testing.pdb")
    cph_ff = CpHForceField("data/amber10-constph.xml")

    builder = ProtonationBuilder(pdb, cph_ff, hydrodef_xml="data/carboxylprotons.xml")
    sites = builder.initializeTitrationSites([1], add_hydrogen=True, auto_fix_h=True)

    positions = builder.getPositions()
    topology = builder.getTopology()

    system = cph_ff.createSystem(topology)
    assert system.getNumParticles() == len(list(topology.atoms()))

    assert len(sites) == 1
    assert sites[0].residue_name in {"AS4", "ASP"}
