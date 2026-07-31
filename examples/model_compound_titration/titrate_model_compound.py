"""
titrate_model_compound.py -- the shortest Protonica example.

Pick a titratable residue below and run. The script builds the capped ACE-<residue>-NME model
compound with build_solvated_model_compound (the SHORT route -- one call does the whole build:
add the titratable protons, solvate in explicit water, minimize), runs constant-pH MD at
pH = the residue's model-compound pKa (Protonica's shipped, calibrated dG_ref titrates it ~50/50),
and writes the sampled protonation states to  protonation_data_ACE-<residue>-NME.pro .

    python titrate_model_compound.py

For the LONG, every-step-spelled-out route on a whole protein, see
examples/anniversary_hewl/run_hewl.py.
"""

# ============================ EDIT ME ============================
residue = "ASP"          # a titratable model compound:  ASP  CYS  GLU  HIS  LYS  TYR
# =================================================================

# Imports
import os
import sys

from openmm import app
from openmm import unit as u

# Make the Protonica package importable straight from a source checkout (no `pip install` needed).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))      # examples/model_compound_titration/ -> repo root
sys.path.insert(0, _ROOT)

from protonica import DATA_DIR                                    # noqa: E402
from protonica.cphforcefield import CpHForceField                 # noqa: E402
from protonica.calibration import build_solvated_model_compound   # noqa: E402

_DATA = DATA_DIR                                                  # bundled inputs: force field, model PDBs

# Titrate AT the residue's model-compound pKa: a correct dG_ref then gives ~50% protonation.
# Histidine is diprotic -- it deprotonates by two parallel microscopic channels (delta and epsilon,
# pKa 6.5 and 7.1). Its 50% point is the MACROSCOPIC pKa, 6.40 = -log10(10^-6.5 + 10^-7.1), where the
# two-channel fraction 1 / (1 + 10^(pH-6.5) + 10^(pH-7.1)) collapses to a monoprotic 1 / (1 + 10^(pH-6.40));
# the arithmetic mean 6.8 would sit at only ~29% protonated. So histidine uses 6.40 here.
MODEL_PKA = {"ASP": 3.9, "CYS": 8.3, "GLU": 4.2, "HIS": 6.40, "LYS": 10.5, "TYR": 10.1}
pH = MODEL_PKA[residue]

# ---- Build the solvated model compound (short route) --------------------
print(f"Building solvated ACE-{residue}-NME")
forcefield = CpHForceField(os.path.join(_DATA, "amber10-constph.xml"))
sim = build_solvated_model_compound(
    app.PDBFile(os.path.join(_DATA, "pdbs", f"ACE-{residue}-NME.pdb")), forcefield,
    hydrodef_xml=os.path.join(_DATA, "carboxylprotons.xml"),
    extra_forcefield_files=["tip3p.xml"],
    padding_nm=1.2,
    temperature=298.15 * u.kelvin,
)

# ---- Titrate at pH = pKa and record -------------------------------------
# The reference energies (dG_ref) that set each residue's intrinsic pKa ship with Protonica, already
# calibrated for the amber10 / TIP3P combination built here -- so ACE-<residue>-NME titrates ~50/50
# at pH = pKa out of the box, with nothing extra to load. (To swap in your own calibration instead,
# see the dG_ref override in examples/anniversary_hewl/run_hewl.py.)
sim.setpH(pH)
print(f"Titrating ACE-{residue}-NME at pH = pKa = {pH:g}")

sim.runCpHMD(20, 1000, record=False)                 # equilibrate (unlogged): 20 sweeps, 2 ps MD each

output = f"protonation_data_ACE-{residue}-NME.pro"   # written to the current directory
sim.openProtonationLog(output, system_name=f"ACE-{residue}-NME", overwrite=True)
sim.runCpHMD(500, 1000, record=True)                 # production (logged): 500 sweeps
sim.closeProtonationLog()

print(f"Done. Acceptance rate {sim.acceptance_rate:.2f}  ->  {output}")
