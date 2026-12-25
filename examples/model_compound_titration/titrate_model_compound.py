"""
titrate_model_compound.py -- the shortest Protonica example.

Pick a titratable residue and a titration engine below and run. The script builds the capped
ACE-<residue>-NME model compound with buildSolvatedModelCompound (the SHORT route: one call adds
the titratable protons, solvates in explicit water, minimizes and relaxes the density at 1 bar),
runs constant-pH MD at the pH where the residue is half protonated, writes the sampled protonation
states to  protonation_data_ACE-<residue>-NME.pro , and reports the protonated fraction. With the
shipped, calibrated reference energies it comes out close to 0.5.

    python titrate_model_compound.py

For a whole protein over a range of pH, see examples/protein_ph_remd/.
"""

# ============================ EDIT ME ============================
residue = "ASP"          # a titratable model compound:  ASP  CYS  GLU  HIS  LYS  TYR
engineName = "ncmc"      # "ncmc" (nonequilibrium switches) or "hybrid" (Amber's explicit/GB scheme)
# =================================================================

# Imports
import json
import math
import os
import sys

from openmm import Platform, app
from openmm import unit as u

# Make the Protonica package importable straight from a source checkout (no `pip install` needed).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))      # examples/model_compound_titration/ -> repo root
sys.path.insert(0, _ROOT)

from protonica import DATA_DIR, CpHForceField, NCMCEngine, ProtonationReporter, TitrationCurves  # noqa: E402
from protonica.calibration import buildSolvatedModelCompound   # noqa: E402
from protonica.hybrid import HybridGBEngine                      # noqa: E402
from protonica.modeller import TITRATABLE_NAME_MAP                # noqa: E402

_DATA = str(DATA_DIR)                                             # bundled force field, model PDBs, pKa

# Titrate where the residue is half protonated: its model-compound pKa, read from the pKa table the
# simulation itself uses (protonica/data/pKa.json). Histidine deprotonates by two parallel channels
# (HD1 and HE2), so its half point is the MACROSCOPIC pKa, -log10(10^-pKa1 + 10^-pKa2) = 6.40 for
# 6.5 and 7.1, not their mean.
with open(os.path.join(_DATA, "pKa.json"), encoding="utf-8") as handle:
    channels = json.load(handle)["residues"][TITRATABLE_NAME_MAP[residue]]
pH = -math.log10(sum(10.0 ** -pka for pka in channels.values()))

# A GPU has to compute in mixed precision: the work of a switch is a sum of small differences between
# large energies, which OpenMM's default there, single precision, biases.
try:
    platform, properties = Platform.getPlatformByName("CUDA"), {"Precision": "mixed"}
except Exception:                                                 # none here: OpenMM takes what there is
    platform, properties = None, None

# ---- Build the solvated model compound (short route) --------------------
# The shipped reference energies were calibrated at 1 bar, so the box is relaxed to that density
# (100 ps at constant pressure) and the barostat stays on: a density mismatch with the calibration
# would shift the titration by a sizeable fraction of a pKa unit.
print(f"Building solvated ACE-{residue}-NME  (engine: {engineName})")
forcefield = CpHForceField(os.path.join(_DATA, "amber10-constph.xml"))
sim = buildSolvatedModelCompound(
    app.PDBFile(os.path.join(_DATA, "pdbs", f"ACE-{residue}-NME.pdb")), forcefield,
    extraForcefieldFiles=["tip3p.xml"],
    padding=1.2 * u.nanometer,
    temperature=298.15 * u.kelvin,
    pressure=1.0 * u.bar, equilibrationSteps=50_000,
    platform=platform, platformProperties=properties,
    # The hybrid engine decides each move in Generalized Born (Amber's igb=2, saltcon 0.1 M) and
    # reads its own shipped reference energies; the NCMC engine switches the charges over 40 ps.
    engine=HybridGBEngine() if engineName == "hybrid" else NCMCEngine(),
)

# ---- Titrate at the half point and record -------------------------------
# The reference energies (dG_ref) that set each residue's intrinsic pKa ship with Protonica, calibrated
# for the amber10 / TIP3P combination built here and for each engine, so nothing extra is loaded.
sim.pH = pH
print(f"Titrating ACE-{residue}-NME at pH {pH:.2f}  (seed of the random numbers: {sim.seed})")

# A hybrid sweep costs a few GB energy evaluations; an NCMC sweep a 40 ps switch. Sample accordingly.
sweeps, md_steps = (20_000, 250) if engineName == "hybrid" else (500, 1000)
sim.titrationInterval = md_steps                       # run() makes a titration sweep every md_steps
sim.run(sweeps // 25 * md_steps)                       # equilibrate (nothing is recorded yet)

# From here on the protonation states are recorded, every md_steps, like a trajectory's frames.
output = f"protonation_data_ACE-{residue}-NME.pro"     # written to the current directory
sim.reporters.append(ProtonationReporter(output, md_steps, systemName=f"ACE-{residue}-NME"))
sim.run(sweeps * md_steps)                             # production
print(f"Done, {sim.getTitrationStatistics()}  ->  {output}")

# ---- Read the log back ---------------------------------------------------
point = TitrationCurves.fromLogs(output).sites[0].points[0]
print(f"Protonated fraction at pH {point.pH:.2f}: {point.fraction:.3f} +/- {point.sem:.3f} "
      f"({point.numTransitions} transitions; {point.verdict})")
