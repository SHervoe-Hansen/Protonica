"""
titrate_model_compound.py -- the shortest Protonica example.

Pick a titratable residue and a titration engine below and run. The script builds the capped
ACE-<residue>-NME model compound with build_solvated_model_compound (the SHORT route: one call adds
the titratable protons, solvates in explicit water, minimizes and relaxes the density at 1 bar),
runs constant-pH MD at the pH where the residue is half protonated, writes the sampled protonation
states to  protonation_data_ACE-<residue>-NME.pro , and reports the protonated fraction. With the
shipped, calibrated reference energies it comes out close to 0.5.

    python titrate_model_compound.py

For a whole protein over a range of pH, see examples/protein_ph_remd/.
"""

# ============================ EDIT ME ============================
residue = "ASP"          # a titratable model compound:  ASP  CYS  GLU  HIS  LYS  TYR
engine = "ncmc"          # "ncmc" (nonequilibrium switches) or "hybrid" (Amber's explicit/GB scheme)
# =================================================================

# Imports
import json
import math
import os
import sys

from openmm import app
from openmm import unit as u

# Make the Protonica package importable straight from a source checkout (no `pip install` needed).
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))      # examples/model_compound_titration/ -> repo root
sys.path.insert(0, _ROOT)

from protonica import DATA_DIR                                    # noqa: E402
from protonica.analysis import TitrationCurves                    # noqa: E402
from protonica.calibration import build_solvated_model_compound   # noqa: E402
from protonica.cphforcefield import CpHForceField                 # noqa: E402
from protonica.hybrid import HybridGBOptions                      # noqa: E402
from protonica.protonationbuilder import TITRATABLE_NAME_MAP      # noqa: E402

_DATA = str(DATA_DIR)                                             # bundled force field, model PDBs, pKa

# Titrate where the residue is half protonated: its model-compound pKa, read from the pKa table the
# simulation itself uses (protonica/data/pKa.json). Histidine deprotonates by two parallel channels
# (HD1 and HE2), so its half point is the MACROSCOPIC pKa, -log10(10^-pKa1 + 10^-pKa2) = 6.40 for
# 6.5 and 7.1, not their mean.
with open(os.path.join(_DATA, "pKa.json"), encoding="utf-8") as handle:
    channels = json.load(handle)["residues"][TITRATABLE_NAME_MAP[residue]]
pH = -math.log10(sum(10.0 ** -pka for pka in channels.values()))

# ---- Build the solvated model compound (short route) --------------------
# The shipped reference energies were calibrated at 1 bar, so the box is relaxed to that density
# (100 ps at constant pressure) and the barostat stays on: a density mismatch with the calibration
# would shift the titration by a sizeable fraction of a pKa unit.
print(f"Building solvated ACE-{residue}-NME  (engine: {engine})")
forcefield = CpHForceField(os.path.join(_DATA, "amber10-constph.xml"))
sim = build_solvated_model_compound(
    app.PDBFile(os.path.join(_DATA, "pdbs", f"ACE-{residue}-NME.pdb")), forcefield,
    hydrodef_xml=os.path.join(_DATA, "carboxylprotons.xml"),
    extra_forcefield_files=["tip3p.xml"],
    padding_nm=1.2,
    temperature=298.15 * u.kelvin,
    pressure_bar=1.0, equilibration_steps=50_000,
    # The hybrid engine decides each move in Generalized Born (Amber's igb=2, saltcon 0.1 M) and
    # reads its own shipped reference energies; None keeps the default NCMC engine.
    hybrid=HybridGBOptions() if engine == "hybrid" else None,
)

# ---- Titrate at the half point and record -------------------------------
# The reference energies (dG_ref) that set each residue's intrinsic pKa ship with Protonica, calibrated
# for the amber10 / TIP3P combination built here and for each engine, so nothing extra is loaded.
sim.setpH(pH)
print(f"Titrating ACE-{residue}-NME at pH {pH:.2f}")

# A hybrid sweep costs a few GB energy evaluations; an NCMC sweep a 40 ps switch. Sample accordingly.
sweeps, md_steps = (20_000, 250) if engine == "hybrid" else (500, 1000)
sim.runCpHMD(sweeps // 25, md_steps, record=False)     # equilibrate (unlogged)

output = f"protonation_data_ACE-{residue}-NME.pro"     # written to the current directory
sim.openProtonationLog(output, system_name=f"ACE-{residue}-NME", overwrite=True)
sim.runCpHMD(sweeps, md_steps, record=True)            # production (logged)
sim.closeProtonationLog()
print(f"Done. Acceptance rate {sim.acceptance_rate:.2f}  ->  {output}")

# ---- Read the log back ---------------------------------------------------
point = TitrationCurves.from_logs(output).sites[0].points[0]
print(f"Protonated fraction at pH {point.pH:.2f}: {point.fraction:.3f} +/- {point.sem:.3f} "
      f"({point.n_transitions} transitions; {point.verdict})")
