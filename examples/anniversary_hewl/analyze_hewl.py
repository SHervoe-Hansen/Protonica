"""
analyze_hewl.py -- titration curves and fitted pKa from a HEWL constant-pH pH sweep.

Reads the protonation logs written by ``run_hewl.py`` (one ``protonation_data_pH_*.pro`` per pH), or
the replica logs of a pH replica-exchange run (``--pattern 'job*_replica_*.pro'``), and
hands them to :mod:`protonica.analysis`, which regroups the records by pH, computes each site's
protonated fraction with a block error bar, fits a Hill titration curve

        f_protonated(pH) = 1 / (1 + 10^( n (pH - pKa) ))

and reports the fitted pKa against the experimental values below. Writes to --results-dir:

    hewl_titration.csv          per-site, per-pH fraction + block SEM + transition count
    hewl_pka.json               fitted pKa / n / CI per site, with the reference comparison
    hewl_titration_curves.png   one titration panel per site (only if matplotlib is installed)

    python analyze_hewl.py            # run in the directory that holds the .pro logs

The same analysis, without the HEWL reference, is ``protonica analyze "logs/*.pro"``.
"""
import argparse
import os
import sys

from protonica import TitrationCurves

# Experimental HEWL pKa -- APPROXIMATE literature values, keyed by residue sequence number. They are a
# convenience reference for the comparison table/plot ONLY: check or replace them before drawing
# conclusions. Those of the acids and His15 are NMR values, the ones that ../protein_ph_remd/README.md
# lists as well; a paper to check them against is Webb et al., Proteins 2011, 79, 685. Values above ~10
# (Tyr20, Tyr53) are at or beyond the last pH of the runs and are especially uncertain; Lys per-residue
# pKa are not reliably resolved individually and are left as None. Edit freely.
REFERENCE_PKA = {
    7: 2.6, 15: 5.5, 18: 2.8, 20: 10.3, 23: 9.8, 35: 6.1, 48: 1.4, 52: 3.6,
    53: 12.1, 66: 1.2, 87: 2.2, 101: 4.5, 119: 3.5,
    1: None, 13: None, 33: None, 96: None, 97: None, 116: None,
}


def main(argv=None):
    p = argparse.ArgumentParser(description="HEWL titration curves + fitted pKa from a pH sweep.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results-dir", default=".",
                   help="folder with the protonation logs (also where the CSV/JSON/PNG are written)")
    p.add_argument("--burnin", type=float, default=0.4, help="analysis burn-in fraction per pH")
    p.add_argument("--out-prefix", default="hewl", help="basename prefix for the CSV/JSON/PNG")
    p.add_argument("--pattern", default="protonation_data_pH_*.pro",
                   help="log filename glob; for pH replica exchange use the replica logs, e.g. "
                        "'job*_replica_*.pro' (records are grouped by their own pH)")
    args = p.parse_args(argv)

    logs = os.path.join(args.results_dir, args.pattern)
    curves = TitrationCurves.fromLogs(logs, burnin=args.burnin)
    print(f"{curves.numLogs} logs · pH {', '.join(f'{v:g}' for v in curves.pHValues)} · "
          f"{len(curves.sites)} sites")
    curves.printTable(REFERENCE_PKA, title="HEWL pKa")

    prefix = os.path.join(args.results_dir, args.out_prefix)
    curves.writeCSV(f"{prefix}_titration.csv")
    curves.writeJSON(f"{prefix}_pka.json", REFERENCE_PKA,
                      report="Protonica HEWL titration -- fitted pKa",
                      reference_pKa_note="APPROXIMATE NMR-literature values; verify/replace "
                                         "(see REFERENCE_PKA).")
    wrote = [f"{prefix}_titration.csv", f"{prefix}_pka.json"]
    if curves.plot(f"{prefix}_titration_curves.png", REFERENCE_PKA, title="HEWL titration curves"):
        wrote.append(f"{prefix}_titration_curves.png")
    print("\nwrote " + ", ".join(wrote))
    return 0


if __name__ == "__main__":
    sys.exit(main())
