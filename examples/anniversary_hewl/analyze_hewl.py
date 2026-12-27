"""
Calculate the titration curves and pKa values of HEWL from runs at several pH values.

The script reads the protonation logs of ``run_hewl.py``, with one ``protonation_data_pH_*.pro`` for
each pH. It can also read the logs of a pH replica exchange (``--pattern 'job*_replica_*.pro'``).
:mod:`protonica.analysis` groups the records by pH and calculates the protonated fraction of each
site with its block error. It then fits a Hill titration curve::

        f_protonated(pH) = 1 / (1 + 10^( n (pH - pKa) ))

The script compares the fitted pKa values with the experimental values below. It writes three files
into ``--results-dir``::

    hewl_titration.csv          fraction, block error and number of transitions for each site and pH
    hewl_pka.json               pKa with its error, Hill coefficient and reference pKa of each site
    hewl_titration_curves.png   one panel for each site (only if matplotlib is installed)

Run it in the folder that contains the logs::

    python analyze_hewl.py

The command ``protonica analyze "logs/*.pro"`` makes the same analysis without the experimental
values.
"""
import argparse
import os
import sys

from protonica import TitrationCurves

# Experimental pKa values of hen egg-white lysozyme by residue number, for the table and the plot.
# Those of the acids and of His15 were measured by NMR (Webb et al., Proteins 2011, 79, 685). Those
# of the tyrosines are from Kuramitsu and Hamaguchi (J. Biochem. 1980, 87, 1215). The lysines have
# pKa values of 10.3 to 10.8 in the second paper, but they are left out here. Like Tyr20 and Tyr53,
# they titrate above the last pH of the runs, where a fitted pKa says little.
REFERENCE_PKA = {
    7: 2.6, 15: 5.5, 18: 2.8, 20: 10.3, 23: 9.8, 35: 6.1, 48: 1.4, 52: 3.6,
    53: 12.1, 66: 1.2, 87: 2.2, 101: 4.5, 119: 3.5,
    1: None, 13: None, 33: None, 96: None, 97: None, 116: None,
}


def main(argv=None):
    p = argparse.ArgumentParser(description="Fit the titration curves and pKa values of lysozyme from a pH sweep.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results-dir", default=".",
                   help="folder with the protonation logs, in which the CSV, JSON and PNG files are written as "
                        "well")
    p.add_argument("--burnin", type=float, default=0.4, help="fraction of the run at each pH that is discarded as "
                                                             "equilibration")
    p.add_argument("--out-prefix", default="hewl", help="beginning of the names of the CSV, JSON and PNG files")
    p.add_argument("--pattern", default="protonation_data_pH_*.pro",
                   help="pattern for the names of the logs. For a pH replica exchange, use the logs of the "
                        "replicas, for example 'job*_replica_*.pro' (the records are grouped by the pH that they "
                        "contain)")
    args = p.parse_args(argv)

    logs = os.path.join(args.results_dir, args.pattern)
    curves = TitrationCurves.fromLogs(logs, burnin=args.burnin)
    print(f"{curves.numLogs} logs, pH {', '.join(f'{v:g}' for v in curves.pHValues)}, "
          f"{len(curves.sites)} sites")
    curves.printTable(REFERENCE_PKA, title="HEWL pKa")

    prefix = os.path.join(args.results_dir, args.out_prefix)
    curves.writeCSV(f"{prefix}_titration.csv")
    curves.writeJSON(f"{prefix}_pka.json", REFERENCE_PKA,
                      report="Fitted pKa values of lysozyme (HEWL)",
                      reference_pKa_note="Webb et al., Proteins 2011, 79, 685 (acids, His15) and Kuramitsu and "
                                         "Hamaguchi, J. Biochem. 1980, 87, 1215 (tyrosines)")
    wrote = [f"{prefix}_titration.csv", f"{prefix}_pka.json"]
    if curves.plot(f"{prefix}_titration_curves.png", REFERENCE_PKA, title="HEWL titration curves"):
        wrote.append(f"{prefix}_titration_curves.png")
    print("\nwrote " + ", ".join(wrote))
    return 0


if __name__ == "__main__":
    sys.exit(main())
