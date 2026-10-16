"""
analyze_hewl.py -- titration curves and fitted pKa from a HEWL constant-pH pH sweep.

Reads every per-pH protonation log written by ``run_hewl.py`` (``protonation_data_pH_*.pro``), and for
each of the 19 titratable sites computes the protonated-macrostate fraction at each pH (with a
moving-block error bar), fits a Hill titration curve

        f_protonated(pH) = 1 / (1 + 10^( n (pH - pKa) ))

by weighted least squares (pure NumPy -- no SciPy), and reports the fitted pKa (and Hill n)
against the experimental reference. Writes three artefacts to --results-dir:

    hewl_titration.csv          per-site, per-pH fraction + block SEM + transition count
    hewl_pka.json               fitted pKa / n / CI per site, with the reference comparison
    hewl_titration_curves.png   one titration panel per site (only if matplotlib is installed)

and prints a pKa table to the terminal. The CSV/JSON are always written; the plot is skipped with
a note if matplotlib is unavailable.

    python analyze_hewl.py            # run in the directory that holds the .pro logs

"protonated" is the max-proton-count macrostate of each residue (AS4/GL4: any of the 4 syn/anti
microstates; HIP: the doubly-protonated ring; LYS: -NH3+; TYR: the phenol), read from the force
field, so it matches run_hewl.py and the calibration exactly.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.abspath(os.path.dirname(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
for _p in (_ROOT, os.path.join(_ROOT, "dev")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from protonica import DATA_DIR                       # noqa: E402
from protonica.cphforcefield import CpHForceField   # noqa: E402
from protonica.io import load_log                    # noqa: E402
from _cphlib import analyze_binary                 # noqa: E402

_XML = os.path.join(DATA_DIR, "amber10-constph.xml")

# Experimental HEWL pKa -- APPROXIMATE literature values from NMR titration studies, keyed by
# residue sequence number. They are a convenience reference for the comparison table/plot ONLY;
# confirm or replace them against your preferred source before drawing conclusions. Values above
# ~10 (e.g. Tyr53) sit above the measured range and are especially uncertain; Lys per-residue pKa
# are not reliably resolved individually and are left as None. Edit freely.
REFERENCE_PKA = {
    7: 2.6, 15: 5.5, 18: 2.8, 20: 10.3, 23: 9.8, 35: 6.1, 48: 1.4, 52: 3.6,
    53: 12.1, 66: 1.6, 87: 2.1, 101: 4.5, 119: 3.2,
    1: None, 13: None, 33: None, 96: None, 97: None, 116: None,
}

# ---- ANSI colors ----------------------------------------------------------------------------
_TTY = sys.stdout.isatty()
def _c(t, code): return f"\033[{code}m{t}\033[0m" if _TTY else str(t)   # noqa: E704
def _bold(t): return _c(t, "1")                                        # noqa: E704
def _dim(t): return _c(t, "2")                                         # noqa: E704
def _red(t): return _c(t, "31")                                        # noqa: E704
def _green(t): return _c(t, "32")                                      # noqa: E704
def _yellow(t): return _c(t, "33")                                     # noqa: E704
def _cyan(t): return _c(t, "36")                                       # noqa: E704


# ---------------------------------------------------------------------------
# Reading the sweep
# ---------------------------------------------------------------------------
def protonated_flag_map(ff):
    """resname -> list mapping state-index to 1 if that state is the max-proton macrostate.

    The 'protonated' macrostate is the one carrying the most titratable protons (AS4/GL4: any of the
    four syn/anti microstates; HIP: the +1 ring; LYS: -NH3+; TYR/CYS: the neutral acid), matching
    _cphlib.protonated_by_max but derived straight from the force field so no simulation is needed.
    """
    out = {}
    for name in ff.listTitratableResidues():
        pcs = [s.proton_count for s in ff.getResidueStates(name)]
        top = max(pcs)
        out[name] = [1 if pc == top else 0 for pc in pcs]
    return out


def read_log(path):
    """One log -> (residues header, records). A record carries the pH it was sampled at."""
    data = load_log(path)
    return data["residues"], data["records"]


def site_stats(residues, series_by_ph, flag_map, burnin):
    """Per-pH state series -> {pH: {residue_index: site_stats}} using the max-proton fraction."""
    out = {}
    for ph, states in series_by_ph.items():
        sites = {}
        for idx_str, meta in residues.items():
            flags = flag_map.get(meta["name"])
            if flags is None:
                continue
            seq = [rec[idx_str] for rec in states]
            stats = analyze_binary([flags[s] for s in seq], burnin=burnin)
            chain = meta.get("chain", "")
            sites[int(idx_str)] = {
                "label": f"{meta['name']} {meta['resSeq']}" + (f" ({chain})" if chain else ""),
                "resname": meta["name"], "resSeq": int(meta["resSeq"]), "chain": chain,
                "f": stats["f"], "sem": stats["sem"], "n_transitions": stats["n_transitions"],
                "verdict": stats["verdict"], "n_samples": len(seq),
            }
        out[ph] = sites
    return out


def collate(results_dir, burnin, pattern="protonation_data_pH_*.pro"):
    """Read every log matching ``pattern`` -> per-site titration curve, sorted by pH.

    Records are grouped by the pH each was sampled at, across all logs, and ordered by MD step
    within a pH. For one constant-pH run per pH (run_hewl.py) that is simply each file; for pH
    replica exchange, whose replicas each visit many pH values, it reassembles each pH's time series
    from whichever replica held that pH at each sweep.
    """
    logs = sorted(glob.glob(os.path.join(results_dir, pattern)))
    if not logs:
        sys.exit(f"No logs found in {results_dir!r} (expected {pattern}). "
                 f"Run run_hewl.py first, once per pH.")
    ff = CpHForceField(_XML)
    flag_map = protonated_flag_map(ff)
    residues, timed = None, {}
    for path in logs:
        header, records = read_log(path)
        if not records:
            print(_yellow(f"  (skipped empty log {os.path.basename(path)})"))
            continue
        if residues is not None and header != residues:
            sys.exit(f"{os.path.basename(path)} titrates other residues than the other logs.")
        residues = header
        for rec in records:
            timed.setdefault(float(rec["pH"]), []).append((rec["step"], rec["states"]))
    series = {ph: [states for _, states in sorted(items, key=lambda x: x[0])]
              for ph, items in timed.items()}
    curves = {}   # residue_index -> {meta..., points: [(pH, f, sem, n_tr, verdict, n_samples)]}
    for ph, sites in site_stats(residues or {}, series, flag_map, burnin).items():
        for idx, s in sites.items():
            c = curves.setdefault(idx, {"label": s["label"], "resname": s["resname"],
                                        "resSeq": s["resSeq"], "chain": s["chain"], "points": []})
            c["points"].append((ph, s["f"], s["sem"], s["n_transitions"], s["verdict"], s["n_samples"]))
    for c in curves.values():
        c["points"].sort(key=lambda r: r[0])
    return curves, sorted(series), len(logs)


# ---------------------------------------------------------------------------
# Hill titration fit  (pure NumPy weighted least squares)
# ---------------------------------------------------------------------------
def _hill(ph, pka, n):
    return 1.0 / (1.0 + 10.0 ** (n * (ph - pka)))


def fit_hill(ph, f, sem):
    """Weighted fit of f = 1/(1+10^(n(pH-pKa))). Returns (pka, pka_sd, n, note).

    Grid seed over (pKa, n) then a damped Gauss-Newton refine; the pKa uncertainty is the
    weighted-least-squares standard error scaled by the reduced chi-square. Robust to curves that
    only partially cross 0.5 within the sampled range (flagged, not silently extrapolated).
    """
    ph = np.asarray(ph, float)
    f = np.asarray(f, float)
    ok = np.isfinite(ph) & np.isfinite(f)
    ph, f = ph[ok], f[ok]
    sem = np.asarray(sem, float)[ok]
    if ph.size < 3:
        return float("nan"), float("nan"), float("nan"), "too few pH points"

    # Inverse-variance weights with a floor so an exact f=0/1 (sem 0 or nan) does not dominate.
    w = 1.0 / np.clip(np.where(np.isfinite(sem), sem, 0.05), 0.02, None) ** 2

    span = f.max() - f.min()
    crosses = f.min() < 0.5 < f.max()

    # Grid seed.
    pka_grid = np.arange(ph.min() - 3.0, ph.max() + 3.0 + 1e-9, 0.1)
    n_grid = np.arange(0.3, 2.51, 0.1)
    best, best_sse = (float(np.median(ph)), 1.0), np.inf
    for pk in pka_grid:
        for nn in n_grid:
            r = _hill(ph, pk, nn) - f
            sse = float(np.sum(w * r * r))
            if sse < best_sse:
                best_sse, best = sse, (pk, nn)
    pka, n = best

    # Damped Gauss-Newton refine.
    ln10 = math.log(10.0)
    lam = 1e-3
    for _ in range(100):
        fm = _hill(ph, pka, n)
        g = fm * (1.0 - fm) * ln10                       # d f / d(-arg)
        j_pka = g * n
        j_n = -g * (ph - pka)
        r = f - fm
        jtwj = np.array([[np.sum(w * j_pka * j_pka), np.sum(w * j_pka * j_n)],
                         [np.sum(w * j_pka * j_n),  np.sum(w * j_n * j_n)]])
        jtwr = np.array([np.sum(w * j_pka * r), np.sum(w * j_n * r)])
        try:
            step = np.linalg.solve(jtwj + lam * np.diag(np.diag(jtwj) + 1e-12), jtwr)
        except np.linalg.LinAlgError:
            break
        pka_new, n_new = pka + step[0], np.clip(n + step[1], 0.1, 5.0)
        if np.sum(w * (_hill(ph, pka_new, n_new) - f) ** 2) <= np.sum(w * r * r):
            pka, n, lam = pka_new, n_new, max(lam * 0.5, 1e-6)
            if abs(step[0]) < 1e-5 and abs(step[1]) < 1e-5:
                break
        else:
            lam = min(lam * 4.0, 1e3)

    # pKa standard error: (JtWJ)^-1 scaled by reduced chi-square.
    fm = _hill(ph, pka, n)
    g = fm * (1.0 - fm) * ln10
    j_pka, j_n = g * n, -g * (ph - pka)
    jtwj = np.array([[np.sum(w * j_pka * j_pka), np.sum(w * j_pka * j_n)],
                     [np.sum(w * j_pka * j_n),  np.sum(w * j_n * j_n)]])
    dof = max(1, ph.size - 2)
    chi2_red = float(np.sum(w * (f - fm) ** 2)) / dof
    try:
        cov = np.linalg.inv(jtwj) * chi2_red
        pka_sd = float(math.sqrt(abs(cov[0, 0])))
    except np.linalg.LinAlgError:
        pka_sd = float("nan")

    note = ""
    if span < 0.3:
        note = "barely titrates in range"
    elif not crosses:
        note = "pKa outside sampled pH (extrapolated)"
    return float(pka), pka_sd, float(n), note


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def write_csv(path, curves):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["residue", "resname", "resSeq", "chain", "pH",
                     "protonated_fraction", "block_sem", "n_transitions", "n_samples", "verdict"])
        for idx in sorted(curves, key=lambda i: curves[i]["resSeq"]):
            c = curves[idx]
            for ph, f, sem, n_tr, verdict, n_samp in c["points"]:
                wr.writerow([c["label"], c["resname"], c["resSeq"], c["chain"], f"{ph:g}",
                             f"{f:.4f}", ("" if not math.isfinite(sem) else f"{sem:.4f}"),
                             n_tr, n_samp, verdict])


def build_pka_table(curves):
    """Fit every site and pair it with the reference pKa. Returns a list of row dicts (sorted)."""
    rows = []
    for idx in sorted(curves, key=lambda i: curves[i]["resSeq"]):
        c = curves[idx]
        ph = [p[0] for p in c["points"]]
        f = [p[1] for p in c["points"]]
        sem = [p[2] for p in c["points"]]
        pka, pka_sd, n, note = fit_hill(ph, f, sem)
        ref = REFERENCE_PKA.get(c["resSeq"])
        delta = (pka - ref) if (ref is not None and math.isfinite(pka)) else None
        rows.append({"residue": c["label"], "resname": c["resname"], "resSeq": c["resSeq"],
                     "chain": c["chain"], "pka_fit": pka, "pka_sd": pka_sd, "hill_n": n,
                     "pka_ref": ref, "delta": delta, "note": note,
                     "curve": [{"pH": p[0], "f": round(p[1], 4),
                                "sem": (None if not math.isfinite(p[2]) else round(p[2], 4)),
                                "n_transitions": p[3]} for p in c["points"]]})
    return rows


def write_json(path, rows, phs, n_logs, burnin):
    payload = {
        "report": "Protonica HEWL titration -- fitted pKa",
        "system": "HEWL (hen egg-white lysozyme, 4LYT)",
        "model": "Hill fit  f_prot(pH) = 1 / (1 + 10^(n (pH - pKa)))",
        "pH_values": phs, "n_logs": n_logs, "analysis_burnin": burnin,
        "reference_pKa_note": "APPROXIMATE NMR-literature values; verify/replace (see REFERENCE_PKA).",
        "sites": [{k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                   for k, v in {**r, "pka_fit": round(r["pka_fit"], 2) if math.isfinite(r["pka_fit"]) else None,
                                "pka_sd": round(r["pka_sd"], 2) if (math.isfinite(r["pka_sd"]) and r["pka_sd"] < 10) else None,
                                "hill_n": round(r["hill_n"], 2) if math.isfinite(r["hill_n"]) else None,
                                "delta": (round(r["delta"], 2) if r["delta"] is not None else None)}.items()}
                  for r in rows],
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")


def plot_curves(path, curves, rows):
    """One titration panel per site (data + fit + fitted/ref pKa). No-op if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print(_yellow("  matplotlib not available — skipping the PNG (CSV + JSON still written). "
                      "pip install matplotlib to get the plot."))
        return False

    rows_by_idx = {r["resSeq"]: r for r in rows}
    ordered = sorted(curves, key=lambda i: curves[i]["resSeq"])
    ncol = 4
    nrow = math.ceil(len(ordered) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 2.5 * nrow), squeeze=False)
    grid = np.linspace(min(p[0] for i in ordered for p in curves[i]["points"]) - 0.5,
                       max(p[0] for i in ordered for p in curves[i]["points"]) + 0.5, 200)
    for ax_i, idx in enumerate(ordered):
        ax = axes[ax_i // ncol][ax_i % ncol]
        c = curves[idx]
        r = rows_by_idx[c["resSeq"]]
        ph = [p[0] for p in c["points"]]
        f = [p[1] for p in c["points"]]
        sem = [p[2] if math.isfinite(p[2]) else 0.0 for p in c["points"]]
        ax.errorbar(ph, f, yerr=sem, fmt="o", ms=4, color="#1f77b4", capsize=2, zorder=3)
        if math.isfinite(r["pka_fit"]):
            ax.plot(grid, _hill(grid, r["pka_fit"], r["hill_n"]), "-", color="#1f77b4", lw=1.5)
            ax.axvline(r["pka_fit"], color="#1f77b4", ls="--", lw=0.8, alpha=0.7)
        if r["pka_ref"] is not None:
            ax.axvline(r["pka_ref"], color="#d62728", ls=":", lw=1.0, alpha=0.8)
        ax.set_title(c["label"] + (f"  pKa {r['pka_fit']:.1f}" if math.isfinite(r["pka_fit"]) else ""),
                     fontsize=9)
        ax.set_ylim(-0.05, 1.05)
        ax.axhline(0.5, color="0.7", lw=0.6, zorder=0)
        ax.tick_params(labelsize=7)
        if ax_i % ncol == 0:
            ax.set_ylabel("prot. frac.", fontsize=8)
        if ax_i // ncol == nrow - 1:
            ax.set_xlabel("pH", fontsize=8)
    for ax_i in range(len(ordered), nrow * ncol):
        axes[ax_i // ncol][ax_i % ncol].axis("off")
    fig.suptitle("HEWL titration curves  (blue = Protonica fit, dashed = fitted pKa, "
                 "red dotted = reference pKa)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def print_table(rows):
    # Justify each cell on its VISIBLE text and only then apply color, so the ANSI escape codes
    # (zero width on screen) never throw off the column alignment in a real terminal.
    print("\n" + _bold(_cyan("━━━ HEWL pKa ━━━")))
    print(_dim(f"  {'residue':<14}{'pKa (fit)':>14}{'pKa (ref)':>11}{'Δ':>8}{'Hill n':>8}   note"))
    for r in rows:
        pka = f"{r['pka_fit']:.2f}" if math.isfinite(r["pka_fit"]) else "--"
        # A near-flat/unconstrained curve gives a meaningless huge SE -- drop it (the note flags why).
        sd = f"±{r['pka_sd']:.2f}" if (math.isfinite(r["pka_sd"]) and r["pka_sd"] < 10) else ""
        pka_cell = f"{(pka + ' ' + sd).strip():>14}"
        if r["pka_ref"] is None:
            ref_cell = _dim(f"{'--':>11}")
        else:
            ref_cell = f"{r['pka_ref']:.2f}".rjust(11)
        if r["delta"] is None:
            d_cell = _dim(f"{'--':>8}")
        else:
            col = _green if abs(r["delta"]) <= 1.0 else _yellow if abs(r["delta"]) <= 2.0 else _red
            d_cell = col(f"{r['delta']:+.2f}".rjust(8))
        n_cell = (f"{r['hill_n']:.2f}" if math.isfinite(r["hill_n"]) else "--").rjust(8)
        note = _yellow(r["note"]) if r["note"] else ""
        residue = _bold(f"{r['residue']:<14}")
        print(f"  {residue}{pka_cell}{ref_cell}{d_cell}{n_cell}   {note}")
    deltas = [abs(r["delta"]) for r in rows if r["delta"] is not None]
    if deltas:
        print(_dim(f"\n  vs reference over {len(deltas)} sites:  "
                   f"MAE {np.mean(deltas):.2f}  ·  RMSE {math.sqrt(np.mean(np.square(deltas))):.2f} pKa units"))


def main(argv=None):
    p = argparse.ArgumentParser(description="HEWL titration curves + fitted pKa from a pH sweep.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--results-dir", default=".",
                   help="folder with the protonation_data_pH_*.pro logs (also where the CSV/JSON/PNG are written)")
    p.add_argument("--burnin", type=float, default=0.4, help="analysis burn-in fraction per pH")
    p.add_argument("--out-prefix", default="hewl", help="basename prefix for the CSV/JSON/PNG")
    p.add_argument("--pattern", default="protonation_data_pH_*.pro",
                   help="log filename glob; for pH replica exchange use the replica logs, e.g. "
                        "'protonation_data_replica_*.pro' (records are grouped by their own pH)")
    args = p.parse_args(argv)

    print(_bold(_cyan("━━━ Protonica · HEWL titration analysis ━━━")))
    curves, phs, n_logs = collate(args.results_dir, args.burnin, args.pattern)
    print(_dim(f"  {n_logs} logs · pH {', '.join(f'{v:g}' for v in phs)} · {len(curves)} sites"))

    rows = build_pka_table(curves)
    csv_path = os.path.join(args.results_dir, f"{args.out_prefix}_titration.csv")
    json_path = os.path.join(args.results_dir, f"{args.out_prefix}_pka.json")
    png_path = os.path.join(args.results_dir, f"{args.out_prefix}_titration_curves.png")
    write_csv(csv_path, curves)
    write_json(json_path, rows, phs, n_logs, args.burnin)
    made_png = plot_curves(png_path, curves, rows)

    print_table(rows)
    print("\n  wrote " + _dim(os.path.relpath(csv_path, _ROOT)))
    print("  wrote " + _dim(os.path.relpath(json_path, _ROOT)))
    if made_png:
        print("  wrote " + _dim(os.path.relpath(png_path, _ROOT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
