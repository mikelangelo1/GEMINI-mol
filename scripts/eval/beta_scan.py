#!/usr/bin/env python3
"""
A6 — β-scan: validate the inverse-temperature selectivity control (Methods §2.6).

For a given dual-target pair (e.g. 3TOP + 1HNY), generates N molecules at each
of several requested selectivity ratios R ∈ {1, 2, 5, 10, 50}, then docks
each ensemble against BOTH targets and computes:

  • Mean Vina_target1 / Vina_target2
  • Mean ΔVina = Vina_target1 − Vina_target2
  • Mean log(Kd2 / Kd1) = ΔVina × ln(10) / RT  (per Eq 5.21)
  • Implied measured selectivity ratio R_obs = exp(βΔE)
  • Compared against the requested R

Output:
    <out>/R_<value>/molecule_*.sdf
    <out>/R_<value>/docking_scores.json   (vina_target1 + vina_target2)
    <out>/beta_scan_summary.csv
    <out>/beta_scan_predicted_vs_measured.png  (predicted R vs measured R)
    <out>/beta_scan_table.tex

This validates major-issue #7 (paper claims R=10 ran but reported balanced
results). A successful β-control mechanism shows monotonic R_obs(R_requested).

Usage:
    python scripts/eval/beta_scan.py \\
        --model-path outputs/best_model.pth \\
        --config configs/train-fg-hybrid.yaml \\
        --target1 examples/3TOP.pdb --center1 -32.143 28.777 26.898 --bbox1 33.6 \\
        --target2 examples/1hny.pdb --center2 8.553 48.893 17.875 --bbox2 30.1 \\
        --target1-name 3TOP --target2-name 1HNY \\
        --ratios 1 2 5 10 50 \\
        --n-molecules 50 \\
        --out-dir results/ablations/beta_scan
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# Thermodynamic constants for ΔG → log Kd conversion at 310 K (Eq 5.21)
# ΔG (kcal/mol) ≈ -RT * ln(Kd)  →  log(Kd2/Kd1) = (Vina2 - Vina1) / (RT * ln 10)
RT_KCAL_310K = 0.6156  # kcal/mol at 310 K
LN10 = math.log(10.0)


def run_generate(python_bin, model_path, config, t1_pdb, c1, b1,
                 t2_pdb, c2, b2, R, n_mol, batch, out_dir, log_path,
                 timeout_s):
    cmd = [
        python_bin, "-m", "gemini_mol.cli.generate",
        "--model-path", str(model_path),
        "--config", str(config),
        "--output-dir", str(out_dir),
        "--num-molecules", str(n_mol),
        "--generation-batch-size", str(batch),
        "--multi-target",
        "--target-proteins", str(t1_pdb), str(t2_pdb),
        "--center", f"{c1[0]:.4f}", f"{c1[1]:.4f}", f"{c1[2]:.4f}",
        "--bbox-size", str(b1),
        "--center2", f"{c2[0]:.4f}", f"{c2[1]:.4f}", f"{c2[2]:.4f}",
        "--bbox-size2", str(b2),
        "--target-selectivity-ratio", str(R),
    ]
    t0 = time.time()
    with open(log_path, "w") as logf:
        logf.write("CMD: " + " ".join(cmd) + "\n\n")
        logf.flush()
        try:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                           cwd=str(REPO), timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            logf.write(f"\nTIMEOUT after {timeout_s}s\n")
    return time.time() - t0


def run_dock(python_bin, run_dir, t1_name, t1_pdb, c1, b1,
             t2_name, t2_pdb, c2, b2, log_path, timeout_s):
    """Dock molecules in run_dir against BOTH targets."""
    targets = [
        f"{t1_name}:{t1_pdb}:{c1[0]:.4f},{c1[1]:.4f},{c1[2]:.4f}:{b1}",
        f"{t2_name}:{t2_pdb}:{c2[0]:.4f},{c2[1]:.4f},{c2[2]:.4f}:{b2}",
    ]
    cmd = [
        python_bin, "-m", "gemini_mol.cli.dock_molecules",
        "--results-dir", str(run_dir),
        "--targets", *targets,
        "--scorer", "vina",
        "--exhaustiveness", "8",
    ]
    with open(log_path, "w") as logf:
        logf.write("CMD: " + " ".join(cmd) + "\n\n")
        logf.flush()
        try:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                           cwd=str(REPO), timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            logf.write(f"\nTIMEOUT after {timeout_s}s\n")


def measure_R(run_dir: Path, t1_name: str, t2_name: str):
    """Read docking_scores.json and compute mean ΔVina and implied R_obs."""
    sp = run_dir / "docking_scores.json"
    if not sp.exists():
        return None, None, 0
    data = json.loads(sp.read_text())
    k1 = f"vina_{t1_name}"
    k2 = f"vina_{t2_name}"
    deltas = []
    for m in data.get("molecules", []):
        v1, v2 = m.get(k1), m.get(k2)
        if v1 is None or v2 is None:
            continue
        # primary preferred over secondary  →  Vina1 < Vina2  →  Δ < 0
        deltas.append(v1 - v2)
    if not deltas:
        return None, None, 0
    mean_delta = statistics.mean(deltas)
    # log10(Kd2/Kd1) = -(Vina1 - Vina2) / (RT ln 10)  (negative ΔV → preferred to t1 → ratio > 1)
    log10_R_obs = -mean_delta / (RT_KCAL_310K * LN10)
    R_obs = 10 ** log10_R_obs
    return mean_delta, R_obs, len(deltas)


def fmt(v, dec=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{dec}f}"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--target1", required=True, help="primary target PDB")
    ap.add_argument("--target1-name", required=True)
    ap.add_argument("--center1", type=float, nargs=3, required=True)
    ap.add_argument("--bbox1", type=float, default=25.0)
    ap.add_argument("--target2", required=True, help="secondary target PDB")
    ap.add_argument("--target2-name", required=True)
    ap.add_argument("--center2", type=float, nargs=3, required=True)
    ap.add_argument("--bbox2", type=float, default=25.0)
    ap.add_argument("--ratios", type=float, nargs="+", default=[1.0, 2.0, 5.0, 10.0, 50.0])
    ap.add_argument("--n-molecules", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--out-dir", default=str(REPO / "results/ablations/beta_scan"))
    ap.add_argument("--gen-timeout-s", type=int, default=14400)
    ap.add_argument("--dock-timeout-s", type=int, default=7200)
    ap.add_argument("--python-bin",
                    default=sys.executable)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    summary_path = out_root / "beta_scan_summary.csv"
    write_header = not summary_path.exists()
    with open(summary_path, "a", newline="") as fcsv:
        w = csv.writer(fcsv)
        if write_header:
            w.writerow(["R_requested", "n_mols_docked",
                        "mean_delta_vina_kcal_mol",
                        "R_observed", "log10_R_obs", "log10_R_req",
                        "gen_runtime_s", "dock_runtime_s"])

        rows_for_table = []
        for R in args.ratios:
            run_dir = out_root / f"R_{R:g}"
            run_dir.mkdir(parents=True, exist_ok=True)
            existing = list(run_dir.glob("molecule_*.sdf"))
            sp = run_dir / "docking_scores.json"

            # Generate
            if args.skip_existing and len(existing) >= args.n_molecules:
                print(f"SKIP gen R={R}: {len(existing)} sdfs present")
                gen_dt = 0.0
            else:
                print(f"\n>> R={R}: generating {args.n_molecules} mols")
                gen_dt = run_generate(
                    args.python_bin, args.model_path, args.config,
                    args.target1, args.center1, args.bbox1,
                    args.target2, args.center2, args.bbox2,
                    R, args.n_molecules, args.batch_size,
                    run_dir, run_dir / "generate.log",
                    args.gen_timeout_s,
                )

            # Dock
            if args.skip_existing and sp.exists():
                print(f"SKIP dock R={R}: docking_scores.json present")
                dock_dt = 0.0
            else:
                print(f"   docking R={R} against both targets")
                t0 = time.time()
                run_dock(args.python_bin, run_dir,
                         args.target1_name, args.target1, args.center1, args.bbox1,
                         args.target2_name, args.target2, args.center2, args.bbox2,
                         run_dir / "dock.log", args.dock_timeout_s)
                dock_dt = time.time() - t0

            mean_delta, R_obs, n_docked = measure_R(run_dir, args.target1_name, args.target2_name)
            log10_obs = math.log10(R_obs) if R_obs and R_obs > 0 else None
            log10_req = math.log10(R)
            w.writerow([R, n_docked,
                        fmt(mean_delta, 3) if mean_delta is not None else "",
                        fmt(R_obs, 3) if R_obs is not None else "",
                        fmt(log10_obs, 3) if log10_obs is not None else "",
                        fmt(log10_req, 3),
                        fmt(gen_dt, 1), fmt(dock_dt, 1)])
            fcsv.flush()
            rows_for_table.append((R, n_docked, mean_delta, R_obs))
            print(f"   R_req={R}  n={n_docked}  ΔVina={fmt(mean_delta,2)}  "
                  f"R_obs={fmt(R_obs,2)}")

    # LaTeX table + plot
    tex = [r"\begin{table}[h]",
           r"\centering",
           r"\caption{Inverse-temperature $\beta$-scan. The mean $\Delta\mathrm{Vina} = "
           r"\mathrm{Vina}_{\text{target1}} - \mathrm{Vina}_{\text{target2}}$ "
           r"is converted to a measured selectivity ratio "
           r"$R_{\text{obs}} = 10^{-\Delta\mathrm{Vina}/(RT\ln 10)}$ at $T=310$\,K. "
           r"A successful selectivity-control mechanism produces monotonic "
           r"$R_{\text{obs}}(R_{\text{requested}})$.}",
           r"\label{tab:beta-scan}",
           r"\begin{tabular}{cccc}",
           r"\hline",
           r"$R_{\text{requested}}$ & N$_\text{docked}$ & $\Delta\mathrm{Vina}$ (kcal/mol) "
           r"& $R_{\text{observed}}$ \\",
           r"\hline"]
    for R, n, dv, robs in rows_for_table:
        tex.append(f"{R:g} & {n} & {fmt(dv,2)} & {fmt(robs,2)} \\\\")
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (out_root / "beta_scan_table.tex").write_text("\n".join(tex) + "\n")

    # Plot if matplotlib is available
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Rs = [r[0] for r in rows_for_table if r[3] is not None]
        Robs = [r[3] for r in rows_for_table if r[3] is not None]
        if Rs and Robs:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.loglog(Rs, Rs, "k--", alpha=0.4, label="ideal R$_\\text{obs}$=R$_\\text{req}$")
            ax.loglog(Rs, Robs, "o-", color="#1f77b4", label="observed")
            ax.set_xlabel("Requested selectivity ratio R")
            ax.set_ylabel("Measured ratio (Vina-derived)")
            ax.set_title("β-scan: predicted vs measured selectivity")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_root / "beta_scan_predicted_vs_measured.png", dpi=160)
            plt.close(fig)
            print(f"→ {out_root/'beta_scan_predicted_vs_measured.png'}")
    except Exception as e:
        print(f"plot skipped: {e}")

    print(f"\n→ {summary_path}\n→ {out_root/'beta_scan_table.tex'}")


if __name__ == "__main__":
    main()
