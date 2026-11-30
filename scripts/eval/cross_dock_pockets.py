#!/usr/bin/env python3
"""
A2 — Cross-dock benchmark molecules with Vina + Gnina.

For each pocket directory under <run-dir>/<FAMILY>/ produced by A1
(scripts/eval/run_benchmark_eval.py), reads _meta.json (receptor PDB,
center, bbox), then invokes `python -m gemini_mol.cli.dock_molecules`
to dock every molecule_*.sdf against THAT pocket's receptor.

Output (per pocket):
    <run-dir>/<FAMILY>/docking_scores.json     (mirrors dual-3TOP-1HNY schema)
    <run-dir>/<FAMILY>/docked_poses/<NAME>/    (PDBQT poses, with --save-poses)

And one repo-level summary:
    <run-dir>/docking_summary.csv

Usage:
    python scripts/eval/cross_dock_pockets.py \\
        --run-dir results/benchmark_eval/full_run \\
        --scorer both --save-poses

By default uses each pocket's own receptor (self-docking on the test split).
For true CROSS-pocket docking (e.g. all 100 mols × all 10 pockets),
pass --cross-all.

This is a thin wrapper. No new docking code; reuses the validated
gemini_mol.cli.dock_molecules CLI.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def discover_runs(run_dir: Path):
    """Return [(family, meta_dict, n_sdfs), ...] for every pocket dir under run_dir."""
    out = []
    for d in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        meta = d / "_meta.json"
        if not meta.exists():
            continue
        sdfs = list(d.glob("molecule_*.sdf"))
        if not sdfs:
            continue
        out.append((d.name, json.loads(meta.read_text()), len(sdfs)))
    return out


def run_docking(python_bin, results_dir, targets, scorer, save_poses,
                exhaustiveness, log_path, timeout_s):
    """targets: list of "NAME:PDB:CX,CY,CZ:BOX" strings."""
    cmd = [
        python_bin, "-m", "gemini_mol.cli.dock_molecules",
        "--results-dir", str(results_dir),
        "--targets", *targets,
        "--scorer", scorer,
        "--exhaustiveness", str(exhaustiveness),
    ]
    if save_poses:
        cmd.append("--save-poses")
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


def summarize_scores(scores_path: Path):
    """Return (n_total, mean_vina, n_with_vina, mean_gnina_aff, n_with_gnina)."""
    if not scores_path.exists():
        return 0, None, 0, None, 0
    data = json.loads(scores_path.read_text())
    mols = data.get("molecules", [])
    n = len(mols)
    # First target column for vina_X / gnina_aff_X (whichever exists)
    targets = list(data.get("targets", {}).keys())
    if not targets:
        return n, None, 0, None, 0
    t = targets[0]
    vinas = [m.get(f"vina_{t}") for m in mols if m.get(f"vina_{t}") is not None]
    affs  = [m.get(f"gnina_aff_{t}") for m in mols if m.get(f"gnina_aff_{t}") is not None]
    mv = sum(vinas) / len(vinas) if vinas else None
    ma = sum(affs) / len(affs) if affs else None
    return n, mv, len(vinas), ma, len(affs)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--run-dir", required=True,
                    help="benchmark run dir from A1 (contains <FAMILY>/molecule_*.sdf)")
    ap.add_argument("--scorer", choices=["vina", "gnina", "both"], default="both")
    ap.add_argument("--exhaustiveness", type=int, default=16)
    ap.add_argument("--save-poses", action="store_true",
                    help="keep PDBQT docked poses (needed for §3.6 / MD prep)")
    ap.add_argument("--cross-all", action="store_true",
                    help="dock every pocket's molecules against ALL pockets' receptors "
                         "(N x N matrix). Default: each pocket vs its own receptor only.")
    ap.add_argument("--families", nargs="*",
                    help="restrict to specific family names")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip pockets whose docking_scores.json already exists")
    ap.add_argument("--timeout-s", type=int, default=14400,
                    help="hard timeout per pocket (default 4h)")
    ap.add_argument("--python-bin",
                    default=sys.executable)
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        sys.exit(f"run dir not found: {run_dir}")

    runs = discover_runs(run_dir)
    print(f"discovered {len(runs)} pockets with SDFs in {run_dir}")
    if args.families:
        wanted = set(args.families)
        runs = [r for r in runs if r[0] in wanted]
        print(f"filtered to {len(runs)} family/families")
    if not runs:
        sys.exit("nothing to dock.")

    summary_path = run_dir / "docking_summary.csv"
    write_header = not summary_path.exists()
    with open(summary_path, "a", newline="") as fcsv:
        w = csv.writer(fcsv)
        if write_header:
            w.writerow([
                "family", "n_mols", "scorer",
                "n_with_vina", "mean_vina_kcal_mol",
                "n_with_gnina", "mean_gnina_aff",
                "runtime_s", "log",
            ])

        for fam, meta, n_sdfs in runs:
            pocket_dir = run_dir / fam
            scores_path = pocket_dir / "docking_scores.json"

            if args.skip_existing and scores_path.exists():
                print(f"SKIP {fam}: docking_scores.json exists")
                continue

            # Build target list
            if args.cross_all:
                targets_list = []
                for fam2, meta2, _ in runs:
                    pdb_abs = (REPO / meta2["rec_pdb"]).resolve()
                    cx, cy, cz = meta2["center"]
                    bbox = meta2["bbox_size"]
                    targets_list.append(
                        f"{fam2}:{pdb_abs}:{cx:.4f},{cy:.4f},{cz:.4f}:{bbox}"
                    )
            else:
                pdb_abs = (REPO / meta["rec_pdb"]).resolve()
                cx, cy, cz = meta["center"]
                bbox = meta["bbox_size"]
                targets_list = [f"{fam}:{pdb_abs}:{cx:.4f},{cy:.4f},{cz:.4f}:{bbox}"]

            log_path = pocket_dir / "dock.log"
            print(f"\n>> {fam}: {n_sdfs} mols, scorer={args.scorer}, "
                  f"targets={len(targets_list)}")
            dt = run_docking(
                args.python_bin, pocket_dir, targets_list,
                args.scorer, args.save_poses, args.exhaustiveness,
                log_path, args.timeout_s,
            )
            n_total, mv, nv, ma, na = summarize_scores(scores_path)
            w.writerow([
                fam, n_total, args.scorer,
                nv, f"{mv:.3f}" if mv is not None else "",
                na, f"{ma:.3f}" if ma is not None else "",
                f"{dt:.1f}", str(log_path.relative_to(REPO)) if str(log_path).startswith(str(REPO)) else str(log_path),
            ])
            fcsv.flush()
            mv_s = f"{mv:.2f}" if mv is not None else "n/a"
            ma_s = f"{ma:.2f}" if ma is not None else "n/a"
            print(f"   {n_total} mols scored | vina_mean={mv_s} gnina_aff_mean={ma_s} | {dt:.1f}s")

    print(f"\nDONE. summary -> {summary_path}")


if __name__ == "__main__":
    main()
