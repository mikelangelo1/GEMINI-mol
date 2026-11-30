#!/usr/bin/env python3
"""
A4 — Ablation: uncertainty rejection sampling on vs off.

For each selected pocket, generates N molecules twice with the SAME RNG seed:
  • arm A: rejection ON  (cli/generate.py default)
  • arm B: rejection OFF (--no-uncertainty-rejection)

Then re-uses A2 (cross_dock_pockets.py) to dock both arms, and emits
side-by-side metrics:

    <out>/rejection_on/<FAMILY>/molecule_*.sdf  + docking_scores.json
    <out>/rejection_off/<FAMILY>/molecule_*.sdf + docking_scores.json
    <out>/ablation_rejection_summary.csv
    <out>/ablation_rejection_table.tex

Reported per arm (averaged over pockets):
    validity, mean Vina, mean QED, diversity, mean rejection_attempts (if logged)

This validates Methods §2.2.3 ("calibrated rejection improves validity").
The output rows directly populate Table 5 of the paper.

Usage:
    python scripts/eval/ablation_rejection.py \\
        --model-path outputs/best_model.pth \\
        --config configs/train-fg-hybrid.yaml \\
        --n-pockets 5 --n-molecules 50 \\
        --out-dir results/ablations/rejection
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
sys.path.insert(0, str(REPO / "scripts/eval"))


def discover_pockets(test_root: Path):
    out = []
    for fam in sorted(p.name for p in test_root.iterdir() if p.is_dir()):
        d = test_root / fam
        recs = sorted(d.glob("*_rec.pdb"))
        sdfs = [s for s in d.glob("*.sdf") if not s.name.endswith("_pocket10.sdf")]
        if recs and sdfs:
            out.append((fam, recs[0], sdfs[0]))
    return out


def ligand_centroid(sdf_path: Path):
    from rdkit import Chem
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        raise RuntimeError(f"could not read {sdf_path}")
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    xs = ys = zs = 0.0
    for i in range(n):
        p = conf.GetAtomPosition(i)
        xs += p.x; ys += p.y; zs += p.z
    return xs / n, ys / n, zs / n


def select_pockets(all_pockets, k, seed=0):
    if k <= 0 or k >= len(all_pockets):
        return all_pockets
    import random
    return random.Random(seed).sample(all_pockets, k)


def run_generate(python_bin, model_path, config, rec_pdb, center, bbox,
                 n_mol, batch_size, out_dir, log_path, no_rejection,
                 timeout_s):
    cmd = [
        python_bin, "-m", "gemini_mol.cli.generate",
        "--model-path", str(model_path),
        "--config", str(config),
        "--output-dir", str(out_dir),
        "--num-molecules", str(n_mol),
        "--generation-batch-size", str(batch_size),
        "--target-proteins", str(rec_pdb),
        "--center", f"{center[0]:.4f}", f"{center[1]:.4f}", f"{center[2]:.4f}",
        "--bbox-size", str(bbox),
    ]
    if no_rejection:
        cmd.append("--no-uncertainty-rejection")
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


def run_dock(python_bin, run_dir, log_path, timeout_s):
    cmd = [
        python_bin, str(REPO / "scripts/eval/cross_dock_pockets.py"),
        "--run-dir", str(run_dir),
        "--scorer", "vina",
        "--exhaustiveness", "8",
        "--timeout-s", str(timeout_s),
    ]
    with open(log_path, "w") as logf:
        logf.write("CMD: " + " ".join(cmd) + "\n\n")
        logf.flush()
        subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                       cwd=str(REPO), timeout=timeout_s + 60, check=False)


def arm_metrics(arm_root: Path) -> dict:
    """Aggregate metrics across all pocket dirs in arm_root."""
    from rdkit import RDLogger
    RDLogger.logger().setLevel(RDLogger.ERROR)
    from rdkit import Chem
    from rdkit.Chem import AllChem, QED, DataStructs

    n_total = n_valid = 0
    qed_vals, vina_vals, fps_per_pocket = [], [], []
    pockets = [p for p in arm_root.iterdir() if p.is_dir()]
    for pdir in pockets:
        sdfs = sorted(pdir.glob("molecule_*.sdf"))
        n_total += len(sdfs)
        valid_mols = []
        for s in sdfs:
            m = Chem.MolFromMolFile(str(s), removeHs=False, sanitize=False)
            if m is None:
                continue
            try:
                Chem.SanitizeMol(m)
            except Exception:
                continue
            valid_mols.append(m)
            try:
                qed_vals.append(QED.qed(m))
            except Exception:
                pass
        n_valid += len(valid_mols)
        if len(valid_mols) > 1:
            fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 1024) for m in valid_mols]
            sims = []
            for i in range(len(fps)):
                sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i+1:]))
            if sims:
                fps_per_pocket.append(1.0 - statistics.mean(sims))
        # Vina
        sp = pdir / "docking_scores.json"
        if sp.exists():
            data = json.loads(sp.read_text())
            tgts = list(data.get("targets", {}).keys())
            if tgts:
                key = f"vina_{tgts[0]}"
                vina_vals.extend(m[key] for m in data.get("molecules", []) if m.get(key) is not None)

    return {
        "n_pockets": len(pockets),
        "n_total": n_total,
        "n_valid": n_valid,
        "validity": (n_valid / n_total) if n_total else None,
        "qed_mean": statistics.mean(qed_vals) if qed_vals else None,
        "vina_mean": statistics.mean(vina_vals) if vina_vals else None,
        "vina_min": min(vina_vals) if vina_vals else None,
        "diversity_mean_per_pocket": statistics.mean(fps_per_pocket) if fps_per_pocket else None,
    }


def fmt(v, dec=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{dec}f}"


def write_tex(rows, path: Path):
    cols = [("validity", "Validity↑", 3),
            ("qed_mean", "QED↑", 3),
            ("vina_mean", "Vina mean↓", 2),
            ("vina_min", "Vina min↓", 2),
            ("diversity_mean_per_pocket", "Diversity↑", 3)]
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Ablation: uncertainty-guided rejection sampling. "
        r"Same RNG seed across arms; lower Vina is better; all other columns higher is better.}",
        r"\label{tab:abl-rejection}",
        r"\begin{tabular}{l" + "c" * (len(cols) + 2) + "}",
        r"\hline",
        r"Arm & N$_\text{pkt}$ & N$_\text{valid}$/N & " + " & ".join(lab for _, lab, _ in cols) + r" \\",
        r"\hline",
    ]
    for r in rows:
        cells = [r["arm"].replace("_", r"\_"),
                 fmt(r.get("n_pockets"), 0),
                 f"{r.get('n_valid','?')}/{r.get('n_total','?')}"]
        for key, _, dec in cols:
            cells.append(fmt(r.get(key), dec))
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--test-root", default=str(REPO / "data/test_set_extracted/test_set"))
    ap.add_argument("--n-pockets", type=int, default=5)
    ap.add_argument("--n-molecules", type=int, default=50)
    ap.add_argument("--bbox-size", type=float, default=20.0)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--out-dir", default=str(REPO / "results/ablations/rejection"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*",
                    help="explicit pocket families (overrides --n-pockets)")
    ap.add_argument("--gen-timeout-s", type=int, default=14400)
    ap.add_argument("--dock-timeout-s", type=int, default=7200)
    ap.add_argument("--python-bin",
                    default=sys.executable)
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip pockets/arms whose SDFs already exist")
    args = ap.parse_args()

    test_root = Path(args.test_root)
    out_root = Path(args.out_dir).resolve()
    on_root = out_root / "rejection_on"
    off_root = out_root / "rejection_off"
    on_root.mkdir(parents=True, exist_ok=True)
    off_root.mkdir(parents=True, exist_ok=True)

    pockets = discover_pockets(test_root)
    if args.families:
        wanted = set(args.families)
        chosen = [p for p in pockets if p[0] in wanted]
    else:
        chosen = select_pockets(pockets, args.n_pockets, seed=args.seed)
    print(f"running ablation on {len(chosen)} pockets, n={args.n_molecules} per arm")

    for arm_name, arm_root, no_reject in (("rejection_on", on_root, False),
                                           ("rejection_off", off_root, True)):
        print(f"\n══ arm: {arm_name} ══")
        for fam, rec, sdf in chosen:
            pdir = arm_root / fam
            pdir.mkdir(parents=True, exist_ok=True)
            existing = list(pdir.glob("molecule_*.sdf"))
            if args.skip_existing and len(existing) >= args.n_molecules:
                print(f"  SKIP {fam}: {len(existing)} sdfs present")
                continue
            try:
                cx, cy, cz = ligand_centroid(sdf)
            except Exception as e:
                print(f"  FAIL center {fam}: {e}")
                continue
            print(f"  >> {fam}  no_reject={no_reject}")
            dt = run_generate(
                args.python_bin, args.model_path, args.config,
                rec, (cx, cy, cz), args.bbox_size,
                args.n_molecules, args.batch_size,
                pdir, pdir / "generate.log", no_reject,
                args.gen_timeout_s,
            )
            (pdir / "_meta.json").write_text(json.dumps({
                "family": fam, "rec_pdb": str(rec),
                "ref_sdf": str(sdf),
                "center": [cx, cy, cz], "bbox_size": args.bbox_size,
                "n_requested": args.n_molecules,
                "n_sdfs_after": len(list(pdir.glob("molecule_*.sdf"))),
                "runtime_s": dt, "no_uncertainty_rejection": no_reject,
            }, indent=2))
            print(f"     -> {len(list(pdir.glob('molecule_*.sdf')))}/{args.n_molecules}  ({dt:.0f}s)")

        # Dock all pockets in this arm
        print(f"  -- docking arm {arm_name} --")
        run_dock(args.python_bin, arm_root, arm_root / "dock_arm.log",
                 args.dock_timeout_s)

    # Aggregate + write tables
    print("\n══ aggregating ══")
    rows = []
    for arm_name, arm_root in (("rejection_on", on_root),
                                ("rejection_off", off_root)):
        m = arm_metrics(arm_root)
        m["arm"] = arm_name
        rows.append(m)
        print(f"  {arm_name}: validity={fmt(m['validity'],3)} "
              f"qed={fmt(m['qed_mean'],3)} vina_mean={fmt(m['vina_mean'],2)}")

    csv_path = out_root / "ablation_rejection_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "n_pockets", "n_total", "n_valid", "validity",
                    "qed_mean", "vina_mean", "vina_min",
                    "diversity_mean_per_pocket"])
        for r in rows:
            w.writerow([r["arm"], r["n_pockets"], r["n_total"], r["n_valid"],
                        fmt(r["validity"], 4), fmt(r["qed_mean"], 4),
                        fmt(r["vina_mean"], 3), fmt(r["vina_min"], 3),
                        fmt(r["diversity_mean_per_pocket"], 4)])
    write_tex(rows, out_root / "ablation_rejection_table.tex")
    print(f"\n→ {csv_path}\n→ {out_root / 'ablation_rejection_table.tex'}")


if __name__ == "__main__":
    main()
