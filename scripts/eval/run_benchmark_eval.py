#!/usr/bin/env python3
"""
A1 — Benchmark generation across CrossDocked test pockets.

Iterates over K test pockets from data/test_set_extracted/test_set/, derives
each binding-site center from the reference ligand centroid, and invokes
`python -m gemini_mol.cli.generate` once per pocket with single-target,
binding-only mode. Outputs SDFs + a summary CSV that downstream A2-A8
scripts consume.

This is a thin wrapper. It does NOT rebuild the generator pipeline — it
shells out to the same CLI you already use, so behavior matches the
existing single-target / dual-target runs.

Output layout per pocket:
    <out-dir>/<FAMILY>/molecule_*.sdf   (from cli/generate.py)
    <out-dir>/<FAMILY>/generation_results.json
    <out-dir>/<FAMILY>/_meta.json       (this script: family, center, runtime)
And one repo-level summary:
    <out-dir>/benchmark_summary.csv

Usage:
    python scripts/eval/run_benchmark_eval.py \\
        --model-path outputs/best_model.pth \\
        --config configs/train-fg-hybrid.yaml \\
        --n-pockets 1 --n-molecules 100 \\
        --out-dir results/benchmark_eval/test_run

For full benchmark (10 pockets, 100 mols each):
    python scripts/eval/run_benchmark_eval.py \\
        --model-path outputs/best_model.pth \\
        --config configs/train-fg-hybrid.yaml \\
        --n-pockets 10 --n-molecules 100 \\
        --out-dir results/benchmark_eval/full_run
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def discover_pockets(test_root: Path):
    """Return [(family, rec_pdb, ref_sdf), ...] for every test family with both files present."""
    out = []
    for fam in sorted(p.name for p in test_root.iterdir() if p.is_dir()):
        d = test_root / fam
        recs = sorted(d.glob("*_rec.pdb"))
        sdfs = [s for s in d.glob("*.sdf") if not s.name.endswith("_pocket10.sdf")]
        if recs and sdfs:
            out.append((fam, recs[0], sdfs[0]))
    return out


def ligand_centroid(sdf_path: Path):
    """Centroid (x,y,z) of reference ligand heavy atoms. Uses RDKit only."""
    from rdkit import Chem
    mol = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        raise RuntimeError(f"could not read 3D conformer: {sdf_path}")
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
    rng = random.Random(seed)
    return rng.sample(all_pockets, k)


def count_sdfs(d: Path) -> int:
    return len(list(d.glob("molecule_*.sdf")))


def run_one_pocket(python_bin, model_path, config, rec_pdb, center, bbox,
                   n_mol, batch_size, out_dir, timeout_s, log_path):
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
    t0 = time.time()
    with open(log_path, "w") as logf:
        logf.write("CMD: " + " ".join(cmd) + "\n\n")
        logf.flush()
        try:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                           cwd=str(REPO), timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            logf.write(f"\n\nTIMEOUT after {timeout_s}s\n")
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--test-root", default=str(REPO / "data/test_set_extracted/test_set"))
    ap.add_argument("--n-pockets", type=int, default=10,
                    help="number of pockets to evaluate (0 or negative = all)")
    ap.add_argument("--n-molecules", type=int, default=100, help="molecules per pocket")
    ap.add_argument("--bbox-size", type=float, default=20.0)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--out-dir", default=str(REPO / "results/benchmark_eval"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*",
                    help="explicit family names (overrides --n-pockets)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip pockets whose out dir already has >= n_molecules sdfs")
    ap.add_argument("--timeout-s", type=int, default=14400,
                    help="hard timeout per pocket (seconds, default 4h)")
    ap.add_argument("--python-bin",
                    default=sys.executable,
                    help="python interpreter that has the gemini-mol env")
    args = ap.parse_args()

    test_root = Path(args.test_root)
    if not test_root.exists():
        sys.exit(f"test root not found: {test_root}\n"
                 f"Run: unzip {REPO}/data/test_set.zip -d {REPO}/data/test_set_extracted/")

    pockets = discover_pockets(test_root)
    print(f"discovered {len(pockets)} test families with rec+lig")
    if not pockets:
        sys.exit("no pockets found.")

    if args.families:
        wanted = set(args.families)
        chosen = [p for p in pockets if p[0] in wanted]
        missing = wanted - set(p[0] for p in chosen)
        if missing:
            print(f"WARNING missing families: {sorted(missing)}")
    else:
        chosen = select_pockets(pockets, args.n_pockets, seed=args.seed)
    print(f"will run on {len(chosen)} pocket(s):")
    for fam, rec, sdf in chosen:
        print(f"  {fam}  rec={rec.name}  ref={sdf.name}")

    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    summary = out_root / "benchmark_summary.csv"
    write_header = not summary.exists()

    with open(summary, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "family", "rec_pdb", "ref_sdf",
                "center_x", "center_y", "center_z", "bbox",
                "n_requested", "n_sdfs_after", "runtime_s", "log",
            ])

        for fam, rec, sdf in chosen:
            out_dir = out_root / fam
            out_dir.mkdir(parents=True, exist_ok=True)
            log_path = out_dir / "generate.log"

            if args.skip_existing and count_sdfs(out_dir) >= args.n_molecules:
                print(f"SKIP {fam}: {count_sdfs(out_dir)} sdfs already present")
                continue

            try:
                cx, cy, cz = ligand_centroid(sdf)
            except Exception as e:
                print(f"FAIL center({fam}): {e}")
                continue

            print(f"\n>> {fam}  center=({cx:.2f},{cy:.2f},{cz:.2f})  rec={rec.name}")
            dt = run_one_pocket(
                args.python_bin, args.model_path, args.config, rec,
                (cx, cy, cz), args.bbox_size, args.n_molecules,
                args.batch_size, out_dir, args.timeout_s, log_path,
            )
            n_after = count_sdfs(out_dir)

            def rel(p):
                try:
                    return str(Path(p).resolve().relative_to(REPO))
                except ValueError:
                    return str(Path(p).resolve())

            (out_dir / "_meta.json").write_text(json.dumps({
                "family": fam,
                "rec_pdb": rel(rec),
                "ref_sdf": rel(sdf),
                "center": [cx, cy, cz],
                "bbox_size": args.bbox_size,
                "n_requested": args.n_molecules,
                "n_sdfs_after": n_after,
                "runtime_s": dt,
            }, indent=2))

            w.writerow([
                fam, rel(rec), rel(sdf),
                f"{cx:.3f}", f"{cy:.3f}", f"{cz:.3f}", args.bbox_size,
                args.n_molecules, n_after, f"{dt:.1f}",
                rel(log_path),
            ])
            f.flush()
            print(f"   {n_after}/{args.n_molecules} sdfs in {dt:.1f}s -> {out_dir}")

    print(f"\nDONE. summary -> {summary}")


if __name__ == "__main__":
    main()
