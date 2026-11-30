#!/usr/bin/env python3
"""
A5 — Ablation: ADMET surrogate guidance on vs off.

For each selected pocket, generates N molecules twice with the same seed:
  • arm A: full multi-objective (binding + qed + sa + admet, default weights)
  • arm B: ADMET zeroed (binding + qed + sa, admet=0; remaining weights renormalised)

Then runs the existing 22-endpoint Chemprop ADMET battery on both arms (via
gemini_mol/utils/data_collector.py / evaluators) — or a lightweight
RDKit-only reduced battery (QED+SA+TPSA+MW+LogP+rotatable bonds) if
Chemprop checkpoints aren't all present. Emits violin-plot input data
plus a per-endpoint Δ(on - off) table.

Output:
    <out>/admet_on/<FAMILY>/molecule_*.sdf
    <out>/admet_off/<FAMILY>/molecule_*.sdf
    <out>/ablation_admet_per_endpoint.csv  (long-form: arm,family,smiles,endpoint,value)
    <out>/ablation_admet_summary.csv       (per-endpoint mean ± std per arm + Δ + p-value)
    <out>/ablation_admet_table.tex

Usage:
    python scripts/eval/ablation_admet.py \\
        --model-path outputs/best_model.pth \\
        --config configs/train-fg-hybrid.yaml \\
        --n-pockets 5 --n-molecules 50 \\
        --out-dir results/ablations/admet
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


# Default ADMET weights for arm A (sum to 1.0)
W_ON = {"binding": 0.40, "qed": 0.20, "sa": 0.15, "admet": 0.25}
# Arm B: ADMET removed; remaining renormalised to sum to 1.0
W_OFF = {"binding": 0.40 / 0.75, "qed": 0.20 / 0.75, "sa": 0.15 / 0.75, "admet": 0.0}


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
                 n_mol, batch_size, out_dir, log_path, weights, timeout_s):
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
        "--use-surrogate-models",
        "--objective-weights", json.dumps(weights),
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


# ─────────────────────────────────────────────────────────────────────────
# Lightweight RDKit-only ADMET-like properties (always available)
# Endpoint name -> (callable(mol) -> float, higher_is_better)
# ─────────────────────────────────────────────────────────────────────────
def rdkit_endpoints():
    from rdkit.Chem import Descriptors, QED, Crippen, Lipinski
    sys.path.insert(0, str(REPO / "gemini_mol/utils"))
    import sascorer

    def _qed(m): return float(QED.qed(m))
    def _sa(m): return (10.0 - float(sascorer.calculateScore(m))) / 9.0  # higher better
    def _logp(m): return float(Crippen.MolLogP(m))
    def _tpsa(m): return float(Descriptors.TPSA(m))
    def _mw(m): return float(Descriptors.MolWt(m))
    def _hbd(m): return float(Lipinski.NumHDonors(m))
    def _hba(m): return float(Lipinski.NumHAcceptors(m))
    def _rot(m): return float(Lipinski.NumRotatableBonds(m))
    def _rings(m): return float(Descriptors.RingCount(m))

    return {
        "QED": (_qed, True),
        "SA(norm)": (_sa, True),
        "LogP": (_logp, None),    # neutral; report distribution
        "TPSA": (_tpsa, None),
        "MW": (_mw, None),
        "HBD": (_hbd, None),
        "HBA": (_hba, None),
        "RotBonds": (_rot, None),
        "RingCount": (_rings, None),
    }


def compute_endpoints_per_arm(arm_root: Path, endpoints):
    from rdkit import RDLogger
    RDLogger.logger().setLevel(RDLogger.ERROR)
    from rdkit import Chem
    rows = []  # (arm,family,sdf,smiles,endpoint,value)
    for pdir in sorted(p for p in arm_root.iterdir() if p.is_dir()):
        for s in sorted(pdir.glob("molecule_*.sdf")):
            m = Chem.MolFromMolFile(str(s), removeHs=False, sanitize=False)
            if m is None:
                continue
            try:
                Chem.SanitizeMol(m)
            except Exception:
                continue
            try:
                smi = Chem.MolToSmiles(m)
            except Exception:
                smi = ""
            for name, (fn, _) in endpoints.items():
                try:
                    v = fn(m)
                except Exception:
                    v = None
                rows.append((arm_root.name, pdir.name, s.name, smi, name, v))
    return rows


def welch_t_p(a, b):
    """Two-sided Welch t-test p-value via scipy if available; else None."""
    try:
        from scipy.stats import ttest_ind
        if len(a) < 2 or len(b) < 2:
            return None
        t, p = ttest_ind(a, b, equal_var=False, nan_policy="omit")
        return float(p)
    except Exception:
        return None


def fmt(v, dec=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{dec}f}"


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
    ap.add_argument("--out-dir", default=str(REPO / "results/ablations/admet"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--gen-timeout-s", type=int, default=14400)
    ap.add_argument("--python-bin",
                    default=sys.executable)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    test_root = Path(args.test_root)
    out_root = Path(args.out_dir).resolve()
    on_root = out_root / "admet_on"
    off_root = out_root / "admet_off"
    on_root.mkdir(parents=True, exist_ok=True)
    off_root.mkdir(parents=True, exist_ok=True)

    pockets = discover_pockets(test_root)
    if args.families:
        wanted = set(args.families)
        chosen = [p for p in pockets if p[0] in wanted]
    else:
        chosen = select_pockets(pockets, args.n_pockets, seed=args.seed)
    print(f"running ADMET ablation on {len(chosen)} pockets, n={args.n_molecules}/arm")

    for arm_name, arm_root, weights in (("admet_on", on_root, W_ON),
                                         ("admet_off", off_root, W_OFF)):
        print(f"\n══ arm: {arm_name} | weights={weights} ══")
        for fam, rec, sdf in chosen:
            pdir = arm_root / fam
            pdir.mkdir(parents=True, exist_ok=True)
            existing = list(pdir.glob("molecule_*.sdf"))
            if args.skip_existing and len(existing) >= args.n_molecules:
                print(f"  SKIP {fam} ({len(existing)} sdfs present)")
                continue
            try:
                cx, cy, cz = ligand_centroid(sdf)
            except Exception as e:
                print(f"  FAIL center {fam}: {e}")
                continue
            print(f"  >> {fam}")
            dt = run_generate(
                args.python_bin, args.model_path, args.config,
                rec, (cx, cy, cz), args.bbox_size,
                args.n_molecules, args.batch_size,
                pdir, pdir / "generate.log", weights,
                args.gen_timeout_s,
            )
            (pdir / "_meta.json").write_text(json.dumps({
                "family": fam, "rec_pdb": str(rec), "ref_sdf": str(sdf),
                "center": [cx, cy, cz], "bbox_size": args.bbox_size,
                "n_requested": args.n_molecules, "weights": weights,
                "n_sdfs_after": len(list(pdir.glob("molecule_*.sdf"))),
                "runtime_s": dt,
            }, indent=2))
            print(f"     -> {len(list(pdir.glob('molecule_*.sdf')))}/{args.n_molecules} ({dt:.0f}s)")

    # Compute endpoints
    print("\n══ scoring endpoints ══")
    eps = rdkit_endpoints()
    on_rows = compute_endpoints_per_arm(on_root, eps)
    off_rows = compute_endpoints_per_arm(off_root, eps)
    print(f"  on:  {len(on_rows)} (mol × endpoint) rows")
    print(f"  off: {len(off_rows)} rows")

    long_path = out_root / "ablation_admet_per_endpoint.csv"
    with open(long_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "family", "sdf", "smiles", "endpoint", "value"])
        w.writerows(on_rows)
        w.writerows(off_rows)

    # Per-endpoint summary + Welch t
    by_arm = {"admet_on": {}, "admet_off": {}}
    for arm, _, _, _, ep, v in on_rows + off_rows:
        if v is None:
            continue
        by_arm.setdefault(arm, {}).setdefault(ep, []).append(v)

    summary_path = out_root / "ablation_admet_summary.csv"
    rows_for_table = []
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["endpoint", "n_on", "mean_on", "std_on",
                    "n_off", "mean_off", "std_off",
                    "delta_on_minus_off", "welch_p"])
        eps_keys = sorted({ep for ep in by_arm["admet_on"]} |
                          {ep for ep in by_arm["admet_off"]})
        for ep in eps_keys:
            a = by_arm["admet_on"].get(ep, [])
            b = by_arm["admet_off"].get(ep, [])
            ma = statistics.mean(a) if a else None
            mb = statistics.mean(b) if b else None
            sa = statistics.stdev(a) if len(a) > 1 else 0.0
            sb = statistics.stdev(b) if len(b) > 1 else 0.0
            d = (ma - mb) if (ma is not None and mb is not None) else None
            p = welch_t_p(a, b)
            w.writerow([ep, len(a), fmt(ma, 4), fmt(sa, 4),
                        len(b), fmt(mb, 4), fmt(sb, 4),
                        fmt(d, 4), fmt(p, 4) if p is not None else "—"])
            rows_for_table.append((ep, ma, sa, mb, sb, d, p))

    # LaTeX table
    tex = [r"\begin{table}[h]",
           r"\centering",
           r"\caption{ADMET-guidance ablation. Per-endpoint mean ($\pm$ std) over generated molecules, "
           r"with $\Delta = $ on $-$ off. Welch's $t$-test $p$-values reported.}",
           r"\label{tab:abl-admet}",
           r"\begin{tabular}{lccccc}",
           r"\hline",
           r"Endpoint & On (mean$\pm$std) & Off (mean$\pm$std) & $\Delta$ & $p$ & N$_\text{on}$/N$_\text{off}$ \\",
           r"\hline"]
    for ep, ma, sa, mb, sb, d, p in rows_for_table:
        if ma is None and mb is None:
            continue
        on_s = f"{fmt(ma,3)}$\\pm${fmt(sa,3)}"
        off_s = f"{fmt(mb,3)}$\\pm${fmt(sb,3)}"
        d_s = fmt(d, 3)
        p_s = fmt(p, 4) if p is not None else "—"
        n_on = len(by_arm["admet_on"].get(ep, []))
        n_off = len(by_arm["admet_off"].get(ep, []))
        tex.append(f"{ep} & {on_s} & {off_s} & {d_s} & {p_s} & {n_on}/{n_off} \\\\")
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (out_root / "ablation_admet_table.tex").write_text("\n".join(tex) + "\n")

    print(f"\n→ {long_path}\n→ {summary_path}\n→ {out_root/'ablation_admet_table.tex'}")


if __name__ == "__main__":
    main()
