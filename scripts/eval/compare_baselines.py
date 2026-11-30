#!/usr/bin/env python3
"""
A3 — Head-to-head comparison: GEMINI-Mol vs DiffSBDD / TargetDiff / DiffGui / Pocket2Mol.

For each method, computes a uniform set of metrics from per-pocket SDFs and
reports them side-by-side in:
    <out>/table_baselines.csv
    <out>/table_baselines.tex   (publication-ready LaTeX)
    <out>/per_pocket_metrics.csv (raw per-pocket numbers)

Per-method input layout (identical to A1 output):
    <method-root>/<FAMILY>/molecule_*.sdf
    <method-root>/<FAMILY>/docking_scores.json   (from A2)
    <method-root>/<FAMILY>/_meta.json            (must contain ref_sdf for novelty/HighAffinity)

If a baseline's SDFs aren't on disk, A3 falls back to paper-reported numbers
in gemini_mol/evaluators/benchmarking.py (DiffBP, DiffSBDD, Pocket2Mol)
and notes "(paper)" in the source column.

Metrics (per method, averaged over pockets):
  Validity         frac of SDFs that RDKit sanitizes
  Uniqueness       |unique SMILES| / |valid|
  Novelty          frac of unique SMILES NOT identical to a training SMILES
                   (training set passed via --train-smiles, otherwise novelty=NaN)
  Diversity        1 − mean pairwise Tanimoto (Morgan r=2, 1024 bits)
  QED (mean)       drug-likeness
  SA (mean)        synthetic accessibility, normalized to [0,1] (higher=better)
  Vina (mean)      mean docking score (kcal/mol, lower = better)
  Vina (top10%)    mean of the best 10% by Vina per pocket
  HighAffinity     frac of generated mols with Vina ≤ reference ligand's Vina

Usage:
  python scripts/eval/compare_baselines.py \\
      --gemini-root  results/benchmark_eval/full_run \\
      --baseline-root diffsbdd:results/baselines/diffsbdd \\
      --baseline-root diffgui:results/baselines/diffgui \\
      --baseline-root targetdiff:results/baselines/targetdiff \\
      --baseline-root pocket2mol:results/baselines/pocket2mol \\
      --train-smiles data/train_smiles.txt \\
      --out results/baseline_comparison
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# ─────────────────────────────────────────────────────────────────────────
# Lazy imports of RDKit / project utils
# ─────────────────────────────────────────────────────────────────────────

def _rdkit():
    from rdkit import RDLogger
    RDLogger.logger().setLevel(RDLogger.ERROR)
    from rdkit import Chem
    from rdkit.Chem import AllChem, QED, DataStructs
    return Chem, AllChem, QED, DataStructs


def _sa_scorer():
    """Return a callable sa(mol)→float using the project's sascorer."""
    sys.path.insert(0, str(REPO / "gemini_mol/utils"))
    import sascorer
    return sascorer.calculateScore


# ─────────────────────────────────────────────────────────────────────────
# Reading per-pocket SDFs / scores
# ─────────────────────────────────────────────────────────────────────────

def list_pockets(method_root: Path) -> List[Path]:
    if not method_root.exists():
        return []
    return sorted(p for p in method_root.iterdir() if p.is_dir() and any(p.glob("molecule_*.sdf")))


def load_mols(pocket_dir: Path):
    Chem, *_ = _rdkit()
    mols = []
    sdfs = sorted(pocket_dir.glob("molecule_*.sdf"))
    for s in sdfs:
        m = Chem.MolFromMolFile(str(s), removeHs=False, sanitize=False)
        if m is None:
            continue
        try:
            Chem.SanitizeMol(m)
        except Exception:
            mols.append(None)
            continue
        mols.append(m)
    # Pad with None for failed parses so n_total == len(sdfs)
    return mols, len(sdfs)


def load_vina_scores(pocket_dir: Path) -> Dict[str, float]:
    """Return {sdf_basename: vina_kcal/mol} for the pocket's own target."""
    sp = pocket_dir / "docking_scores.json"
    if not sp.exists():
        return {}
    data = json.loads(sp.read_text())
    targets = list(data.get("targets", {}).keys())
    if not targets:
        return {}
    key = f"vina_{targets[0]}"
    out = {}
    for m in data.get("molecules", []):
        v = m.get(key)
        if v is None:
            continue
        # m['molecule'] looks like 'molecule_3'  → file basename is 'molecule_3.sdf'
        out[f"{m['molecule']}.sdf"] = v
    return out


def reference_vina(pocket_dir: Path) -> Optional[float]:
    """Try to read a reference-ligand Vina from _meta.json or a sibling JSON.
    Returns None if not available — HighAffinity metric will be NaN.
    """
    meta = pocket_dir / "_meta.json"
    if meta.exists():
        d = json.loads(meta.read_text())
        if "reference_vina" in d:
            return float(d["reference_vina"])
    return None


# ─────────────────────────────────────────────────────────────────────────
# Metric routines
# ─────────────────────────────────────────────────────────────────────────

@dataclass
class PocketMetrics:
    family: str
    n_total: int
    n_valid: int
    validity: float
    uniqueness: Optional[float]
    novelty: Optional[float]
    diversity: Optional[float]
    qed_mean: Optional[float]
    sa_mean: Optional[float]
    vina_mean: Optional[float]
    vina_top10: Optional[float]
    high_affinity: Optional[float]


def compute_pocket_metrics(pocket_dir: Path, train_smiles_set: Optional[set],
                           sa_scorer) -> PocketMetrics:
    Chem, AllChem, QED, DataStructs = _rdkit()
    mols, n_total = load_mols(pocket_dir)
    valid_mols = [m for m in mols if m is not None]
    n_valid = len(valid_mols)
    validity = n_valid / n_total if n_total else 0.0

    smiles = []
    qed_vals, sa_vals = [], []
    for m in valid_mols:
        try:
            smi = Chem.MolToSmiles(m)
            smiles.append(smi)
            qed_vals.append(QED.qed(m))
            sa_vals.append(sa_scorer(m))
        except Exception:
            continue

    uniq = len(set(smiles)) / len(smiles) if smiles else None
    novelty = None
    if train_smiles_set is not None and smiles:
        novel = sum(1 for s in set(smiles) if s not in train_smiles_set)
        novelty = novel / len(set(smiles))

    diversity = None
    if len(valid_mols) > 1:
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, 2, 1024) for m in valid_mols]
        sims = []
        for i in range(len(fps)):
            sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i+1:]))
        if sims:
            diversity = 1.0 - statistics.mean(sims)

    qed_mean = statistics.mean(qed_vals) if qed_vals else None
    # Normalize SA to [0,1]: original SA in [1,10] (1=easy, 10=hard) → (10-sa)/9
    sa_norm_mean = statistics.mean((10 - s) / 9 for s in sa_vals) if sa_vals else None

    vina_map = load_vina_scores(pocket_dir)
    vinas_per_mol = []
    for s in sorted(pocket_dir.glob("molecule_*.sdf")):
        v = vina_map.get(s.name)
        if v is not None:
            vinas_per_mol.append(v)
    vina_mean = statistics.mean(vinas_per_mol) if vinas_per_mol else None
    if vinas_per_mol:
        sorted_v = sorted(vinas_per_mol)
        k = max(1, math.ceil(0.10 * len(sorted_v)))
        vina_top10 = statistics.mean(sorted_v[:k])
    else:
        vina_top10 = None

    ref_v = reference_vina(pocket_dir)
    if ref_v is not None and vinas_per_mol:
        high_aff = sum(1 for v in vinas_per_mol if v <= ref_v) / len(vinas_per_mol)
    else:
        high_aff = None

    return PocketMetrics(
        family=pocket_dir.name,
        n_total=n_total, n_valid=n_valid, validity=validity,
        uniqueness=uniq, novelty=novelty, diversity=diversity,
        qed_mean=qed_mean, sa_mean=sa_norm_mean,
        vina_mean=vina_mean, vina_top10=vina_top10, high_affinity=high_aff,
    )


# ─────────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────────

def _agg(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return None, None
    return statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0


def aggregate_method(method_name: str, pocket_metrics: List[PocketMetrics]) -> dict:
    out = {"method": method_name, "n_pockets": len(pocket_metrics),
           "n_mols_total": sum(p.n_total for p in pocket_metrics)}
    for col in ("validity", "uniqueness", "novelty", "diversity",
                "qed_mean", "sa_mean", "vina_mean", "vina_top10",
                "high_affinity"):
        m, s = _agg([getattr(p, col) for p in pocket_metrics])
        out[col + "_mean"] = m
        out[col + "_std"] = s
    out["source"] = "computed"
    return out


def paper_reported_rows():
    """Pull paper-reported numbers from the in-repo benchmarking module."""
    try:
        from gemini_mol.evaluators.benchmarking import BenchmarkingFramework
        runner = BenchmarkingFramework.__new__(BenchmarkingFramework)
        cfgs = BenchmarkingFramework.get_baseline_configs(runner)
    except Exception as e:
        print(f"WARN: could not load paper-reported baselines: {e}")
        return []
    rows = []
    for name, c in cfgs.items():
        rm = c.get("reference_metrics", {})
        rows.append({
            "method": f"{name} (paper)",
            "n_pockets": None, "n_mols_total": None,
            "validity_mean": rm.get("validity"), "validity_std": None,
            "uniqueness_mean": rm.get("uniqueness"), "uniqueness_std": None,
            "novelty_mean": rm.get("novelty"), "novelty_std": None,
            "diversity_mean": None, "diversity_std": None,
            "qed_mean_mean": rm.get("qed_score"), "qed_mean_std": None,
            "sa_mean_mean": None, "sa_mean_std": None,
            "vina_mean_mean": rm.get("vina_score_mean"), "vina_mean_std": None,
            "vina_top10_mean": None, "vina_top10_std": None,
            "high_affinity_mean": None, "high_affinity_std": None,
            "source": "paper",
        })
    return rows


# ─────────────────────────────────────────────────────────────────────────
# Output writers
# ─────────────────────────────────────────────────────────────────────────

CSV_COLS = ["method", "source", "n_pockets", "n_mols_total",
            "validity_mean", "validity_std",
            "uniqueness_mean", "uniqueness_std",
            "novelty_mean", "novelty_std",
            "diversity_mean", "diversity_std",
            "qed_mean_mean", "qed_mean_std",
            "sa_mean_mean", "sa_mean_std",
            "vina_mean_mean", "vina_mean_std",
            "vina_top10_mean", "vina_top10_std",
            "high_affinity_mean", "high_affinity_std"]


def fmt(v, decimals=3):
    if v is None:
        return "—"
    if isinstance(v, float) and math.isnan(v):
        return "—"
    return f"{v:.{decimals}f}"


def write_csv(rows, path: Path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_per_pocket_csv(method_to_pockets: Dict[str, List[PocketMetrics]], path: Path):
    cols = ["method", "family", "n_total", "n_valid",
            "validity", "uniqueness", "novelty", "diversity",
            "qed_mean", "sa_mean", "vina_mean", "vina_top10", "high_affinity"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for method, pms in method_to_pockets.items():
            for pm in pms:
                row = asdict(pm)
                row["method"] = method
                w.writerow(row)


def write_tex(rows, path: Path):
    """Compact LaTeX table with mean ± std. Bold-faces best per column."""
    cols = [("validity_mean", "Valid.↑", 3),
            ("uniqueness_mean", "Uniq.↑", 3),
            ("novelty_mean", "Novel.↑", 3),
            ("diversity_mean", "Div.↑", 3),
            ("qed_mean_mean", "QED↑", 3),
            ("sa_mean_mean", "SA↑", 3),
            ("vina_mean_mean", "Vina↓", 2),
            ("vina_top10_mean", "Vina(top10\\%)↓", 2),
            ("high_affinity_mean", "HighAff↑", 3)]
    # Find best per col (higher better unless suffix ↓)
    best = {}
    for key, _, _ in cols:
        vals = [(i, r.get(key)) for i, r in enumerate(rows) if r.get(key) is not None]
        if not vals:
            best[key] = -1
            continue
        if "↓" in dict(((k, lab) for k, lab, _ in cols))[key]:
            best[key] = min(vals, key=lambda x: x[1])[0]
        else:
            best[key] = max(vals, key=lambda x: x[1])[0]

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Head-to-head comparison on the CrossDocked test pocket set. "
        r"Best per column in \textbf{bold}. ``Vina↓'' lower is better, all others ↑ higher is better. "
        r"``HighAff'' = fraction of generated molecules with Vina $\leq$ reference ligand.}",
        r"\label{tab:baselines}",
        r"\begin{tabular}{l" + "c" * (len(cols) + 1) + "}",
        r"\hline",
        r"Method & N$_{\text{pkt}}$ & " + " & ".join(lab for _, lab, _ in cols) + r" \\",
        r"\hline",
    ]
    for i, r in enumerate(rows):
        cells = [r["method"].replace("_", r"\_"),
                 fmt(r.get("n_pockets"), 0)]
        for key, _, dec in cols:
            v = r.get(key)
            txt = fmt(v, dec)
            if i == best[key] and v is not None:
                txt = r"\textbf{" + txt + "}"
            cells.append(txt)
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\hline")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n")


# ─────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────

def parse_baseline_arg(s: str) -> Tuple[str, Path]:
    if ":" not in s:
        raise argparse.ArgumentTypeError(
            f"--baseline-root expects NAME:PATH, got '{s}'")
    name, path = s.split(":", 1)
    return name, Path(path).resolve()


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gemini-root", required=True,
                    help="A1/A2 output dir for GEMINI-Mol (contains <FAMILY>/molecule_*.sdf + docking_scores.json)")
    ap.add_argument("--baseline-root", action="append", default=[],
                    type=parse_baseline_arg, metavar="NAME:PATH",
                    help="repeat per baseline, e.g. diffsbdd:results/baselines/diffsbdd")
    ap.add_argument("--train-smiles", default=None,
                    help="text file with one training SMILES per line (for novelty)")
    ap.add_argument("--include-paper", action="store_true",
                    help="append paper-reported rows for baselines without on-disk SDFs")
    ap.add_argument("--out", default=str(REPO / "results/baseline_comparison"))
    ap.add_argument("--restrict-families", nargs="*",
                    help="only evaluate these family names (intersect across methods)")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # Load training SMILES set if provided
    train_set = None
    if args.train_smiles and Path(args.train_smiles).exists():
        with open(args.train_smiles) as f:
            train_set = {ln.strip() for ln in f if ln.strip()}
        print(f"loaded {len(train_set)} training SMILES for novelty")
    elif args.train_smiles:
        print(f"WARN: train smiles file not found: {args.train_smiles}; novelty=NaN")

    sa_scorer = _sa_scorer()

    methods: List[Tuple[str, Path]] = [("GEMINI-Mol", Path(args.gemini_root).resolve())] + args.baseline_root

    method_to_pockets: Dict[str, List[PocketMetrics]] = {}
    rows = []
    for name, root in methods:
        pockets = list_pockets(root)
        if args.restrict_families:
            pockets = [p for p in pockets if p.name in set(args.restrict_families)]
        if not pockets:
            print(f"SKIP {name}: no pocket dirs with SDFs at {root}")
            continue
        print(f"\n>> {name}: {len(pockets)} pockets")
        pms = []
        for pdir in pockets:
            pm = compute_pocket_metrics(pdir, train_set, sa_scorer)
            pms.append(pm)
            print(f"   {pm.family:35s} n={pm.n_valid}/{pm.n_total} "
                  f"validity={fmt(pm.validity,3)} qed={fmt(pm.qed_mean,3)} "
                  f"vina={fmt(pm.vina_mean,2)}")
        method_to_pockets[name] = pms
        rows.append(aggregate_method(name, pms))

    if args.include_paper:
        rows.extend(paper_reported_rows())

    csv_path = out / "table_baselines.csv"
    tex_path = out / "table_baselines.tex"
    pp_path = out / "per_pocket_metrics.csv"
    write_csv(rows, csv_path)
    write_tex(rows, tex_path)
    write_per_pocket_csv(method_to_pockets, pp_path)
    print(f"\n→ {csv_path}\n→ {tex_path}\n→ {pp_path}")


if __name__ == "__main__":
    main()
