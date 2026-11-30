#!/usr/bin/env python3
"""
A8 — ADMET surrogate validation on TDC official test splits.

For each loaded Chemprop checkpoint, runs prediction on the matching
TDC test set under data/tdc_admet/<ENDPOINT>/<ENDPOINT>_test.csv and
computes the standard metric:

  - regression endpoints  → MAE, RMSE, R², Spearman ρ
  - classification endpoints → AUROC, AUPRC, Accuracy@0.5

Output:
    <out>/admet_surrogate_validation.csv
    <out>/admet_surrogate_validation.tex   (LaTeX table)

Pure CPU. Reuses ChempropSurrogate.predict_admet() — no model retraining.

Usage:
    python scripts/eval/admet_surrogate_validation.py \\
        --tdc-root data/tdc_admet \\
        --models-root models/chemprop_surrogates/ADMET \\
        --out results/admet_validation
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from gemini_mol.models.surrogates.chemprop_surrogate import (  # noqa: E402
    ADMET_ENDPOINTS, ChempropSurrogate,
)


def load_test_csv(tdc_root: Path, endpoint: str):
    """Return (smiles_list, y_list)."""
    p = tdc_root / endpoint / f"{endpoint}_test.csv"
    if not p.exists():
        return None, None
    smis, ys = [], []
    with open(p) as f:
        r = csv.DictReader(f)
        for row in r:
            s = row.get("smiles") or row.get("Drug")
            y = row.get("Y") or row.get("y")
            if s is None or y is None:
                continue
            try:
                ys.append(float(y))
                smis.append(s)
            except ValueError:
                continue
    return smis, ys


# ─────────────────────────────────────────────────────────────────────────
# Metrics (no sklearn dependency — implement directly)
# ─────────────────────────────────────────────────────────────────────────

def mae(y, yhat):
    return sum(abs(a - b) for a, b in zip(y, yhat)) / len(y)


def rmse(y, yhat):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y, yhat)) / len(y))


def r2(y, yhat):
    if len(y) < 2:
        return None
    my = sum(y) / len(y)
    ss_tot = sum((a - my) ** 2 for a in y)
    ss_res = sum((a - b) ** 2 for a, b in zip(y, yhat))
    if ss_tot == 0:
        return None
    return 1.0 - ss_res / ss_tot


def spearman(y, yhat):
    if len(y) < 3:
        return None
    def ranks(xs):
        s = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0] * len(xs)
        for k, i in enumerate(s):
            r[i] = k + 1
        return r
    ry, rh = ranks(y), ranks(yhat)
    n = len(y)
    mry = sum(ry) / n
    mrh = sum(rh) / n
    num = sum((ry[i] - mry) * (rh[i] - mrh) for i in range(n))
    den = math.sqrt(sum((ry[i] - mry) ** 2 for i in range(n)) *
                    sum((rh[i] - mrh) ** 2 for i in range(n)))
    return None if den == 0 else num / den


def auroc(y_true, scores):
    """Mann–Whitney AUROC (binary y_true)."""
    pos = [s for s, y in zip(scores, y_true) if y == 1]
    neg = [s for s, y in zip(scores, y_true) if y == 0]
    if not pos or not neg:
        return None
    n_pairs = len(pos) * len(neg)
    s = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                s += 1.0
            elif p == n:
                s += 0.5
    return s / n_pairs


def auprc(y_true, scores):
    """Average precision via the standard step-function definition."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    tp = fp = 0
    n_pos = sum(1 for y in y_true if y == 1)
    if n_pos == 0:
        return None
    last_recall = 0.0
    ap = 0.0
    for idx in order:
        if y_true[idx] == 1:
            tp += 1
        else:
            fp += 1
        prec = tp / (tp + fp)
        rec = tp / n_pos
        ap += prec * (rec - last_recall)
        last_recall = rec
    return ap


def accuracy_at_threshold(y_true, scores, thr=0.5):
    return sum(1 for y, s in zip(y_true, scores) if (s >= thr) == bool(y)) / len(y_true)


# ─────────────────────────────────────────────────────────────────────────
# Surrogate loading + per-endpoint eval
# ─────────────────────────────────────────────────────────────────────────

def evaluate_endpoint(surr: ChempropSurrogate, endpoint: str, smiles, y_true):
    meta = ADMET_ENDPOINTS.get(endpoint, {})
    metric_type = meta.get("metric")
    try:
        out = surr.predict_admet(smiles, endpoint, return_uncertainty=False)
    except Exception as e:
        return {"endpoint": endpoint, "n": len(smiles), "error": str(e),
                "metric_type": metric_type}
    means = out.get("mean")
    if hasattr(means, "tolist"):
        means = means.tolist()
    if isinstance(means, list) and means and isinstance(means[0], (list, tuple)):
        means = [m[0] if len(m) > 0 else None for m in means]
    if means is None or len(means) != len(y_true):
        return {"endpoint": endpoint, "n": len(smiles), "error": "shape mismatch",
                "metric_type": metric_type}

    row = {"endpoint": endpoint, "n": len(smiles), "metric_type": metric_type,
           "category": meta.get("category", "?")}
    if metric_type == "regression":
        row["mae"] = mae(y_true, means)
        row["rmse"] = rmse(y_true, means)
        row["r2"] = r2(y_true, means)
        row["spearman"] = spearman(y_true, means)
    else:
        # Make sure y_true is binary-like
        try:
            yb = [int(round(y)) for y in y_true]
        except Exception:
            yb = y_true
        row["auroc"] = auroc(yb, means)
        row["auprc"] = auprc(yb, means)
        row["acc"] = accuracy_at_threshold(yb, means, thr=0.5)
    return row


def fmt(v, dec=3):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    return f"{v:.{dec}f}"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tdc-root", default=str(REPO / "data/tdc_admet"))
    ap.add_argument("--models-root", default=str(REPO / "models/chemprop_surrogates/ADMET"),
                    help="root dir containing per-endpoint chemprop checkpoint folders")
    ap.add_argument("--out", default=str(REPO / "results/admet_validation"))
    ap.add_argument("--endpoints", nargs="*",
                    help="restrict to specific endpoint names (default: all 22)")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tdc_root = Path(args.tdc_root)
    models_root = Path(args.models_root)

    eps = args.endpoints or list(ADMET_ENDPOINTS.keys())
    print(f"endpoints to evaluate: {len(eps)}")

    # Load surrogate suite (all requested endpoints together if possible)
    print("loading ChempropSurrogate...")
    surr = ChempropSurrogate(
        device=args.device,
        load_admet=True,
        admet_endpoints=eps,
    )
    loaded = list(surr.admet_models.keys()) if hasattr(surr, "admet_models") else []
    print(f"loaded {len(loaded)} ADMET endpoints from {models_root}")

    rows = []
    for ep in eps:
        if ep not in loaded:
            print(f"  SKIP {ep}: no checkpoint loaded")
            rows.append({"endpoint": ep, "n": None, "metric_type": ADMET_ENDPOINTS.get(ep, {}).get("metric"),
                         "category": ADMET_ENDPOINTS.get(ep, {}).get("category", "?"),
                         "error": "no checkpoint"})
            continue
        smis, ys = load_test_csv(tdc_root, ep)
        if smis is None:
            print(f"  SKIP {ep}: test split missing under {tdc_root/ep}")
            rows.append({"endpoint": ep, "n": None, "metric_type": ADMET_ENDPOINTS.get(ep, {}).get("metric"),
                         "category": ADMET_ENDPOINTS.get(ep, {}).get("category", "?"),
                         "error": "no test split"})
            continue
        print(f"  >> {ep}: {len(smis)} test mols")
        r = evaluate_endpoint(surr, ep, smis, ys)
        rows.append(r)
        if "error" in r:
            print(f"     ERROR: {r['error']}")
        elif r["metric_type"] == "regression":
            print(f"     MAE={fmt(r['mae'])} RMSE={fmt(r['rmse'])} R2={fmt(r['r2'])} ρ={fmt(r['spearman'])}")
        else:
            print(f"     AUROC={fmt(r['auroc'])} AUPRC={fmt(r['auprc'])} Acc={fmt(r['acc'])}")

    # CSV
    fields = ["category", "endpoint", "metric_type", "n",
              "mae", "rmse", "r2", "spearman",
              "auroc", "auprc", "acc", "error"]
    csv_path = out / "admet_surrogate_validation.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # LaTeX
    tex = [r"\begin{table}[h]",
           r"\centering",
           r"\caption{ADMET surrogate validation on TDC official test splits. "
           r"Regression: MAE, RMSE, R$^2$, Spearman $\rho$. "
           r"Classification: AUROC, AUPRC, Accuracy@0.5.}",
           r"\label{tab:admet-validation}",
           r"\begin{tabular}{llrlrrr}",
           r"\hline",
           r"Category & Endpoint & N & Metric & A & B & C \\",
           r"\hline"]
    for r in rows:
        cat = r.get("category", "?")
        ep = r["endpoint"].replace("_", r"\_")
        n = r.get("n") or "—"
        mt = r.get("metric_type") or "?"
        if r.get("error"):
            tex.append(f"{cat} & {ep} & {n} & {mt} & "
                       f"\\multicolumn{{3}}{{l}}{{{r['error']}}} \\\\")
            continue
        if mt == "regression":
            tex.append(f"{cat} & {ep} & {n} & R$^2$/MAE/$\\rho$ & "
                       f"{fmt(r.get('r2'))} & {fmt(r.get('mae'))} & {fmt(r.get('spearman'))} \\\\")
        else:
            tex.append(f"{cat} & {ep} & {n} & AUROC/AUPRC/Acc & "
                       f"{fmt(r.get('auroc'))} & {fmt(r.get('auprc'))} & {fmt(r.get('acc'))} \\\\")
    tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (out / "admet_surrogate_validation.tex").write_text("\n".join(tex) + "\n")
    print(f"\n→ {csv_path}\n→ {out/'admet_surrogate_validation.tex'}")


if __name__ == "__main__":
    main()
