#!/usr/bin/env python3
"""
Publication-quality geometry distribution figures for GEMINI-Mol.

Produces Nature Communications-style pairwise distance distribution plots
matching DiffGui paper (Figs 2 & 3):
  - Figure A: C-C pairwise distance distribution (0-2 A)
  - Figure B: All-atom pairwise distance distribution (0-12 A)

Each panel shows "True" (gray fill) vs "GEMINI-Mol" (colored line) with
JS divergence in the title.

Usage:
    python scripts/plot_geometry_distributions.py \
        --results-dirs results/run1 results/run2 \
        --output figures/geometry.pdf
"""

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import jensenshannon, pdist

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── Reference distributions ─────────────────────────────────────────────

REF_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..",
    "gemini_mol", "infra", "tools", "geometry",
    "_ref_pairdist_distribution.npy",
)

CC_BINS = np.linspace(0, 2, 101)   # 100 bins, 101 edges
ALL_BINS = np.linspace(0, 12, 101)


def load_reference():
    """Load reference (training data) pairwise distance distributions."""
    data = np.load(REF_PATH, allow_pickle=True).item()
    # 101 values → histogram counts for 100 bins (last value is overflow/edge)
    ref_cc = np.array(data["CC_2A"][:100], dtype=np.float64)
    ref_all = np.array(data["All_12A"][:100], dtype=np.float64)
    # Normalize to probability distributions
    ref_cc = ref_cc / (ref_cc.sum() + 1e-12)
    ref_all = ref_all / (ref_all.sum() + 1e-12)
    return ref_cc, ref_all


# ── Molecule loading ─────────────────────────────────────────────────────

def load_mols_from_sdf(sdf_paths):
    """Load RDKit molecules from SDF files."""
    from rdkit.Chem import SDMolSupplier
    mols = []
    for path in sdf_paths:
        supplier = SDMolSupplier(path, removeHs=True, sanitize=False)
        for mol in supplier:
            if mol is not None and mol.GetNumAtoms() >= 2:
                mols.append(mol)
    return mols


def load_mols_from_dir(results_dir):
    """Load all SDF molecules from a results directory."""
    # Try combined SDF first
    combined = os.path.join(results_dir, "generated_molecules.sdf")
    if os.path.exists(combined):
        mols = load_mols_from_sdf([combined])
        if mols:
            return mols

    # Fall back to individual SDFs
    sdf_files = sorted(glob.glob(os.path.join(results_dir, "molecule_*.sdf")))
    if sdf_files:
        return load_mols_from_sdf(sdf_files)

    return []


# ── Distribution computation ────────────────────────────────────────────

def compute_pairwise_distributions(mols):
    """Compute C-C and all-atom pairwise distance distributions from molecules."""
    cc_distances = []
    all_distances = []

    for mol in mols:
        conf = mol.GetConformer()
        positions = conf.GetPositions()

        # All-atom pairwise distances
        if len(positions) >= 2:
            pw = pdist(positions)
            all_distances.extend(pw.tolist())

        # C-C pairwise distances
        c_indices = [
            a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 6
        ]
        if len(c_indices) >= 2:
            c_pos = positions[c_indices]
            cc_pw = pdist(c_pos)
            cc_distances.extend(cc_pw.tolist())

    # Build histograms
    cc_hist, _ = np.histogram(cc_distances, bins=CC_BINS, density=False)
    all_hist, _ = np.histogram(all_distances, bins=ALL_BINS, density=False)

    # Normalize to probability
    cc_hist = cc_hist.astype(np.float64)
    all_hist = all_hist.astype(np.float64)
    cc_hist = cc_hist / (cc_hist.sum() + 1e-12)
    all_hist = all_hist / (all_hist.sum() + 1e-12)

    return cc_hist, all_hist, len(cc_distances), len(all_distances)


# ── Plotting ─────────────────────────────────────────────────────────────

# Nature Communications style settings
NATURE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.2,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.dpi": 150,
}

COLOR_REF = "#B0B0B0"  # Gray for reference
COLOR_GEN = "#2166AC"  # Blue for generated


def plot_distributions(run_results, ref_cc, ref_all, output_path):
    """
    Create publication figure with C-C and all-atom pairwise distance panels.

    Args:
        run_results: list of (name, cc_hist, all_hist) tuples
        ref_cc, ref_all: reference distributions
        output_path: output file path (PDF/PNG)
    """
    plt.rcParams.update(NATURE_RC)

    n_runs = len(run_results)
    fig, axes = plt.subplots(
        n_runs, 2,
        figsize=(7.2, 1.8 * max(n_runs, 1)),  # ~180mm wide (Nature single column)
        squeeze=False,
    )

    cc_centers = (CC_BINS[:-1] + CC_BINS[1:]) / 2
    all_centers = (ALL_BINS[:-1] + ALL_BINS[1:]) / 2

    for row, (name, cc_hist, all_hist) in enumerate(run_results):
        # C-C panel
        ax_cc = axes[row, 0]
        js_cc = float(jensenshannon(ref_cc + 1e-12, cc_hist + 1e-12))
        ax_cc.fill_between(cc_centers, ref_cc, alpha=0.4, color=COLOR_REF, label="True")
        ax_cc.plot(cc_centers, cc_hist, color=COLOR_GEN, label="GEMINI-Mol")
        ax_cc.set_title(f"{name} — C-C (JS={js_cc:.4f})")
        ax_cc.set_xlabel("Distance (Å)")
        ax_cc.set_ylabel("Density")
        ax_cc.set_xlim(0, 2)
        ax_cc.legend(frameon=False)
        ax_cc.spines["top"].set_visible(False)
        ax_cc.spines["right"].set_visible(False)

        # All-atom panel
        ax_all = axes[row, 1]
        js_all = float(jensenshannon(ref_all + 1e-12, all_hist + 1e-12))
        ax_all.fill_between(all_centers, ref_all, alpha=0.4, color=COLOR_REF, label="True")
        ax_all.plot(all_centers, all_hist, color=COLOR_GEN, label="GEMINI-Mol")
        ax_all.set_title(f"{name} — All-atom (JS={js_all:.4f})")
        ax_all.set_xlabel("Distance (Å)")
        ax_all.set_ylabel("Density")
        ax_all.set_xlim(0, 12)
        ax_all.legend(frameon=False)
        ax_all.spines["top"].set_visible(False)
        ax_all.spines["right"].set_visible(False)

    fig.tight_layout(pad=1.0)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    print(f"Saved figure to {output_path}")


# ── CLI ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Plot pairwise distance distributions for generated molecules."
    )
    parser.add_argument(
        "--results-dirs", nargs="+", required=True,
        help="Directories containing generated SDF files",
    )
    parser.add_argument(
        "--labels", nargs="+", default=None,
        help="Labels for each run (defaults to directory names)",
    )
    parser.add_argument(
        "--output", default="figures/geometry_distributions.pdf",
        help="Output figure path (PDF or PNG)",
    )
    args = parser.parse_args()

    labels = args.labels or [os.path.basename(d.rstrip("/")) for d in args.results_dirs]
    if len(labels) != len(args.results_dirs):
        parser.error("Number of --labels must match number of --results-dirs")

    # Load reference
    ref_cc, ref_all = load_reference()
    print(f"Loaded reference distributions from {REF_PATH}")

    # Process each run
    run_results = []
    for label, rdir in zip(labels, args.results_dirs):
        mols = load_mols_from_dir(rdir)
        if not mols:
            print(f"WARNING: No molecules found in {rdir}, skipping.")
            continue
        cc_hist, all_hist, n_cc, n_all = compute_pairwise_distributions(mols)
        print(f"  {label}: {len(mols)} molecules, {n_cc} C-C pairs, {n_all} all-atom pairs")
        run_results.append((label, cc_hist, all_hist))

    if not run_results:
        print("ERROR: No molecules loaded from any directory.")
        sys.exit(1)

    plot_distributions(run_results, ref_cc, ref_all, args.output)


if __name__ == "__main__":
    main()
