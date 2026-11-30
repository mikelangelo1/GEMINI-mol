"""
Post-generation docking CLI.

Dock all generated molecules against one or more protein targets using
AutoDock Vina and/or Gnina CNN scoring.

Usage:
  python -m gemini_mol.cli.dock_molecules \
      --results-dir results/single-3top \
      --targets 3TOP:examples/3TOP.pdb:2.862,-11.929,0.836:22.034 \
                1HNY:examples/1hny.pdb:8.523,49.444,17.668:15.551

  # Gnina only (no Vina)
  python -m gemini_mol.cli.dock_molecules \
      --results-dir results/single-3top \
      --targets 3TOP:examples/3TOP.pdb:2.862,-11.929,0.836:22.034 \
      --scorer gnina

  # Both scorers
  python -m gemini_mol.cli.dock_molecules \
      --results-dir results/dual-3top-1hny \
      --targets 3TOP:examples/3TOP.pdb:2.862,-11.929,0.836:22.034 \
                1HNY:examples/1hny.pdb:8.523,49.444,17.668:15.551 \
      --scorer both

Target format:  NAME:PDB_PATH:CX,CY,CZ:BOX_SIZE
"""

import argparse
import glob
import json
import os
import logging
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_target(target_str: str) -> dict:
    """Parse target string: NAME:PDB_PATH:CX,CY,CZ:BOX_SIZE"""
    parts = target_str.split(':')
    if len(parts) != 4:
        raise ValueError(
            f"Invalid target format: '{target_str}'. "
            "Expected NAME:PDB_PATH:CX,CY,CZ:BOX_SIZE"
        )
    name = parts[0]
    pdb_path = parts[1]
    center = [float(x) for x in parts[2].split(',')]
    box_size = float(parts[3])

    if not os.path.exists(pdb_path):
        raise FileNotFoundError(f"PDB not found: {pdb_path}")
    if len(center) != 3:
        raise ValueError(f"Center must have 3 coordinates, got {len(center)}")

    return {'name': name, 'pdb': pdb_path, 'center': center, 'box_size': box_size}


# ═══════════════════════════════════════════════════════════════════════
# Vina batch docking
# ═══════════════════════════════════════════════════════════════════════

def dock_vina_batch(
    sdf_dir: str,
    target: dict,
    exhaustiveness: int = 8,
    save_poses: bool = False,
) -> List[Dict[str, Any]]:
    """Dock all molecule_*.sdf against a target using Vina CLI."""
    from ..utils.docking import batch_dock, pdb_to_pdbqt
    import shutil

    # Prepare receptor once
    cache_dir = os.path.join(sdf_dir, ".receptor_cache")
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{target['name']}.pdbqt")
    if not os.path.exists(cache_path):
        print(f"  Preparing receptor {target['name']} (PDBQT)...")
        pdb_to_pdbqt(target['pdb'], cache_path)

    poses_dir = None
    if save_poses:
        poses_dir = os.path.join(sdf_dir, "docked_poses", target['name'])
        os.makedirs(poses_dir, exist_ok=True)
        # Copy receptor PDBQT into poses dir for easy visualization
        shutil.copy2(cache_path, os.path.join(poses_dir, f"receptor_{target['name']}.pdbqt"))

    results = batch_dock(
        sdf_dir=sdf_dir,
        receptor_pdb=target['pdb'],
        center=target['center'],
        box_size=target['box_size'],
        exhaustiveness=exhaustiveness,
        receptor_pdbqt_cache=cache_path,
        save_poses=poses_dir,
    )

    # Rename score key for clarity
    for r in results:
        r['vina_score'] = r.pop('score', None)
    return results


# ═══════════════════════════════════════════════════════════════════════
# Gnina batch scoring
# ═══════════════════════════════════════════════════════════════════════

def dock_gnina_batch(
    sdf_dir: str,
    target: dict,
) -> List[Dict[str, Any]]:
    """Score all molecule_*.sdf against a target using Gnina subprocess."""
    from ..models.surrogates.gnina_subprocess import GninaSubprocessScorer

    scorer = GninaSubprocessScorer(model_name='crossdock_default2018', device='cuda')
    if not scorer.available:
        print("  WARNING: Gnina not available, skipping CNN scoring")
        return []

    sdf_files = sorted(glob.glob(os.path.join(sdf_dir, 'molecule_*.sdf')))
    results = []

    for sdf_path in sdf_files:
        mol_name = Path(sdf_path).stem
        result = scorer.score_sdf(
            sdf_path=sdf_path,
            protein_pdb=target['pdb'],
            center=target['center'],
            box_size=target['box_size'],
        )
        results.append({
            'sdf': sdf_path,
            'molecule': mol_name,
            'success': 'error' not in result,
            'cnn_score': result.get('cnn_score'),
            'cnn_affinity': result.get('cnn_affinity'),
            'error': result.get('error'),
        })

    scorer.shutdown()
    return results


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Dock generated molecules against protein targets",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--results-dir", required=True,
        help="Directory containing molecule_*.sdf files",
    )
    parser.add_argument(
        "--targets", nargs="+", required=True,
        help="Target specs: NAME:PDB:CX,CY,CZ:BOX_SIZE",
    )
    parser.add_argument(
        "--scorer", choices=["vina", "gnina", "both"], default="vina",
        help="Which scorer to use (default: vina)",
    )
    parser.add_argument(
        "--exhaustiveness", type=int, default=8,
        help="Vina search exhaustiveness (default: 8)",
    )
    parser.add_argument(
        "--output", default=None,
        help="Output JSON path (default: {results-dir}/docking_scores.json)",
    )
    parser.add_argument(
        "--save-poses", action="store_true", default=False,
        help="Save docked pose PDBQT files and receptor PDBQT for visualization",
    )
    args = parser.parse_args()

    output_path = args.output or os.path.join(args.results_dir, "docking_scores.json")
    targets = [parse_target(t) for t in args.targets]
    use_vina = args.scorer in ("vina", "both")
    use_gnina = args.scorer in ("gnina", "both")

    sdf_count = len(glob.glob(os.path.join(args.results_dir, 'molecule_*.sdf')))

    print(f"\n{'='*60}")
    print(f"  Post-Generation Docking")
    print(f"  Results: {args.results_dir} ({sdf_count} molecules)")
    print(f"  Targets: {', '.join(t['name'] for t in targets)}")
    print(f"  Scorer: {args.scorer}")
    if use_vina:
        print(f"  Vina exhaustiveness: {args.exhaustiveness}")
    print(f"{'='*60}\n")

    # Collect results per target
    all_vina = {}
    all_gnina = {}

    for target in targets:
        print(f"\n--- Target: {target['name']} ---")
        print(f"  PDB: {target['pdb']}")
        print(f"  Center: ({target['center'][0]:.3f}, {target['center'][1]:.3f}, {target['center'][2]:.3f})")
        print(f"  Box: {target['box_size']:.1f} A")

        if use_vina:
            print(f"\n  [Vina docking]")
            vina_results = dock_vina_batch(args.results_dir, target, args.exhaustiveness,
                                              save_poses=args.save_poses)
            n_ok = sum(1 for r in vina_results if r['success'])
            scores = [r['vina_score'] for r in vina_results if r['success'] and r['vina_score'] is not None]
            print(f"  Docked: {n_ok}/{len(vina_results)}")
            if scores:
                arr = np.array(scores)
                print(f"  Vina: mean={arr.mean():.2f}, min={arr.min():.2f}, max={arr.max():.2f} kcal/mol")
            all_vina[target['name']] = vina_results

        if use_gnina:
            print(f"\n  [Gnina CNN scoring]")
            gnina_results = dock_gnina_batch(args.results_dir, target)
            n_ok = sum(1 for r in gnina_results if r['success'])
            cnn_scores = [r['cnn_affinity'] for r in gnina_results if r['success'] and r['cnn_affinity'] is not None]
            print(f"  Scored: {n_ok}/{len(gnina_results)}")
            if cnn_scores:
                arr = np.array(cnn_scores)
                print(f"  CNN affinity: mean={arr.mean():.2f}, min={arr.min():.2f}, max={arr.max():.2f}")
            all_gnina[target['name']] = gnina_results

    # Merge per-molecule results across targets and scorers
    molecules = {}
    target_names = [t['name'] for t in targets]

    for tn in target_names:
        for r in all_vina.get(tn, []):
            mol = r.get('molecule', '')
            if mol not in molecules:
                molecules[mol] = {'molecule': mol, 'sdf': r.get('sdf', '')}
            molecules[mol][f"vina_{tn}"] = r.get('vina_score')

        for r in all_gnina.get(tn, []):
            mol = r.get('molecule', '')
            if mol not in molecules:
                molecules[mol] = {'molecule': mol, 'sdf': r.get('sdf', '')}
            molecules[mol][f"gnina_cnn_{tn}"] = r.get('cnn_score')
            molecules[mol][f"gnina_aff_{tn}"] = r.get('cnn_affinity')

    # Print summary table
    mol_list = sorted(molecules.values(), key=lambda m: m['molecule'])

    print(f"\n{'='*70}")
    print(f"  Docking Summary")
    print(f"{'='*70}")

    # Build header
    cols = []
    for tn in target_names:
        if use_vina:
            cols.append(f"Vina_{tn}")
        if use_gnina:
            cols.append(f"CNN_{tn}")

    header = f"  {'Molecule':<15}"
    for c in cols:
        header += f" {c:>12}"
    print(header)
    print(f"  {'-'*15}" + f" {'-'*12}" * len(cols))

    for mol in mol_list:
        line = f"  {mol['molecule']:<15}"
        for tn in target_names:
            if use_vina:
                v = mol.get(f"vina_{tn}")
                line += f" {v:>12.2f}" if v is not None else f" {'FAIL':>12}"
            if use_gnina:
                g = mol.get(f"gnina_aff_{tn}")
                line += f" {g:>12.2f}" if g is not None else f" {'FAIL':>12}"
        print(line)

    print(f"{'='*70}\n")

    # Save JSON
    output_data = {
        'targets': {t['name']: {'pdb': t['pdb'], 'center': t['center'], 'box_size': t['box_size']}
                     for t in targets},
        'scorer': args.scorer,
        'exhaustiveness': args.exhaustiveness if use_vina else None,
        'molecules': mol_list,
    }
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    print(f"Saved docking scores to {output_path}")


if __name__ == "__main__":
    main()
