#!/usr/bin/env python3
"""
A7 — Redock RMSD: crystal-pose recovery + GEMINI-Mol pose strain.

Two evaluations per pocket:

  (i) CRYSTAL REDOCK: take the reference ligand (the one used to define
      the pocket), strip its 3D pose, redock with Vina, then measure
      RMSD between the docked pose and the original crystal pose.
      This is the standard SBDD docking-recovery benchmark.

  (ii) GEMINI POSE STRAIN: for every molecule_*.sdf in the matching
       benchmark pocket dir (from A1), redock with Vina and measure
       RMSD between the model's emitted 3D coords (translated into
       the pocket) and the Vina-relaxed pose. Large strain ⇒ model
       generates poses Vina rejects.

Output (per pocket):
    <out>/<FAMILY>/crystal_redock.json   {ref_sdf, vina_score, rmsd_to_crystal}
    <out>/<FAMILY>/gemini_strain.csv     molecule, vina_score, rmsd_to_gen, n_atoms
And one summary:
    <out>/redock_summary.csv

Pure CPU. Uses gemini_mol/utils/docking.py + RDKit GetBestRMS.

Usage:
    python scripts/eval/redock_rmsd.py \\
        --gemini-root results/benchmark_eval/full_run \\
        --bbox-size 25.0 \\
        --out-dir results/redock_rmsd
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def _rdkit():
    from rdkit import RDLogger
    RDLogger.logger().setLevel(RDLogger.ERROR)
    from rdkit import Chem
    from rdkit.Chem import AllChem
    return Chem, AllChem


def _docking():
    from gemini_mol.utils import docking as d
    return d


# ─────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────

def ligand_centroid(sdf_path: Path):
    Chem, _ = _rdkit()
    m = Chem.MolFromMolFile(str(sdf_path), removeHs=True, sanitize=False)
    conf = m.GetConformer()
    n = m.GetNumAtoms()
    xs = ys = zs = 0.0
    for i in range(n):
        p = conf.GetAtomPosition(i)
        xs += p.x; ys += p.y; zs += p.z
    return xs / n, ys / n, zs / n


def heavy_atom_rmsd(mol_a, mol_b):
    """Use RDKit best-match RMSD (handles atom permutations / symmetry)."""
    Chem, AllChem = _rdkit()
    try:
        return float(AllChem.GetBestRMS(mol_a, mol_b))
    except Exception:
        # Fallback: assume same atom ordering
        try:
            a = mol_a.GetConformer().GetPositions()
            b = mol_b.GetConformer().GetPositions()
            if a.shape != b.shape:
                return None
            return float(((a - b) ** 2).sum(1).mean() ** 0.5)
        except Exception:
            return None


def load_mol_with_h(sdf_path):
    Chem, _ = _rdkit()
    m = Chem.MolFromMolFile(str(sdf_path), removeHs=False, sanitize=False)
    if m is None:
        return None
    try:
        Chem.SanitizeMol(m)
    except Exception:
        pass
    return m


def pdbqt_pose_to_mol(pdbqt_path, template_mol):
    """Convert a Vina docked pose (PDBQT, MODEL 1) to RDKit Mol with bond template."""
    Chem, AllChem = _rdkit()
    # obabel converts pdbqt → sdf preserving the docked coords
    with tempfile.TemporaryDirectory() as td:
        sdf = Path(td) / "pose.sdf"
        r = subprocess.run(
            ["obabel", str(pdbqt_path), "-O", str(sdf), "-l", "1"],
            capture_output=True, text=True,
        )
        if r.returncode != 0 or not sdf.exists():
            return None
        m = Chem.MolFromMolFile(str(sdf), removeHs=False, sanitize=False)
        if m is None:
            return None
        try:
            Chem.SanitizeMol(m)
        except Exception:
            pass
        # Use template bond orders if heavy atom counts match
        if template_mol is not None and m.GetNumHeavyAtoms() == template_mol.GetNumHeavyAtoms():
            try:
                m = AllChem.AssignBondOrdersFromTemplate(template_mol, m)
            except Exception:
                pass
        return m


# ─────────────────────────────────────────────────────────────────────────
# Discovery
# ─────────────────────────────────────────────────────────────────────────

def discover_pockets(gemini_root: Path):
    """Each subdir of gemini_root with _meta.json + molecule_*.sdf."""
    out = []
    for d in sorted(p for p in gemini_root.iterdir() if p.is_dir()):
        meta = d / "_meta.json"
        if not meta.exists():
            continue
        out.append((d.name, json.loads(meta.read_text()), d))
    return out


# ─────────────────────────────────────────────────────────────────────────
# Per-pocket evaluation
# ─────────────────────────────────────────────────────────────────────────

def crystal_redock(ref_sdf, rec_pdb, center, bbox, work_dir, exhaustiveness=8):
    """Strip 3D pose of ref ligand → redock with Vina → return (vina_score, rmsd_to_crystal)."""
    docking = _docking()
    Chem, AllChem = _rdkit()

    work_dir = Path(work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    rec_pdbqt = work_dir / "receptor.pdbqt"
    if not rec_pdbqt.exists():
        docking.pdb_to_pdbqt(str(rec_pdb), str(rec_pdbqt))

    # Crystal mol
    crystal = load_mol_with_h(ref_sdf)
    if crystal is None:
        return None, None, "could not parse ref sdf"

    # Strip 3D: regenerate 3D from SMILES via UFF embedding (loses crystal pose)
    try:
        smi = Chem.MolToSmiles(crystal)
        stripped = Chem.MolFromSmiles(smi)
        stripped = Chem.AddHs(stripped)
        AllChem.EmbedMolecule(stripped, randomSeed=0)
        AllChem.UFFOptimizeMolecule(stripped, maxIters=200)
    except Exception as e:
        return None, None, f"strip+embed failed: {e}"

    stripped_sdf = work_dir / "ref_stripped.sdf"
    Chem.SDWriter(str(stripped_sdf)).write(stripped)
    centered_sdf = work_dir / "ref_centered.sdf"
    docking.translate_sdf_to_center(str(stripped_sdf), list(center), str(centered_sdf))
    lig_pdbqt = work_dir / "ref_lig.pdbqt"
    docking.sdf_to_pdbqt(str(centered_sdf), str(lig_pdbqt))

    res = docking.dock_vina_cli(
        str(lig_pdbqt), str(rec_pdbqt), list(center), [float(bbox)] * 3,
        exhaustiveness=exhaustiveness,
    )
    score = res.get("score") if isinstance(res, dict) else None
    docked_pdbqt_path = res.get("poses_pdbqt") if isinstance(res, dict) else None
    docked_pdbqt = Path(docked_pdbqt_path) if docked_pdbqt_path else None
    if docked_pdbqt is not None:
        # Persist a copy in the work dir (dock_vina_cli writes to a tempfile)
        kept = work_dir / "ref_docked.pdbqt"
        try:
            kept.write_bytes(docked_pdbqt.read_bytes())
            docked_pdbqt = kept
        except Exception:
            pass
    docked_mol = pdbqt_pose_to_mol(docked_pdbqt, crystal) if (docked_pdbqt and docked_pdbqt.exists()) else None
    rmsd = None
    if docked_mol is not None:
        # Compare docked pose vs crystal (heavy atoms only)
        c_no_h = Chem.RemoveHs(crystal)
        d_no_h = Chem.RemoveHs(docked_mol)
        rmsd = heavy_atom_rmsd(c_no_h, d_no_h)
    return score, rmsd, None


def gemini_pose_strain(pocket_dir, rec_pdb, center, bbox, work_dir, exhaustiveness=8,
                       max_mols=None):
    """For each molecule_*.sdf in pocket_dir, redock and measure RMSD vs the model's pose."""
    docking = _docking()
    Chem, _ = _rdkit()

    work_dir = Path(work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    rec_pdbqt = work_dir / "receptor.pdbqt"
    if not rec_pdbqt.exists():
        docking.pdb_to_pdbqt(str(rec_pdb), str(rec_pdbqt))

    rows = []
    sdfs = sorted(pocket_dir.glob("molecule_*.sdf"))
    if max_mols is not None:
        sdfs = sdfs[:max_mols]
    for sdf in sdfs:
        gen_mol = load_mol_with_h(sdf)
        if gen_mol is None:
            rows.append((sdf.name, None, None, None, "parse_fail"))
            continue
        try:
            with tempfile.TemporaryDirectory() as td:
                centered_sdf = Path(td) / "centered.sdf"
                docking.translate_sdf_to_center(str(sdf), list(center), str(centered_sdf))
                lig_pdbqt = Path(td) / "lig.pdbqt"
                docking.sdf_to_pdbqt(str(centered_sdf), str(lig_pdbqt))
                res = docking.dock_vina_cli(
                    str(lig_pdbqt), str(rec_pdbqt), list(center), [float(bbox)] * 3,
                    exhaustiveness=exhaustiveness,
                )
                score = res.get("score") if isinstance(res, dict) else None
                docked_pdbqt_path = res.get("poses_pdbqt") if isinstance(res, dict) else None
                docked_pdbqt = Path(docked_pdbqt_path) if docked_pdbqt_path else None
                docked_mol = pdbqt_pose_to_mol(docked_pdbqt, gen_mol) if (docked_pdbqt and docked_pdbqt.exists()) else None
                rmsd = None
                if docked_mol is not None:
                    g_no_h = Chem.RemoveHs(gen_mol)
                    d_no_h = Chem.RemoveHs(docked_mol)
                    rmsd = heavy_atom_rmsd(g_no_h, d_no_h)
                rows.append((sdf.name, score, rmsd, gen_mol.GetNumHeavyAtoms(), None))
        except Exception as e:
            rows.append((sdf.name, None, None, None, f"err: {type(e).__name__}: {e}"))
    return rows


def fmt(v, dec=2):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    return f"{v:.{dec}f}"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gemini-root", required=True,
                    help="A1 output dir (each <FAMILY>/ has molecule_*.sdf + _meta.json)")
    ap.add_argument("--bbox-size", type=float, default=25.0,
                    help="Vina search box (override _meta.json bbox_size)")
    ap.add_argument("--exhaustiveness", type=int, default=8)
    ap.add_argument("--out-dir", default=str(REPO / "results/redock_rmsd"))
    ap.add_argument("--max-mols-per-pocket", type=int, default=None,
                    help="cap molecules per pocket for cost control")
    ap.add_argument("--families", nargs="*",
                    help="restrict to these family names")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip pockets whose summary line already exists")
    args = ap.parse_args()

    out_root = Path(args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    gemini_root = Path(args.gemini_root).resolve()
    if not gemini_root.exists():
        sys.exit(f"gemini root not found: {gemini_root}")
    pockets = discover_pockets(gemini_root)
    if args.families:
        wanted = set(args.families)
        pockets = [p for p in pockets if p[0] in wanted]
    print(f"redocking on {len(pockets)} pockets from {gemini_root}")

    summary = out_root / "redock_summary.csv"
    write_header = not summary.exists()
    seen = set()
    if not write_header:
        with open(summary) as f:
            for r in csv.DictReader(f):
                seen.add(r["family"])

    with open(summary, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "family", "n_mols",
                "crystal_redock_vina", "crystal_redock_rmsd",
                "mean_gen_vina", "mean_gen_strain_rmsd",
                "median_gen_strain_rmsd",
                "frac_strain_le2", "frac_strain_le4",
                "runtime_s",
            ])

        for fam, meta, pdir in pockets:
            if args.skip_existing and fam in seen:
                print(f"SKIP {fam}: already in summary")
                continue
            t0 = time.time()
            ref_sdf = (REPO / meta["ref_sdf"]).resolve() if not Path(meta["ref_sdf"]).is_absolute() else Path(meta["ref_sdf"])
            rec_pdb = (REPO / meta["rec_pdb"]).resolve() if not Path(meta["rec_pdb"]).is_absolute() else Path(meta["rec_pdb"])
            center = meta["center"]
            bbox = args.bbox_size or meta.get("bbox_size", 25.0)
            wdir = out_root / fam
            wdir.mkdir(parents=True, exist_ok=True)

            print(f"\n>> {fam}")
            print(f"   crystal redock...")
            cs, crmsd, cerr = crystal_redock(ref_sdf, rec_pdb, center, bbox,
                                              wdir / "_crystal", args.exhaustiveness)
            if cerr:
                print(f"   crystal redock FAILED: {cerr}")
            (wdir / "crystal_redock.json").write_text(json.dumps({
                "ref_sdf": str(ref_sdf),
                "vina_score": cs, "rmsd_to_crystal": crmsd,
                "error": cerr,
            }, indent=2))

            print(f"   gemini pose strain...")
            rows = gemini_pose_strain(pdir, rec_pdb, center, bbox,
                                       wdir / "_strain", args.exhaustiveness,
                                       args.max_mols_per_pocket)
            with open(wdir / "gemini_strain.csv", "w", newline="") as gf:
                gw = csv.writer(gf)
                gw.writerow(["sdf", "vina_score", "rmsd_to_gen_pose",
                             "n_heavy_atoms", "error"])
                for r in rows:
                    gw.writerow(list(r))

            vinas = [r[1] for r in rows if r[1] is not None]
            rmsds = [r[2] for r in rows if r[2] is not None]
            mv = statistics.mean(vinas) if vinas else None
            mr = statistics.mean(rmsds) if rmsds else None
            md = statistics.median(rmsds) if rmsds else None
            f2 = sum(1 for x in rmsds if x <= 2.0) / len(rmsds) if rmsds else None
            f4 = sum(1 for x in rmsds if x <= 4.0) / len(rmsds) if rmsds else None
            dt = time.time() - t0
            w.writerow([
                fam, len(rows),
                fmt(cs, 2), fmt(crmsd, 3),
                fmt(mv, 2), fmt(mr, 3), fmt(md, 3),
                fmt(f2, 3), fmt(f4, 3),
                fmt(dt, 1),
            ])
            f.flush()
            print(f"   crystal: vina={fmt(cs,2)} rmsd={fmt(crmsd,2)}Å  | "
                  f"gen: mean_vina={fmt(mv,2)}  mean_rmsd={fmt(mr,2)}Å  "
                  f"frac≤2Å={fmt(f2,2)}  | {dt:.1f}s")

    print(f"\nDONE. summary -> {summary}")


if __name__ == "__main__":
    main()
