"""
AutoDock Vina docking utilities.

Supports two backends:
  1. vina Python bindings (if installed) — original path via LigandPreparer + VinaRunner
  2. obabel + vina CLI — fallback that works without meeko/pyvina

Receptor preparation:
  - AutoDockTools prepare_receptor4.py (if installed)
  - obabel PDB→PDBQT fallback
"""

import os
import sys
import tempfile
import subprocess
import logging
import shutil
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import contextlib

import rdkit.Chem as Chem
from rdkit.Chem import AllChem

logger = logging.getLogger(__name__)

# Soft dependency checks
try:
    from openbabel import pybel, openbabel
    OPENBABEL_AVAILABLE = True
except ImportError:
    OPENBABEL_AVAILABLE = False

try:
    from meeko import MoleculePreparation, obutils
    MEEKO_AVAILABLE = True
except ImportError:
    MEEKO_AVAILABLE = False

try:
    from vina import Vina
    VINA_AVAILABLE = True
except ImportError:
    VINA_AVAILABLE = False

try:
    import AutoDockTools
    ADT_AVAILABLE = True
except ImportError:
    ADT_AVAILABLE = False

# Check for CLI tools
OBABEL_PATH = shutil.which('obabel')
VINA_CLI_PATH = shutil.which('vina')


def suppress_stdout(func):
    """Decorator to suppress stdout for noisy functions."""
    def wrapper(*args, **kwargs):
        with open(os.devnull, 'w') as devnull:
            with contextlib.redirect_stdout(devnull):
                return func(*args, **kwargs)
    return wrapper


# ═══════════════════════════════════════════════════════════════════════
# Ligand Preparation
# ═══════════════════════════════════════════════════════════════════════

class LigandPreparer:
    """Prepares ligands for docking using meeko (legacy path)."""

    def __init__(self, rdmol: Chem.Mol):
        if not MEEKO_AVAILABLE:
            raise RuntimeError(
                "meeko/openbabel required for LigandPreparer. "
                "Use sdf_to_pdbqt() as fallback."
            )
        self.rdmol = rdmol
        self.ob_mol = None

    def _rdkit_to_openbabel(self) -> None:
        mol_with_h = Chem.AddHs(self.rdmol, addCoords=True)
        if mol_with_h.GetNumConformers() == 0:
            AllChem.EmbedMolecule(mol_with_h, AllChem.ETKDG())
            AllChem.UFFOptimizeMolecule(mol_with_h)
        sdf_block = Chem.MolToMolBlock(mol_with_h)
        self.ob_mol = pybel.readstring('sdf', sdf_block)

    @suppress_stdout
    def to_pdbqt_string(self) -> str:
        if self.ob_mol is None:
            self._rdkit_to_openbabel()
        preparator = MoleculePreparation()
        preparator.prepare(self.ob_mol.OBMol)
        return preparator.write_pdbqt_string()

    def to_pdbqt_file(self, output_path: str) -> str:
        if self.ob_mol is None:
            self._rdkit_to_openbabel()
        preparator = MoleculePreparation()
        preparator.prepare(self.ob_mol.OBMol)
        preparator.write_pdbqt_file(output_path)
        return output_path


def sdf_to_pdbqt(sdf_path: str, pdbqt_path: str) -> str:
    """
    Convert SDF to PDBQT using obabel CLI.

    This is the primary ligand preparation path — works without meeko.
    Adds hydrogens and computes Gasteiger charges.
    """
    if OBABEL_PATH is None:
        raise RuntimeError("obabel not found. Install with: conda install -c conda-forge openbabel")

    result = subprocess.run(
        [OBABEL_PATH, sdf_path, '-O', pdbqt_path, '-h', '--partialcharge', 'gasteiger'],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not os.path.exists(pdbqt_path):
        raise RuntimeError(f"obabel SDF→PDBQT failed: {result.stderr}")
    return pdbqt_path


def translate_sdf_to_center(sdf_path: str, center: List[float], output_path: str) -> str:
    """
    Translate a molecule's coordinates so its centroid matches *center*.

    Generated molecules are often centered at the origin and must be
    repositioned into the binding pocket before Vina docking.
    """
    mol = Chem.MolFromMolFile(sdf_path, removeHs=False, sanitize=False)
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError(f"Cannot read conformer from {sdf_path}")

    import numpy as np
    conf = mol.GetConformer()
    pos = conf.GetPositions()
    centroid = pos.mean(axis=0)
    shift = np.array(center, dtype=float) - centroid

    for i in range(mol.GetNumAtoms()):
        x, y, z = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (x + shift[0], y + shift[1], z + shift[2]))

    writer = Chem.SDWriter(output_path)
    writer.write(mol)
    writer.close()
    return output_path


# ═══════════════════════════════════════════════════════════════════════
# Receptor Preparation
# ═══════════════════════════════════════════════════════════════════════

class ReceptorPreparer:
    """Prepares protein receptors for docking."""

    def __init__(self, pdb_path: str):
        if not os.path.exists(pdb_path):
            raise FileNotFoundError(f"PDB file not found: {pdb_path}")
        self.pdb_path = pdb_path
        self.pqr_path = None
        self.pdbqt_path = None

    def remove_water(self, output_path: str) -> str:
        with open(self.pdb_path) as f:
            lines = [l for l in f.readlines()
                     if l.startswith('ATOM') or l.startswith('HETATM')]
            dry_lines = [l for l in lines if 'HOH' not in l]
        with open(output_path, 'w') as f:
            f.write(''.join(dry_lines))
        self.pdb_path = output_path
        return output_path

    def add_hydrogens(self, output_pqr: str) -> Optional[str]:
        pdb2pqr = shutil.which('pdb2pqr30') or shutil.which('pdb2pqr')
        if pdb2pqr is None:
            logger.warning("pdb2pqr not found. Skipping hydrogen addition.")
            return None
        try:
            subprocess.run(
                [pdb2pqr, '--ff=AMBER', self.pdb_path, output_pqr],
                stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True,
            )
            self.pqr_path = output_pqr
            return output_pqr
        except subprocess.CalledProcessError as e:
            logger.warning(f"pdb2pqr failed: {e}")
            return None

    def to_pdbqt(self, output_pdbqt: str, input_pqr: Optional[str] = None) -> str:
        """Convert receptor to PDBQT. Tries ADT first, falls back to obabel."""
        input_file = input_pqr or self.pqr_path or self.pdb_path

        if ADT_AVAILABLE:
            prepare_receptor = os.path.join(
                AutoDockTools.__path__[0],
                'Utilities24/prepare_receptor4.py'
            )
            if os.path.exists(prepare_receptor):
                subprocess.run(
                    ['python3', prepare_receptor, '-r', input_file, '-o', output_pdbqt],
                    stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True,
                )
                self.pdbqt_path = output_pdbqt
                return output_pdbqt

        # Fallback: obabel
        return pdb_to_pdbqt(input_file, output_pdbqt)


def pdb_to_pdbqt(pdb_path: str, pdbqt_path: str) -> str:
    """Convert PDB to PDBQT using obabel CLI."""
    if OBABEL_PATH is None:
        raise RuntimeError("obabel not found. Install with: conda install -c conda-forge openbabel")

    result = subprocess.run(
        [OBABEL_PATH, pdb_path, '-O', pdbqt_path, '-xr', '-h'],
        capture_output=True, text=True,
    )
    if result.returncode != 0 or not os.path.exists(pdbqt_path):
        raise RuntimeError(f"obabel PDB→PDBQT failed: {result.stderr}")
    return pdbqt_path


# ═══════════════════════════════════════════════════════════════════════
# Vina Docking
# ═══════════════════════════════════════════════════════════════════════

class VinaRunner:
    """Runs AutoDock Vina docking via Python bindings."""

    def __init__(
        self,
        ligand_pdbqt: str,
        receptor_pdbqt: str,
        center: List[float],
        box_size: List[float],
        exhaustiveness: int = 8,
    ):
        if not VINA_AVAILABLE:
            raise RuntimeError("vina Python bindings required. Use dock_vina_cli() instead.")
        self.ligand_pdbqt = ligand_pdbqt
        self.receptor_pdbqt = receptor_pdbqt
        self.center = center
        self.box_size = box_size
        self.exhaustiveness = exhaustiveness

    def dock(
        self, mode: str = 'dock', n_poses: int = 1, seed: int = 0,
    ) -> Tuple[float, Optional[str]]:
        v = Vina(sf_name='vina', seed=seed, verbosity=0)
        v.set_receptor(self.receptor_pdbqt)
        v.set_ligand_from_file(self.ligand_pdbqt)
        v.compute_vina_maps(center=self.center, box_size=self.box_size)

        if mode == 'score_only':
            score = v.score()[0]
            pose = None
        elif mode == 'minimize':
            score = v.optimize()[0]
            pose = v.poses(n_poses=1)
        elif mode == 'dock':
            v.dock(exhaustiveness=self.exhaustiveness, n_poses=n_poses)
            score = v.energies(n_poses=1)[0][0]
            pose = v.poses(n_poses=1)
        else:
            raise ValueError(f"Invalid mode: {mode}")
        return score, pose


def dock_vina_cli(
    ligand_pdbqt: str,
    receptor_pdbqt: str,
    center: List[float],
    box_size: List[float],
    exhaustiveness: int = 8,
    n_poses: int = 1,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Dock using vina CLI (no Python bindings needed).

    Returns dict with 'score', 'poses_pdbqt' (path), 'success'.
    """
    if VINA_CLI_PATH is None:
        raise RuntimeError("vina CLI not found. Install AutoDock Vina.")

    with tempfile.NamedTemporaryFile(suffix='.pdbqt', delete=False) as f:
        out_path = f.name

    cmd = [
        VINA_CLI_PATH,
        '--receptor', receptor_pdbqt,
        '--ligand', ligand_pdbqt,
        '--center_x', str(center[0]),
        '--center_y', str(center[1]),
        '--center_z', str(center[2]),
        '--size_x', str(box_size[0]),
        '--size_y', str(box_size[1]),
        '--size_z', str(box_size[2]),
        '--exhaustiveness', str(exhaustiveness),
        '--num_modes', str(n_poses),
        '--out', out_path,
    ]
    if seed != 0:
        cmd.extend(['--seed', str(seed)])

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

    if result.returncode != 0:
        # Clean up
        if os.path.exists(out_path):
            os.unlink(out_path)
        return {'success': False, 'error': result.stderr, 'score': None}

    # Parse score from vina output
    score = _parse_vina_score(result.stdout)

    return {
        'success': True,
        'score': score,
        'poses_pdbqt': out_path,
    }


def _parse_vina_score(vina_output: str) -> Optional[float]:
    """Parse best score from vina stdout.

    Vina 1.2 outputs a results table like:
        mode |   affinity | dist from best mode
             | (kcal/mol) | rmsd l.b.| rmsd u.b.
        -----+------------+----------+----------
           1       -7.2      0.000      0.000
           2       -6.8      1.234      2.567

    We look for lines in this table (after the separator line) where the
    first token is an integer mode number and the second is a float score.
    The progress bar line ("0%   10   20 ...") is skipped because it
    contains '%'.
    """
    in_table = False
    for line in vina_output.split('\n'):
        stripped = line.strip()
        # Detect the separator that precedes score rows
        if stripped.startswith('-----+'):
            in_table = True
            continue
        if not in_table:
            continue
        # Empty line or non-data line ends the table
        if not stripped:
            break
        parts = stripped.split()
        if len(parts) >= 2:
            try:
                mode = int(parts[0])
                score = float(parts[1])
                if mode == 1:
                    return score
            except ValueError:
                continue
    return None


# ═══════════════════════════════════════════════════════════════════════
# Batch Docking
# ═══════════════════════════════════════════════════════════════════════

def dock_sdf_against_receptor(
    sdf_path: str,
    receptor_pdb: str,
    center: List[float],
    box_size: List[float],
    exhaustiveness: int = 8,
) -> Dict[str, Any]:
    """
    Dock a single SDF molecule against a receptor.

    Handles full pipeline: SDF→PDBQT, PDB→PDBQT, dock.
    Returns dict with 'score', 'success', 'error'.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Translate ligand centroid into pocket center, then convert
        centered_sdf = os.path.join(tmpdir, 'ligand_centered.sdf')
        lig_pdbqt = os.path.join(tmpdir, 'ligand.pdbqt')
        try:
            translate_sdf_to_center(sdf_path, center, centered_sdf)
            sdf_to_pdbqt(centered_sdf, lig_pdbqt)
        except Exception as e:
            return {'success': False, 'score': None, 'error': f'Ligand prep failed: {e}'}

        # Prepare receptor (cache outside this function for batch use)
        rec_pdbqt = os.path.join(tmpdir, 'receptor.pdbqt')
        try:
            pdb_to_pdbqt(receptor_pdb, rec_pdbqt)
        except Exception as e:
            return {'success': False, 'score': None, 'error': f'Receptor prep failed: {e}'}

        # Dock
        try:
            result = dock_vina_cli(
                lig_pdbqt, rec_pdbqt, center,
                box_size=[box_size] * 3 if isinstance(box_size, (int, float)) else box_size,
                exhaustiveness=exhaustiveness,
            )
            # Clean up pose file
            if result.get('poses_pdbqt') and os.path.exists(result['poses_pdbqt']):
                os.unlink(result['poses_pdbqt'])
            return result
        except Exception as e:
            return {'success': False, 'score': None, 'error': f'Docking failed: {e}'}


def batch_dock(
    sdf_dir: str,
    receptor_pdb: str,
    center: List[float],
    box_size: List[float],
    exhaustiveness: int = 8,
    receptor_pdbqt_cache: Optional[str] = None,
    save_poses: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Dock all molecule_*.sdf files in a directory against a receptor.

    Args:
        sdf_dir: Directory containing molecule_*.sdf files
        receptor_pdb: Path to receptor PDB
        center: Binding site center [x, y, z]
        box_size: Search box size [x, y, z] or scalar
        exhaustiveness: Vina exhaustiveness
        receptor_pdbqt_cache: Pre-computed receptor PDBQT (avoids re-prep)
        save_poses: If set, directory to save docked pose PDBQT files into.

    Returns:
        List of docking result dicts with 'sdf', 'score', 'success'
    """
    import glob

    # Prepare receptor once
    if receptor_pdbqt_cache and os.path.exists(receptor_pdbqt_cache):
        rec_pdbqt = receptor_pdbqt_cache
    else:
        rec_pdbqt = receptor_pdbqt_cache or tempfile.mktemp(suffix='.pdbqt')
        pdb_to_pdbqt(receptor_pdb, rec_pdbqt)
        logger.info(f"Receptor PDBQT: {rec_pdbqt}")

    box = [box_size] * 3 if isinstance(box_size, (int, float)) else list(box_size)

    sdf_files = sorted(glob.glob(os.path.join(sdf_dir, 'molecule_*.sdf')))
    results = []

    for sdf_path in sdf_files:
        mol_name = Path(sdf_path).stem
        with tempfile.TemporaryDirectory() as tmpdir:
            lig_pdbqt = os.path.join(tmpdir, 'ligand.pdbqt')
            try:
                # Translate molecule centroid to pocket center so Vina
                # can sample poses inside the binding site.
                centered_sdf = os.path.join(tmpdir, 'ligand_centered.sdf')
                translate_sdf_to_center(sdf_path, center, centered_sdf)
                sdf_to_pdbqt(centered_sdf, lig_pdbqt)
                dock_result = dock_vina_cli(
                    lig_pdbqt, rec_pdbqt, center, box,
                    exhaustiveness=exhaustiveness,
                )
                # Save or clean up pose file
                if dock_result.get('poses_pdbqt') and os.path.exists(dock_result['poses_pdbqt']):
                    if save_poses:
                        os.makedirs(save_poses, exist_ok=True)
                        dest = os.path.join(save_poses, f'{mol_name}_docked.pdbqt')
                        shutil.copy2(dock_result['poses_pdbqt'], dest)
                        dock_result['poses_pdbqt'] = dest
                    else:
                        os.unlink(dock_result['poses_pdbqt'])
                        dock_result.pop('poses_pdbqt', None)
                dock_result['sdf'] = sdf_path
                dock_result['molecule'] = mol_name
                results.append(dock_result)
            except Exception as e:
                results.append({
                    'sdf': sdf_path, 'molecule': mol_name,
                    'success': False, 'score': None, 'error': str(e),
                })

    return results


def calculate_box_from_ligand(rdmol: Chem.Mol, buffer: float = 5.0) -> Tuple[List[float], List[float]]:
    """Calculate docking box from ligand coordinates."""
    if rdmol.GetNumConformers() == 0:
        raise ValueError("Molecule has no 3D coordinates")
    pos = rdmol.GetConformer(0).GetPositions()
    center = ((pos.max(0) + pos.min(0)) / 2).tolist()
    box_size = ((pos.max(0) - pos.min(0)) + buffer).tolist()
    return center, box_size
