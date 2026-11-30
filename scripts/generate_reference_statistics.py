#!/usr/bin/env python3
"""
Generate Reference Statistics for GEMINI-Mol Validation

This script computes reference distributions from molecular datasets
that are used for validating generated molecules. The original statistics
were computed from ~100K molecules from CrossDocked2020.

Usage:
    # Generate from 100K molecules (original)
    python scripts/generate_reference_statistics.py \
        --dataset-path data/crossdocked_pocket10 \
        --subset-size 100000 \
        --output-dir gemini_mol/infra/tools/

    # Generate from 50K molecules
    python scripts/generate_reference_statistics.py \
        --dataset-path data/crossdocked_pocket10 \
        --subset-size 50000 \
        --output-dir outputs/reference_stats_50k/

    # Generate from 200K molecules
    python scripts/generate_reference_statistics.py \
        --dataset-path data/crossdocked_pocket10 \
        --subset-size 200000 \
        --output-dir outputs/reference_stats_200k/

    # Compare with existing statistics
    python scripts/generate_reference_statistics.py \
        --dataset-path data/crossdocked_pocket10 \
        --subset-size 100000 \
        --output-dir outputs/reference_stats_comparison/ \
        --compare-with gemini_mol/infra/tools/
"""

import sys
import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict, Counter
from tqdm import tqdm
import logging

# Add parent directory to path for importing gemini_mol
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Fragments
from scipy.spatial.distance import jensenshannon

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReferenceStatisticsGenerator:
    """Generate reference statistics from molecular dataset."""

    def __init__(
        self,
        dataset_path: str,
        subset_size: int,
        output_dir: str,
        seed: int = 42
    ):
        """
        Initialize statistics generator.

        Args:
            dataset_path: Path to LMDB dataset
            subset_size: Number of molecules to sample
            output_dir: Directory to save statistics
            seed: Random seed for reproducibility
        """
        self.dataset_path = Path(dataset_path)
        self.subset_size = subset_size
        self.output_dir = Path(output_dir)
        self.seed = seed

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize counters
        self.atom_counts = Counter()
        self.bond_lengths = defaultdict(list)
        self.bond_angles = defaultdict(list)
        self.pair_distances = defaultdict(list)
        self.functional_groups = Counter()
        self.num_molecules_analyzed = 0

        # Atomic numbers to track
        self.tracked_atoms = {6, 7, 8, 9, 15, 16, 17, 35, 53}  # C, N, O, F, P, S, Cl, Br, I

        logger.info(f"Initialized generator:")
        logger.info(f"  Dataset: {self.dataset_path}")
        logger.info(f"  Subset size: {self.subset_size:,}")
        logger.info(f"  Output: {self.output_dir}")
        logger.info(f"  Random seed: {self.seed}")

    def load_dataset(self) -> List[Chem.Mol]:
        """Load molecules from dataset."""
        logger.info("Loading dataset...")

        # Load from LMDB (CrossDocked2020 data)
        molecules = self._load_from_lmdb()

        if not molecules:
            raise RuntimeError(
                "Failed to load molecules from LMDB. "
                "This script requires CrossDocked2020 LMDB data."
            )

        return molecules

    def _load_from_lmdb(self) -> List[Chem.Mol]:
        """Load molecules directly from LMDB without full package import."""
        try:
            import lmdb
            import pickle
            import io
            import sys

            # Create dummy modules for unpickling
            class DummyModule:
                def __getattr__(self, name):
                    return DummyModule()

            # Register dummy modules
            sys.modules['utils'] = DummyModule()
            sys.modules['utils.data'] = DummyModule()

            # Custom unpickler
            class SafeUnpickler(pickle.Unpickler):
                def find_class(self, module, name):
                    # Redirect problematic imports
                    if module.startswith('utils'):
                        # Use torch_geometric.data.Data instead
                        from torch_geometric.data import Data
                        return Data
                    return super().find_class(module, name)

            # Find LMDB file
            lmdb_path = None

            if self.dataset_path.is_dir():
                # Look for processed LMDB files
                for lmdb_file in self.dataset_path.glob("*_processed.lmdb"):
                    if lmdb_file.stat().st_size > 1000000:  # > 1MB (skip test DBs)
                        lmdb_path = lmdb_file
                        break

            if lmdb_path is None:
                logger.info("No LMDB file found")
                return []

            logger.info(f"Loading LMDB from: {lmdb_path}")

            # Open LMDB - the .lmdb file itself
            env = lmdb.open(
                str(lmdb_path),
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                subdir=False  # Treat as single file, not directory
            )

            # Count entries
            with env.begin() as txn:
                num_entries = txn.stat()['entries']

            logger.info(f"Found {num_entries} entries in LMDB")

            # Sample indices
            np.random.seed(self.seed)
            if num_entries > self.subset_size:
                indices = np.random.choice(num_entries, self.subset_size, replace=False)
            else:
                indices = np.arange(num_entries)
                logger.warning(f"Dataset has only {num_entries} samples, using all")

            molecules = []
            logger.info(f"Extracting {len(indices)} ligands...")

            # Debug: Check first entry structure
            with env.begin() as txn:
                first_value = txn.get(b'0')
                if first_value:
                    try:
                        first_data = SafeUnpickler(io.BytesIO(first_value)).load()
                        logger.info(f"First entry type: {type(first_data)}")
                        logger.info(f"First entry attributes: {[k for k in dir(first_data) if not k.startswith('_')][:20]}")
                    except Exception as e:
                        logger.warning(f"Failed to inspect first entry: {e}")

            with env.begin() as txn:
                for idx in tqdm(sorted(indices), desc="Loading from LMDB"):
                    try:
                        # Load data
                        key = str(idx).encode()
                        value = txn.get(key)

                        if value is None:
                            continue

                        # Use SafeUnpickler to handle missing modules
                        data = SafeUnpickler(io.BytesIO(value)).load()

                        # Extract ligand coordinates and atoms
                        if hasattr(data, 'ligand_pos') and hasattr(data, 'ligand_element'):
                            # Convert torch tensors to numpy arrays
                            if torch.is_tensor(data.ligand_pos):
                                positions = data.ligand_pos.numpy()
                            else:
                                positions = np.array(data.ligand_pos)

                            if torch.is_tensor(data.ligand_element):
                                atomic_nums = data.ligand_element.numpy()
                            else:
                                atomic_nums = np.array(data.ligand_element)

                            # Get bond information if available
                            bond_index = None
                            bond_types = None
                            if hasattr(data, 'ligand_bond_index') and hasattr(data, 'ligand_bond_type'):
                                if torch.is_tensor(data.ligand_bond_index):
                                    bond_index = data.ligand_bond_index.numpy()
                                else:
                                    bond_index = np.array(data.ligand_bond_index)

                                if torch.is_tensor(data.ligand_bond_type):
                                    bond_types = data.ligand_bond_type.numpy()
                                else:
                                    bond_types = np.array(data.ligand_bond_type)

                            mol = self._reconstruct_molecule_from_atomic_nums(
                                positions=positions,
                                atomic_nums=atomic_nums,
                                bond_index=bond_index,
                                bond_types=bond_types
                            )

                            if mol is not None:
                                molecules.append(mol)
                        else:
                            # Log what attributes are actually present
                            if idx == sorted(indices)[0]:  # First item only
                                logger.warning(f"Data missing expected attributes. Has: {[k for k in dir(data) if not k.startswith('_')]}")
                    except Exception as e:
                        if idx == sorted(indices)[0]:  # First item only
                            logger.error(f"Failed to load entry {idx}: {e}")
                        continue

            env.close()

            logger.info(f"Successfully loaded {len(molecules)} molecules from LMDB")
            return molecules

        except Exception as e:
            logger.error(f"Failed to load from LMDB: {e}")
            return []

    def _reconstruct_molecule_from_atomic_nums(
        self,
        positions: np.ndarray,
        atomic_nums: np.ndarray,
        bond_index: Optional[np.ndarray] = None,
        bond_types: Optional[np.ndarray] = None
    ) -> Optional[Chem.Mol]:
        """Reconstruct RDKit molecule from positions, atomic numbers, and bond information."""
        try:
            # Create molecule
            mol = Chem.RWMol()
            for atomic_num in atomic_nums:
                atom = Chem.Atom(int(atomic_num))
                mol.AddAtom(atom)

            # Add coordinates
            conf = Chem.Conformer(len(atomic_nums))
            for i, coord in enumerate(positions):
                conf.SetAtomPosition(i, coord.tolist())
            mol.AddConformer(conf)

            # Add bonds with proper bond types if available
            if bond_index is not None and bond_types is not None:
                # bond_index is shape [2, num_bonds]
                # bond_types is shape [num_bonds] with values 1=SINGLE, 2=DOUBLE, 3=TRIPLE, 4=AROMATIC
                bond_type_map = {
                    1: Chem.BondType.SINGLE,
                    2: Chem.BondType.DOUBLE,
                    3: Chem.BondType.TRIPLE,
                    4: Chem.BondType.AROMATIC,
                }

                num_bonds = bond_index.shape[1]
                for i in range(num_bonds):
                    atom_i = int(bond_index[0, i])
                    atom_j = int(bond_index[1, i])
                    bond_type = int(bond_types[i])

                    # Only add bond if it doesn't exist yet (bonds are bidirectional)
                    if not mol.GetBondBetweenAtoms(atom_i, atom_j):
                        rdkit_bond_type = bond_type_map.get(bond_type, Chem.BondType.SINGLE)
                        mol.AddBond(atom_i, atom_j, rdkit_bond_type)
            else:
                # Fallback: infer bonds from distances
                mol = self._infer_bonds(mol)

            # Sanitize
            Chem.SanitizeMol(mol)

            return mol.GetMol()

        except Exception as e:
            logger.debug(f"Failed to reconstruct molecule: {e}")
            return None

    def _load_from_sdf(self) -> List[Chem.Mol]:
        """Fallback: load from SDF files if available."""
        sdf_files = list(self.dataset_path.rglob("*.sdf"))

        if not sdf_files:
            raise FileNotFoundError(f"No SDF files found in {self.dataset_path}")

        logger.info(f"Found {len(sdf_files)} SDF files")

        molecules = []
        np.random.seed(self.seed)

        # Sample SDF files if needed
        if len(sdf_files) > self.subset_size:
            sdf_files = np.random.choice(sdf_files, self.subset_size, replace=False)

        for sdf_path in tqdm(sdf_files, desc="Loading SDF files"):
            try:
                suppl = Chem.SDMolSupplier(str(sdf_path))
                for mol in suppl:
                    if mol is not None:
                        molecules.append(mol)
                        if len(molecules) >= self.subset_size:
                            break
            except Exception as e:
                logger.debug(f"Failed to load {sdf_path}: {e}")

            if len(molecules) >= self.subset_size:
                break

        logger.info(f"Loaded {len(molecules)} molecules from SDF files")
        return molecules

    def _reconstruct_molecule_from_data(self, data) -> Optional[Chem.Mol]:
        """Reconstruct RDKit molecule from dataset entry."""
        try:
            # Get ligand positions and atom features
            pos = data.ligand_pos.numpy()

            # Get atomic numbers
            if hasattr(data, 'ligand_atom_feature'):
                atom_features = data.ligand_atom_feature.numpy()
                if atom_features.shape[1] > 0:
                    atomic_nums = atom_features[:, 0].astype(int)
                else:
                    return None
            else:
                return None

            # Create molecule
            mol = Chem.RWMol()
            for atomic_num in atomic_nums:
                atom = Chem.Atom(int(atomic_num))
                mol.AddAtom(atom)

            # Add coordinates
            conf = Chem.Conformer(len(atomic_nums))
            for i, coord in enumerate(pos):
                conf.SetAtomPosition(i, coord.tolist())
            mol.AddConformer(conf)

            # Infer bonds from distances
            mol = self._infer_bonds(mol)

            # Sanitize
            Chem.SanitizeMol(mol)

            return mol.GetMol()

        except Exception as e:
            logger.debug(f"Failed to reconstruct molecule: {e}")
            return None

    def _infer_bonds(self, mol: Chem.RWMol) -> Chem.RWMol:
        """Infer bonds from 3D coordinates using distance heuristics."""
        conf = mol.GetConformer()
        num_atoms = mol.GetNumAtoms()

        # Covalent radii (Angstroms)
        COVALENT_RADII = {
            1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57,
            15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39
        }

        for i in range(num_atoms):
            for j in range(i + 1, num_atoms):
                pos_i = conf.GetAtomPosition(i)
                pos_j = conf.GetAtomPosition(j)

                distance = pos_i.Distance(pos_j)

                atom_i = mol.GetAtomWithIdx(i)
                atom_j = mol.GetAtomWithIdx(j)

                # Get covalent radii
                r_i = COVALENT_RADII.get(atom_i.GetAtomicNum(), 1.5)
                r_j = COVALENT_RADII.get(atom_j.GetAtomicNum(), 1.5)

                # Bond if distance < sum of radii + tolerance
                if distance < (r_i + r_j + 0.4):
                    mol.AddBond(i, j, Chem.BondType.SINGLE)

        return mol

    def compute_statistics(self, molecules: List[Chem.Mol]):
        """Compute all reference statistics."""
        logger.info("Computing reference statistics...")

        # Debug: Check first molecule
        if molecules:
            first_mol = molecules[0]
            logger.info(f"First molecule: {first_mol.GetNumAtoms()} atoms, "
                       f"{first_mol.GetNumConformers()} conformers")

        for mol in tqdm(molecules, desc="Analyzing molecules"):
            self._analyze_molecule(mol)

        logger.info("Analysis complete. Generating outputs...")

    def _analyze_molecule(self, mol: Chem.Mol):
        """Analyze single molecule and update statistics."""
        try:
            # Increment molecule counter
            self.num_molecules_analyzed += 1

            # Count atoms from original molecule
            atoms_before = sum(self.atom_counts.values())
            atom_types_in_mol = set()
            for atom in mol.GetAtoms():
                atomic_num = atom.GetAtomicNum()
                atom_types_in_mol.add(atomic_num)
                if atomic_num in self.tracked_atoms:
                    self.atom_counts[atomic_num] += 1
            atoms_after = sum(self.atom_counts.values())

            # Debug: Log first molecule's details
            if atoms_before == 0:
                logger.info(f"First molecule: atom types {sorted(atom_types_in_mol)}, "
                           f"counted {atoms_after} atoms, "
                           f"tracked: {self.tracked_atoms}")

            # Use original molecule with existing conformer for geometry analysis
            if mol.GetNumConformers() == 0:
                logger.debug("Molecule has no conformer, skipping geometry analysis")
                # Still count functional groups
                self._count_functional_groups(mol)
                return

            conf = mol.GetConformer()
            mol_h = mol  # Use original molecule, skip adding H to avoid issues
            for bond in mol_h.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()

                atom_i = mol_h.GetAtomWithIdx(i).GetAtomicNum()
                atom_j = mol_h.GetAtomWithIdx(j).GetAtomicNum()

                # Get bond length
                pos_i = np.array(conf.GetAtomPosition(i))
                pos_j = np.array(conf.GetAtomPosition(j))
                length = np.linalg.norm(pos_i - pos_j)

                # Store by atom pair (sorted)
                pair = tuple(sorted([atom_i, atom_j]))
                self.bond_lengths[pair].append(length)

            # Analyze angles (for all atom triplets connected by bonds)
            for atom in mol_h.GetAtoms():
                idx = atom.GetIdx()
                neighbors = [n.GetIdx() for n in atom.GetNeighbors()]

                if len(neighbors) >= 2:
                    for i in range(len(neighbors)):
                        for j in range(i + 1, len(neighbors)):
                            idx_i = neighbors[i]
                            idx_j = neighbors[j]

                            # Calculate angle i-idx-j
                            pos_i = np.array(conf.GetAtomPosition(idx_i))
                            pos_center = np.array(conf.GetAtomPosition(idx))
                            pos_j = np.array(conf.GetAtomPosition(idx_j))

                            v1 = pos_i - pos_center
                            v2 = pos_j - pos_center

                            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                            cos_angle = np.clip(cos_angle, -1.0, 1.0)
                            angle = np.arccos(cos_angle) * 180 / np.pi

                            # Store by atom types
                            atom_i = mol_h.GetAtomWithIdx(idx_i).GetAtomicNum()
                            atom_center = atom.GetAtomicNum()
                            atom_j = mol_h.GetAtomWithIdx(idx_j).GetAtomicNum()

                            triplet = tuple(sorted([atom_i, atom_j]) + [atom_center])
                            self.bond_angles[triplet].append(angle)

            # Analyze pair distances (all pairs, not just bonded)
            positions = [conf.GetAtomPosition(i) for i in range(mol_h.GetNumAtoms())]
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    atom_i = mol_h.GetAtomWithIdx(i).GetAtomicNum()
                    atom_j = mol_h.GetAtomWithIdx(j).GetAtomicNum()

                    if atom_i in self.tracked_atoms and atom_j in self.tracked_atoms:
                        dist = np.linalg.norm(
                            np.array(positions[i]) - np.array(positions[j])
                        )

                        pair = tuple(sorted([atom_i, atom_j]))
                        self.pair_distances[pair].append(dist)

            # Analyze functional groups
            try:
                self._count_functional_groups(mol)
            except Exception as fg_error:
                logger.warning(f"Failed to count functional groups: {fg_error}")

        except Exception as e:
            logger.debug(f"Failed to analyze molecule: {e}")

    def _count_functional_groups(self, mol: Chem.Mol):
        """Count functional groups in molecule using SMARTS patterns."""
        # Common functional groups defined as SMARTS patterns
        # SMARTS is a language for describing molecular patterns (like regex for molecules)
        fg_smarts = {
            'hydroxyl': '[OX2H]',  # -OH
            'carbonyl': '[CX3]=[OX1]',  # C=O
            'carboxyl': '[CX3](=O)[OX2H1]',  # -COOH
            'amine': '[NX3;H2,H1;!$(NC=O)]',  # -NH2, -NH- (not amide)
            'amide': '[NX3][CX3](=[OX1])[#6]',  # -CONH-
            'ester': '[#6][CX3](=O)[OX2H0][#6]',  # -COO-
            'ether': '[OD2]([#6])[#6]',  # C-O-C
            'ketone': '[#6][CX3](=O)[#6]',  # R-CO-R
            'aldehyde': '[CX3H1](=O)[#6]',  # R-CHO
            'aromatic_ring': 'c1ccccc1',  # benzene ring
            'nitrile': '[NX1]#[CX2]',  # -C≡N
            'nitro': '[$([NX3](=O)=O),$([NX3+](=O)[O-])][!#8]',  # -NO2
            'sulfone': '[$([#16X4](=[OX1])(=[OX1])([#6])[#6]),$([#16X4+2]([OX1-])([OX1-])([#6])[#6])]',  # -SO2-
            'sulfonamide': '[#16X4]([NX3])(=[OX1])(=[OX1])[#6]',  # -SO2NH-
            'halogen': '[F,Cl,Br,I]',  # F, Cl, Br, I
            'thiol': '[#16X2H]',  # -SH
            'phosphate': '[PX4](=[OX1])([OX2])[OX2]',  # phosphate group
        }

        total_count = 0
        for name, smarts in fg_smarts.items():
            try:
                pattern = Chem.MolFromSmarts(smarts)
                if pattern is not None:
                    matches = mol.GetSubstructMatches(pattern)
                    count = len(matches)
                    if count > 0:
                        self.functional_groups[name] += count
                        total_count += count
                else:
                    logger.debug(f"Invalid SMARTS pattern for {name}: {smarts}")
            except Exception as e:
                logger.debug(f"Failed to count {name}: {e}")

        # Debug: log first molecule with functional groups
        if total_count > 0 and sum(self.functional_groups.values()) == total_count:
            logger.info(f"First molecule with functional groups: {dict(self.functional_groups)}")

    def save_statistics(self):
        """Save all computed statistics to files."""
        logger.info("Saving statistics...")

        # 1. Save atom type distribution
        self._save_atom_type_distribution()

        # 2. Save bond length distributions
        self._save_bond_lengths()

        # 3. Save bond angle distributions
        self._save_bond_angles()

        # 4. Save pair distance distributions
        self._save_pair_distances()

        # 5. Save functional group distribution
        self._save_functional_groups()

        # 6. Save metadata
        self._save_metadata()

        logger.info(f"All statistics saved to {self.output_dir}")

    def _save_atom_type_distribution(self):
        """Save atom type distribution as Python config."""
        total_atoms = sum(self.atom_counts.values())

        distribution = {
            atom: count / total_atoms
            for atom, count in sorted(self.atom_counts.items())
        }

        # Create Python file matching original format
        output_file = self.output_dir / "eval_atom_type.py"

        with open(output_file, 'w') as f:
            f.write('"""\n')
            f.write('Atom type distribution and validation.\n')
            f.write(f'Generated from {self.subset_size:,} molecules.\n')
            f.write('"""\n\n')
            f.write('import numpy as np\n\n')

            # Write raw counts as comments
            f.write('# Raw atom counts:\n')
            for atom, count in sorted(self.atom_counts.items()):
                f.write(f'# {atom}: {count:,} atoms\n')
            f.write(f'# Total: {total_atoms:,} atoms\n\n')

            # Write distribution
            f.write('ATOM_TYPE_DISTRIBUTION = {\n')
            for atom, prob in sorted(distribution.items()):
                f.write(f'    {atom}: {prob:.4f},  # {prob*100:.2f}%\n')
            f.write('}\n\n')

            # Write ratios
            if 6 in distribution:
                f.write('ATOM_TYPE_RATIOS = {\n')
                for atom, prob in sorted(distribution.items()):
                    if atom != 6:
                        ratio = prob / distribution[6]
                        f.write(f'    {atom}: {ratio:.4f},  # {atom}:C ratio\n')
                f.write('}\n\n')

            # Write validation function
            f.write('''
def validate_atom_distribution(generated_counts, tolerance=0.05):
    """
    Validate that generated atom distribution matches reference.

    Args:
        generated_counts: Dict mapping atomic number to count
        tolerance: Maximum allowed JS divergence

    Returns:
        (is_valid, js_divergence)
    """
    from scipy.spatial.distance import jensenshannon

    total = sum(generated_counts.values())
    generated_dist = {k: v/total for k, v in generated_counts.items()}

    # Align distributions
    all_atoms = set(ATOM_TYPE_DISTRIBUTION.keys()) | set(generated_dist.keys())

    ref_probs = [ATOM_TYPE_DISTRIBUTION.get(a, 0) for a in sorted(all_atoms)]
    gen_probs = [generated_dist.get(a, 0) for a in sorted(all_atoms)]

    # Compute JS divergence
    js_div = jensenshannon(ref_probs, gen_probs)

    return js_div <= tolerance, js_div
''')

        logger.info(f"  Saved atom type distribution: {output_file}")

        # Also save as JSON for easy loading
        json_file = self.output_dir / "atom_type_distribution.json"
        with open(json_file, 'w') as f:
            json.dump({
                'distribution': {int(k): float(v) for k, v in distribution.items()},
                'counts': {int(k): int(v) for k, v in self.atom_counts.items()},
                'total_atoms': int(total_atoms),
                'num_molecules': self.subset_size
            }, f, indent=2)

    def _save_bond_lengths(self):
        """Save bond length distributions as numpy arrays."""
        geometry_dir = self.output_dir / "geometry"
        geometry_dir.mkdir(exist_ok=True)

        # Save each bond type separately
        bond_length_data = {}

        for pair, lengths in self.bond_lengths.items():
            if len(lengths) > 10:  # Only save if enough samples
                bond_length_data[str(pair)] = {
                    'mean': float(np.mean(lengths)),
                    'std': float(np.std(lengths)),
                    'histogram': np.histogram(lengths, bins=50),
                    'raw_data': np.array(lengths)
                }

        # Save as .npy
        output_file = geometry_dir / "bond_lengths.npy"
        np.save(output_file, bond_length_data)
        logger.info(f"  Saved bond lengths ({len(bond_length_data)} pairs): {output_file}")

        # Create Python config file
        config_file = geometry_dir / "eval_bond_length_config.py"
        with open(config_file, 'w') as f:
            f.write('"""\n')
            f.write('Bond length reference distributions.\n')
            f.write(f'Generated from {self.subset_size:,} molecules.\n')
            f.write('"""\n\n')
            f.write('import numpy as np\n\n')
            f.write('# Mean ± std for common bond types (Angstroms)\n')
            f.write('BOND_LENGTH_STATS = {\n')

            for pair, stats in sorted(bond_length_data.items()):
                f.write(f"    {pair}: {{'mean': {stats['mean']:.3f}, 'std': {stats['std']:.3f}}},\n")

            f.write('}\n')

        logger.info(f"  Saved bond length config: {config_file}")

    def _save_bond_angles(self):
        """Save bond angle distributions."""
        geometry_dir = self.output_dir / "geometry"
        geometry_dir.mkdir(exist_ok=True)

        bond_angle_data = {}

        for triplet, angles in self.bond_angles.items():
            if len(angles) > 10:
                bond_angle_data[str(triplet)] = {
                    'mean': float(np.mean(angles)),
                    'std': float(np.std(angles)),
                    'histogram': np.histogram(angles, bins=50),
                    'raw_data': np.array(angles)
                }

        output_file = geometry_dir / "bond_angles.npy"
        np.save(output_file, bond_angle_data)
        logger.info(f"  Saved bond angles ({len(bond_angle_data)} triplets): {output_file}")

        # Create config file
        config_file = geometry_dir / "eval_bond_angle_config.py"
        with open(config_file, 'w') as f:
            f.write('"""\n')
            f.write('Bond angle reference distributions.\n')
            f.write(f'Generated from {self.subset_size:,} molecules.\n')
            f.write('"""\n\n')
            f.write('import numpy as np\n\n')
            f.write('# Mean ± std for common bond angles (degrees)\n')
            f.write('BOND_ANGLE_STATS = {\n')

            for triplet, stats in sorted(bond_angle_data.items()):
                f.write(f"    {triplet}: {{'mean': {stats['mean']:.1f}, 'std': {stats['std']:.1f}}},\n")

            f.write('}\n')

    def _save_pair_distances(self):
        """Save pair distance distributions."""
        geometry_dir = self.output_dir / "geometry"
        geometry_dir.mkdir(exist_ok=True)

        pair_dist_data = {}

        for pair, distances in self.pair_distances.items():
            if len(distances) > 10:
                pair_dist_data[str(pair)] = {
                    'mean': float(np.mean(distances)),
                    'std': float(np.std(distances)),
                    'histogram': np.histogram(distances, bins=100, range=(0, 20)),
                    'raw_data': np.array(distances)
                }

        output_file = geometry_dir / "pair_distances.npy"
        np.save(output_file, pair_dist_data)
        logger.info(f"  Saved pair distances ({len(pair_dist_data)} pairs): {output_file}")

    def _save_functional_groups(self):
        """Save functional group distribution."""
        # SMARTS patterns used for detection
        fg_smarts = {
            'hydroxyl': '[OX2H]',
            'carbonyl': '[CX3]=[OX1]',
            'carboxyl': '[CX3](=O)[OX2H1]',
            'amine': '[NX3;H2,H1;!$(NC=O)]',
            'amide': '[NX3][CX3](=[OX1])[#6]',
            'ester': '[#6][CX3](=O)[OX2H0][#6]',
            'ether': '[OD2]([#6])[#6]',
            'ketone': '[#6][CX3](=O)[#6]',
            'aldehyde': '[CX3H1](=O)[#6]',
            'aromatic_ring': 'c1ccccc1',
            'nitrile': '[NX1]#[CX2]',
            'nitro': '[$([NX3](=O)=O),$([NX3+](=O)[O-])][!#8]',
            'sulfone': '[$([#16X4](=[OX1])(=[OX1])([#6])[#6]),$([#16X4+2]([OX1-])([OX1-])([#6])[#6])]',
            'sulfonamide': '[#16X4]([NX3])(=[OX1])(=[OX1])[#6]',
            'halogen': '[F,Cl,Br,I]',
            'thiol': '[#16X2H]',
            'phosphate': '[PX4](=[OX1])([OX2])[OX2]',
        }

        total_groups = sum(self.functional_groups.values())
        num_molecules = self.num_molecules_analyzed

        # Create mappings with SMARTS patterns as keys
        smarts_counts = {}
        smarts_list = []
        for name, count in self.functional_groups.items():
            smarts = fg_smarts.get(name, name)
            smarts_counts[smarts] = count
            smarts_list.append(smarts)

        # Distribution: proportion of total functional groups
        distribution = {
            smarts: count / total_groups if total_groups > 0 else 0
            for smarts, count in smarts_counts.items()
        }

        # Ratio: average count per molecule
        ratio = {
            smarts: count / num_molecules if num_molecules > 0 else 0
            for smarts, count in smarts_counts.items()
        }

        output_file = self.output_dir / "eval_fg_type.py"

        with open(output_file, 'w') as f:
            f.write('"""\n')
            f.write('Functional group distribution.\n')
            f.write(f'Generated from {self.subset_size:,} molecules.\n')
            f.write('"""\n\n')

            f.write('# SMARTS patterns for functional group detection\n\n')

            # FUNCTIONAL_GROUPS list (SMARTS patterns)
            f.write('FUNCTIONAL_GROUPS = [\n')
            for smarts in sorted(smarts_list):
                f.write(f"    '{smarts}',\n")
            f.write(']\n\n')

            f.write('# Raw functional group counts:\n')
            for smarts, count in sorted(smarts_counts.items(), key=lambda x: -x[1]):
                f.write(f'# {smarts}: {count:,}\n')
            f.write(f'# Total: {total_groups:,}\n\n')

            # FUNCTIONAL_GROUP_DISTRIBUTION
            f.write('FUNCTIONAL_GROUP_DISTRIBUTION = {\n')
            for smarts, prob in sorted(distribution.items(), key=lambda x: -x[1]):
                f.write(f"    '{smarts}': {prob:.6f},  # {prob*100:.2f}%\n")
            f.write('}\n\n')

            # FUNCTIONAL_GROUP_RATIO (per molecule)
            f.write('FUNCTIONAL_GROUP_RATIO = {\n')
            for smarts, r in sorted(ratio.items(), key=lambda x: -x[1]):
                f.write(f"    '{smarts}': {r:.6f},  # avg {r:.2f} per molecule\n")
            f.write('}\n')

        logger.info(f"  Saved functional groups: {output_file}")

        # Save as JSON too
        json_file = self.output_dir / "functional_groups.json"
        with open(json_file, 'w') as f:
            json.dump({
                'smarts_patterns': fg_smarts,
                'functional_groups': list(self.functional_groups.keys()),
                'distribution': distribution,
                'ratio': ratio,
                'counts': dict(self.functional_groups),
                'total_groups': int(total_groups),
                'num_molecules': num_molecules
            }, f, indent=2)

    def _save_metadata(self):
        """Save metadata about generation."""
        metadata = {
            'dataset_path': str(self.dataset_path),
            'subset_size': self.subset_size,
            'actual_molecules_analyzed': len(self.atom_counts),
            'total_atoms': sum(self.atom_counts.values()),
            'random_seed': self.seed,
            'generation_date': str(np.datetime64('now')),
        }

        output_file = self.output_dir / "metadata.json"
        with open(output_file, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"  Saved metadata: {output_file}")

    def compare_with_existing(self, existing_dir: str):
        """Compare generated statistics with existing ones."""
        existing_dir = Path(existing_dir)

        if not existing_dir.exists():
            logger.warning(f"Existing directory not found: {existing_dir}")
            return

        logger.info("\n" + "="*80)
        logger.info("Comparison with Existing Statistics")
        logger.info("="*80)

        # Compare atom type distribution
        self._compare_atom_distributions(existing_dir)

        # Compare functional groups
        self._compare_functional_groups(existing_dir)

        logger.info("="*80 + "\n")

    def _compare_atom_distributions(self, existing_dir: Path):
        """Compare atom type distributions."""
        try:
            # Load existing
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "existing_atom_type",
                existing_dir / "eval_atom_type.py"
            )
            existing_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(existing_module)

            existing_dist = existing_module.ATOM_TYPE_DISTRIBUTION

            # Load new
            spec = importlib.util.spec_from_file_location(
                "new_atom_type",
                self.output_dir / "eval_atom_type.py"
            )
            new_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(new_module)

            new_dist = new_module.ATOM_TYPE_DISTRIBUTION

            # Compare
            logger.info("\nAtom Type Distribution Comparison:")
            logger.info(f"{'Atom':<8} {'Existing':<12} {'New':<12} {'Diff':<12}")
            logger.info("-" * 48)

            all_atoms = set(existing_dist.keys()) | set(new_dist.keys())
            for atom in sorted(all_atoms):
                existing_prob = existing_dist.get(atom, 0)
                new_prob = new_dist.get(atom, 0)
                diff = new_prob - existing_prob

                logger.info(
                    f"{atom:<8} {existing_prob*100:>10.2f}% {new_prob*100:>10.2f}% "
                    f"{diff*100:>+10.2f}%"
                )

            # Compute JS divergence
            atoms_sorted = sorted(all_atoms)
            existing_probs = [existing_dist.get(a, 0) for a in atoms_sorted]
            new_probs = [new_dist.get(a, 0) for a in atoms_sorted]

            js_div = jensenshannon(existing_probs, new_probs)
            logger.info(f"\nJensen-Shannon Divergence: {js_div:.6f}")

            if js_div < 0.01:
                logger.info("Distributions are very similar (JS < 0.01)")
            elif js_div < 0.05:
                logger.info("Distributions are similar (JS < 0.05)")
            elif js_div < 0.1:
                logger.info("Distributions show some difference (JS < 0.1)")
            else:
                logger.info("Distributions are significantly different (JS >= 0.1)")

        except Exception as e:
            logger.error(f"Failed to compare atom distributions: {e}")

    def _compare_functional_groups(self, existing_dir: Path):
        """Compare functional group distributions."""
        try:
            # Load existing
            import importlib.util
            spec = importlib.util.spec_from_file_location(
                "existing_fg",
                existing_dir / "eval_fg_type.py"
            )
            existing_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(existing_module)

            existing_dist = existing_module.FUNCTIONAL_GROUP_DISTRIBUTION

            # Load new
            spec = importlib.util.spec_from_file_location(
                "new_fg",
                self.output_dir / "eval_fg_type.py"
            )
            new_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(new_module)

            new_dist = new_module.FUNCTIONAL_GROUP_DISTRIBUTION

            logger.info("\nFunctional Group Distribution Comparison:")
            logger.info(f"{'Group':<20} {'Existing':<12} {'New':<12} {'Diff':<12}")
            logger.info("-" * 60)

            all_groups = set(existing_dist.keys()) | set(new_dist.keys())
            for group in sorted(all_groups):
                existing_prob = existing_dist.get(group, 0)
                new_prob = new_dist.get(group, 0)
                diff = new_prob - existing_prob

                logger.info(
                    f"{group:<20} {existing_prob*100:>10.2f}% {new_prob*100:>10.2f}% "
                    f"{diff*100:>+10.2f}%"
                )

        except Exception as e:
            logger.error(f"Failed to compare functional groups: {e}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate reference statistics for GEMINI-Mol validation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        help="Path to dataset (LMDB or directory with SDF files)"
    )

    parser.add_argument(
        "--subset-size",
        type=int,
        required=True,
        help="Number of molecules to sample (e.g., 50000, 100000, 200000)"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for statistics"
    )

    parser.add_argument(
        "--compare-with",
        type=str,
        help="Compare with existing statistics in this directory"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )

    args = parser.parse_args()

    # Create generator
    generator = ReferenceStatisticsGenerator(
        dataset_path=args.dataset_path,
        subset_size=args.subset_size,
        output_dir=args.output_dir,
        seed=args.seed
    )

    # Load dataset
    molecules = generator.load_dataset()

    if len(molecules) == 0:
        logger.error("No molecules loaded. Exiting.")
        return

    # Compute statistics
    generator.compute_statistics(molecules)

    # Save statistics
    generator.save_statistics()

    # Compare if requested
    if args.compare_with:
        generator.compare_with_existing(args.compare_with)

    logger.info("\nReference statistics generation complete!")


if __name__ == "__main__":
    main()
