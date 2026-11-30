"""
Functional group frame featurizers.

Transforms that compute local coordinate frames for functional groups,
providing SE3-equivariant geometric features.
"""

import torch
import numpy as np
from typing import Dict, Any, Optional
import logging

from ._base import BaseTransform, register_transform
from ..functional_groups import FunctionalGroupDetector
from ..fg_frames import FGFrameComputer

logger = logging.getLogger(__name__)


@register_transform('add_fg_frames')
class AddFGFrames(BaseTransform):
    """
    Add local coordinate frame information for functional groups.

    Computes SE3-equivariant geometric features for each FG:
    - Local coordinate frames (rotation matrices)
    - SO(3) rotation vectors (axis-angle)
    - Local positions relative to frame center
    - RMSD to canonical geometries

    This is Level 3 of feature hierarchy!

    Args:
        use_rotation_vectors: If True, store SO(3) rotation vectors (default: True)
        use_local_positions: If True, store per-atom local positions (default: True)
        compute_rmsd: If True, compute RMSD to canonical geometries (default: False)

    Features created:
        - ligand['fg_frames']: List of frame dictionaries
        - ligand['fg_rotation_vectors']: [num_fgs, 3] rotation vectors
        - ligand['fg_local_pos']: [num_atoms, 3] local positions
        - ligand['fg_centers']: [num_fgs, 3] frame centers
        - ligand['has_fg_frames']: Boolean flag

    Example:
        >>> transform = AddFGFrames()
        >>> data = transform(data)
        >>> data['ligand']['fg_rotation_vectors']  # [N_fgs, 3]
        >>> data['ligand']['fg_local_pos']  # [N_atoms, 3]
    """

    def __init__(
        self,
        use_rotation_vectors: bool = True,
        use_local_positions: bool = True,
        compute_rmsd: bool = False
    ):
        super().__init__()
        self.use_rotation_vectors = use_rotation_vectors
        self.use_local_positions = use_local_positions
        self.compute_rmsd = compute_rmsd

        # Lazy initialization
        self.frame_computer = None
        self.fg_detector = None

        logger.info(
            f"AddFGFrames: rotation_vectors={use_rotation_vectors}, "
            f"local_positions={use_local_positions}, "
            f"compute_rmsd={compute_rmsd}"
        )

    def _ensure_initialized(self):
        """Lazy initialization of detector and frame computer."""
        if self.frame_computer is None:
            self.frame_computer = FGFrameComputer()
        if self.fg_detector is None:
            self.fg_detector = FunctionalGroupDetector()

    def _add_empty_frame_features(self, ligand: Dict[str, Any]) -> None:
        """Add zero-filled frame features so PyG batching works consistently."""
        num_atoms = len(ligand.get('element', ligand.get('pos', [])))
        ligand['has_fg_frames'] = False
        if self.use_local_positions and num_atoms > 0:
            ligand['fg_local_pos'] = np.zeros((num_atoms, 3), dtype=np.float32)
        if self.use_rotation_vectors:
            ligand['fg_rotation_vectors'] = np.zeros((0, 3), dtype=np.float32)
            ligand['fg_centers'] = np.zeros((0, 3), dtype=np.float32)

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute functional group frames and add to data.

        Args:
            data: Data dictionary with 'ligand' key

        Returns:
            Data with added frame features
        """
        if 'ligand' not in data or not data['ligand']:
            logger.warning("No ligand data found, skipping FG frame computation")
            data.setdefault('ligand', {})['has_fg_frames'] = False
            return data

        ligand = data['ligand']

        # Need to reconstruct RDKit molecule from ligand data
        mol = self._reconstruct_mol_from_ligand(ligand)

        if mol is None:
            logger.warning("Could not reconstruct molecule, skipping FG frames")
            self._add_empty_frame_features(ligand)
            return data

        # Ensure 3D conformer exists
        if mol.GetNumConformers() == 0:
            logger.warning("Molecule has no 3D conformer, trying to generate...")
            mol = self._ensure_3d_conformer(mol)
            if mol is None or mol.GetNumConformers() == 0:
                logger.warning("Failed to generate 3D conformer, skipping FG frames")
                self._add_empty_frame_features(ligand)
                return data

        # Initialize
        self._ensure_initialized()

        # Detect functional groups (with matches)
        try:
            fg_types, fg_matches = self.fg_detector.detect_groups(
                mol, return_matches=True
            )
        except Exception as e:
            logger.warning(f"FG detection failed: {e}")
            self._add_empty_frame_features(ligand)
            return data

        # Compute frames for all FG occurrences
        try:
            fg_frames = self.frame_computer.compute_frames_for_molecule(
                mol, fg_matches
            )
        except Exception as e:
            logger.warning(f"Frame computation failed: {e}")
            self._add_empty_frame_features(ligand)
            return data

        if not fg_frames:
            logger.debug("No functional group frames computed")
            self._add_empty_frame_features(ligand)
            return data

        # Store frame data
        ligand['fg_frames'] = fg_frames
        ligand['num_fg_frames'] = len(fg_frames)
        ligand['has_fg_frames'] = True

        # Extract rotation vectors
        if self.use_rotation_vectors:
            rotation_vectors = np.stack([
                frame['rotation_vector'] for frame in fg_frames
            ])  # [num_fgs, 3]
            ligand['fg_rotation_vectors'] = rotation_vectors

            # Also store frame centers
            centers = np.stack([
                frame['center'] for frame in fg_frames
            ])  # [num_fgs, 3]
            ligand['fg_centers'] = centers

        # Create per-atom local positions
        if self.use_local_positions:
            num_atoms = len(ligand.get('element', ligand.get('pos', [])))
            local_positions = np.zeros((num_atoms, 3), dtype=np.float32)

            # For each FG, assign local positions to its atoms
            for frame in fg_frames:
                atom_indices = frame['atom_indices']
                frame_local_pos = frame['local_positions']

                for atom_idx, local_pos in zip(atom_indices, frame_local_pos):
                    # If atom belongs to multiple FGs, use the first one
                    # (could also average or use priority)
                    if np.allclose(local_positions[atom_idx], 0.0):
                        local_positions[atom_idx] = local_pos

            ligand['fg_local_pos'] = local_positions

        # Store RMSD values if requested
        if self.compute_rmsd:
            rmsd_values = np.array([frame['rmsd'] for frame in fg_frames])
            ligand['fg_rmsd'] = rmsd_values

        logger.debug(
            f"Computed {len(fg_frames)} FG frames for molecule "
            f"with {num_atoms} atoms"
        )

        return data

    def _reconstruct_mol_from_ligand(self, ligand: Dict[str, Any]):
        """
        Reconstruct RDKit molecule from ligand dictionary.

        Tries multiple methods:
        1. Use stored RDKit mol if available
        2. From SMILES + 3D positions
        3. From atoms + bonds

        Args:
            ligand: Ligand dictionary

        Returns:
            RDKit Mol object or None
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
        except ImportError:
            logger.warning("RDKit not available")
            return None

        # Method 1: Use stored mol if available
        if 'rdmol' in ligand and ligand['rdmol'] is not None:
            return ligand['rdmol']

        # Method 2: From SMILES + 3D positions
        if 'smiles' in ligand and ligand['smiles']:
            try:
                mol = Chem.MolFromSmiles(ligand['smiles'])
                if mol is not None and 'pos' in ligand:
                    # Add 3D conformer from positions
                    positions = ligand['pos']
                    if isinstance(positions, torch.Tensor):
                        positions = positions.cpu().numpy()

                    conf = Chem.Conformer(mol.GetNumAtoms())
                    for i in range(mol.GetNumAtoms()):
                        conf.SetAtomPosition(i, positions[i].tolist())
                    mol.AddConformer(conf)

                    return mol
            except Exception as e:
                logger.debug(f"Could not create mol from SMILES: {e}")

        # Method 3: Build from atoms and bonds
        try:
            elements = ligand.get('element')
            positions = ligand.get('pos')

            if elements is None or positions is None:
                return None

            if isinstance(elements, torch.Tensor):
                elements = elements.cpu().numpy()
            if isinstance(positions, torch.Tensor):
                positions = positions.cpu().numpy()

            # Create editable molecule
            mol = Chem.RWMol()

            # Add atoms
            for atomic_num in elements:
                atom = Chem.Atom(int(atomic_num))
                mol.AddAtom(atom)

            # Add bonds if available
            if 'bond_index' in ligand and 'bond_type' in ligand:
                bond_index = ligand['bond_index']
                bond_type = ligand['bond_type']

                if isinstance(bond_index, torch.Tensor):
                    bond_index = bond_index.cpu().numpy()
                if isinstance(bond_type, torch.Tensor):
                    bond_type = bond_type.cpu().numpy()

                # Add bonds (handle bidirectional edges)
                added_bonds = set()
                if len(bond_index.shape) == 2 and bond_index.shape[0] == 2:
                    for i in range(bond_index.shape[1]):
                        src = int(bond_index[0, i])
                        dst = int(bond_index[1, i])

                        bond_id = tuple(sorted([src, dst]))
                        if bond_id in added_bonds:
                            continue

                        # Map bond type
                        btype = int(bond_type[i])
                        if btype == 1:
                            rdkit_bond = Chem.BondType.SINGLE
                        elif btype == 2:
                            rdkit_bond = Chem.BondType.DOUBLE
                        elif btype == 3:
                            rdkit_bond = Chem.BondType.TRIPLE
                        elif btype == 4:
                            rdkit_bond = Chem.BondType.AROMATIC
                        else:
                            rdkit_bond = Chem.BondType.SINGLE

                        try:
                            mol.AddBond(src, dst, rdkit_bond)
                            added_bonds.add(bond_id)
                        except:
                            pass

            # Convert to regular Mol
            mol = mol.GetMol()

            # Add 3D conformer
            conf = Chem.Conformer(mol.GetNumAtoms())
            for i in range(mol.GetNumAtoms()):
                conf.SetAtomPosition(i, positions[i].tolist())
            mol.AddConformer(conf)

            # Try to sanitize
            try:
                Chem.SanitizeMol(mol)
            except:
                # Partial sanitization
                try:
                    Chem.SanitizeMol(
                        mol,
                        sanitizeOps=Chem.SANITIZE_ALL^Chem.SANITIZE_PROPERTIES
                    )
                except:
                    logger.debug("Sanitization failed, using unsanitized mol")

            return mol

        except Exception as e:
            logger.debug(f"Could not reconstruct molecule: {e}")
            return None

    def _ensure_3d_conformer(self, mol):
        """
        Ensure molecule has a 3D conformer.

        If not, try to generate one using RDKit's ETKDG.

        Args:
            mol: RDKit molecule

        Returns:
            Molecule with 3D conformer or None
        """
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem

            if mol.GetNumConformers() > 0:
                return mol

            # Try to generate 3D conformer
            mol = Chem.AddHs(mol)
            result = AllChem.EmbedMolecule(mol, AllChem.ETKDG())

            if result == -1:
                logger.debug("Failed to generate 3D conformer")
                return None

            AllChem.MMFFOptimizeMolecule(mol)
            mol = Chem.RemoveHs(mol)

            return mol

        except Exception as e:
            logger.debug(f"Error generating 3D conformer: {e}")
            return None

    def __repr__(self) -> str:
        return (
            f"AddFGFrames("
            f"rotation_vectors={self.use_rotation_vectors}, "
            f"local_positions={self.use_local_positions}, "
            f"compute_rmsd={self.compute_rmsd}"
            f")"
        )


@register_transform('add_fg_geometric_features')
class AddFGGeometricFeatures(BaseTransform):
    """
    Combined transform: FG detection + frame computation.

    Convenience transform that runs both FG detection and frame computation
    in a single step.

    Args:
        fg_mode: Functional group mode ('fg_only', 'hybrid')
        use_frames: Whether to compute local frames (default: True)
        use_rotation_vectors: Store rotation vectors (default: True)

    Example:
        >>> transform = AddFGGeometricFeatures(fg_mode='fg_only')
        >>> data = transform(data)
        >>> # Has both FG types and geometric features
    """

    def __init__(
        self,
        fg_mode: str = 'fg_only',
        use_frames: bool = True,
        use_rotation_vectors: bool = True
    ):
        super().__init__()
        self.fg_mode = fg_mode
        self.use_frames = use_frames
        self.use_rotation_vectors = use_rotation_vectors

        # Import here to avoid circular imports
        from .fg_featurizer import FeaturizeLigandFunctionalGroup

        # Create sub-transforms
        self.fg_featurizer = FeaturizeLigandFunctionalGroup(use_as_primary=True)

        if use_frames:
            self.frame_featurizer = AddFGFrames(
                use_rotation_vectors=use_rotation_vectors
            )
        else:
            self.frame_featurizer = None

        logger.info(
            f"AddFGGeometricFeatures: mode={fg_mode}, "
            f"frames={use_frames}"
        )

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Apply FG detection and frame computation."""
        # Apply FG featurization
        data = self.fg_featurizer(data)

        # Apply frame computation if enabled
        if self.frame_featurizer is not None:
            data = self.frame_featurizer(data)

        return data

    def __repr__(self) -> str:
        return (
            f"AddFGGeometricFeatures("
            f"fg_mode='{self.fg_mode}', "
            f"use_frames={self.use_frames}"
            f")"
        )


@register_transform('add_fragment_owner')
class AddFragmentOwner(BaseTransform):
    """Per-ligand-atom FRAGMENT OWNERSHIP for D3FG-style rigid-fragment diffusion.

    Stores ``ligand['ligand_atom_owner']`` [num_ligand_atoms]: the fragment-instance id (>=0)
    each atom belongs to, or -1 for linker atoms. The trainer (fragment_mode) uses this to noise
    fragment atoms as rigid bodies. Computed from the ligand's element/bond graph via the shared
    ``decompose_mol`` so it exactly matches generation-side assembly.
    """

    _BOND = None

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if 'ligand' not in data or not data['ligand']:
            return data
        owner = self._compute(data['ligand'])
        if owner is not None:
            data['ligand']['ligand_atom_owner'] = owner
        return data

    def _compute(self, ligand: Dict[str, Any]):
        from rdkit import Chem
        from ..fragment_targets import decompose_mol
        if AddFragmentOwner._BOND is None:
            AddFragmentOwner._BOND = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE,
                                      3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}
        el = ligand.get('element'); pos = ligand.get('pos')
        bi = ligand.get('bond_index'); bt = ligand.get('bond_type')
        if el is None or pos is None or bi is None or bt is None:
            return None
        el = np.asarray(el).reshape(-1); pos = np.asarray(pos).reshape(-1, 3)
        bi = np.asarray(bi); bt = np.asarray(bt).reshape(-1)
        n = len(el)
        if bi.ndim != 2 or bi.shape[0] != 2:
            return np.full(n, -1, dtype=np.int64)
        rw = Chem.RWMol()
        for z in el:
            rw.AddAtom(Chem.Atom(int(z)))
        seen = set()
        for e in range(bi.shape[1]):
            a, b = int(bi[0, e]), int(bi[1, e]); k = (min(a, b), max(a, b))
            if a == b or k in seen or a >= n or b >= n:
                continue
            seen.add(k); c = int(bt[e]) if e < len(bt) else 1
            rw.AddBond(a, b, AddFragmentOwner._BOND.get(c, Chem.BondType.SINGLE))
            if c == 4:
                rw.GetBondBetweenAtoms(a, b).SetIsAromatic(True)
                rw.GetAtomWithIdx(a).SetIsAromatic(True); rw.GetAtomWithIdx(b).SetIsAromatic(True)
        m = rw.GetMol()
        try:
            Chem.SanitizeMol(m)
        except Exception:
            return np.full(n, -1, dtype=np.int64)
        try:
            owner = decompose_mol(m, pos).atom_owner
        except Exception:
            owner = None
        if owner is None or len(owner) != n:
            return np.full(n, -1, dtype=np.int64)
        return np.asarray(owner, dtype=np.int64)
