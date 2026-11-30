"""
Local coordinate frame computation for functional groups.

Computes SE3-equivariant local frames for each functional group occurrence
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Any
import logging

from .fg_canonical_geometries import (
    get_canonical_geometry,
    get_frame_atoms,
    CANONICAL_FG_GEOMETRIES,
    FG_FRAME_ATOMS,
)

logger = logging.getLogger(__name__)


def normalize_vector(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    Normalize a vector (or batch of vectors).

    Args:
        v: Vector(s) to normalize [..., 3]
        eps: Small value for numerical stability

    Returns:
        Normalized vector(s) with unit length
    """
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / (norm + eps)


def project_v2v(v: np.ndarray, e: np.ndarray) -> np.ndarray:
    """
    Project vector v onto vector e.

    Args:
        v: Vector to project [..., 3]
        e: Target vector [..., 3]

    Returns:
        Projection of v onto e
    """
    dot_product = np.sum(v * e, axis=-1, keepdims=True)
    return dot_product * e


def construct_3d_basis(
    center: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray
) -> np.ndarray:
    """
    Construct orthonormal 3D basis from 3 points.

    This is SE(3)-equivariant: if we rotate all input points by R,
    the output basis also rotates by R.

    Args:
        center: Center point [3]
        p1: First point defining first axis [3]
        p2: Second point defining plane [3]

    Returns:
        Rotation matrix [3, 3] with columns [e1, e2, e3]

    Example:
        >>> center = np.array([0, 0, 0])
        >>> p1 = np.array([1, 0, 0])
        >>> p2 = np.array([0, 1, 0])
        >>> R = construct_3d_basis(center, p1, p2)
        >>> # R is identity matrix
    """
    # First axis: center → p1
    v1 = p1 - center
    e1 = normalize_vector(v1)

    # Second axis: perpendicular to e1, in plane(center, p1, p2)
    v2 = p2 - center
    u2 = v2 - project_v2v(v2, e1)  # Gram-Schmidt orthogonalization
    e2 = normalize_vector(u2)

    # Third axis: perpendicular to both (right-hand rule)
    e3 = np.cross(e1, e2)

    # Stack into rotation matrix (column vectors)
    R = np.column_stack([e1, e2, e3])  # [3, 3]

    return R


def log_rotation(R: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Compute matrix logarithm of rotation matrix.

    Args:
        R: Rotation matrix [3, 3] or [..., 3, 3]
        eps: Small value for numerical stability

    Returns:
        Skew-symmetric matrix (Lie algebra element)
    """
    trace = np.trace(R, axis1=-2, axis2=-1)
    cos_theta = np.clip((trace - 1) / 2, -0.999, 1.0)
    sin_theta = np.sqrt(1 - cos_theta**2 + eps)
    theta = np.arccos(cos_theta)

    # Coefficient for skew-symmetric part
    coef = (theta + eps) / (2 * sin_theta + 2 * eps)

    # Extract skew-symmetric part
    logR = coef[..., None, None] * (R - R.swapaxes(-2, -1))

    return logR


def skewsym_to_so3vec(S: np.ndarray) -> np.ndarray:
    """
    Convert skew-symmetric matrix to SO(3) rotation vector.

    Args:
        S: Skew-symmetric matrix [3, 3]

    Returns:
        Rotation vector [3] (axis-angle representation)
    """
    if S.ndim == 2:
        x = S[1, 2]
        y = S[2, 0]
        z = S[0, 1]
    else:
        x = S[..., 1, 2]
        y = S[..., 2, 0]
        z = S[..., 0, 1]

    v = np.stack([x, y, z], axis=-1)
    return v


def rotation_to_so3vec(R: np.ndarray) -> np.ndarray:
    """
    Convert rotation matrix to SO(3) rotation vector (axis-angle).

    The output is a 3D vector where:
    - Direction = rotation axis
    - Magnitude = rotation angle

    Args:
        R: Rotation matrix [3, 3]

    Returns:
        Rotation vector [3]
    """
    logR = log_rotation(R)
    v = skewsym_to_so3vec(logR)
    return v


class FGFrameComputer:
    """
    Compute local coordinate frames for functional groups.

    For each FG occurrence in a molecule:
    1. Identify frame-defining atoms (center, p1, p2)
    2. Construct orthonormal basis (R matrix)
    3. Transform atoms to local coordinates
    4. Compute SO(3) rotation vector

    Example:
        >>> computer = FGFrameComputer()
        >>> frame = computer.compute_frame(
        ...     mol=rdkit_mol,
        ...     fg_name='benzene',
        ...     atom_indices=[0, 1, 2, 3, 4, 5]
        ... )
        >>> frame['rotation_vector']  # [3] SO(3) vector
        >>> frame['local_positions']  # [6, 3] local coords
    """

    def __init__(self):
        """Initialize frame computer with canonical geometries."""
        self.canonical_geometries = CANONICAL_FG_GEOMETRIES
        self.frame_definitions = FG_FRAME_ATOMS

        logger.info(
            f"FGFrameComputer initialized with {len(self.canonical_geometries)} "
            f"functional group geometries"
        )

    def compute_frame(
        self,
        positions: np.ndarray,
        fg_name: str,
        atom_indices: Optional[List[int]] = None
    ) -> Dict[str, Any]:
        """
        Compute local frame for a functional group.

        Args:
            positions: 3D positions of FG atoms [num_atoms, 3]
                      If atom_indices provided, positions should be full molecule
            fg_name: FG name (e.g., 'benzene')
            atom_indices: Indices of atoms in this FG (optional)

        Returns:
            Dictionary with:
                - 'center': Frame origin [3]
                - 'rotation_matrix': R matrix [3, 3]
                - 'rotation_vector': SO(3) vector [3]
                - 'local_positions': Local coords [num_atoms, 3]
                - 'frame_atoms': Indices of atoms defining frame (relative)
                - 'canonical_geometry': Ideal geometry [num_atoms, 3]
                - 'rmsd': RMSD to canonical geometry (float)

        Raises:
            ValueError: If fg_name not recognized or positions invalid
        """
        # Validate FG name
        if fg_name not in self.frame_definitions:
            raise ValueError(f"Unknown functional group: {fg_name}")

        # Extract FG positions if atom_indices provided
        if atom_indices is not None:
            positions = positions[atom_indices]

        # Get frame definition
        frame_def = get_frame_atoms(fg_name)
        center_idx = frame_def['center']
        p1_idx = frame_def['p1']
        p2_idx = frame_def['p2']

        # Validate indices
        num_atoms = len(positions)
        for key, idx in frame_def.items():
            if idx >= num_atoms:
                raise ValueError(
                    f"Frame atom '{key}'={idx} out of range "
                    f"(fg has {num_atoms} atoms)"
                )

        # Get frame-defining points
        center = positions[center_idx]
        p1 = positions[p1_idx]
        p2 = positions[p2_idx]

        # Construct orthonormal basis
        R = construct_3d_basis(center, p1, p2)

        # Transform to local coordinates
        # local_pos = (pos - center) @ R
        centered_pos = positions - center[None, :]
        local_pos = centered_pos @ R

        # Compute rotation vector
        rotation_vec = rotation_to_so3vec(R)

        # Get canonical geometry for comparison
        canonical = get_canonical_geometry(fg_name)

        # Compute RMSD to canonical
        rmsd = self._compute_rmsd(local_pos, canonical)

        return {
            'center': center,
            'rotation_matrix': R,
            'rotation_vector': rotation_vec,
            'local_positions': local_pos,
            'frame_atoms': [center_idx, p1_idx, p2_idx],
            'canonical_geometry': canonical,
            'rmsd': rmsd,
            'fg_name': fg_name,
        }

    def compute_frames_for_molecule(
        self,
        mol,
        fg_matches: Dict[str, List[Tuple[int, ...]]]
    ) -> List[Dict[str, Any]]:
        """
        Compute frames for all FG occurrences in a molecule.

        Args:
            mol: RDKit molecule object
            fg_matches: Dictionary mapping FG names to lists of atom tuples
                       e.g., {'benzene': [(0,1,2,3,4,5), (10,11,12,13,14,15)]}

        Returns:
            List of frame dictionaries, one per FG occurrence

        Example:
            >>> from rdkit import Chem
            >>> mol = Chem.MolFromSmiles('c1ccccc1CCc2ccccc2')
            >>> fg_matches = {'benzene': [(0,1,2,3,4,5), (7,8,9,10,11,12)]}
            >>> frames = computer.compute_frames_for_molecule(mol, fg_matches)
            >>> len(frames)
            2  # Two benzene rings
        """
        try:
            from rdkit import Chem
        except ImportError:
            raise ImportError("RDKit required for molecule processing")

        # Get 3D conformer
        if mol.GetNumConformers() == 0:
            raise ValueError("Molecule has no 3D conformer")

        conformer = mol.GetConformer()
        num_atoms = mol.GetNumAtoms()

        # Extract all atom positions
        positions = np.zeros((num_atoms, 3))
        for i in range(num_atoms):
            pos = conformer.GetAtomPosition(i)
            positions[i] = [pos.x, pos.y, pos.z]

        # Compute frame for each FG occurrence
        all_frames = []

        for fg_name, matches in fg_matches.items():
            for match in matches:
                atom_indices = list(match)

                try:
                    frame = self.compute_frame(
                        positions=positions,
                        fg_name=fg_name,
                        atom_indices=atom_indices
                    )

                    # Add global atom indices
                    frame['atom_indices'] = atom_indices

                    all_frames.append(frame)

                except Exception as e:
                    logger.warning(
                        f"Failed to compute frame for {fg_name} "
                        f"at atoms {atom_indices}: {e}"
                    )
                    continue

        return all_frames

    def _compute_rmsd(
        self,
        positions1: np.ndarray,
        positions2: np.ndarray
    ) -> float:
        """
        Compute RMSD between two sets of positions.

        Args:
            positions1: First set of positions [N, 3]
            positions2: Second set of positions [N, 3]

        Returns:
            RMSD value (float)
        """
        if len(positions1) != len(positions2):
            return float('inf')

        diff = positions1 - positions2
        squared_dist = np.sum(diff ** 2)
        rmsd = np.sqrt(squared_dist / len(positions1))

        return rmsd

    def __repr__(self) -> str:
        return (
            f"FGFrameComputer("
            f"num_fg_types={len(self.canonical_geometries)}"
            f")"
        )


# Utility Functions

def compute_frame_from_positions(
    positions: np.ndarray,
    fg_name: str
) -> Dict[str, Any]:
    """
    Convenience function to compute frame from positions.

    Args:
        positions: FG atom positions [num_atoms, 3]
        fg_name: Functional group name

    Returns:
        Frame dictionary

    Example:
        >>> pos = np.array([[0,0,0], [1.4,0,0], [2.1,1.2,0], ...])
        >>> frame = compute_frame_from_positions(pos, 'benzene')
    """
    computer = FGFrameComputer()
    return computer.compute_frame(positions, fg_name)


def validate_frame_se3_equivariance():
    """
    Test that frame computation is SE(3)-equivariant.

    SE(3)-equivariance means:
    If we rotate/translate input → output rotates/translates consistently

    Returns:
        True if validation passes

    Raises:
        AssertionError: If equivariance violated
    """
    # Get benzene canonical geometry
    positions = get_canonical_geometry('benzene')

    # Compute frame for original
    frame1 = compute_frame_from_positions(positions, 'benzene')

    # Apply random rotation and translation
    from scipy.spatial.transform import Rotation
    R_global = Rotation.random().as_matrix()
    t_global = np.random.randn(3)

    positions_transformed = (positions @ R_global.T) + t_global

    # Compute frame for transformed
    frame2 = compute_frame_from_positions(positions_transformed, 'benzene')

    # Check: local positions should be IDENTICAL (up to numerical error)
    # (that's the whole point of local frames!)
    local_pos_diff = np.abs(frame1['local_positions'] - frame2['local_positions'])
    max_diff = np.max(local_pos_diff)

    assert max_diff < 1e-6, (
        f"SE(3)-equivariance violated: local positions differ by {max_diff}"
    )

    # Check: rotation matrices should differ by R_global
    # R2 = R_global @ R1
    R_expected = R_global @ frame1['rotation_matrix']
    R_diff = np.abs(frame2['rotation_matrix'] - R_expected)
    max_R_diff = np.max(R_diff)

    assert max_R_diff < 1e-6, (
        f"SE(3)-equivariance violated: rotation matrices differ by {max_R_diff}"
    )

    logger.info("SE(3)-equivariance validation passed")
    return True


if __name__ == '__main__':
    # Test frame computation
    import logging
    logging.basicConfig(level=logging.INFO)

    # Test with benzene
    benzene_pos = get_canonical_geometry('benzene')
    frame = compute_frame_from_positions(benzene_pos, 'benzene')

    print("\nBenzene frame computation:")
    print(f"  Center: {frame['center']}")
    print(f"  Rotation vector: {frame['rotation_vector']}")
    print(f"  RMSD to canonical: {frame['rmsd']:.6f}")
    print(f"  Local positions shape: {frame['local_positions'].shape}")

    # Test SE(3)-equivariance
    print("\nTesting SE(3)-equivariance...")
    validate_frame_se3_equivariance()
    print("All tests passed!")
