"""
Featurization transforms for atoms and edges.

Converts raw atomic/bond data into feature vectors for neural networks.
"""

import numpy as np
import torch
from typing import Dict, Any
import logging

from ._base import BaseTransform, register_transform

logger = logging.getLogger(__name__)


@register_transform('atom_featurizer')
class AtomFeaturizer(BaseTransform):
    """
    Convert atomic numbers to feature vectors.

    Creates one-hot encodings for atom types and additional features.

    Args:
        num_atom_types: Number of atom types to encode (default: 100)
        include_charge: Whether to include charge features (default: False)
        include_aromatic: Whether to include aromaticity (default: False)
    """

    def __init__(
        self,
        num_atom_types: int = 100,
        include_charge: bool = False,
        include_aromatic: bool = False
    ):
        self.num_atom_types = num_atom_types
        self.include_charge = include_charge
        self.include_aromatic = include_aromatic

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add atom features to data dictionary.

        Args:
            data: Dictionary with 'element' key (atomic numbers)

        Returns:
            Data with added 'atom_feature' key
        """
        # Get atomic numbers
        if 'element' not in data:
            raise ValueError("Data must contain 'element' field")

        element = data['element']
        if isinstance(element, np.ndarray):
            element = element.astype(np.int64)
        else:
            element = np.array(element, dtype=np.int64)

        num_atoms = len(element)

        # Create one-hot encoding for atom types
        atom_features = np.zeros((num_atoms, self.num_atom_types), dtype=np.float32)
        for i, atomic_num in enumerate(element):
            if 0 <= atomic_num < self.num_atom_types:
                atom_features[i, atomic_num] = 1.0
            else:
                logger.warning(f"Atomic number {atomic_num} out of range [0, {self.num_atom_types})")

        # Add additional features if requested
        # (These would require additional data in the input dictionary)
        if self.include_charge and 'charge' in data:
            charge = np.array(data['charge'], dtype=np.float32).reshape(-1, 1)
            atom_features = np.concatenate([atom_features, charge], axis=1)

        if self.include_aromatic and 'is_aromatic' in data:
            aromatic = np.array(data['is_aromatic'], dtype=np.float32).reshape(-1, 1)
            atom_features = np.concatenate([atom_features, aromatic], axis=1)

        data['atom_feature'] = atom_features

        return data

    def __repr__(self) -> str:
        return (
            f"AtomFeaturizer(num_atom_types={self.num_atom_types}, "
            f"include_charge={self.include_charge}, "
            f"include_aromatic={self.include_aromatic})"
        )


@register_transform('edge_featurizer')
class EdgeFeaturizer(BaseTransform):
    """
    Convert bond types to edge feature vectors.

    Creates one-hot encodings for bond types.

    Args:
        num_bond_types: Number of bond types (default: 5)
            - 0: no bond
            - 1: single
            - 2: double
            - 3: triple
            - 4: aromatic
    """

    def __init__(self, num_bond_types: int = 5):
        self.num_bond_types = num_bond_types

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Add edge features to data dictionary.

        Args:
            data: Dictionary with 'bond_type' key

        Returns:
            Data with added 'edge_feature' key
        """
        if 'bond_type' not in data:
            # No bonds - create empty edge features
            data['edge_feature'] = np.array([], dtype=np.float32).reshape(0, self.num_bond_types)
            return data

        bond_type = data['bond_type']
        if isinstance(bond_type, np.ndarray):
            bond_type = bond_type.astype(np.int64)
        else:
            bond_type = np.array(bond_type, dtype=np.int64)

        num_edges = len(bond_type)

        # Create one-hot encoding for bond types
        edge_features = np.zeros((num_edges, self.num_bond_types), dtype=np.float32)
        for i, btype in enumerate(bond_type):
            if 0 <= btype < self.num_bond_types:
                edge_features[i, btype] = 1.0
            else:
                logger.warning(f"Bond type {btype} out of range [0, {self.num_bond_types})")

        data['edge_feature'] = edge_features

        return data

    def __repr__(self) -> str:
        return f"EdgeFeaturizer(num_bond_types={self.num_bond_types})"


@register_transform('torchify')
class TorchifyTransform(BaseTransform):
    """
    Convert numpy arrays to PyTorch tensors.

    Converts all numpy arrays in the data dictionary to torch tensors.

    Args:
        keys: List of keys to convert (default: None means all arrays)
        dtype_map: Optional mapping of keys to dtypes
    """

    def __init__(
        self,
        keys: list = None,
        dtype_map: Dict[str, torch.dtype] = None
    ):
        self.keys = keys
        self.dtype_map = dtype_map or {}

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert numpy arrays to torch tensors.

        Args:
            data: Dictionary with numpy arrays

        Returns:
            Data with torch tensors
        """
        keys_to_convert = self.keys if self.keys else data.keys()

        for key in keys_to_convert:
            if key not in data:
                continue

            value = data[key]
            if isinstance(value, np.ndarray):
                # Get dtype for this key
                dtype = self.dtype_map.get(key, None)
                if dtype:
                    data[key] = torch.from_numpy(value).to(dtype)
                else:
                    data[key] = torch.from_numpy(value)

        return data

    def __repr__(self) -> str:
        return f"TorchifyTransform(keys={self.keys})"
