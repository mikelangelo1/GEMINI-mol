"""
PyTorch Geometric converter transform.

Converts parsed protein-ligand data into PyTorch Geometric Data format
suitable for the GEMINI-Mol model.
"""

import torch
import numpy as np
from typing import Dict, Any, Optional
import logging
from torch_geometric.data import Data

from ._base import BaseTransform, register_transform

logger = logging.getLogger(__name__)


@register_transform('pyg_converter')
class PyGConverter(BaseTransform):
    """
    Convert protein-ligand data to PyTorch Geometric format.

    Takes parsed dictionaries (from parsers) and converts them into
    PyG Data objects with proper node features, edge indices, and positions.

    Args:
        node_input_size: Size of node feature vector (default: 30)
        edge_input_size: Size of edge feature vector (default: 10)
        include_protein: Whether to include protein data (default: True)
        include_ligand: Whether to include ligand data (default: True)
    """

    def __init__(
        self,
        node_input_size: int = 30,
        edge_input_size: int = 10,
        include_protein: bool = True,
        include_ligand: bool = True
    ):
        self.node_input_size = node_input_size
        self.edge_input_size = edge_input_size
        self.include_protein = include_protein
        self.include_ligand = include_ligand

    def __call__(self, data: Any) -> Any:
        """
        Convert data to PyTorch Geometric format.

        Args:
            data: ProteinLigandData object or dictionary with protein/ligand data

        Returns:
            PyG Data object or modified data object with torch tensors
        """
        # Handle different input formats
        if hasattr(data, 'protein_pos') and hasattr(data, 'ligand_pos'):
            # Already a ProteinLigandData object - convert attributes
            return self._convert_protein_ligand_data(data)
        elif isinstance(data, dict):
            # Dictionary format - convert to Data
            return self._convert_dict_data(data)
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")

    def _convert_protein_ligand_data(self, data: Any) -> Any:
        """
        Convert ProteinLigandData object to PyG format.

        Converts all numpy arrays to torch tensors in-place.
        """
        # Convert protein data
        if self.include_protein and hasattr(data, 'protein_pos'):
            data.protein_pos = self._to_tensor(data.protein_pos, torch.float32)

            if hasattr(data, 'protein_atom_feature'):
                data.protein_atom_feature = self._to_tensor(
                    data.protein_atom_feature, torch.float32
                )
            elif hasattr(data, 'protein_element'):
                # Create features from elements if not present
                data.protein_atom_feature = self._element_to_feature(
                    data.protein_element, self.node_input_size
                )

            if hasattr(data, 'protein_edge_index'):
                data.protein_edge_index = self._to_tensor(
                    data.protein_edge_index, torch.long
                )

            if hasattr(data, 'protein_edge_attr'):
                data.protein_edge_attr = self._to_tensor(
                    data.protein_edge_attr, torch.float32
                )

        # Convert ligand data
        if self.include_ligand and hasattr(data, 'ligand_pos'):
            data.ligand_pos = self._to_tensor(data.ligand_pos, torch.float32)

            if hasattr(data, 'ligand_atom_feature'):
                data.ligand_atom_feature = self._to_tensor(
                    data.ligand_atom_feature, torch.float32
                )
            elif hasattr(data, 'ligand_element'):
                # Create features from elements if not present
                data.ligand_atom_feature = self._element_to_feature(
                    data.ligand_element, self.node_input_size
                )

            if hasattr(data, 'ligand_edge_index'):
                data.ligand_edge_index = self._to_tensor(
                    data.ligand_edge_index, torch.long
                )

            if hasattr(data, 'ligand_edge_attr'):
                data.ligand_edge_attr = self._to_tensor(
                    data.ligand_edge_attr, torch.float32
                )

        return self._finalize_data(data)

    def _finalize_data(self, data: Any) -> Any:
        """
        Create unified fields, convert structural features, validate, and clean up.

        Shared finalization logic used by both _convert_protein_ligand_data
        and _convert_dict_data code paths.
        """
        num_protein_atoms = 0
        if hasattr(data, 'protein_pos') and data.protein_pos is not None:
            num_protein_atoms = data.protein_pos.size(0)
        num_ligand_atoms = 0
        if hasattr(data, 'ligand_pos') and data.ligand_pos is not None:
            num_ligand_atoms = data.ligand_pos.size(0)

        # Create lig_flag for categorical embeddings (required by the categorical embeddings)
        # This distinguishes protein (False) from ligand (True) atoms
        if num_protein_atoms > 0 or num_ligand_atoms > 0:
            data.lig_flag = torch.cat([
                torch.zeros(num_protein_atoms, dtype=torch.bool),
                torch.ones(num_ligand_atoms, dtype=torch.bool)
            ])

        # Set num_nodes for PyG batching (required for batch.batch creation)
        total_atoms = num_protein_atoms + num_ligand_atoms
        if total_atoms > 0:
            data.num_nodes = total_atoms

        # Create unified node features (batch.x) and positions (batch.pos) required by model
        if num_protein_atoms > 0 or num_ligand_atoms > 0:
            # Unified positions (protein + ligand)
            if hasattr(data, 'protein_pos') and hasattr(data, 'ligand_pos'):
                data.pos = torch.cat([data.protein_pos, data.ligand_pos], dim=0)
            elif hasattr(data, 'protein_pos'):
                data.pos = data.protein_pos
            elif hasattr(data, 'ligand_pos'):
                data.pos = data.ligand_pos

            # Unified atom type indices (protein + ligand)
            from ...data.constants import MAP_ATOM_TYPE_ONLY_TO_INDEX

            def map_atomic_numbers_to_indices(elements):
                """Map atomic numbers to 0-based indices for embedding."""
                indices = torch.zeros_like(elements, dtype=torch.long)
                for atomic_num, idx in MAP_ATOM_TYPE_ONLY_TO_INDEX.items():
                    indices[elements == atomic_num] = idx
                return indices

            if hasattr(data, 'protein_element') and hasattr(data, 'ligand_element'):
                protein_indices = map_atomic_numbers_to_indices(data.protein_element)
                ligand_indices = map_atomic_numbers_to_indices(data.ligand_element)
                data.x = torch.cat([protein_indices, ligand_indices], dim=0)
            elif hasattr(data, 'protein_element'):
                data.x = map_atomic_numbers_to_indices(data.protein_element)
            elif hasattr(data, 'ligand_element'):
                data.x = map_atomic_numbers_to_indices(data.ligand_element)
            else:
                raise ValueError(
                    "Either protein_element or ligand_element required for creating batch.x"
                )

            # Unified edge_index (protein + ligand edges)
            if hasattr(data, 'protein_edge_index') and hasattr(data, 'ligand_edge_index'):
                protein_edges = data.protein_edge_index
                ligand_edges = data.ligand_edge_index + num_protein_atoms
                data.edge_index = torch.cat([protein_edges, ligand_edges], dim=1)
            elif hasattr(data, 'protein_edge_index'):
                data.edge_index = data.protein_edge_index
            elif hasattr(data, 'ligand_edge_index'):
                data.edge_index = data.ligand_edge_index + num_protein_atoms
            else:
                data.edge_index = torch.zeros((2, 0), dtype=torch.long)

        # Convert structural protein features if present
        self._convert_protein_sota_features(data)

        # Convert structural ligand features if present
        self._convert_ligand_sota_features(data)

        # Remove non-batchable metadata attributes
        self._remove_non_batchable_attrs(data)

        # Ensure required attributes exist for model
        self._validate_required_attributes(data)

        return data

    def _remove_non_batchable_attrs(self, data: Any) -> None:
        """
        Remove attributes that can't be batched by PyTorch Geometric.

        Non-batchable categories:
        1. String metadata (filenames, molecule names)
        2. Variable-length 1D arrays with different sizes per sample
        3. Nested structures (dicts, lists)
        4. Attributes not used by the model

        Args:
            data: ProteinLigandData object to clean
        """
        # String metadata - kept in batch as lists automatically
        # protein_filename, ligand_filename - PyG handles these

        # Variable-length arrays that differ per structure
        # These would fail concatenation in PyG's collate
        attrs_to_remove = [
            # Protein metadata (not used by model)
            'protein_is_backbone',       # bool[num_protein_atoms] - variable length
            'protein_atom_name',          # list[num_protein_atoms] - variable length list
            'protein_atom_to_aa_type',    # int[num_protein_atoms] - variable length
            'protein_molecule_name',      # str - metadata only

            # Ligand metadata (not used by model)
            'ligand_nbh_list',            # dict - nested structure, not batchable
            'ligand_center_of_mass',      # float[3] - per-structure, would stack incorrectly
        ]

        for attr in attrs_to_remove:
            if hasattr(data, attr):
                delattr(data, attr)

    def _validate_required_attributes(self, data: Any) -> None:
        """
        Validate that all required attributes for the model are present.

        REQUIRED attributes (model will fail without these):
        - protein_pos, ligand_pos: 3D coordinates
        - protein_atom_feature, ligand_atom_feature: Node features
        - lig_flag: Distinguishes protein from ligand atoms
        - protein_element, ligand_element: Atomic numbers

        OPTIONAL attributes (structural features):
        - Protein sidechain/torsion features
        - Ligand FG/scaffold features

        Args:
            data: Data object to validate

        Raises:
            ValueError: If required attributes are missing
        """
        required_attrs = {
            'protein_pos': 'Protein 3D coordinates',
            'ligand_pos': 'Ligand 3D coordinates',
            'protein_atom_feature': 'Protein node features',
            'ligand_atom_feature': 'Ligand node features',
            'lig_flag': 'Protein/ligand atom labels',
            'protein_element': 'Protein atomic numbers',
            'ligand_element': 'Ligand atomic numbers',
        }

        missing = []
        for attr, description in required_attrs.items():
            if not hasattr(data, attr) or getattr(data, attr) is None:
                missing.append(f"{attr} ({description})")

        if missing:
            raise ValueError(
                f"Missing required attributes for model:\n" +
                "\n".join(f"  - {m}" for m in missing) +
                "\n\nEnsure PyGConverter is applied to the data."
            )

        return data

    def _convert_dict_data(self, data: Dict[str, Any]) -> 'Data':
        """
        Convert dictionary data to PyG Data object.

        Handles both standard and decomposed (conditional generation) data.
        Propagates all fields including structural features from nested dicts to
        flat PyG attributes, then creates unified fields via _finalize_data.

        Args:
            data: Dictionary with protein/ligand data

        Returns:
            PyG Data object
        """
        pyg_data = Data()

        # Check if this is decomposed data (for conditional generation tasks)
        is_decomposed = (
            'ligand_gen' in data and
            'ligand_ctx' in data and
            'anchor_info' in data and
            not data.get('decomposition_failed', False)
        )

        # Handle protein data (same for both modes)
        if 'protein' in data and self.include_protein:
            protein = data['protein']
            if 'pos' in protein:
                pyg_data.protein_pos = self._to_tensor(protein['pos'], torch.float32)

            if 'element' in protein:
                pyg_data.protein_element = self._to_tensor(protein['element'], torch.long)

            if 'atom_feature' in protein:
                pyg_data.protein_atom_feature = self._to_tensor(
                    protein['atom_feature'], torch.float32
                )
            elif 'element' in protein:
                pyg_data.protein_atom_feature = self._element_to_feature(
                    protein['element'], self.node_input_size
                )

            if 'edge_index' in protein:
                pyg_data.protein_edge_index = self._to_tensor(
                    protein['edge_index'], torch.long
                )

            # Protein structural features: amino acid type, residue mapping
            if 'aa_type' in protein:
                pyg_data.protein_atom_to_aa_type = self._to_tensor(
                    protein['aa_type'], torch.long
                )
            elif 'atom_to_aa_type' in protein:
                pyg_data.protein_atom_to_aa_type = self._to_tensor(
                    protein['atom_to_aa_type'], torch.long
                )

            if 'residue_id' in protein:
                pyg_data.residue_id = self._to_tensor(protein['residue_id'], torch.long)

            # Protein sidechain features (if LMDB was processed with sidechain data)
            for key in ['pos_heavyatom', 'element_heavyatom', 'mask_heavyatom']:
                if key in protein:
                    dtype = torch.bool if 'mask' in key else (
                        torch.long if 'element' in key else torch.float32
                    )
                    setattr(pyg_data, key, self._to_tensor(protein[key], dtype))

            # Protein torsion features
            for key in ['chi', 'chi_sin', 'chi_cos', 'phi', 'phi_sin', 'phi_cos',
                        'psi', 'psi_sin', 'psi_cos', 'chi_mask']:
                if key in protein:
                    dtype = torch.bool if 'mask' in key else torch.float32
                    setattr(pyg_data, key, self._to_tensor(protein[key], dtype))

        # Handle ligand data - different paths for decomposed vs standard
        if is_decomposed:
            # Decomposed mode: Separate generated and context parts
            self._add_decomposed_ligand_data(pyg_data, data)
        elif 'ligand' in data and self.include_ligand:
            # Standard mode: Full ligand
            ligand = data['ligand']
            if 'pos' in ligand:
                pyg_data.ligand_pos = self._to_tensor(ligand['pos'], torch.float32)

            if 'element' in ligand:
                pyg_data.ligand_element = self._to_tensor(ligand['element'], torch.long)

            if 'atom_feature' in ligand:
                pyg_data.ligand_atom_feature = self._to_tensor(
                    ligand['atom_feature'], torch.float32
                )
            elif 'element' in ligand:
                pyg_data.ligand_atom_feature = self._element_to_feature(
                    ligand['element'], self.node_input_size
                )

            if 'bond_index' in ligand:
                pyg_data.ligand_edge_index = self._to_tensor(
                    ligand['bond_index'], torch.long
                )
            # Carry bond TYPE labels (single/double/triple/aromatic) for the bond
            # prediction head — previously dropped, leaving no bond supervision.
            if 'bond_type' in ligand:
                pyg_data.ligand_bond_type = self._to_tensor(
                    ligand['bond_type'], torch.long
                )

            # Ligand structural features: FG types, atom types, frames
            if 'fg_types' in ligand:
                pyg_data.fg_types = self._to_tensor(ligand['fg_types'], torch.long)
            if 'ligand_atom_owner' in ligand:  # per-ligand-atom fragment id (-1 linker)
                pyg_data.ligand_atom_owner = self._to_tensor(ligand['ligand_atom_owner'], torch.long)
            if 'atom_type' in ligand:
                pyg_data.ligand_atom_type = self._to_tensor(
                    ligand['atom_type'], torch.long
                )

            # FG frame features (from add_fg_frames transform)
            if 'fg_rotation_vectors' in ligand:
                pyg_data.fg_rotation_vectors = self._to_tensor(
                    ligand['fg_rotation_vectors'], torch.float32
                )
            if 'fg_local_pos' in ligand:
                pyg_data.fg_local_pos = self._to_tensor(
                    ligand['fg_local_pos'], torch.float32
                )
            if 'fg_centers' in ligand:
                pyg_data.fg_centers = self._to_tensor(
                    ligand['fg_centers'], torch.float32
                )
            if 'has_fg_frames' in ligand:
                pyg_data.has_fg_frames = ligand['has_fg_frames']

            # Scaffold features
            if 'is_scaffold' in ligand:
                pyg_data.is_scaffold = self._to_tensor(
                    ligand['is_scaffold'], torch.bool
                )
            if 'rgroup_id' in ligand:
                pyg_data.rgroup_id = self._to_tensor(
                    ligand['rgroup_id'], torch.long
                )

        # Copy top-level metadata
        for key in ['protein_filename', 'ligand_filename']:
            if key in data:
                setattr(pyg_data, key, data[key])

        # Create unified fields, convert structural features, validate
        return self._finalize_data(pyg_data)

    def _add_decomposed_ligand_data(
        self,
        pyg_data: 'Data',
        data: Dict[str, Any]
    ) -> None:
        """
        Add decomposed ligand data for conditional generation.

        Creates separate fields for generated and context parts, plus anchor info.

        Args:
            pyg_data: PyG Data object to modify
            data: Dictionary with decomposed ligand data

        Modifies:
            pyg_data: Adds ligand_gen_*, ligand_ctx_*, anchor_*, task fields
        """
        # Generated part (what model will create)
        ligand_gen = data['ligand_gen']
        pyg_data.ligand_gen_pos = self._to_tensor(ligand_gen['pos'], torch.float32)
        pyg_data.ligand_gen_element = self._to_tensor(ligand_gen['element'], torch.long)
        pyg_data.ligand_gen_num_atoms = ligand_gen['num_atoms']

        if 'atom_feature' in ligand_gen:
            pyg_data.ligand_gen_atom_feature = self._to_tensor(
                ligand_gen['atom_feature'], torch.float32
            )
        else:
            # Create features from elements
            pyg_data.ligand_gen_atom_feature = self._element_to_feature(
                ligand_gen['element'], self.node_input_size
            )

        # Context part (kept fixed)
        ligand_ctx = data['ligand_ctx']
        pyg_data.ligand_ctx_pos = self._to_tensor(ligand_ctx['pos'], torch.float32)
        pyg_data.ligand_ctx_element = self._to_tensor(ligand_ctx['element'], torch.long)
        pyg_data.ligand_ctx_num_atoms = ligand_ctx['num_atoms']

        if 'atom_feature' in ligand_ctx:
            pyg_data.ligand_ctx_atom_feature = self._to_tensor(
                ligand_ctx['atom_feature'], torch.float32
            )
        else:
            # Create features from elements
            pyg_data.ligand_ctx_atom_feature = self._element_to_feature(
                ligand_ctx['element'], self.node_input_size
            )

        # Anchor information
        anchor_info = data['anchor_info']
        pyg_data.anchor_indices_in_mol = self._to_tensor(
            torch.tensor(anchor_info['indices_in_mol']), torch.long
        )
        pyg_data.anchor_indices_in_gen = self._to_tensor(
            torch.tensor(anchor_info['indices_in_gen']), torch.long
        )
        pyg_data.anchor_indices_in_ctx = self._to_tensor(
            torch.tensor(anchor_info['indices_in_ctx']), torch.long
        )
        pyg_data.num_anchors = anchor_info['num_anchors']

        # Task metadata
        if 'decomp_metadata' in data:
            metadata = data['decomp_metadata']
            pyg_data.task = metadata['task']

            # Add all metadata as attributes
            for key, value in metadata.items():
                if key != 'task' and not hasattr(pyg_data, key):
                    setattr(pyg_data, f'decomp_{key}', value)

        # Create masks for conditional generation
        # gen_mask: True for atoms to generate
        # ctx_mask: True for context atoms
        num_gen = pyg_data.ligand_gen_num_atoms
        num_ctx = pyg_data.ligand_ctx_num_atoms

        pyg_data.gen_mask = torch.ones(num_gen, dtype=torch.bool)
        pyg_data.ctx_mask = torch.ones(num_ctx, dtype=torch.bool)

    def _to_tensor(self, data: Any, dtype: torch.dtype) -> torch.Tensor:
        """
        Convert data to torch tensor with specified dtype.

        Args:
            data: Input data (numpy array, list, or tensor)
            dtype: Target dtype

        Returns:
            Torch tensor
        """
        if isinstance(data, torch.Tensor):
            return data.to(dtype)
        elif isinstance(data, np.ndarray):
            return torch.from_numpy(data).to(dtype)
        else:
            return torch.tensor(data, dtype=dtype)

    def _element_to_feature(
        self,
        elements: Any,
        feature_size: int
    ) -> torch.Tensor:
        """
        Convert atomic numbers to one-hot feature vectors.

        Args:
            elements: Array of atomic numbers
            feature_size: Size of feature vector

        Returns:
            Feature tensor [num_atoms, feature_size]
        """
        if isinstance(elements, torch.Tensor):
            elements = elements.cpu().numpy()
        elif not isinstance(elements, np.ndarray):
            elements = np.array(elements)

        num_atoms = len(elements)
        features = np.zeros((num_atoms, feature_size), dtype=np.float32)

        for i, atomic_num in enumerate(elements):
            if 0 <= atomic_num < feature_size:
                features[i, atomic_num] = 1.0
            else:
                # Use last position for unknown elements
                features[i, feature_size - 1] = 1.0

        return torch.from_numpy(features)

    def _convert_protein_sota_features(self, data: Any) -> None:
        """
        Convert structural protein features (sidechains, torsions) to tensors.

        Modifies data in-place.
        """
        # Sidechain heavy atoms
        if hasattr(data, 'pos_heavyatom'):
            data.pos_heavyatom = self._to_tensor(data.pos_heavyatom, torch.float32)
        if hasattr(data, 'element_heavyatom'):
            data.element_heavyatom = self._to_tensor(data.element_heavyatom, torch.long)
        if hasattr(data, 'mask_heavyatom'):
            data.mask_heavyatom = self._to_tensor(data.mask_heavyatom, torch.bool)

        # Torsion angles
        if hasattr(data, 'chi_sin'):
            data.chi_sin = self._to_tensor(data.chi_sin, torch.float32)
        if hasattr(data, 'chi_cos'):
            data.chi_cos = self._to_tensor(data.chi_cos, torch.float32)
        if hasattr(data, 'phi_sin'):
            data.phi_sin = self._to_tensor(data.phi_sin, torch.float32)
        if hasattr(data, 'phi_cos'):
            data.phi_cos = self._to_tensor(data.phi_cos, torch.float32)
        if hasattr(data, 'psi_sin'):
            data.psi_sin = self._to_tensor(data.psi_sin, torch.float32)
        if hasattr(data, 'psi_cos'):
            data.psi_cos = self._to_tensor(data.psi_cos, torch.float32)
        if hasattr(data, 'chi_mask'):
            data.chi_mask = self._to_tensor(data.chi_mask, torch.bool)

        # Residue ID mapping for atom-level features
        if hasattr(data, 'residue_id'):
            data.residue_id = self._to_tensor(data.residue_id, torch.long)

    def _convert_ligand_sota_features(self, data: Any) -> None:
        """
        Convert structural ligand features (FG, frames, scaffolds) to tensors.

        Modifies data in-place.
        """
        # Functional groups
        if hasattr(data, 'fg_types'):
            data.fg_types = self._to_tensor(data.fg_types, torch.long)
        if hasattr(data, 'fg_mask'):
            data.fg_mask = self._to_tensor(data.fg_mask, torch.bool)

        # FG frames
        if hasattr(data, 'fg_rotation_vectors'):
            data.fg_rotation_vectors = self._to_tensor(data.fg_rotation_vectors, torch.float32)
        if hasattr(data, 'fg_local_pos'):
            data.fg_local_pos = self._to_tensor(data.fg_local_pos, torch.float32)

        # Scaffolds
        if hasattr(data, 'is_scaffold'):
            data.is_scaffold = self._to_tensor(data.is_scaffold, torch.bool)
        if hasattr(data, 'rgroup_id'):
            data.rgroup_id = self._to_tensor(data.rgroup_id, torch.long)

    def __repr__(self) -> str:
        return (
            f"PyGConverter(node_input_size={self.node_input_size}, "
            f"edge_input_size={self.edge_input_size}, "
            f"include_protein={self.include_protein}, "
            f"include_ligand={self.include_ligand})"
        )


@register_transform('pyg_to_dict')
class PyGToDict(BaseTransform):
    """
    Convert ProteinLigandData objects to nested dict format.

    Legacy LMDB databases store ProteinLigandData objects with flat attributes
    (e.g., protein_pos, ligand_element). The featurize transforms expect nested
    dicts (e.g., data['protein']['pos'], data['ligand']['element']).

    This transform bridges the gap by converting flat PyG attributes to the
    nested dict format. If data is already a dict, it passes through unchanged.

    Must be the FIRST transform in the pipeline when using legacy LMDB data.
    """

    # Attributes that should stay at the top level (not nested)
    TOP_LEVEL_ATTRS = {'protein_filename', 'ligand_filename'}

    def __call__(self, data: Any) -> Any:
        # If already in nested dict format, pass through
        if isinstance(data, dict) and 'protein' in data and 'ligand' in data:
            return data
        
        # If it's a flat dict (TargetDiff format), convert to nested
        if isinstance(data, dict):
            # Check if it has flat keys like protein_element, ligand_element
            has_flat_keys = any(k.startswith(('protein_', 'ligand_')) for k in data.keys())
            if has_flat_keys:
                result = {}
                protein = {}
                ligand = {}
                
                for key, val in data.items():
                    if key in self.TOP_LEVEL_ATTRS:
                        result[key] = val
                    elif key.startswith('protein_'):
                        nested_key = key[len('protein_'):]
                        protein[nested_key] = val
                    elif key.startswith('ligand_'):
                        nested_key = key[len('ligand_'):]
                        ligand[nested_key] = val
                    else:
                        result[key] = val
                
                if protein:
                    result['protein'] = protein
                if ligand:
                    result['ligand'] = ligand
                
                return result
            else:
                # Dict without flat keys, pass through
                return data

        # Check if this is a ProteinLigandData or similar PyG Data object
        if not hasattr(data, 'protein_pos') and not hasattr(data, 'ligand_pos'):
            return data

        result = {}
        protein = {}
        ligand = {}

        for key in data.keys():
            val = data[key]
            if key in self.TOP_LEVEL_ATTRS:
                result[key] = val
            elif key.startswith('protein_'):
                nested_key = key[len('protein_'):]
                protein[nested_key] = val
            elif key.startswith('ligand_'):
                nested_key = key[len('ligand_'):]
                ligand[nested_key] = val
            else:
                result[key] = val

        if protein:
            result['protein'] = protein
        if ligand:
            result['ligand'] = ligand

        return result

    def __repr__(self) -> str:
        return "PyGToDict()"


@register_transform('normalize_positions')
class NormalizePositions(BaseTransform):
    """
    Normalize 3D positions to zero mean and unit variance.

    Useful for improving model training stability.

    Args:
        center: Whether to center positions (default: True)
        scale: Whether to scale positions (default: True)
        per_structure: Whether to normalize per structure or globally (default: True)
    """

    def __init__(
        self,
        center: bool = True,
        scale: bool = True,
        per_structure: bool = True
    ):
        self.center = center
        self.scale = scale
        self.per_structure = per_structure

    def __call__(self, data: Any) -> Any:
        """
        Normalize positions in data.

        Args:
            data: Data with position attributes

        Returns:
            Data with normalized positions
        """
        # Normalize protein positions
        if hasattr(data, 'protein_pos'):
            data.protein_pos = self._normalize(data.protein_pos)

        # Normalize ligand positions
        if hasattr(data, 'ligand_pos'):
            data.ligand_pos = self._normalize(data.ligand_pos)

        return data

    def _normalize(self, pos: torch.Tensor) -> torch.Tensor:
        """Normalize position tensor."""
        if self.center:
            pos = pos - pos.mean(dim=0, keepdim=True)

        if self.scale:
            std = pos.std()
            if std > 1e-6:  # Avoid division by zero
                pos = pos / std

        return pos

    def __repr__(self) -> str:
        return (
            f"NormalizePositions(center={self.center}, "
            f"scale={self.scale}, per_structure={self.per_structure})"
        )
