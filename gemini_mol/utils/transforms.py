"""
Molecular data transformation pipeline for protein-ligand interactions.

This module provides a comprehensive set of transforms for processing molecular data,
including protein pocket extraction, ligand featurization, and graph construction.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import compress
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torch_geometric.nn as pyg_nn
import torch_geometric.nn.pool as pyg_pool
import torch_geometric.transforms as pyg_transforms
import torch_geometric.utils as pyg_utils
# Import torch_scatter functions lazily to avoid import errors
_scatter_add = None

def _get_scatter_add():
    """Get scatter_add function with fallback."""
    global _scatter_add
    if _scatter_add is None:
        try:
            from torch_scatter import scatter_add as _scatter_add_func
            _scatter_add = _scatter_add_func
        except ImportError:
            # Fallback implementation if torch_scatter is not available
            def scatter_add_fallback(src, index, dim=-1, out=None, dim_size=None):
                """Fallback implementation of scatter_add."""
                if out is None:
                    if dim_size is None:
                        dim_size = index.max().item() + 1
                    out = torch.zeros(dim_size, src.size(-1), device=src.device, dtype=src.dtype)
                
                for i in range(src.size(0)):
                    out[index[i]] += src[i]
                return out
            _scatter_add = scatter_add_fallback
    return _scatter_add

from gemini_mol.data.types import ProteinLigandData

logger = logging.getLogger(__name__)

# Type aliases for better code readability
Tensor = torch.Tensor
LongTensor = torch.LongTensor
FloatTensor = torch.FloatTensor
BoolTensor = torch.BoolTensor


@dataclass
class TransformConfig:
    """Configuration for molecular transforms."""
    
    # Graph construction parameters
    k_nearest_neighbors: int = 48
    interaction_radius: float = 4.0
    num_workers: int = 16
    
    # Feature parameters
    max_embedding_index: int = 100
    atomic_numbers: List[int] = None
    
    # Validation parameters
    validate_output: bool = True
    max_atoms: int = 1000
    
    def __post_init__(self):
        if self.atomic_numbers is None:
            self.atomic_numbers = [6, 7, 8, 9, 15, 16, 17, 35]  # C, N, O, F, P, S, Cl, Br


class BaseTransform(ABC):
    """Base class for all molecular transforms."""
    
    def __init__(self, config: Optional[TransformConfig] = None):
        self.config = config or TransformConfig()
    
    @abstractmethod
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Apply the transform to the input data."""
        pass
    
    def validate_input(self, data: ProteinLigandData) -> None:
        """Validate input data before transformation."""
        if not hasattr(data, 'protein_pos') or not hasattr(data, 'ligand_pos'):
            raise ValueError("Data must contain protein_pos and ligand_pos attributes")
    
    def validate_output(self, data: ProteinLigandData) -> None:
        """Validate output data after transformation."""
        if self.config.validate_output:
            if hasattr(data, 'compose_pos') and len(data.compose_pos) > self.config.max_atoms:
                logger.warning(f"Large number of atoms: {len(data.compose_pos)}")


class DataCleaner(BaseTransform):
    """
    Clean molecular data by removing hydrogen atoms and updating related features.
    
    This transform removes hydrogen atoms from both protein and ligand structures,
    updating all related features including neighbor lists, bond indices, and
    atom properties to maintain consistency.
    """
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Remove hydrogen atoms and update related features."""
        self.validate_input(data)
        
        # Clean protein data
        data = self._clean_protein_data(data)
        
        # Clean ligand data
        data = self._clean_ligand_data(data)
        
        self.validate_output(data)
        return data
    
    def _clean_protein_data(self, data: ProteinLigandData) -> ProteinLigandData:
        """Remove hydrogen atoms from protein data."""
        protein_elements = data.protein_element
        non_hydrogen_mask = protein_elements != 1  # 1 = Hydrogen
        
        if torch.sum(non_hydrogen_mask) < len(protein_elements):
            logger.info(f"Removing {len(protein_elements) - torch.sum(non_hydrogen_mask)} hydrogen atoms from protein")
            
            # Update protein attributes
            data.protein_atom_name = list(compress(data.protein_atom_name, non_hydrogen_mask.tolist()))
            data.protein_atom_to_aa_type = data.protein_atom_to_aa_type[non_hydrogen_mask]
            data.protein_element = data.protein_element[non_hydrogen_mask]
            data.protein_is_backbone = data.protein_is_backbone[non_hydrogen_mask]
            data.protein_pos = data.protein_pos[non_hydrogen_mask]
        
        return data
    
    def _clean_ligand_data(self, data: ProteinLigandData) -> ProteinLigandData:
        """Remove hydrogen atoms from ligand data."""
        ligand_elements = data.ligand_element
        non_hydrogen_mask = ligand_elements != 1  # 1 = Hydrogen
        
        if torch.sum(non_hydrogen_mask) < len(ligand_elements):
            logger.info(f"Removing {len(ligand_elements) - torch.sum(non_hydrogen_mask)} hydrogen atoms from ligand")
            
            # Update ligand features
            data.ligand_atom_feature = data.ligand_atom_feature[non_hydrogen_mask]
            data.ligand_element = data.ligand_element[non_hydrogen_mask]
            data.ligand_pos = data.ligand_pos[non_hydrogen_mask]
            
            # Update neighbor list and bond indices
            data = self._update_ligand_connectivity(data, non_hydrogen_mask)
        
        return data
    
    def _update_ligand_connectivity(self, data: ProteinLigandData, mask: BoolTensor) -> ProteinLigandData:
        """Update ligand connectivity after hydrogen removal."""
        hydrogen_indices = torch.nonzero(~mask)[:, 0]
        index_mapper = np.full(len(mask), -1, dtype=np.int64)
        index_mapper[mask] = np.arange(torch.sum(mask))
        
        # Update neighbor list
        data.ligand_nbh_list = {
            i: [index_mapper[node] for node in neigh if node not in hydrogen_indices]
            for i, neigh in enumerate(data.ligand_nbh_list.values())
            if mask[i]
        }
        
        # Update bond indices
        non_hydrogen_bond_mask = ~np.array([
            (bond_i in hydrogen_indices) or (bond_j in hydrogen_indices)
            for bond_i, bond_j in zip(*data.ligand_bond_index)
        ])
        
        if torch.sum(torch.tensor(non_hydrogen_bond_mask, dtype=torch.bool)) < len(non_hydrogen_bond_mask):
            old_bond_index = data.ligand_bond_index[:, non_hydrogen_bond_mask]
            data.ligand_bond_index = torch.tensor(index_mapper, dtype=torch.long)[old_bond_index]
            data.ligand_bond_type = data.ligand_bond_type[non_hydrogen_bond_mask]
        
        return data


class CenterProteinCoordinates(BaseTransform):
    """
    Center protein coordinates around their mean position.
    
    This transform centers all molecular coordinates (protein, ligand, composite)
    around the protein's center of mass, which is useful for consistent
    spatial reference across different molecular structures.
    """
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Center all coordinates around protein center."""
        self.validate_input(data)
        
        # Calculate protein center
        protein_center = data.protein_pos.mean(dim=0)
        
        # Center all coordinate sets
        data.compose_pos = data.compose_pos - protein_center.view(1, -1)
        data.protein_pos = data.protein_pos - protein_center.view(1, -1)
        data.ligand_pos = data.ligand_pos - protein_center.view(1, -1)
        
        # Store original center for reference
        data.protein_pos_center = protein_center
        
        logger.debug(f"Centered coordinates around protein center: {protein_center}")
        return data


class GraphBuilder(BaseTransform):
    """Base class for graph construction transforms."""
    
    def __init__(self, k_nearest_neighbors: int = 48, num_workers: int = 16):
        super().__init__()
        self.k_nearest_neighbors = k_nearest_neighbors
        self.num_workers = num_workers


class ProteinGraphBuilder(GraphBuilder):
    """
    Build k-nearest neighbor graph for protein atoms.
    
    Creates a graph structure connecting each protein atom to its k nearest
    neighbors, which is essential for message passing in graph neural networks.
    """
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Construct protein graph."""
        self.validate_input(data)
        
        data.protein_edge_index = pyg_pool.knn_graph(
            data.protein_pos,
            self.k_nearest_neighbors,
            flow='target_to_source',
            num_workers=self.num_workers
        )
        
        logger.debug(f"Built protein graph with {data.protein_edge_index.size(1)} edges")
        return data


class LigandGraphBuilder(GraphBuilder):
    """
    Build complete graph connections for ligand atoms.
    
    Creates both k-nearest neighbor connections and bond-based connections
    for ligand atoms, providing comprehensive connectivity information.
    """
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Construct ligand graph."""
        self.validate_input(data)
        
        # KNN graph for ligand atoms
        data.ligand_complete_edge_index = pyg_pool.knn_graph(
            data.ligand_pos,
            self.k_nearest_neighbors,
            flow='target_to_source',
            num_workers=self.num_workers
        ) + data.protein_num_node
        
        # Edge attributes (default to 1 for all edges)
        data.ligand_complete_edge_attr = torch.ones_like(data.ligand_complete_edge_index[0])
        
        logger.debug(f"Built ligand graph with {data.ligand_complete_edge_index.size(1)} edges")
        return data


class InteractionFrontierBuilder(BaseTransform):
    """
    Build interaction frontier between protein and ligand atoms.
    
    Identifies protein atoms that are close to ligand atoms and creates
    inter-molecular edges to model protein-ligand interactions.
    """
    
    def __init__(self, interaction_radius: float = 4.0, num_workers: int = 16):
        super().__init__()
        self.interaction_radius = interaction_radius
        self.num_workers = num_workers
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Build interaction frontier."""
        self.validate_input(data)
        
        # Find protein atoms near ligand atoms
        frontier_indices = pyg_nn.radius(
            x=data.ligand_pos,
            y=data.protein_pos,
            r=self.interaction_radius,
            num_workers=self.num_workers
        )[0].unique()
        
        # Mark frontier atoms - match dtype with positions for mixed precision
        data.protein_is_frontier = torch.zeros(data.protein_pos.size(0), dtype=data.protein_pos.dtype, device=data.protein_pos.device)
        data.protein_is_frontier[frontier_indices] = 1
        
        # Create inter-molecular edges
        ligand_indices = torch.where(data.ligand_mask == 1)[0]
        inter_edge_index = self._create_inter_edges(frontier_indices, ligand_indices)
        
        # Combine with existing edges
        data.edge_index = torch.cat([data.protein_edge_index, inter_edge_index], dim=-1)
        
        logger.debug(f"Built interaction frontier with {len(frontier_indices)} frontier atoms")
        return data
    
    def _create_inter_edges(self, frontier_indices: LongTensor, ligand_indices: LongTensor) -> LongTensor:
        """Create edges between frontier protein atoms and ligand atoms."""
        edge_row = frontier_indices.view(1, -1).repeat(ligand_indices.size(0), 1).view(-1)
        edge_column = ligand_indices.view(-1, 1).repeat(1, frontier_indices.size(0)).view(-1)
        inter_edge_index = pyg_utils.to_undirected(torch.stack([edge_row, edge_column], dim=0))
        return inter_edge_index


class FeatureComposer(BaseTransform):
    """
    Compose atom features from protein and ligand data.
    
    Combines protein and ligand atom features into unified representations
    suitable for graph neural network processing.
    """
    
    def __init__(self, max_embedding_index: int = 100):
        super().__init__()
        self.max_embedding_index = max_embedding_index
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Compose atom features."""
        self.validate_input(data)
        
        # Combine positions
        data.compose_pos = torch.cat([data.protein_pos, data.ligand_pos], dim=0)
        
        # Track atom counts
        data.num_protein_atom = len(data.protein_pos)
        data.num_ligand_atom = len(data.ligand_pos)
        
        # Compose atom-level features
        data.compose_atom = torch.cat([data.protein_element, data.ligand_element], dim=0).long().view(-1, 1)
        
        # Create backbone indicator
        data.compose_is_backbone = self._create_backbone_indicator(data)
        
        # Compose amino acid and family type features
        data.compose_amino_acid = self._compose_amino_acid_features(data)
        data.compose_family_type = self._compose_family_type_features(data)
        
        # Create protein and ligand masks
        data.protein_mask, data.ligand_mask = self._create_masks(data)
        
        self.validate_output(data)
        return data
    
    def _create_backbone_indicator(self, data: ProteinLigandData) -> Tensor:
        """Create backbone indicator for composed atoms."""
        compose_is_backbone = torch.cat([
            data.protein_is_backbone,
            torch.zeros((data.num_ligand_atom,), dtype=torch.bool, device=data.protein_is_backbone.device)
        ], dim=0).view(-1, 1)
        return F.one_hot(compose_is_backbone.long(), num_classes=2)
    
    def _compose_amino_acid_features(self, data: ProteinLigandData) -> LongTensor:
        """Compose amino acid type features."""
        return torch.cat([
            data.protein_atom_to_aa_type,
            torch.ones(data.num_ligand_atom, dtype=torch.long, device=data.protein_atom_to_aa_type.device) * (self.max_embedding_index - 1)
        ], dim=0).long().view(-1, 1)
    
    def _compose_family_type_features(self, data: ProteinLigandData) -> Tensor:
        """Compose family type features."""
        return torch.cat([
            torch.zeros(data.num_protein_atom, data.ligand_family_type.shape[-1],
                       dtype=data.ligand_family_type.dtype, device=data.ligand_family_type.device),
            data.ligand_family_type
        ], dim=0)
    
    def _create_masks(self, data: ProteinLigandData) -> Tuple[LongTensor, LongTensor]:
        """Create protein and ligand masks."""
        # Get device from existing data
        device = data.protein_pos.device if hasattr(data, 'protein_pos') else 'cpu'
        protein_mask = torch.cat([
            torch.ones((data.num_protein_atom,), dtype=torch.long, device=device),
            torch.zeros((data.num_ligand_atom,), dtype=torch.long, device=device)
        ]).long().view(-1, 1)
        
        ligand_mask = 1 - protein_mask
        return protein_mask, ligand_mask


class AtomFeaturizer(BaseTransform):
    """Base class for atom featurization transforms."""
    
    def __init__(self, atomic_numbers: Optional[List[int]] = None):
        super().__init__()
        self.atomic_numbers = torch.LongTensor(atomic_numbers or [6, 7, 8, 9, 15, 16, 17, 35])


class ProteinAtomFeaturizer(AtomFeaturizer):
    """
    Featurize protein atoms with chemical and structural properties.
    
    Creates comprehensive feature vectors for protein atoms including
    element type, amino acid type, backbone status, and position.
    """
    
    def __init__(self, atomic_numbers: Optional[List[int]] = None, max_num_aa: int = 20):
        super().__init__(atomic_numbers)
        self.max_num_aa = max_num_aa
    
    @property
    def feature_dim(self) -> int:
        """Get the dimension of protein atom features."""
        return len(self.atomic_numbers) + self.max_num_aa + 2
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Featurize protein atoms."""
        self.validate_input(data)
        
        # Ensure all protein attributes have the same length as protein_pos
        num_protein_atoms = data.protein_pos.size(0)
        
        # Element encoding - ensure correct length
        if len(data.protein_element) != num_protein_atoms:
            if len(data.protein_element) < num_protein_atoms:
                # Pad with zeros
                padding = torch.zeros(num_protein_atoms - len(data.protein_element), dtype=data.protein_element.dtype)
                protein_element = torch.cat([data.protein_element, padding])
            else:
                # Truncate
                protein_element = data.protein_element[:num_protein_atoms]
        else:
            protein_element = data.protein_element
            
        element_encoding = protein_element.view(-1, 1) == self.atomic_numbers.view(1, -1)
        
        # Amino acid encoding - ensure correct length
        if len(data.protein_atom_to_aa_type) != num_protein_atoms:
            if len(data.protein_atom_to_aa_type) < num_protein_atoms:
                # Pad with zeros
                padding = torch.zeros(num_protein_atoms - len(data.protein_atom_to_aa_type), dtype=data.protein_atom_to_aa_type.dtype)
                protein_atom_to_aa_type = torch.cat([data.protein_atom_to_aa_type, padding])
            else:
                # Truncate
                protein_atom_to_aa_type = data.protein_atom_to_aa_type[:num_protein_atoms]
        else:
            protein_atom_to_aa_type = data.protein_atom_to_aa_type
            
        amino_acid_encoding = F.one_hot(protein_atom_to_aa_type, num_classes=self.max_num_aa)
        
        # Backbone and molecular atom indicators - ensure correct length
        if len(data.protein_is_backbone) != num_protein_atoms:
            if len(data.protein_is_backbone) < num_protein_atoms:
                # Pad with False
                padding = torch.zeros(num_protein_atoms - len(data.protein_is_backbone), dtype=data.protein_is_backbone.dtype).bool()
                protein_is_backbone = torch.cat([data.protein_is_backbone, padding])
            else:
                # Truncate
                protein_is_backbone = data.protein_is_backbone[:num_protein_atoms]
        else:
            protein_is_backbone = data.protein_is_backbone
            
        is_backbone = protein_is_backbone.view(-1, 1).long()
        is_mol_atom = torch.zeros_like(is_backbone)
        
        # Combine features
        atom_features = torch.cat([
            element_encoding,
            amino_acid_encoding,
            is_backbone,
            is_mol_atom
        ], dim=-1)
        
        data.protein_atom_feature = atom_features
        data.full_protein_atom_feature = torch.cat([atom_features, data.protein_pos], dim=-1)
        
        return data


class LigandAtomFeaturizer(AtomFeaturizer):
    """
    Featurize ligand atoms with chemical properties.
    
    Creates feature vectors for ligand atoms including element type,
    neighbor count, valence, and bond type information.
    """
    
    @property
    def feature_dim(self) -> int:
        """Get the dimension of ligand atom features."""
        return len(self.atomic_numbers) + 5  # elements + (is_mol_atom + n_neigh + n_valence + 3 bond types)
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Featurize ligand atoms."""
        self.validate_input(data)
        
        # Store family type
        data.ligand_family_type = data.ligand_atom_feature
        
        # Element encoding
        element_encoding = data.ligand_element.view(-1, 1) == self.atomic_numbers.view(1, -1)
        
        # Chemical properties
        is_mol_atom = torch.ones([len(data.ligand_element), 1], dtype=torch.long)
        
        # Ensure all tensors have the same length as ligand_element
        num_ligand_atoms = len(data.ligand_element)
        
        # Pad or truncate n_neighbors to match num_ligand_atoms
        if len(data.ligand_num_neighbors) != num_ligand_atoms:
            if len(data.ligand_num_neighbors) < num_ligand_atoms:
                # Pad with zeros
                padding = torch.zeros(num_ligand_atoms - len(data.ligand_num_neighbors), dtype=data.ligand_num_neighbors.dtype)
                n_neighbors = torch.cat([data.ligand_num_neighbors, padding]).view(-1, 1)
            else:
                # Truncate
                n_neighbors = data.ligand_num_neighbors[:num_ligand_atoms].view(-1, 1)
        else:
            n_neighbors = data.ligand_num_neighbors.view(-1, 1)
        
        # Pad or truncate n_valence to match num_ligand_atoms
        if len(data.ligand_atom_valence) != num_ligand_atoms:
            if len(data.ligand_atom_valence) < num_ligand_atoms:
                # Pad with zeros
                padding = torch.zeros(num_ligand_atoms - len(data.ligand_atom_valence), dtype=data.ligand_atom_valence.dtype)
                n_valence = torch.cat([data.ligand_atom_valence, padding]).view(-1, 1)
            else:
                # Truncate
                n_valence = data.ligand_atom_valence[:num_ligand_atoms].view(-1, 1)
        else:
            n_valence = data.ligand_atom_valence.view(-1, 1)
        
        # Pad or truncate bond_counts to match num_ligand_atoms
        if len(data.ligand_atom_num_bonds) != num_ligand_atoms:
            if len(data.ligand_atom_num_bonds) < num_ligand_atoms:
                # Pad with zeros
                padding = torch.zeros(num_ligand_atoms - len(data.ligand_atom_num_bonds), dtype=data.ligand_atom_num_bonds.dtype)
                bond_counts = torch.cat([data.ligand_atom_num_bonds, padding]).view(-1, 1)
            else:
                # Truncate
                bond_counts = data.ligand_atom_num_bonds[:num_ligand_atoms].view(-1, 1)
        else:
            bond_counts = data.ligand_atom_num_bonds.view(-1, 1)
        
        # Combine features
        data.ligand_atom_feature = torch.cat([
            element_encoding,
            is_mol_atom,
            n_neighbors,
            n_valence,
            bond_counts
        ], dim=-1)
        
        return data


class LigandNeighborCounter(BaseTransform):
    """
    Count and process ligand atom neighbors and bonds.
    
    Computes neighbor counts, valence, and bond type distributions
    for ligand atoms, which are essential for chemical feature representation.
    """
    
    @staticmethod
    def count_neighbors(
        edge_index: LongTensor,
        symmetry: bool = True,
        valence: Optional[Tensor] = None,
        num_nodes: Optional[int] = None
    ) -> LongTensor:
        """Count neighbors for each node in the graph."""
        if not symmetry:
            raise ValueError('Only symmetrical edges are supported.')
        
        if num_nodes is None:
            num_nodes = pyg_utils.maybe_num_nodes(edge_index)
        
        if valence is None:
            valence = torch.ones([edge_index.size(1)], device=edge_index.device, dtype=torch.float32)
        
        scatter_add_func = _get_scatter_add()
        return scatter_add_func(valence, index=edge_index[0], dim=0, dim_size=num_nodes).long()
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Count neighbors and bonds for ligand atoms."""
        self.validate_input(data)
        
        # Count neighbors
        data.ligand_num_neighbors = self.count_neighbors(
            data.ligand_bond_index,
            symmetry=True,
            num_nodes=data.ligand_element.size(0)
        )
        
        # Count valence
        data.ligand_atom_valence = self.count_neighbors(
            data.ligand_bond_index,
            symmetry=True,
            valence=data.ligand_bond_type,
            num_nodes=data.ligand_element.size(0)
        )
        
        # Count bond types
        data.ligand_atom_num_bonds = torch.stack([
            self.count_neighbors(
                data.ligand_bond_index,
                symmetry=True,
                valence=(data.ligand_bond_type == i).long(),
                num_nodes=data.ligand_element.size(0)
            ) for i in [1, 2, 3]  # Single, double, triple bonds
        ], dim=-1)
        
        return data


class LigandBondProcessor(BaseTransform):
    """
    Process and featurize ligand bonds.
    
    Converts bond types to one-hot encodings and adjusts bond indices
    to account for protein atoms in the composed graph.
    """
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Process ligand bonds."""
        self.validate_input(data)
        
        # Convert bond types to one-hot encoding
        data.ligand_bond_feature = F.one_hot(data.ligand_bond_type - 1, num_classes=3)
        
        # Adjust bond indices for composed graph
        data.ligand_edge_index = data.ligand_bond_index + data.protein_num_node
        
        return data


class MolecularTransformPipeline:
    """
    Complete pipeline for molecular data transformation.
    
    Orchestrates the application of all necessary transforms in the correct order
    to convert raw protein-ligand data into a format suitable for neural networks.
    """
    
    def __init__(self, config: Optional[TransformConfig] = None):
        self.config = config or TransformConfig()
        self.transforms = self._create_transforms()
    
    def _create_transforms(self) -> List[BaseTransform]:
        """Create the transform pipeline."""
        return [
            DataCleaner(self.config),
            CenterProteinCoordinates(self.config),
            ProteinGraphBuilder(
                k_nearest_neighbors=self.config.k_nearest_neighbors,
                num_workers=self.config.num_workers
            ),
            LigandGraphBuilder(
                k_nearest_neighbors=self.config.k_nearest_neighbors,
                num_workers=self.config.num_workers
            ),
            InteractionFrontierBuilder(
                interaction_radius=self.config.interaction_radius,
                num_workers=self.config.num_workers
            ),
            ProteinAtomFeaturizer(atomic_numbers=self.config.atomic_numbers),
            LigandAtomFeaturizer(atomic_numbers=self.config.atomic_numbers),
            LigandBondProcessor(self.config),
            FeatureComposer(max_embedding_index=self.config.max_embedding_index),
        ]
    
    def __call__(self, data: ProteinLigandData) -> ProteinLigandData:
        """Apply the complete transform pipeline."""
        logger.info("Starting molecular transform pipeline")
        
        for i, transform in enumerate(self.transforms):
            logger.debug(f"Applying transform {i+1}/{len(self.transforms)}: {transform.__class__.__name__}")
            data = transform(data)
        
        logger.info("Completed molecular transform pipeline")
        return data
    
    def get_transform_names(self) -> List[str]:
        """Get names of all transforms in the pipeline."""
        return [transform.__class__.__name__ for transform in self.transforms]


# Convenience function for backward compatibility
def create_complete_transform_pipeline(config: Optional[TransformConfig] = None) -> MolecularTransformPipeline:
    """Create a complete pipeline of molecular data transforms."""
    return MolecularTransformPipeline(config)


# Legacy class for backward compatibility
class MolecularTransforms:
    """Legacy class providing access to individual transforms."""
    
    DataCleaner = DataCleaner
    CenterProteinCoordinates = CenterProteinCoordinates
    BuildProteinInteractionFrontier = InteractionFrontierBuilder
    ComposeAtomFeatures = FeatureComposer
    ProteinGraphBuilder = ProteinGraphBuilder
    LigandGraphBuilder = LigandGraphBuilder
    LigandBondProcessor = LigandBondProcessor
    LigandAtomFeaturizer = LigandAtomFeaturizer
    ProteinAtomFeaturizer = ProteinAtomFeaturizer
    LigandNeighborCounter = LigandNeighborCounter
