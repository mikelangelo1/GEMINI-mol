"""
Categorical embedding layers for functional groups and amino acids.

Provides learnable embeddings for:
- Ligand functional group types (26 types)
- Ligand atom types (8-23 types depending on mode)
- Protein amino acid types (21 types)
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class CategoricalEmbedding(nn.Module):
    """
    Embedding layer for categorical molecular features.

    Converts discrete categorical indices (e.g., functional group IDs)
    to dense continuous embeddings that are learned during training.

    Args:
        num_categories: Number of distinct categories (vocabulary size)
        embedding_dim: Dimension of embedding vectors
        padding_idx: Index to use for padding (optional)

    Example:
        >>> embedding = CategoricalEmbedding(num_categories=26, embedding_dim=128)
        >>> fg_indices = torch.LongTensor([0, 1, 2, 0, 25])  # Benzene, amide, etc.
        >>> embeddings = embedding(fg_indices)  # [5, 128]
    """

    def __init__(
        self,
        num_categories: int,
        embedding_dim: int,
        padding_idx: Optional[int] = None
    ):
        super().__init__()

        self.num_categories = num_categories
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx

        # Create embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=num_categories,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )

        # Initialize embeddings with small random values
        # (better than default uniform initialization)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

        if padding_idx is not None:
            # Padding embeddings should be zero
            with torch.no_grad():
                self.embedding.weight[padding_idx].fill_(0)

        logger.info(
            f"CategoricalEmbedding: {num_categories} categories → {embedding_dim}D"
        )

    def forward(self, indices: torch.LongTensor) -> torch.Tensor:
        """
        Convert categorical indices to embeddings.

        Args:
            indices: Categorical indices [batch, seq] or [seq]

        Returns:
            Embeddings [batch, seq, embedding_dim] or [seq, embedding_dim]
        """
        return self.embedding(indices)

    def __repr__(self) -> str:
        return (
            f"CategoricalEmbedding("
            f"num_categories={self.num_categories}, "
            f"embedding_dim={self.embedding_dim}"
            f")"
        )


class ProteinLigandEmbedding(nn.Module):
    """
    Combined embedding for protein-ligand complexes.

    Handles:
    - Ligand atoms: Functional group or atom-level embeddings
    - Protein atoms: Amino acid type embeddings

    Distinguishes protein vs ligand atoms using lig_flag.

    Args:
        num_ligand_types: Number of ligand types (FG or atom types)
        num_protein_types: Number of protein types (AA types)
        ligand_embedding_dim: Ligand embedding dimension
        protein_embedding_dim: Protein embedding dimension (optional, defaults to ligand_dim)
        use_separate_embeddings: If True, protein and ligand have separate embedding spaces

    Example:
        >>> pl_embed = ProteinLigandEmbedding(
        ...     num_ligand_types=26,  # Functional groups
        ...     num_protein_types=21,  # Amino acids
        ...     ligand_embedding_dim=128
        ... )
        >>>
        >>> # Combined batch: 10 ligand atoms + 50 protein atoms
        >>> atom_types = torch.LongTensor([...])  # [60] indices
        >>> lig_flag = torch.BoolTensor([True]*10 + [False]*50)
        >>>
        >>> embeddings = pl_embed(atom_types, lig_flag)  # [60, 128]
    """

    def __init__(
        self,
        num_ligand_types: int,
        num_protein_types: int,
        ligand_embedding_dim: int = 128,
        protein_embedding_dim: Optional[int] = None,
        use_separate_embeddings: bool = True
    ):
        super().__init__()

        self.num_ligand_types = num_ligand_types
        self.num_protein_types = num_protein_types
        self.ligand_embedding_dim = ligand_embedding_dim
        self.protein_embedding_dim = protein_embedding_dim or ligand_embedding_dim
        self.use_separate_embeddings = use_separate_embeddings

        # Create embeddings
        self.ligand_embedding = CategoricalEmbedding(
            num_ligand_types,
            ligand_embedding_dim
        )

        if use_separate_embeddings:
            # Separate embedding space for protein
            self.protein_embedding = CategoricalEmbedding(
                num_protein_types,
                self.protein_embedding_dim
            )

            # Project to same dimension if needed
            if self.protein_embedding_dim != ligand_embedding_dim:
                self.protein_projection = nn.Linear(
                    self.protein_embedding_dim,
                    ligand_embedding_dim
                )
            else:
                self.protein_projection = None
        else:
            # Shared embedding space (protein and ligand vocab combined)
            # Protein indices offset by num_ligand_types
            total_types = num_ligand_types + num_protein_types
            self.shared_embedding = CategoricalEmbedding(
                total_types,
                ligand_embedding_dim
            )
            self.protein_embedding = None
            self.protein_projection = None

        self.output_dim = ligand_embedding_dim

        logger.info(
            f"ProteinLigandEmbedding: "
            f"Ligand({num_ligand_types}) + Protein({num_protein_types}) "
            f"→ {self.output_dim}D "
            f"({'separate' if use_separate_embeddings else 'shared'} embeddings)"
        )

    def forward(
        self,
        atom_types: torch.LongTensor,
        lig_flag: torch.BoolTensor
    ) -> torch.Tensor:
        """
        Embed protein and ligand atoms.

        Args:
            atom_types: Atom type indices [batch, seq] or [seq]
                       For ligand: FG or atom type indices
                       For protein: AA type indices
            lig_flag: Boolean flags [batch, seq] or [seq]
                     True = ligand atom, False = protein atom

        Returns:
            Embeddings [batch, seq, output_dim] or [seq, output_dim]
        """
        if self.use_separate_embeddings:
            # Embed ligand and protein separately
            ligand_embeds = self.ligand_embedding(atom_types)
            protein_embeds = self.protein_embedding(atom_types)

            # Project protein if needed
            if self.protein_projection is not None:
                protein_embeds = self.protein_projection(protein_embeds)

            # Select based on lig_flag
            # Ensure lig_flag is boolean (it might be 0/1 LongTensor)
            lig_flag_bool = lig_flag.bool()
            
            # Expand lig_flag to match embedding dimension
            lig_mask = lig_flag_bool.unsqueeze(-1).expand_as(ligand_embeds)

            # Combine: use ligand_embeds where lig_flag=True, else protein_embeds
            embeddings = torch.where(lig_mask, ligand_embeds, protein_embeds)

        else:
            # Shared embedding: offset protein indices
            adjusted_types = atom_types.clone()
            protein_mask = ~lig_flag
            adjusted_types[protein_mask] += self.num_ligand_types

            embeddings = self.shared_embedding(adjusted_types)

        return embeddings

    def __repr__(self) -> str:
        return (
            f"ProteinLigandEmbedding("
            f"ligand_types={self.num_ligand_types}, "
            f"protein_types={self.num_protein_types}, "
            f"embedding_dim={self.output_dim}, "
            f"separate={self.use_separate_embeddings}"
            f")"
        )

# Todo: factory function - need to use this function
def create_embedding_layer(config: Dict[str, Any]) -> nn.Module:
    """
    Factory function to create appropriate embedding layer from config.

    Args:
        config: Configuration dictionary with keys:
            - num_atom_types: Number of ligand types (required)
            - num_aa_types: Number of protein AA types (optional)
            - embedding_dim: Embedding dimension (default: 128)
            - use_embeddings: Whether to use embeddings (default: True)
            - num_fg_types: Number of FG types (optional, for dual stream)
            - fusion_method: Fusion method for dual stream (default: 'concat')

    Returns:
        Embedding module (CategoricalEmbedding, DualStream, or ProteinLigand)

    Example:
        >>> config = {
        ...     'num_atom_types': 26,
        ...     'num_aa_types': 21,
        ...     'embedding_dim': 128,
        ...     'use_embeddings': True
        ... }
        >>> embedding = create_embedding_layer(config)
        >>> # Returns ProteinLigandEmbedding
    """
    if not config.get('use_embeddings', False):
        # No embeddings - return identity (expect one-hot input)
        return None

    num_atom_types = config.get('num_atom_types')
    num_aa_types = config.get('num_aa_types')
    embedding_dim = config.get('embedding_dim', 128)

    if num_atom_types is None:
        raise ValueError("num_atom_types is required when use_embeddings=True")

    # Check if dual stream (FG + atom)
    num_fg_types = config.get('num_fg_types')
    if num_fg_types is not None:
        # Dual stream mode
        fg_dim = config.get('fg_embedding_dim', embedding_dim)
        atom_dim = config.get('atom_embedding_dim', embedding_dim // 2)
        fusion = config.get('fusion_method', 'concat')

        return DualStreamEmbedding(
            num_fg_types=num_fg_types,
            num_atom_types=num_atom_types,
            fg_embedding_dim=fg_dim,
            atom_embedding_dim=atom_dim,
            fusion_method=fusion
        )

    # Check if protein-ligand mode
    if num_aa_types is not None:
        # Protein-ligand mode
        protein_dim = config.get('protein_embedding_dim', embedding_dim)
        use_separate = config.get('use_separate_embeddings', True)

        return ProteinLigandEmbedding(
            num_ligand_types=num_atom_types,
            num_protein_types=num_aa_types,
            ligand_embedding_dim=embedding_dim,
            protein_embedding_dim=protein_dim,
            use_separate_embeddings=use_separate
        )

    # Simple categorical embedding
    return CategoricalEmbedding(
        num_categories=num_atom_types,
        embedding_dim=embedding_dim
    )
