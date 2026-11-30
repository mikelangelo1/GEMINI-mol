"""
Encoders for the structural ligand features (functional groups, local
frames, scaffolds).

Provides neural network modules for encoding:
- Functional group features (26 types)
- FG local coordinate frames (SE3-equivariant)
- Scaffold decomposition (Murcko scaffolds, R-groups)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

Tensor = torch.Tensor


class FunctionalGroupEncoder(nn.Module):
    """
    Encode functional group features.

    Args:
        hidden_size: Dimension of output features
        num_fg_types: Number of functional group types (default: 26)
        dropout: Dropout probability
    """

    def __init__(
        self,
        hidden_size: int = 256,
        num_fg_types: int = 26,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_fg_types = num_fg_types

        # FG type embedding
        self.fg_embedding = nn.Embedding(num_fg_types + 1, hidden_size)  # +1 for no-FG

        # Per-atom FG feature encoder
        self.fg_feature_encoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )

        logger.info(f"Initialized FunctionalGroupEncoder: num_fg_types={num_fg_types}")

    def forward(
        self,
        fg_types: Tensor,           # (total_atoms,) - FG type per atom (PyG concatenated)
        fg_mask: Optional[Tensor] = None  # (total_atoms,) - Has FG?
    ) -> Tensor:
        """
        Encode functional group features.

        Args:
            fg_types: FG type indices per atom (total_atoms,) - PyG concatenated format
            fg_mask: Optional mask for atoms with FGs

        Returns:
            FG features (total_atoms, hidden_size)
        """
        # Embed FG types
        fg_features = self.fg_embedding(fg_types.long())  # (total_atoms, H)

        # Apply mask if provided
        if fg_mask is not None:
            fg_features = fg_features * fg_mask.unsqueeze(-1).float()

        # Encode features
        fg_features = self.fg_feature_encoder(fg_features)  # (total_atoms, H)

        return fg_features


class FGFrameEncoder(nn.Module):
    """
    Encode FG local coordinate frame features (SE3-equivariant).

    Args:
        hidden_size: Dimension of output features
        dropout: Dropout probability
    """

    def __init__(
        self,
        hidden_size: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size

        # SO(3) rotation vector encoder (3D rotation representation)
        self.rotation_encoder = nn.Sequential(
            nn.Linear(3, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 2)
        )

        # Local position encoder (positions in FG frame)
        self.local_pos_encoder = nn.Sequential(
            nn.Linear(3, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 2)
        )

        # Combined frame feature encoder
        self.frame_encoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )

        logger.info("Initialized FGFrameEncoder")

    def forward(
        self,
        fg_rotation_vectors: Optional[Tensor] = None,  # (total_fgs, 3) - per FG
        fg_local_pos: Optional[Tensor] = None          # (total_atoms, 3) - per atom
    ) -> Dict[str, Tensor]:
        """
        Encode FG frame features in PyG concatenated format.

        fg_rotation_vectors are per-FG (different count than atoms).
        fg_local_pos are per-atom (same count as fg_types).
        We use fg_local_pos as the primary per-atom feature since it aligns
        with the atom dimension needed by the rest of the model.

        Args:
            fg_rotation_vectors: SO(3) rotation vectors per FG (total_fgs, 3)
            fg_local_pos: Local positions in FG frames per atom (total_atoms, 3)

        Returns:
            Dictionary with frame features (total_atoms, hidden_size)
        """
        if fg_local_pos is not None:
            # Per-atom local position features (primary)
            local_pos_features = self.local_pos_encoder(fg_local_pos)  # (total_atoms, H/2)
            # Duplicate to fill full hidden size, then project
            combined = torch.cat([local_pos_features, local_pos_features], dim=-1)
        elif fg_rotation_vectors is not None:
            # Fallback: per-FG rotation features (not per-atom, less useful)
            rotation_features = self.rotation_encoder(fg_rotation_vectors)
            combined = torch.cat([rotation_features, rotation_features], dim=-1)
        else:
            raise ValueError("No FG frame features provided")

        frame_features = self.frame_encoder(combined)

        return {
            'frame_features': frame_features
        }


class ScaffoldEncoder(nn.Module):
    """
    Encode scaffold decomposition features.

    Args:
        hidden_size: Dimension of output features
        dropout: Dropout probability
    """

    def __init__(
        self,
        hidden_size: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size

        # Scaffold membership encoder (binary: is_scaffold or not)
        self.scaffold_flag_encoder = nn.Sequential(
            nn.Linear(1, hidden_size // 4),
            nn.ReLU(),
            nn.Linear(hidden_size // 4, hidden_size // 2)
        )

        # R-group encoder (which R-group does this atom belong to)
        self.rgroup_encoder = nn.Embedding(10, hidden_size // 2)  # Up to 10 R-groups

        # Combined scaffold feature encoder
        self.scaffold_encoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )

        logger.info("Initialized ScaffoldEncoder")

    def forward(
        self,
        is_scaffold: Tensor,                  # (batch, num_atoms) - Binary flag
        rgroup_id: Optional[Tensor] = None    # (batch, num_atoms) - R-group ID
    ) -> Tensor:
        """
        Encode scaffold features.

        Args:
            is_scaffold: Binary flag per atom (1=scaffold, 0=R-group)
            rgroup_id: R-group ID per atom (0=scaffold, 1-9=R-groups)

        Returns:
            Scaffold features (batch, num_atoms, hidden_size)
        """
        # Encode scaffold membership
        scaffold_features = self.scaffold_flag_encoder(
            is_scaffold.unsqueeze(-1).float()
        )  # (B, N, H/2)

        # Encode R-group if available
        if rgroup_id is not None:
            rgroup_features = self.rgroup_encoder(rgroup_id.long())  # (B, N, H/2)
            combined = torch.cat([scaffold_features, rgroup_features], dim=-1)  # (B, N, H)
        else:
            # No R-group info - duplicate scaffold features
            combined = torch.cat([scaffold_features, scaffold_features], dim=-1)  # (B, N, H)

        # Final encoding
        scaffold_features = self.scaffold_encoder(combined)  # (B, N, H)

        return scaffold_features


class CombinedLigandEncoder(nn.Module):
    """
    Combined encoder for all structural ligand features.

    Integrates:
    - Functional group encoding
    - FG frame encoding (SE3-equivariant)
    - Scaffold decomposition encoding

    Args:
        hidden_size: Dimension of output features
        use_fg: Whether to encode functional groups
        use_fg_frames: Whether to encode FG frames
        use_scaffolds: Whether to encode scaffolds
        num_fg_types: Number of functional group types
        dropout: Dropout probability
    """

    def __init__(
        self,
        hidden_size: int = 256,
        use_fg: bool = True,
        use_fg_frames: bool = True,
        use_scaffolds: bool = True,
        num_fg_types: int = 26,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.use_fg = use_fg
        self.use_fg_frames = use_fg_frames
        self.use_scaffolds = use_scaffolds

        # Functional group encoder
        if use_fg:
            self.fg_encoder = FunctionalGroupEncoder(
                hidden_size=hidden_size,
                num_fg_types=num_fg_types,
                dropout=dropout
            )

        # FG frame encoder
        if use_fg_frames:
            self.frame_encoder = FGFrameEncoder(
                hidden_size=hidden_size,
                dropout=dropout
            )

        # Scaffold encoder
        if use_scaffolds:
            self.scaffold_encoder = ScaffoldEncoder(
                hidden_size=hidden_size,
                dropout=dropout
            )

        # Feature fusion (if using multiple encoders)
        num_encoders = sum([use_fg, use_fg_frames, use_scaffolds])
        if num_encoders > 1:
            self.fusion = nn.Sequential(
                nn.Linear(hidden_size * num_encoders, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size)
            )

        logger.info(
            f"Initialized CombinedLigandEncoder: use_fg={use_fg}, "
            f"use_fg_frames={use_fg_frames}, use_scaffolds={use_scaffolds}"
        )

    def forward(self, data: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """
        Encode ligand with all available features.

        Args:
            data: Dictionary containing ligand features

        Returns:
            Dictionary with encoded features
        """
        features = []
        output = {}

        # Encode functional groups if available
        if self.use_fg and 'fg_types' in data:
            fg_features = self.fg_encoder(
                fg_types=data['fg_types'],
                fg_mask=data.get('fg_mask')
            )
            features.append(fg_features)
            output['fg_features'] = fg_features

        # Encode FG frames if available
        if self.use_fg_frames:
            if 'fg_rotation_vectors' in data or 'fg_local_pos' in data:
                frame_out = self.frame_encoder(
                    fg_rotation_vectors=data.get('fg_rotation_vectors'),
                    fg_local_pos=data.get('fg_local_pos')
                )
                features.append(frame_out['frame_features'])
                output['frame_features'] = frame_out['frame_features']

        # Encode scaffolds if available
        if self.use_scaffolds and 'is_scaffold' in data:
            scaffold_features = self.scaffold_encoder(
                is_scaffold=data['is_scaffold'],
                rgroup_id=data.get('rgroup_id')
            )
            features.append(scaffold_features)
            output['scaffold_features'] = scaffold_features

        # Fuse features if multiple present
        # All features are 2D (total_atoms, H) in PyG concatenated format
        if len(features) > 1:
            # Align to minimum atom count (handles edge cases)
            min_len = min(f.size(0) for f in features)
            features_aligned = [f[:min_len] for f in features]

            combined = torch.cat(features_aligned, dim=-1)  # (total_atoms, num_encoders*H)
            output['ligand_features'] = self.fusion(combined)  # (total_atoms, H)
        elif len(features) == 1:
            output['ligand_features'] = features[0]
        else:
            logger.warning("No structural ligand features could be encoded")

        return output


__all__ = [
    'FunctionalGroupEncoder',
    'FGFrameEncoder',
    'ScaffoldEncoder',
    'CombinedLigandEncoder',
]
