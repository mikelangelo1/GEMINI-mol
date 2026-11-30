"""
Protein sidechain and torsion angle encoders for structural protein features.

Provides neural network modules for encoding:
- Sidechain heavy atom positions (15 atoms per residue)
- Chi torsion angles (sidechain conformations)
- Phi/Psi torsion angles (backbone conformations)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

Tensor = torch.Tensor


class ProteinSidechainEncoder(nn.Module):
    """
    Encode protein sidechain heavy atoms into latent representations.

    Uses structured 15-atom per residue representation with masks.
    Processes each residue's heavy atoms through SE3-equivariant layers.

    Args:
        hidden_size: Dimension of output features
        max_heavy_atoms: Maximum heavy atoms per residue (default: 15)
        dropout: Dropout probability
    """

    def __init__(
        self,
        hidden_size: int = 256,
        max_heavy_atoms: int = 15,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_heavy_atoms = max_heavy_atoms

        # Element embedding (atomic numbers 0-118)
        self.element_embedding = nn.Embedding(119, hidden_size // 4)

        # Position encoding for sidechain atoms (15 positions)
        self.position_embedding = nn.Embedding(max_heavy_atoms, hidden_size // 4)

        # Per-atom feature encoder
        self.atom_encoder = nn.Sequential(
            nn.Linear(hidden_size // 2 + 3, hidden_size),  # element + position + xyz
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )

        # Residue-level aggregation (over 15 atoms)
        self.residue_aggregator = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )

        # Attention weights for masked aggregation
        self.attention_weights = nn.Linear(hidden_size, 1)

        logger.info(
            f"Initialized ProteinSidechainEncoder: "
            f"hidden_size={hidden_size}, max_heavy_atoms={max_heavy_atoms}"
        )

    def forward(
        self,
        pos_heavyatom: Tensor,          # (batch, num_res, 15, 3)
        element_heavyatom: Tensor,      # (batch, num_res, 15)
        mask_heavyatom: Tensor          # (batch, num_res, 15)
    ) -> Dict[str, Tensor]:
        """
        Encode sidechain heavy atoms.

        Args:
            pos_heavyatom: Heavy atom positions (batch, num_res, 15, 3)
            element_heavyatom: Atomic numbers (batch, num_res, 15)
            mask_heavyatom: Presence mask (batch, num_res, 15)

        Returns:
            Dictionary with:
                - residue_features: (batch, num_res, hidden_size)
                - atom_features: (batch, num_res, 15, hidden_size)
        """
        batch_size, num_res, max_atoms, _ = pos_heavyatom.shape

        # Embed atomic numbers
        element_emb = self.element_embedding(element_heavyatom.long())  # (B, R, 15, H/4)

        # Add position embeddings (which atom in the 15-atom array)
        positions_idx = torch.arange(max_atoms, device=pos_heavyatom.device)
        positions_idx = positions_idx.unsqueeze(0).unsqueeze(0).expand(batch_size, num_res, -1)
        position_emb = self.position_embedding(positions_idx)  # (B, R, 15, H/4)

        # Concatenate embeddings with 3D positions
        atom_input = torch.cat([
            element_emb,
            position_emb,
            pos_heavyatom  # xyz coordinates
        ], dim=-1)  # (B, R, 15, H/2 + 3)

        # Encode per-atom features
        atom_features = self.atom_encoder(atom_input)  # (B, R, 15, H)

        # Masked attention aggregation to residue-level
        # Compute attention scores
        attention_scores = self.attention_weights(atom_features).squeeze(-1)  # (B, R, 15)

        # Apply mask (set masked positions to -inf)
        attention_scores = attention_scores.masked_fill(~mask_heavyatom, float('-inf'))

        # Softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)  # (B, R, 15)

        # Handle all-masked residues (NaN from softmax)
        attention_weights = torch.nan_to_num(attention_weights, nan=0.0)

        # Aggregate atom features using attention
        residue_features = torch.sum(
            atom_features * attention_weights.unsqueeze(-1),
            dim=2
        )  # (B, R, H)

        # Final residue-level processing
        residue_features = self.residue_aggregator(residue_features)  # (B, R, H)

        return {
            'residue_features': residue_features,
            'atom_features': atom_features,
            'attention_weights': attention_weights
        }


class TorsionAngleEncoder(nn.Module):
    """
    Encode protein torsion angles (chi, phi, psi) as features.

    Uses sin/cos representations for periodic angles and learns
    amino-acid-specific torsion patterns.

    Args:
        hidden_size: Dimension of output features
        num_chi_angles: Maximum number of chi angles (default: 4)
        dropout: Dropout probability
    """

    def __init__(
        self,
        hidden_size: int = 256,
        num_chi_angles: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_chi_angles = num_chi_angles

        # Chi angle encoder (4 chi angles × 2 for sin/cos = 8 features)
        self.chi_encoder = nn.Sequential(
            nn.Linear(num_chi_angles * 2, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 2)
        )

        # Backbone angle encoder (phi, psi, each × 2 for sin/cos = 4 features)
        self.backbone_encoder = nn.Sequential(
            nn.Linear(4, hidden_size // 2),
            nn.LayerNorm(hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 2)
        )

        # Combined torsion feature encoder
        self.combined_encoder = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )

        logger.info(
            f"Initialized TorsionAngleEncoder: "
            f"hidden_size={hidden_size}, num_chi_angles={num_chi_angles}"
        )

    def forward(
        self,
        chi_sin: Optional[Tensor] = None,       # (batch, num_res, 4)
        chi_cos: Optional[Tensor] = None,       # (batch, num_res, 4)
        phi_sin: Optional[Tensor] = None,       # (batch, num_res)
        phi_cos: Optional[Tensor] = None,       # (batch, num_res)
        psi_sin: Optional[Tensor] = None,       # (batch, num_res)
        psi_cos: Optional[Tensor] = None,       # (batch, num_res)
        chi_mask: Optional[Tensor] = None       # (batch, num_res, 4)
    ) -> Tensor:
        """
        Encode torsion angles.

        Args:
            chi_sin/chi_cos: Sidechain chi angles (sin/cos encoding)
            phi_sin/phi_cos: Backbone phi angles (sin/cos encoding)
            psi_sin/psi_cos: Backbone psi angles (sin/cos encoding)
            chi_mask: Mask for valid chi angles

        Returns:
            Torsion angle features (batch, num_res, hidden_size)
        """
        features = []

        # Encode chi angles if available
        if chi_sin is not None and chi_cos is not None:
            # Concatenate sin/cos for all chi angles
            chi_features = torch.cat([chi_sin, chi_cos], dim=-1)  # (B, R, 8)

            # Apply mask if provided
            if chi_mask is not None:
                # Expand mask for sin and cos
                expanded_mask = torch.cat([chi_mask, chi_mask], dim=-1)  # (B, R, 8)
                chi_features = chi_features * expanded_mask.float()

            chi_encoded = self.chi_encoder(chi_features)  # (B, R, H/2)
            features.append(chi_encoded)

        # Encode backbone angles if available
        if phi_sin is not None and phi_cos is not None and psi_sin is not None and psi_cos is not None:
            backbone_features = torch.stack([
                phi_sin, phi_cos, psi_sin, psi_cos
            ], dim=-1)  # (B, R, 4)

            backbone_encoded = self.backbone_encoder(backbone_features)  # (B, R, H/2)
            features.append(backbone_encoded)

        # Combine features
        if len(features) == 0:
            raise ValueError("No torsion angle features provided")

        if len(features) == 1:
            # Either chi or backbone only - pad to full hidden_size
            combined = torch.cat([features[0], features[0]], dim=-1)  # (B, R, H)
        else:
            # Both chi and backbone
            combined = torch.cat(features, dim=-1)  # (B, R, H)

        # Final encoding
        torsion_features = self.combined_encoder(combined)  # (B, R, H)

        return torsion_features


class CombinedProteinEncoder(nn.Module):
    """
    Combined encoder for structural protein features.

    Integrates:
    - Sidechain heavy atom encoding
    - Torsion angle encoding
    - Residue-level features

    Args:
        hidden_size: Dimension of output features
        use_sidechain: Whether to encode sidechain atoms
        use_torsion: Whether to encode torsion angles
        max_heavy_atoms: Maximum heavy atoms per residue
        num_chi_angles: Maximum number of chi angles
        dropout: Dropout probability
    """

    def __init__(
        self,
        hidden_size: int = 256,
        use_sidechain: bool = True,
        use_torsion: bool = True,
        max_heavy_atoms: int = 15,
        num_chi_angles: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.use_sidechain = use_sidechain
        self.use_torsion = use_torsion

        # Sidechain encoder
        if use_sidechain:
            self.sidechain_encoder = ProteinSidechainEncoder(
                hidden_size=hidden_size,
                max_heavy_atoms=max_heavy_atoms,
                dropout=dropout
            )

        # Torsion angle encoder
        if use_torsion:
            self.torsion_encoder = TorsionAngleEncoder(
                hidden_size=hidden_size,
                num_chi_angles=num_chi_angles,
                dropout=dropout
            )

        # Feature fusion if using both
        if use_sidechain and use_torsion:
            self.fusion = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size, hidden_size)
            )

        logger.info(
            f"Initialized CombinedProteinEncoder: use_sidechain={use_sidechain}, "
            f"use_torsion={use_torsion}"
        )

    def forward(self, data: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """
        Encode protein with all available features.

        Args:
            data: Dictionary containing protein features

        Returns:
            Dictionary with encoded features
        """
        features = []
        output = {}

        # Encode sidechain if available
        if self.use_sidechain:
            if all(k in data for k in ['pos_heavyatom', 'element_heavyatom', 'mask_heavyatom']):
                sidechain_out = self.sidechain_encoder(
                    pos_heavyatom=data['pos_heavyatom'],
                    element_heavyatom=data['element_heavyatom'],
                    mask_heavyatom=data['mask_heavyatom']
                )
                features.append(sidechain_out['residue_features'])
                output['sidechain_features'] = sidechain_out['residue_features']
                output['atom_features'] = sidechain_out['atom_features']
            else:
                logger.warning("Sidechain encoder enabled but data not available")

        # Encode torsion angles if available
        if self.use_torsion:
            if 'chi_sin' in data and 'phi_sin' in data:
                torsion_features = self.torsion_encoder(
                    chi_sin=data.get('chi_sin'),
                    chi_cos=data.get('chi_cos'),
                    phi_sin=data.get('phi_sin'),
                    phi_cos=data.get('phi_cos'),
                    psi_sin=data.get('psi_sin'),
                    psi_cos=data.get('psi_cos'),
                    chi_mask=data.get('chi_mask')
                )
                features.append(torsion_features)
                output['torsion_features'] = torsion_features
            else:
                logger.warning("Torsion encoder enabled but data not available")

        # Fuse features if both present
        if len(features) == 2:
            combined = torch.cat(features, dim=-1)  # (B, R, 2H)
            output['protein_features'] = self.fusion(combined)  # (B, R, H)
        elif len(features) == 1:
            output['protein_features'] = features[0]
        else:
            raise ValueError("No protein features could be encoded")

        return output


__all__ = [
    'ProteinSidechainEncoder',
    'TorsionAngleEncoder',
    'CombinedProteinEncoder',
]
