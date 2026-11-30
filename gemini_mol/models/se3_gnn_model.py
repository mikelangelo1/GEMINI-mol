"""
Combined model for molecular generation.

This module implements a unified architecture that combines SE3-equivariant transformers
and unified graph neural networks with molecular generation with uncertainty quantification 
and adaptive feature fusion.

Feature pipeline (all levels enabled by default):
- Level 0: Categorical embeddings (protein/ligand learned embeddings)
- Level 2: Functional group features (26 FG types)
- Level 3: FG local coordinate frames (SE3-equivariant)
- Level 4: Scaffold decomposition (Murcko scaffolds + R-groups)
- Level 5: Protein sidechain atoms (15 heavy atoms per residue)
- Level 6: Protein torsion angles (chi1-4, phi, psi)

Data Requirements:
- batch.x: atom types [N]
- batch.lig_flag: protein/ligand distinction [N] (REQUIRED)
- batch.residue_id: atom-to-residue mapping [N_protein] (REQUIRED for protein features)
- structural features from transforms: featurize_protein_complete, add_complete_structure_features

Includes proper diffusion model components:
- Sinusoidal timestep embeddings
- Timestep-conditioned layers
- Noise prediction heads for DDPM training
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np
from .branches.se3_transformer import SE3EfficientTransformer
from .config import ModelConfig
from gemini_mol.models import config


logger = logging.getLogger(__name__)


class SinusoidalPosEmb(nn.Module):
    """
    Sinusoidal positional embedding for timesteps.
    Simple sin/cos encoding without additional projections.
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


def _zeros_like_ref(size, reference_tensor=None, device=None, dtype=None):
    """
    Create zeros tensor with proper dtype for mixed precision compatibility.

    Args:
        size: Tensor size (int or tuple)
        reference_tensor: Tensor to copy device/dtype from
        device: Device override
        dtype: Dtype override

    Returns:
        Zeros tensor with appropriate dtype for autocast context
    """
    if reference_tensor is not None:
        device = device or reference_tensor.device
        dtype = dtype or reference_tensor.dtype
    else:
        device = device or 'cpu'
        dtype = dtype or torch.float32

    return torch.zeros(size, device=device, dtype=dtype)

# Type aliases
Tensor = torch.Tensor
LongTensor = torch.LongTensor
FloatTensor = torch.FloatTensor



class GeminiMol(nn.Module):
    """
    Combined model integrating SE3-equivariant and unified architectures.

    This model combines the strengths of SE3-equivariant transformers and unified
    graph neural networks to provide robust molecular generation capabilities with
    uncertainty quantification and adaptive feature fusion.

    Attributes:
        se3_branch: SE3-equivariant transformer branch
        unified_branch: Unified graph neural network branch
        feature_fusion: Adaptive feature fusion module
        molecule_head: Prediction head for molecular properties
        gradient_scales: Learnable weights for gradient scaling
    """
    
    def __init__(
        self,
        # Core architecture parameters
        hidden_size: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        vector_size: int = 64,
        scalar_dim: int = 128,
        dropout: float = 0.1,
        use_checkpointing: bool = True,
        enable_uncertainty: bool = True,
        enable_consistency_loss: bool = True,
        enable_geometric_features: bool = True,
        enable_attention: bool = True,
        embedding_dim: int = 128,
        num_fg_types: int = 26,
        # protein features (ALL ENABLED BY DEFAULT)
        use_protein_sidechain: bool = True,
        use_protein_torsion: bool = True,
        max_heavy_atoms: int = 15,
        num_chi_angles: int = 4,
        #ligand features (ALL ENABLED BY DEFAULT)
        use_ligand_embeddings: bool = True,
        use_ligand_fg: bool = True,
        use_ligand_fg_frames: bool = True,
        use_ligand_scaffolds: bool = True,
        # Edge configuration
        num_r_gaussian: int = 20,
        edge_cutoff: float = 10.0,
        # Geometry backbone selection
        backbone_type: str = 'se3_transformer',
        egnn_cutoff: float = 3.7,
        num_knn: int = 32,
    ):
        super().__init__()

        # Store configuration (node_input_size and edge_input_size computed automatically)
        self.config = ModelConfig(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            vector_size=vector_size,
            scalar_dim=scalar_dim,
            dropout=dropout,
            use_checkpointing=use_checkpointing,
            enable_uncertainty=enable_uncertainty,
            enable_consistency_loss=enable_consistency_loss,
            enable_geometric_features=enable_geometric_features,
            enable_attention=enable_attention,
            embedding_dim=embedding_dim,
            num_fg_types=num_fg_types,
            use_protein_sidechain=use_protein_sidechain,
            use_protein_torsion=use_protein_torsion,
            max_heavy_atoms=max_heavy_atoms,
            num_chi_angles=num_chi_angles,
            use_ligand_embeddings=use_ligand_embeddings,
            use_ligand_fg=use_ligand_fg,
            use_ligand_fg_frames=use_ligand_fg_frames,
            use_ligand_scaffolds=use_ligand_scaffolds,
            num_r_gaussian=num_r_gaussian,
            edge_cutoff=edge_cutoff,
            backbone_type=backbone_type,
            egnn_cutoff=egnn_cutoff,
            num_knn=num_knn,
        )
        
        # Initialize sub-modules
        self._init_categorical_embeddings()  # NEW: Level 0 embeddings (init first to compute size)
        self._init_protein_encoder()         # NEW: structural protein features
        self._init_ligand_encoder()          # NEW: structural ligand features
        self._init_feature_projection()      # NEW: Project variable-size features to fixed size
        self._init_se3_branch()
        # NOTE: the unified branch + adaptive fusion were removed — they operated on
        # invariant scalar features only and contributed nothing to the equivariant
        # noise prediction (see MODELS_REVIEW.md / ARCHITECTURE_AUDIT.md). The
        # genuinely-equivariant SE3 transformer is now the sole backbone.
        self._init_output_heads()

        # Gradient scaling for progressive training
        self.gradient_scales = nn.Parameter(torch.ones(2))

        # Timestep embedding for diffusion (TargetDiff-style)
        # Simple sinusoidal embedding, then MLP to project to embedding_dim
        self.timestep_sinusoidal = SinusoidalPosEmb(dim=64)
        self.timestep_projection = nn.Sequential(
            nn.Linear(64, self.config.embedding_dim),
            nn.SiLU(),
            nn.Linear(self.config.embedding_dim, self.config.embedding_dim)
        )

        logger.info(f"Initialized GeminiMol with {self._count_parameters():,} parameters")
    
    def _init_se3_branch(self):
        """Initialize the geometry backbone: our message-passing EGNN (backbone_type='egnn')
        or the dense-attention SE3 transformer (default). Both expose the same interface
        (forward -> scalar_features + vector_features) and a `.rbf` used by the bond head."""
        backbone = getattr(self.config, 'backbone_type', 'se3_transformer')
        if backbone == 'egnn':
            from .branches.egnn_backbone import EGNNBackbone
            self.se3_branch = EGNNBackbone(
                input_size=self.config.node_input_size,
                hidden_size=self.config.hidden_size,
                num_layers=self.config.num_layers,
                num_rbf=self.config.num_r_gaussian,      # consistent with bond_head
                cutoff=getattr(self.config, 'egnn_cutoff', 3.7),  # LOCAL graph (normalised frame)
                knn=getattr(self.config, 'num_knn', 32),
                enable_geometric=self.config.enable_geometric_features,
            )
        else:
            self.se3_branch = SE3EfficientTransformer(
                hidden_size=self.config.hidden_size,
                num_layers=self.config.num_layers,
                num_heads=self.config.num_heads,
                enable_geometric=self.config.enable_geometric_features,
                node_input_size=self.config.node_input_size,
                num_rbf=self.config.num_r_gaussian,   # keep RBF size consistent with bond_head
                cutoff=self.config.edge_cutoff,       # RBF/envelope span (10A) — was defaulting to 5A
                knn=getattr(self.config, 'num_knn', 32),  # KNN graph (TargetDiff-style), was radius cutoff
                dropout=self.config.dropout,          # enables MC-dropout epistemic uncertainty
            )
    
    def _compute_enriched_feature_size(self, include_timestep: bool = True) -> int:
        """
        Compute the total size of enriched features after encoding + timestep.

        Args:
            include_timestep: Whether to include timestep embedding dimension

        Returns:
            Total feature dimension
        """
        # Base features
        if self.config.use_ligand_embeddings:
            size = self.config.embedding_dim
        else:
            size = self.config.node_input_size

        # Add timestep embedding (always concatenated during training)
        if include_timestep:
            size += self.config.embedding_dim

        # Add protein structural features if enabled
        if self.config.use_protein_sidechain or self.config.use_protein_torsion:
            size += self.config.hidden_size

        # Add ligand structural features if enabled
        if self.config.use_ligand_fg or self.config.use_ligand_fg_frames or self.config.use_ligand_scaffolds:
            size += self.config.hidden_size

        return size

    def _init_feature_projection(self):
        """
        Initialize feature projection layer.

        Projects variable-size enriched features to fixed node_input_size
        expected by SE3 and Unified branches.
        """
        enriched_size = self._compute_enriched_feature_size()

        if enriched_size != self.config.node_input_size:
            self.feature_projection = nn.Sequential(
                nn.Linear(enriched_size, self.config.node_input_size),
                nn.LayerNorm(self.config.node_input_size),
                nn.ReLU(),
                nn.Dropout(self.config.dropout)
            )
            logger.info(
                f"Initialized feature projection: {enriched_size} → {self.config.node_input_size}"
            )
        else:
            self.feature_projection = None
            logger.info("No feature projection needed (sizes match)")

    def _init_categorical_embeddings(self):
        """Initialize categorical embeddings (Level 0 - REQUIRED in new system)."""
        from .categorical_embeddings import ProteinLigandEmbedding

        # Use ProteinLigandEmbedding for combined protein-ligand complexes
        # This handles both ligand atoms (FG types or atom types) and protein AA types
        self.categorical_embedding = ProteinLigandEmbedding(
            num_ligand_types=self.config.num_fg_types,  # 26 FG types
            num_protein_types=21,  # 20 AA + unknown
            ligand_embedding_dim=self.config.embedding_dim,
            protein_embedding_dim=self.config.embedding_dim,
            use_separate_embeddings=True
        )
        # Continuous ligand-type projection for de-novo TYPE DIFFUSION. At
        # training/generation the ligand atom type is a noisy continuous one-hot
        # over the 13 add_aromatic classes (so aromatic atoms can be generated);
        # it is projected to the embedding space instead of looked up. Protein
        # atoms keep their known discrete amino-acid embedding.
        self.ligand_type_proj = nn.Linear(self.NUM_ATOM_TYPES, self.config.embedding_dim)

        logger.info(
            f"Initialized categorical embeddings: "
            f"{self.config.num_fg_types} ligand types + 21 protein types "
            f"→ {self.config.embedding_dim}D"
        )

    def _init_protein_encoder(self):
        """Initialize the protein feature encoder (required)."""
        from .protein_encoder import CombinedProteinEncoder

        self.protein_encoder = CombinedProteinEncoder(
            hidden_size=self.config.hidden_size,
            use_sidechain=self.config.use_protein_sidechain,
            use_torsion=self.config.use_protein_torsion,
            max_heavy_atoms=self.config.max_heavy_atoms,
            num_chi_angles=self.config.num_chi_angles,
            dropout=self.config.dropout
        )
        logger.info(
            f"Initialized protein encoder: "
            f"sidechain={self.config.use_protein_sidechain}, "
            f"torsion={self.config.use_protein_torsion}"
        )

    def _init_ligand_encoder(self):
        """Initialize the ligand feature encoder (required)."""
        from .ligand_encoder import CombinedLigandEncoder

        self.ligand_encoder = CombinedLigandEncoder(
            hidden_size=self.config.hidden_size,
            use_fg=self.config.use_ligand_fg,
            use_fg_frames=self.config.use_ligand_fg_frames,
            use_scaffolds=self.config.use_ligand_scaffolds,
            num_fg_types=self.config.num_fg_types,
            dropout=self.config.dropout
        )
        logger.info(
            f"Initialized ligand encoder: "
            f"fg={self.config.use_ligand_fg}, "
            f"frames={self.config.use_ligand_fg_frames}, "
            f"scaffolds={self.config.use_ligand_scaffolds}"
        )

    # Diffusion output dimensions (de-novo joint generation).
    # Atom types use the 'add_aromatic' encoding (13 element+aromaticity classes,
    # e.g. aromatic-C, aromatic-N, ...). Element-only (8) cannot represent aromatic
    # atoms, so the model could never generate aromatic rings/bonds — the cause of
    # the previous non-aromatic / invalid compounds. Sourced from the canonical map.
    from ..data.constants import MAP_ATOM_TYPE_AROMATIC_TO_INDEX as _AROM_MAP
    NUM_ATOM_TYPES = len(_AROM_MAP)   # 13 (add_aromatic)
    NUM_BOND_TYPES = 5                # none, single, double, triple, aromatic

    def _init_output_heads(self):
        """Initialize prediction heads.

        For joint type+coordinate+bond diffusion:
          * coordinate noise  — the SE3 transformer's equivariant vector output
          * atom-type noise   — invariant per-atom logits (type_head, below)
          * bond type         — invariant pairwise logits (bond_head, below)
        Plus the aleatoric sigma head and a small molecular-property head.
        """
        h = self.config.hidden_size
        # Per-molecule property head (kept for evaluator compatibility)
        self.molecule_head = nn.Sequential(
            nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h // 2, 1)
        )
        # Atom-type head (invariant): per-atom CLEAN-type logits over element classes.
        # Trained as the x0-predictor of a categorical (multinomial) diffusion process
        # — see self.catdiff — not as a Gaussian noise regressor.
        # Leading LayerNorm: the SE3 scalar residual stream drifts in scale/variance over
        # training (residual accumulation + structural covariate shift when the receptive
        # field widens). Every backbone consumer reads s through a LayerNorm; the type head
        # historically read it raw → logits track the drift → categorical VLB saturates/
        # explodes under wide-radius graphs. Normalising the head input bounds the logits.
        self.type_head = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, self.NUM_ATOM_TYPES)
        )
        # Categorical diffusion schedule for the atom-type stream (own cosine schedule,
        # independent of the coordinate DDPM schedule). The trainer/generator use it to
        # diffuse / denoise types; held on the model so the sampler can reach it.
        from ..core.categorical_diffusion import CategoricalDiffusion
        self.catdiff = CategoricalDiffusion(
            num_timesteps=getattr(self.config, 'num_timesteps', 1000),
            num_classes=self.NUM_ATOM_TYPES,
        )
        # Bond-type head (invariant): pairwise logits, computed via bond_logits()
        self.bond_head = nn.Sequential(
            nn.Linear(2 * h + self.config.num_r_gaussian, h), nn.SiLU(),
            nn.Linear(h, self.NUM_BOND_TYPES)
        )

        # Initialize molecule head weights
        for module in self.molecule_head:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.1)
                nn.init.uniform_(module.bias, -0.1, 0.1)
    
        # Initialize aleatoric uncertainty head if enabled
        if self.config.enable_uncertainty:
            self.aleatoric_head = nn.Sequential(
                nn.Linear(self.config.hidden_size, self.config.hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(self.config.hidden_size // 2, 1),
                nn.Softplus()  # Ensure positive sigma
            )
            
            # Initialize aleatoric head weights
            for module in self.aleatoric_head:
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, mean=0.0, std=0.01)  # Smaller std for uncertainty
                    nn.init.constant_(module.bias, 0.0)

    def forward(self, batch, timesteps: Optional[Tensor] = None) -> Dict[str, Tensor]:
        """
        Forward pass through the combined model with structural features.

        Args:
            batch: Input batch containing molecular data (PyTorch Geometric batch)
            timesteps: Per-atom timesteps [num_atoms] for diffusion training (optional)

        Returns:
            Dictionary containing model outputs, intermediate features, and losses
        """
        # Validate input
        self._validate_batch(batch)

        # Prepare invariant node features (categorical embeddings + encoders +
        # timestep), temporarily writing them to batch.x for the backbone.
        original_x = batch.x if hasattr(batch, 'x') else None
        enriched_features = self._prepare_node_features(batch, timesteps)
        if enriched_features is not None:
            batch.x = enriched_features

        # Single equivariant backbone: SE3 transformer -> invariant scalars + equivariant vectors
        if hasattr(batch, 'batch') and batch.batch is not None:
            from torch_geometric.utils import to_dense_batch
            dense_x, mask = to_dense_batch(batch.x, batch.batch)
            if hasattr(batch, 'pos') and batch.pos is not None:
                dense_pos, _ = to_dense_batch(batch.pos, batch.batch)
            else:
                dense_pos = None
            # Conditioning dropout (classifier-free guidance): batch.cond_drop[N] marks
            # nodes (the protein pocket of unconditional graphs) that must be hidden
            # from attention so the model learns p(ligand) without the pocket.
            keep = None
            if getattr(batch, 'cond_drop', None) is not None:
                vis, _ = to_dense_batch((~batch.cond_drop.bool()).float().unsqueeze(-1), batch.batch)
                keep = vis.squeeze(-1) > 0.5
            # Iterative coord refinement: only LIGAND atoms move; protein is fixed context.
            movable = None
            if getattr(batch, 'lig_flag', None) is not None:
                ld, _ = to_dense_batch(batch.lig_flag.float().unsqueeze(-1), batch.batch)
                movable = ld.squeeze(-1) > 0.5
            se3_dense = self.se3_branch(dense_x, dense_pos, mask=mask, keep=keep, movable=movable)
            scalar = se3_dense['scalar_features'][mask]    # [N, H] invariant
            vector = se3_dense['vector_features'][mask]     # [N, 3] equivariant
            batch_idx = batch.batch
        else:
            se3_outputs = self._forward_se3_branch(batch)
            scalar = se3_outputs['scalar_features']
            vector = se3_outputs['vector_features']
            batch_idx = None

        # Heads (all operate on the invariant scalar features, except coord noise
        # which IS the equivariant vector):
        type_logits = self.type_head(scalar)               # [N, K] clean-type logits (categorical diffusion)
        sigma_output = (self.aleatoric_head(scalar)
                        if self.config.enable_uncertainty and hasattr(self, 'aleatoric_head')
                        else None)

        # Per-molecule property head (pooled invariant features)
        if batch_idx is not None:
            G = int(batch_idx.max().item()) + 1
            pooled = torch.zeros(G, scalar.size(1), device=scalar.device, dtype=scalar.dtype)
            count = torch.zeros(G, 1, device=scalar.device, dtype=scalar.dtype)
            pooled.index_add_(0, batch_idx, scalar)
            count.index_add_(0, batch_idx, torch.ones(scalar.size(0), 1,
                                                      device=scalar.device, dtype=scalar.dtype))
            pooled = pooled / (count + 1e-8)
        else:
            pooled = scalar.mean(dim=0, keepdim=True)
        prediction = self.molecule_head(pooled)

        # Restore original batch.x
        if original_x is not None:
            batch.x = original_x

        final_outputs = {
            'prediction': prediction,
            'se3_features': scalar,
            'se3_vector_features': vector,   # equivariant coordinate-noise prediction
            'fused_features': scalar,        # alias: no fusion branch — features ARE the se3 scalars
            'type_logits': type_logits,      # clean atom-type logits (categorical diffusion)
        }
        if sigma_output is not None:
            final_outputs['sigma'] = sigma_output

        return final_outputs

    def bond_logits(self, scalar_lig: Tensor, coords_lig: Tensor) -> Tensor:
        """Pairwise bond-type logits over ligand atoms (single graph).

        Args: scalar_lig [M, H] invariant features; coords_lig [M, 3].
        Returns: [M, M, NUM_BOND_TYPES] symmetric, rotation-invariant logits.
        """
        M, H = scalar_lig.shape
        si = scalar_lig.unsqueeze(1).expand(M, M, H)
        sj = scalar_lig.unsqueeze(0).expand(M, M, H)
        dist = torch.cdist(coords_lig, coords_lig).unsqueeze(-1)   # [M,M,1] invariant
        rbf = self.se3_branch.rbf(dist)                            # reuse backbone RBF
        pair = torch.cat([si + sj, (si - sj).abs(), rbf], dim=-1)  # symmetric in i,j
        logits = self.bond_head(pair)
        return 0.5 * (logits + logits.transpose(0, 1))            # enforce symmetry

    def _forward_se3_branch(self, batch) -> Dict[str, Tensor]:
        """Forward pass through SE3 branch."""
        
        # Extract node features and positions for SE3 processing
        if hasattr(batch, 'x') and batch.x is not None:
            node_features = batch.x
            # Convert to float if needed (handles integer atom types)
            if node_features.dtype != torch.float32:
                if node_features.dim() == 1:
                    # One-hot encode integer node types
                    num_nodes = node_features.size(0)
                    # Get reference dtype from batch.pos for mixed precision
                    ref_dtype = batch.pos.dtype if hasattr(batch, 'pos') and batch.pos is not None else torch.float32
                    one_hot = _zeros_like_ref((num_nodes, self.config.node_input_size),
                                             device=node_features.device, dtype=ref_dtype)
                    one_hot.scatter_(1, node_features.long().unsqueeze(1), 1.0)
                    node_features = one_hot
                else:
                    node_features = node_features.float()
        else:
            # For Data objects, use num_nodes instead of num_graphs
            if hasattr(batch, 'num_nodes'):
                num_nodes = batch.num_nodes
            else:
                # Fallback: count nodes from positions
                if hasattr(batch, 'pos') and batch.pos is not None:
                    num_nodes = batch.pos.size(0)
                else:
                    num_nodes = 100  # Default fallback
            
            # Get device from positions or use the same device as the model
            if hasattr(batch, 'pos') and batch.pos is not None:
                device = batch.pos.device
            else:
                # Use the same device as the model parameters
                device = next(self.parameters()).device
            # Create meaningful node features instead of random
            if hasattr(batch, 'pos') and batch.pos is not None:
                # Use position coordinates as initial features
                pos_features = batch.pos
                if pos_features.size(1) < self.config.node_input_size:
                    # Pad with zeros if needed - match dtype
                    padding = _zeros_like_ref((num_nodes, self.config.node_input_size - pos_features.size(1)),
                                            reference_tensor=pos_features)
                    node_features = torch.cat([pos_features, padding], dim=1)
                else:
                    # Truncate if too large
                    node_features = pos_features[:, :self.config.node_input_size]
            else:
                # Fallback to zeros instead of random - match dtype
                ref_dtype = batch.pos.dtype if hasattr(batch, 'pos') and batch.pos is not None else torch.float32
                node_features = _zeros_like_ref((num_nodes, self.config.node_input_size),
                                              device=device, dtype=ref_dtype)
        
        # Extract positions if available
        positions = None
        if hasattr(batch, 'pos') and batch.pos is not None:
            positions = batch.pos
        elif hasattr(batch, 'protein_pos') and batch.protein_pos is not None:
            positions = batch.protein_pos
        elif hasattr(batch, 'ligand_pos') and batch.ligand_pos is not None:
            positions = batch.ligand_pos
        else:
            # Create dummy positions if none available - use zeros, not random
            if hasattr(batch, 'x') and batch.x is not None:
                num_nodes = batch.x.size(0)
                device = batch.x.device
            else:
                num_nodes = 100
                device = next(self.parameters()).device
            # Use zeros instead of random - random positions break SE3 equivariance learning
            # Match dtype for mixed precision
            ref_dtype = node_features.dtype if node_features is not None else torch.float32
            positions = _zeros_like_ref((num_nodes, 3), device=device, dtype=ref_dtype)
            logger.warning("No position data found in batch, using zero positions")
        
        # Extract edge index if available
        edge_index = None
        if hasattr(batch, 'edge_index'):
            edge_index = batch.edge_index
        
        # Reshape for transformer if needed (SE3 expects [batch_size, seq_len, features])
        if len(node_features.shape) == 2:
            node_features = node_features.unsqueeze(0)  # Add batch dimension: [1, num_nodes, features]
            if positions is not None and len(positions.shape) == 2:
                positions = positions.unsqueeze(0)  # Add batch dimension: [1, num_nodes, 3]
        
        # Apply SE3 transformer
        # Note: checkpoint doesn't work well with dict returns, so we disable it for SE3
        # The unified branch already uses checkpointing, so memory savings are still achieved
        # Now supporting batch processing directly if batch is provided
        if hasattr(batch, 'batch') and batch.batch is not None:
             # Already handled in main loop via dense batch, this is fallback for single graph/mixed usage
             pass
        
        # NOTE: This method is now primarily used for single graph cases.
        # Batched cases are handled inline in forward() for efficiency
        
        se3_outputs = self.se3_branch(node_features, positions, edge_index)
        
        # Remove batch dimension if it was added
        if 'scalar_features' in se3_outputs and len(se3_outputs['scalar_features'].shape) == 3:
            se3_outputs['scalar_features'] = se3_outputs['scalar_features'].squeeze(0)  # [num_nodes, features]
        if 'vector_features' in se3_outputs and len(se3_outputs['vector_features'].shape) == 3:
            se3_outputs['vector_features'] = se3_outputs['vector_features'].squeeze(0)  # [num_nodes, features]
        
        return se3_outputs
    
    def _combine_graph_outputs(self, se3_outputs_list: List[Dict[str, Tensor]]) -> Dict[str, Tensor]:
        """Combine SE3 outputs from multiple graphs in a batch."""
        if not se3_outputs_list:
            raise ValueError("Empty SE3 outputs list")
        
        # Concatenate scalar features from all graphs
        scalar_features = torch.cat([output['scalar_features'] for output in se3_outputs_list], dim=0)
        
        # Concatenate vector features from all graphs
        vector_features = torch.cat([output['vector_features'] for output in se3_outputs_list], dim=0)
        
        return {
            'scalar_features': scalar_features,
            'vector_features': vector_features
        }
    
    def _has_protein_sidechain_and_torsion_features(self, batch) -> bool:
        """Check if batch contains protein features."""
        if self.config.use_protein_sidechain:
            if not all(hasattr(batch, k) for k in ['pos_heavyatom', 'element_heavyatom', 'mask_heavyatom']):
                return False
        if self.config.use_protein_torsion:
            if not all(hasattr(batch, k) for k in ['chi_sin', 'phi_sin']):
                return False
        return True

    def _has_ligand_fg_and_scaffold_features(self, batch) -> bool:
        """Check if batch contains ligand features."""
        if self.config.use_ligand_fg and not hasattr(batch, 'fg_types'):
            return False
        if self.config.use_ligand_fg_frames and not hasattr(batch, 'fg_local_pos'):
            return False
        if self.config.use_ligand_scaffolds and not hasattr(batch, 'is_scaffold'):
            return False
        return True

    def _extract_protein_features(self, batch) -> Dict[str, Tensor]:
        """Extract protein structural features from batch."""
        protein_data = {}

        if self.config.use_protein_sidechain:
            protein_data['pos_heavyatom'] = batch.pos_heavyatom
            protein_data['element_heavyatom'] = batch.element_heavyatom
            protein_data['mask_heavyatom'] = batch.mask_heavyatom

        if self.config.use_protein_torsion:
            protein_data['chi_sin'] = batch.chi_sin
            protein_data['chi_cos'] = batch.chi_cos
            protein_data['phi_sin'] = batch.phi_sin
            protein_data['phi_cos'] = batch.phi_cos
            protein_data['psi_sin'] = batch.psi_sin
            protein_data['psi_cos'] = batch.psi_cos
            if hasattr(batch, 'chi_mask'):
                protein_data['chi_mask'] = batch.chi_mask

        return protein_data

    def _extract_ligand_features(self, batch) -> Dict[str, Tensor]:
        """Extract ligand structural features from batch."""
        ligand_data = {}

        if self.config.use_ligand_fg and hasattr(batch, 'fg_types'):
            ligand_data['fg_types'] = batch.fg_types
            if hasattr(batch, 'fg_mask'):
                ligand_data['fg_mask'] = batch.fg_mask

        if self.config.use_ligand_fg_frames:
            if hasattr(batch, 'fg_rotation_vectors'):
                ligand_data['fg_rotation_vectors'] = batch.fg_rotation_vectors
            if hasattr(batch, 'fg_local_pos'):
                ligand_data['fg_local_pos'] = batch.fg_local_pos

        if self.config.use_ligand_scaffolds and hasattr(batch, 'is_scaffold'):
            ligand_data['is_scaffold'] = batch.is_scaffold
            if hasattr(batch, 'rgroup_id'):
                ligand_data['rgroup_id'] = batch.rgroup_id

        return ligand_data

    def _residue_to_atom(self, residue_features: Tensor, batch) -> Tensor:
        """
        Map residue-level protein features to atom-level.

        Args:
            residue_features: [R, H] - per-residue features
            batch: PyG batch with residue_id mapping

        Returns:
            atom_features: [N, H] - per-atom features
        """
        device = residue_features.device
        num_total_atoms = batch.x.size(0) if hasattr(batch, 'x') else 0

        if num_total_atoms == 0:
            return _zeros_like_ref((0, residue_features.size(-1)), reference_tensor=residue_features)

        # Check if we have residue_id mapping
        if hasattr(batch, 'residue_id'):
            # Use residue_id to map features
            # residue_id: [N_protein] - which residue each protein atom belongs to
            residue_id = batch.residue_id
            atom_features = residue_features[residue_id]  # [N_protein, H]

            # Pad with zeros for ligand atoms
            num_protein_atoms = residue_id.size(0)
            if num_protein_atoms < num_total_atoms:
                # Match dtype with residue_features for mixed precision
                ligand_zeros = torch.zeros(
                    num_total_atoms - num_protein_atoms,
                    residue_features.size(-1),
                    device=device,
                    dtype=residue_features.dtype
                )
                atom_features = torch.cat([atom_features, ligand_zeros], dim=0)
        else:
            # Fallback: broadcast mean residue features to all atoms
            logger.warning("No residue_id mapping found - using mean residue features")
            mean_features = residue_features.mean(dim=0, keepdim=True)  # [1, H]
            atom_features = mean_features.expand(num_total_atoms, -1)

        return atom_features

    def _ligand_to_atom(self, ligand_features: Tensor, batch) -> Tensor:
        """
        Map ligand-level features to atom-level.

        Args:
            ligand_features: [L, H] - per-ligand-atom features
            batch: PyG batch

        Returns:
            atom_features: [N, H] - per-atom features (zero for protein atoms)
        """
        device = ligand_features.device
        num_total_atoms = batch.x.size(0) if hasattr(batch, 'x') else 0
        num_ligand_atoms = ligand_features.size(0)

        if num_total_atoms == 0:
            return _zeros_like_ref((0, ligand_features.size(-1)), reference_tensor=ligand_features)

        # Protein atoms get zeros, ligand atoms get their features
        num_protein_atoms = num_total_atoms - num_ligand_atoms

        if num_protein_atoms > 0:
            protein_zeros = _zeros_like_ref((num_protein_atoms, ligand_features.size(-1)), reference_tensor=ligand_features)
            atom_features = torch.cat([protein_zeros, ligand_features], dim=0)
        else:
            atom_features = ligand_features

        return atom_features

    def _build_edge_types(self, edge_index: Tensor, lig_flag: Tensor) -> Tensor:
        """
        Build edge type features based on protein-ligand interactions.

        Creates 4 edge types:
        - 0: ligand-ligand edges
        - 1: ligand-protein edges
        - 2: protein-ligand edges
        - 3: protein-protein edges

        Args:
            edge_index: (2, num_edges) edge connectivity
            lig_flag: (num_nodes,) boolean flag (True=ligand, False=protein)

        Returns:
            edge_type: (num_edges, 4) one-hot edge type features
        """
        src, dst = edge_index
        edge_type = torch.zeros(edge_index.size(1), dtype=torch.long, device=edge_index.device)

        n_src = lig_flag[src]
        n_dst = lig_flag[dst]

        # 4 edge types based on source and destination
        edge_type[n_src & n_dst] = 0      # ligand-ligand
        edge_type[n_src & ~n_dst] = 1     # ligand-protein
        edge_type[~n_src & n_dst] = 2     # protein-ligand
        edge_type[~n_src & ~n_dst] = 3    # protein-protein

        return F.one_hot(edge_type, num_classes=4).float()

    def _build_distance_embeddings(self, positions: Tensor, edge_index: Tensor) -> Tensor:
        """
        Build Gaussian RBF distance embeddings.

        Args:
            positions: (num_nodes, 3) 3D coordinates
            edge_index: (2, num_edges) edge connectivity

        Returns:
            distance_emb: (num_edges, num_r_gaussian) distance features
        """
        src, dst = edge_index
        dist = torch.norm(positions[dst] - positions[src], p=2, dim=-1, keepdim=True)

        # Gaussian RBF with centers uniformly distributed
        centers = torch.linspace(
            0, self.config.edge_cutoff, self.config.num_r_gaussian, device=dist.device
        )
        gamma = 1.0 / (self.config.edge_cutoff / self.config.num_r_gaussian)
        dist_emb = torch.exp(-gamma * (dist - centers.view(1, -1))**2)

        return dist_emb

    def _prepare_node_features(self, batch, timesteps: Optional[Tensor] = None) -> Tensor:
        """
        Prepare enriched node features with all components including timestep.

        This is the REQUIRED feature pipeline. All features are expected.

        Steps:
        1. Apply categorical embeddings to atom types (REQUIRED)
        2. Inject timestep embedding (for diffusion training)
        3. Extract and encode protein features (REQUIRED)
        4. Extract and encode ligand features (REQUIRED)
        5. Concatenate all features into unified representation
        6. Project to fixed size for branches
        7. Return enriched features
        """
        # 1. Categorical embeddings (Level 0 - REQUIRED)
        atom_types = batch.x if hasattr(batch, 'x') else None
        lig_flag = batch.lig_flag if hasattr(batch, 'lig_flag') else None

        if atom_types is None:
            raise ValueError("batch.x (atom types) is required")
        if lig_flag is None:
            raise ValueError("batch.lig_flag is required. Ensure the data pipeline includes pyg_converter.")

        # Apply categorical embeddings.
        # De-novo TYPE DIFFUSION: if a continuous ligand atom-type tensor is
        # provided (batch.ligand_type_t, [N, NUM_ATOM_TYPES] noisy one-hot), use the
        # learned projection for ligand atoms while protein atoms keep their
        # discrete amino-acid embedding. Otherwise fall back to discrete lookup.
        base_features = self.categorical_embedding(atom_types, lig_flag)
        ligand_type_t = getattr(batch, 'ligand_type_t', None)
        if ligand_type_t is not None:
            lig_cont = self.ligand_type_proj(ligand_type_t.to(base_features.dtype))
            base_features = torch.where(
                lig_flag.bool().unsqueeze(-1), lig_cont, base_features
            )

        # 2. Inject timestep embedding (TargetDiff-style: CONCATENATE at input)
        # Critical: Must concatenate, not add, to preserve timestep signal through normalization
        if timesteps is not None:
            time_sinusoidal = self.timestep_sinusoidal(timesteps)  # [num_atoms, 64]
            time_emb = self.timestep_projection(time_sinusoidal)    # [num_atoms, embedding_dim]
            base_features = torch.cat([base_features, time_emb], dim=-1)  # [num_atoms, 2*embedding_dim]

        features_list = [base_features]

        num_atoms = base_features.size(0)

        # 2. Protein features (Levels 5-6)
        if self.config.use_protein_sidechain or self.config.use_protein_torsion:
            if not self._has_protein_sidechain_and_torsion_features(batch):
                if not hasattr(self, '_warned_protein_missing'):
                    logger.warning(
                        "Protein features enabled but data missing sidechain or torsion. "
                        "Padding with zeros. Add featurize_protein_complete transform to fix."
                    )
                    self._warned_protein_missing = True
                features_list.append(torch.zeros(num_atoms, self.config.hidden_size, device=base_features.device))
            else:
                protein_data = self._extract_protein_features(batch)
                protein_encoded = self.protein_encoder(protein_data)
                protein_features = protein_encoded['protein_features']

                # Map residue-level to atom-level
                protein_atom_features = self._residue_to_atom(protein_features, batch)
                features_list.append(protein_atom_features)

        # 3. Ligand features (Levels 2-4)
        if self.config.use_ligand_fg or self.config.use_ligand_fg_frames or self.config.use_ligand_scaffolds:
            if not self._has_ligand_fg_and_scaffold_features(batch):
                if not hasattr(self, '_warned_ligand_missing'):
                    # This is EXPECTED during generation (ligand doesn't exist yet)
                    # Only warn during training if features are actually missing
                    if self.training:
                        logger.warning(
                            "Ligand features enabled but data missing during training. "
                            "Add add_complete_structure_features transform to training pipeline."
                        )
                    else:
                        logger.debug(
                            "Ligand features not present (expected during generation). "
                            "Using zero padding for FG/scaffold features."
                        )
                    self._warned_ligand_missing = True
                features_list.append(torch.zeros(num_atoms, self.config.hidden_size, device=base_features.device))
            else:
                ligand_data = self._extract_ligand_features(batch)
                ligand_encoded = self.ligand_encoder(ligand_data)

                if 'ligand_features' in ligand_encoded:
                    ligand_features = ligand_encoded['ligand_features']
                    ligand_atom_features = self._ligand_to_atom(ligand_features, batch)
                    features_list.append(ligand_atom_features)

        # 4. Concatenate all features
        if len(features_list) > 1:
            enriched_features = torch.cat(features_list, dim=-1)
        else:
            enriched_features = features_list[0]

        # 5. Project to fixed size
        if self.feature_projection is not None:
            enriched_features = self.feature_projection(enriched_features)

        return enriched_features

    def _validate_batch(self, batch):
        """Validate input batch."""
        if batch is None:
            raise ValueError("Input batch cannot be None")
    
    def _count_parameters(self) -> int:
        """Count total number of parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    @property
    def device(self) -> torch.device:
        """Get the device of the model."""
        return next(self.parameters()).device
    
    def get_model_info(self) -> Dict[str, any]:
        """Get model information."""
        return {
            'total_parameters': self._count_parameters(),
            'config': self.config.__dict__,
            'device': str(self.device)
        }


def create_combined_model(config: ModelConfig) -> GeminiMol:
    """
    Factory function to create an enhanced combined model.
    
    Args:
        config: Model configuration
        
    Returns:
        Configured enhanced combined model
    """
    # Filter out computed fields that aren't GeminiMol __init__ parameters
    kwargs = {k: v for k, v in config.__dict__.items()
              if k not in ('node_input_size', 'edge_input_size')}
    return GeminiMol(**kwargs)