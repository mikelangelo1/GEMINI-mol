import torch
import torch.nn as nn
from torch import Tensor

class AdaptiveFeatureFusion(nn.Module):
    """Adaptive feature fusion module with multiple fusion strategies."""
    
    def __init__(self, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Learnable fusion weights
        self.fusion_weights = nn.Parameter(torch.ones(4))  # se3, unified, cross, gated
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 4),
            nn.Softmax(dim=-1)
        )
        
        # Cross-attention mechanism
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Gating mechanism
        self.se3_gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Sigmoid()
        )
        
        self.unified_gate = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Sigmoid()
        )
        
        # Feature transformation
        self.se3_transform = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )
        
        self.unified_transform = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size)
        )
        
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(self, se3_features: Tensor, unified_features: Tensor) -> Tensor:
        """Fuse SE3 and unified features with multiple strategies."""
        # Ensure same dtype for mixed precision compatibility
        # Both features must have the same dtype before any operations
        if se3_features.dtype != unified_features.dtype:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[FUSION DTYPE MISMATCH] se3={se3_features.dtype}, unified={unified_features.dtype}")
            # Convert both to lower precision if either is FP16 (autocast behavior)
            target_dtype = torch.float16 if (se3_features.dtype == torch.float16 or unified_features.dtype == torch.float16) else torch.float32
            se3_features = se3_features.to(dtype=target_dtype)
            unified_features = unified_features.to(dtype=target_dtype)
            logger.error(f"[FUSION AFTER CONVERT] se3={se3_features.dtype}, unified={unified_features.dtype}")

        # Ensure same shape for processing
        if se3_features.shape != unified_features.shape:
            if len(se3_features.shape) == 2 and len(unified_features.shape) == 3:
                se3_features = se3_features.unsqueeze(0)
            elif len(se3_features.shape) == 3 and len(unified_features.shape) == 2:
                unified_features = unified_features.unsqueeze(0)

        # 1. Simple weighted fusion
        try:
            combined = torch.cat([se3_features, unified_features], dim=-1)
        except RuntimeError as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[FUSION CAT ERROR] se3={se3_features.dtype}/{se3_features.shape}, unified={unified_features.dtype}/{unified_features.shape}")
            raise
        weights = self.fusion_gate(combined)
        
        # Ensure weights have the right shape for broadcasting
        if len(weights.shape) == 2:
            weights = weights.unsqueeze(1)
        
        simple_fused = (
            weights[:, :, 0:1] * se3_features +
            weights[:, :, 1:2] * unified_features
        )
        
        # 2. Cross-attention fusion
        cross_attended, _ = self.cross_attention(
            se3_features, unified_features, unified_features
        )
        
        # 3. Gated fusion
        se3_gate = self.se3_gate(combined)
        unified_gate = self.unified_gate(combined)
        
        gated_fused = (
            se3_gate * self.se3_transform(se3_features) +
            unified_gate * self.unified_transform(unified_features)
        )
        
        # 4. Residual fusion
        residual_fused = se3_features + unified_features
        
        # Combine all fusion strategies
        all_fused = torch.cat([
            simple_fused,
            cross_attended,
            gated_fused,
            residual_fused
        ], dim=-1)
        
        # Project to final output
        fused_features = self.output_projection(all_fused)
        fused_features = self.layer_norm(fused_features)
        
        return self.dropout(fused_features)
