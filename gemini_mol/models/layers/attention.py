import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

Tensor = torch.Tensor
LongTensor = torch.LongTensor
FloatTensor = torch.FloatTensor


class SE3AttentionLayer(nn.Module):
    """SE3-equivariant attention layer with geometric awareness."""
    
    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # Query, Key, Value projections
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        
        # Output projection
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        
        # Geometric attention weights
        self.geometric_attention = nn.Sequential(
            nn.Linear(1, hidden_size // 4),
            nn.ReLU(),
            nn.Linear(hidden_size // 4, num_heads),
            nn.Softmax(dim=-1)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(self, x: Tensor, positions: Optional[Tensor], mask: Optional[Tensor] = None) -> Tensor:
        """Forward pass with geometric attention bias and Flash Attention."""
        batch_size, seq_len, _ = x.shape
        
        # Project to Q, K, V
        # SDPA expects: [batch, num_heads, seq_len, head_dim]
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Prepare attention mask
        attn_mask = None
        if mask is not None:
            # Create mask for valid positions [batch, 1, 1, seq_len] -> broadcast to [batch, heads, seq, seq]
            # 1.0 for valid, 0.0 for invalid
            # Mask to exclude padded tokens from attending or being attended to
            # Shape: [batch, seq]
            
            # Create boolean mask: True = ignore (pad), False = keep
            # SDPA attn_mask can be boolean (True = masking out) or float (add to scores)
            # PyTorch SDPA boolean mask semantic: True indicates values that participate in attention (opposite of transformer mask)
            # wait, PyTorch docs say: "If a boolean mask is provided, a value of True indicates that the element *should* take part in attention."
            # So we pass mask directly (1=keep, 0=ignore) as boolean
            attn_mask = mask.bool().unsqueeze(1).unsqueeze(1) # [batch, 1, 1, seq]
            attn_mask = attn_mask.expand(-1, self.num_heads, seq_len, -1) # [batch, heads, seq, seq]
            
            # However, we also have geometric bias to ADD.
            # SDPA supports adding a float mask.
            # So we should convert boolean mask to float additive mask (0 for keep, -inf for mask)
            mask_float = torch.zeros_like(attn_mask, dtype=q.dtype)
            mask_float.masked_fill_(~attn_mask, float('-inf'))
            attn_mask = mask_float

        # Compute geometric bias if positions are provided
        if positions is not None:
            try:
                # Compute pairwise distances
                if len(positions.shape) == 2:
                    positions = positions.unsqueeze(0)  # Add batch dimension
                
                # Compute distances between all pairs
                diff = positions.unsqueeze(2) - positions.unsqueeze(1)  # [batch, seq, seq, 3]
                distances = torch.norm(diff, dim=-1)  # [batch, seq, seq]
                
                # Normalize distances
                distances = distances / (distances.max() + 1e-8)
                
                # Simple geometric bias (scalar per position pair)
                distance_bias = distances.unsqueeze(1)  # [batch, 1, seq, seq]
                distance_bias = distance_bias.expand(-1, self.num_heads, -1, -1)  # [batch, num_heads, seq, seq]
                
                # Add to attn_mask
                if attn_mask is None:
                    attn_mask = distance_bias
                else:
                    attn_mask = attn_mask + distance_bias
            except Exception as e:
                # Fallback: skip geometric bias if there's an error
                pass
        
        # Use Flash Attention (scaled_dot_product_attention)
        # Note: 'dropout_p' argument enables dropout internally
        # Note: If is_causal is False (default), it's bidirectional
        attended = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout.p if self.training else 0.0
        )
        
        # Reshape back to [batch, seq, hidden]
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        
        # Apply mask to output to zero out padded tokens
        if mask is not None:
            attended = attended * mask.unsqueeze(-1)
        
        # Output projection and residual connection
        output = self.out_proj(attended)
        output = self.layer_norm(x + output)
        
        return output