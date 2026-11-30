import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

Tensor = torch.Tensor
LongTensor = torch.LongTensor
FloatTensor = torch.FloatTensor

class AttentionPooling(nn.Module):
    """Enhanced attention-based pooling for graph-level features."""
    
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Multi-head attention mechanism
        self.num_heads = 4
        self.head_dim = hidden_size // self.num_heads
        
        # Attention projections
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.key_proj = nn.Linear(hidden_size, hidden_size)
        self.value_proj = nn.Linear(hidden_size, hidden_size)
        
        # Global attention
        self.global_attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # Multiple pooling strategies
        self.pooling_weights = nn.Parameter(torch.ones(4))  # attention, mean, max, learned
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_size * 4, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size * 2, hidden_size)
        )
        
        self.dropout = nn.Dropout(0.1)
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(self, node_features: Tensor, batch: Optional[Tensor] = None) -> Tensor:
        """Forward pass with enhanced attention pooling."""
        # Compute attention scores
        attention_scores = self.global_attention(node_features)
        
        # Apply softmax within each graph
        if batch is not None:
            # Mask attention scores for different graphs
            max_graph_size = batch.max().item() + 1
            # full_like inherits dtype from attention_scores, so this is safe for mixed precision
            masked_scores = torch.full_like(attention_scores, float('-inf'))

            for i in range(max_graph_size):
                mask = (batch == i)
                if mask.any():
                    # This assignment is safe because masked_scores matches attention_scores dtype
                    masked_scores[mask] = attention_scores[mask]
            
            attention_weights = F.softmax(masked_scores, dim=0)
        else:
            attention_weights = F.softmax(attention_scores, dim=0)
        
        # Apply dropout to attention weights
        attention_weights = self.dropout(attention_weights)
        
        # Multiple pooling strategies
        # 1. Attention pooling
        attention_pooled = (node_features * attention_weights).sum(dim=0, keepdim=True)
        
        # 2. Mean pooling
        if batch is not None:
            mean_pooled = torch.zeros_like(attention_pooled)
            for i in range(max_graph_size):
                mask = (batch == i)
                if mask.any():
                    mean_pooled += node_features[mask].mean(dim=0, keepdim=True)
            mean_pooled = mean_pooled / max_graph_size
        else:
            mean_pooled = node_features.mean(dim=0, keepdim=True)
        
        # 3. Max pooling
        if batch is not None:
            max_pooled = torch.zeros_like(attention_pooled)
            for i in range(max_graph_size):
                mask = (batch == i)
                if mask.any():
                    max_pooled = torch.max(max_pooled, node_features[mask].max(dim=0, keepdim=True)[0].unsqueeze(0))
        else:
            max_pooled = node_features.max(dim=0, keepdim=True)[0]
        
        # 4. Learned pooling (using multi-head attention)
        query = self.query_proj(node_features).view(-1, self.num_heads, self.head_dim).transpose(0, 1)
        key = self.key_proj(node_features).view(-1, self.num_heads, self.head_dim).transpose(0, 1)
        value = self.value_proj(node_features).view(-1, self.num_heads, self.head_dim).transpose(0, 1)
        
        # Compute multi-head attention
        scores = torch.matmul(query, key.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if batch is not None:
            # Apply batch masking
            batch_mask = torch.zeros_like(scores)
            for i in range(max_graph_size):
                mask = (batch == i)
                if mask.any():
                    batch_mask[:, mask, :] = 1
            scores = scores.masked_fill(batch_mask == 0, float('-inf'))
        
        attention_weights_mh = F.softmax(scores, dim=-1)
        attention_weights_mh = self.dropout(attention_weights_mh)
        
        attended = torch.matmul(attention_weights_mh, value)
        attended = attended.transpose(0, 1).contiguous().view(-1, self.hidden_size)
        
        if batch is not None:
            learned_pooled = torch.zeros_like(attention_pooled)
            for i in range(max_graph_size):
                mask = (batch == i)
                if mask.any():
                    learned_pooled += attended[mask].mean(dim=0, keepdim=True)
            learned_pooled = learned_pooled / max_graph_size
        else:
            learned_pooled = attended.mean(dim=0, keepdim=True)
        
        # Ensure all pooled features have the same shape
        if len(attention_pooled.shape) == 2:
            attention_pooled = attention_pooled.unsqueeze(0)
        if len(mean_pooled.shape) == 2:
            mean_pooled = mean_pooled.unsqueeze(0)
        if len(max_pooled.shape) == 2:
            max_pooled = max_pooled.unsqueeze(0)
        if len(learned_pooled.shape) == 2:
            learned_pooled = learned_pooled.unsqueeze(0)
        
        # Combine all pooling strategies
        combined_features = torch.cat([
            attention_pooled,
            mean_pooled,
            max_pooled,
            learned_pooled
        ], dim=-1)
        
        # Project to final output
        graph_features = self.output_projection(combined_features)
        graph_features = self.layer_norm(graph_features)
        
        return graph_features