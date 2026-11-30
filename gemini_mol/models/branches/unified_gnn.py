import torch
import torch.nn as nn
from ..layers.pooling import AttentionPooling
from ..layers.convolution import GraphConvolutionLayer

from typing import  Dict

Tensor = torch.Tensor
LongTensor = torch.LongTensor
FloatTensor = torch.FloatTensor

class UnifiedEfficientModel(nn.Module):
    """ Unified model with advanced molecular representation."""
    
    def __init__(self, node_input_size: int, edge_input_size: int, hidden_size: int, num_layers: int):
        super().__init__()
        self.node_input_size = node_input_size
        self.edge_input_size = edge_input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Node encoder with molecular features
        self.node_encoder = nn.Sequential(
            nn.Linear(node_input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size)
        )
        
        # Edge encoder
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_input_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, hidden_size)
        )
        
        # Graph convolution layers
        self.graph_layers = nn.ModuleList([
            GraphConvolutionLayer(hidden_size) for _ in range(num_layers)
        ])
        
        # Attention pooling for graph-level features
        self.attention_pooling = AttentionPooling(hidden_size)
        
        # Output projections
        self.node_projection = nn.Linear(hidden_size, hidden_size)
        self.graph_projection = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, batch) -> Dict[str, Tensor]:
        """Forward pass through unified model."""
        # Extract features
        if hasattr(batch, 'x') and batch.x is not None:
            node_features = batch.x
            # Convert to float if needed
            if node_features.dtype != torch.float32:
                if node_features.dim() == 1:
                    # One-hot encode integer node types
                    num_nodes = node_features.size(0)
                    # Get dtype from batch positions if available for mixed precision
                    ref_dtype = batch.pos.dtype if hasattr(batch, 'pos') and batch.pos is not None else torch.float32
                    one_hot = torch.zeros(num_nodes, self.node_input_size, device=node_features.device, dtype=ref_dtype)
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
                if pos_features.size(1) < self.node_input_size:
                    # Pad with zeros if needed - match dtype
                    padding = torch.zeros(num_nodes, self.node_input_size - pos_features.size(1),
                                        device=device, dtype=pos_features.dtype)
                    node_features = torch.cat([pos_features, padding], dim=1)
                else:
                    # Truncate if too large
                    node_features = pos_features[:, :self.node_input_size]
            else:
                # Fallback to zeros instead of random
                ref_dtype = batch.pos.dtype if hasattr(batch, 'pos') and batch.pos is not None else torch.float32
                node_features = torch.zeros(num_nodes, self.node_input_size, device=device, dtype=ref_dtype)
        
        # 1. Determine Edge Index first
        if hasattr(batch, 'edge_index') and batch.edge_index is not None:
            edge_index = batch.edge_index
        else:
            # Create k-nearest neighbor graph instead of random edges
            num_nodes = node_features.shape[0]
            if num_nodes <= 1:
                # No edges possible for single node
                edge_index = torch.zeros(2, 0, dtype=torch.long, device=node_features.device)
            else:
                # Create simple fully connected graph for small graphs, or sparse for large
                if num_nodes <= 50:
                    # Fully connected (excluding self-loops)
                    src = torch.arange(num_nodes, device=node_features.device).repeat_interleave(num_nodes - 1)
                    dst = torch.cat([torch.cat([torch.arange(i, device=node_features.device),
                                                torch.arange(i+1, num_nodes, device=node_features.device)])
                                    for i in range(num_nodes)])
                    edge_index = torch.stack([src, dst])
                else:
                    # For larger graphs, use sequential connectivity (chain graph)
                    src = torch.arange(num_nodes - 1, device=node_features.device)
                    dst = torch.arange(1, num_nodes, device=node_features.device)
                    # Add reverse edges for undirected graph
                    edge_index = torch.stack([
                        torch.cat([src, dst]),
                        torch.cat([dst, src])
                    ])

        # 2. Determine Edge Features (using edge_index)
        if hasattr(batch, 'edge_attr') and batch.edge_attr is not None:
            edge_features = batch.edge_attr
            # Convert to float if needed
            if edge_features.dtype != torch.float32:
                if edge_features.dim() == 1:
                    # One-hot encode integer edge types
                    num_edges = edge_features.size(0)
                    ref_dtype = node_features.dtype if node_features is not None else torch.float32
                    one_hot = torch.zeros(num_edges, self.edge_input_size,
                                        device=edge_features.device, dtype=ref_dtype)
                    one_hot.scatter_(1, edge_features.long().unsqueeze(1), 1.0)
                    edge_features = one_hot
                else:
                    edge_features = edge_features.float()
        else:
            # Create default edge features
            num_edges = edge_index.shape[1]
            
            # Create meaningful edge features instead of random
            # Use distance-based features if positions are available
            if hasattr(batch, 'pos') and batch.pos is not None:
                # Calculate distances between connected nodes
                src_pos = batch.pos[edge_index[0]]
                dst_pos = batch.pos[edge_index[1]]
                distances = torch.norm(dst_pos - src_pos, dim=1, keepdim=True)
                
                # Create edge features from distances
                if distances.size(1) < self.edge_input_size:
                    # Pad with zeros if needed - match dtype
                    padding = torch.zeros(num_edges, self.edge_input_size - distances.size(1),
                                        device=node_features.device, dtype=node_features.dtype)
                    edge_features = torch.cat([distances, padding], dim=1)
                else:
                    # Truncate if too large
                    edge_features = distances[:, :self.edge_input_size]
            else:
                # Fallback to zeros instead of random - match dtype
                edge_features = torch.zeros(num_edges, self.edge_input_size,
                                          device=node_features.device, dtype=node_features.dtype)
        
        # Encode nodes and edges
        node_hidden = self.node_encoder(node_features)
        edge_hidden = self.edge_encoder(edge_features)
        
        # Process through graph layers
        for layer in self.graph_layers:
            node_hidden = layer(node_hidden, edge_index, edge_hidden)
            node_hidden = self.dropout(node_hidden)
        
        # Generate graph-level features
        graph_features = self.attention_pooling(node_hidden, batch.batch if hasattr(batch, 'batch') else None)
        
        # Project outputs
        node_output = self.node_projection(node_hidden)
        graph_output = self.graph_projection(graph_features)
        
        return {
            'node_features': node_output,
            'graph_features': graph_output,
            'edge_features': edge_hidden
        }
