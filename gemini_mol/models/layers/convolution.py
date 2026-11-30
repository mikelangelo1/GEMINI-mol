import torch
import torch.nn as nn

Tensor = torch.Tensor
LongTensor = torch.LongTensor
FloatTensor = torch.FloatTensor

class GraphConvolutionLayer(nn.Module):
    """graph convolution layer with edge features and attention."""
    
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        
        # Message passing networks
        self.message_net = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size * 2, hidden_size)
        )
        
        # Update network with residual connection
        self.update_net = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size * 2, hidden_size)
        )
        
        # Enhanced edge attention
        self.edge_attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        # Edge feature update
        self.edge_update = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size)
        )
    
    def forward(self, node_features: Tensor, edge_index: Tensor, edge_features: Tensor) -> Tensor:
        """Forward pass through enhanced graph convolution layer."""
        # Gather source and target node features
        src_nodes = edge_index[0]
        dst_nodes = edge_index[1]
        
        src_features = node_features[src_nodes]
        dst_features = node_features[dst_nodes]
        
        # Compute enhanced attention weights
        edge_input = torch.cat([src_features, edge_features], dim=-1)
        attention_weights = self.edge_attention(edge_input)
        
        # Compute messages with edge features
        message_input = torch.cat([src_features, edge_features], dim=-1)
        messages = self.message_net(message_input)
        
        # Apply attention to messages
        weighted_messages = messages * attention_weights
        
        # Aggregate messages for each node using scatter_add
        # Match dtype with weighted_messages (not node_features!)
        # because weighted_messages may be FP16 in autocast while node_features are FP32
        aggregated_messages = torch.zeros(node_features.size(0), node_features.size(1),
                                         device=weighted_messages.device, dtype=weighted_messages.dtype)
        aggregated_messages.index_add_(0, dst_nodes, weighted_messages)
        
        # Update node features with residual connection
        # Convert node_features to match aggregated_messages dtype for mixed precision
        node_features_cast = node_features.to(dtype=aggregated_messages.dtype)
        update_input = torch.cat([node_features_cast, aggregated_messages], dim=-1)
        updated_features = self.update_net(update_input)
        
        # Apply residual connection and layer normalization
        # Use the cast version for residual connection too
        updated_features = self.layer_norm(node_features_cast + updated_features)
        
        return updated_features
