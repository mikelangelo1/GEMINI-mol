"""
Pre-generation model for DiffBP-style atom initialization.

Implements the network Psi_u(P) described in DiffBP (Eq. 26) to predict:
1. Molecule Center of Mass (CoM) via SE(3)-equivariant pooling.
2. Number of atoms (N_mol) via SE(3)-invariant features.
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, List, Optional
import numpy as np

from .branches.se3_transformer import SE3EfficientTransformer
from .config import ModelConfig

class PreGenerationModel(nn.Module):
    """
    Predicts molecule CoM and size from protein pocket structure.
    
    Architecture:
    - Backbone: SE3-Equivariant Transformer (shared or separate)
    - CoM Head: Mean pooling of updated coordinate features
    - Size Head: Max pooling of invariant features -> MLP -> Logits
    """
    
    def __init__(
        self,
        config: ModelConfig,
        atom_counts: List[int] = None
    ):
        """
        Args:
            config: Model configuration for the backbone.
            atom_counts: List of possible atom counts (classes) for classification.
                         If None, defaults to [10, ..., 100].
        """
        super().__init__()
        self.config = config
        self.atom_counts = atom_counts or list(range(10, 50)) # Default range if not specified
        self.num_classes = len(self.atom_counts)
        
        # 1. SE3 Backbone
        # Matches intermediate architecture of the main model
        self.encoder = SE3EfficientTransformer(
            hidden_size=config.hidden_size,
            num_layers=config.num_layers // 2, # Lighter weight
            num_heads=config.num_heads,
            enable_geometric=config.enable_geometric_features,
            node_input_size=config.node_input_size
        )
        
        # 2. Size Prediction Head (Invariant)
        self.size_mlp = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Linear(config.hidden_size, self.num_classes)
        )
        
        # 3. CoM Head (Equivariant)
        # Implicitly handled by pooling the vector outputs from SE3 transformer
        # x_c = Mean(x_j + v_j) where v_j are vector features
        
    def forward(self, batch) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            batch: PyG batch of protein graphs.
            
        Returns:
            pred_com: Predicted Center of Mass [Batch, 3]
            pred_sizes: Predicted atom counts [Batch]
        """
        # We need to process each graph separately for the SE3 transformer
        # because it expects [Batch, Seq, Feat] and PyG provides concatenated [TotalNodes, Feat]
        
        scalar_feats_list = []
        vector_feats_list = []
        batch_indices = []
        
        if hasattr(batch, 'batch') and batch.batch is not None:
            batch_idx = batch.batch
            num_graphs = batch_idx.max().item() + 1
            batch_indices = range(num_graphs)
        else:
            # Single graph case
            batch_idx = torch.zeros(batch.x.size(0), dtype=torch.long, device=batch.x.device)
            num_graphs = 1
            batch_indices = [0]

        # Process each graph
        for i in batch_indices:
            mask = batch_idx == i
            if not mask.any():
                continue
                
            # Extract subgraph features
            x_i = batch.x[mask]
            pos_i = batch.pos[mask]
            
            # Prepare edges
            edge_index_i = None
            if hasattr(batch, 'edge_index') and batch.edge_index is not None:
                # Filter edges for this graph
                # Global indices of nodes in this graph
                node_indices = torch.where(mask)[0]
                # Map global index -> local index (0 to N-1)
                node_map = {global_idx.item(): local_idx for local_idx, global_idx in enumerate(node_indices)}
                
                # Check which edges connect nodes within this graph
                # batch.edge_index is [2, E_total]
                src, dst = batch.edge_index
                
                # Fast boolean mask for edges where both src and dst are in the graph
                # Using bucketization or simpler logic optimization
                # Since batch.batch is provided, we can assume batch.edge_index is somewhat sorted or local
                # But to be safe, we check if src is in mask. 
                # Actually, PyG usually sorts edges by batch if created via Batch.from_data_list
                # But let's be robust:
                
                # Optim: Only check edges mapping to nodes in this batch
                # Ideally, PyG provides batch.edge_index relative to batch? No, it's global.
                # However, usually edges don't cross batches.
                
                # Gather edges (this might be slow for huge batches, but fine for now)
                # Filter locally:
                edge_mask = mask[src] & mask[dst]
                
                if edge_mask.any():
                    sub_edges = batch.edge_index[:, edge_mask]
                    # Remap
                    # Vectorized lookup using bucketization requires contiguous IDs...
                    # Fallback to simple lookup or robust method
                    
                    # Create a dense map or use searchsorted if sorted
                    # Let's simple apply map. 
                    # Optimization: sub_edges - start_index (if contiguous)
                    min_idx = node_indices.min().item()
                    max_idx = node_indices.max().item()
                    
                    # Assuming contiguous batching (standard PyG)
                    if (node_indices == torch.arange(min_idx, max_idx + 1, device=batch.x.device)).all():
                        edge_index_i = sub_edges - min_idx
                    else:
                        # Fallback for non-contiguous
                        # CPU map for correctness
                        sub_edges_cpu = sub_edges.cpu()
                        remapped = torch.tensor([
                            [node_map[s.item()] for s in sub_edges_cpu[0]],
                            [node_map[d.item()] for d in sub_edges_cpu[1]]
                        ], device=batch.x.device, dtype=torch.long)
                        edge_index_i = remapped
            
            # Fallback: Compute KNN if no edges found or provided
            if edge_index_i is None and pos_i is not None and pos_i.size(0) > 1:
                try:
                    from torch_cluster import knn_graph
                    # k=16 is standard for geometric encoders
                    k = min(16, pos_i.size(0) - 1)
                    if k > 0:
                        edge_index_i = knn_graph(pos_i, k=k)
                except ImportError:
                    pass

            # Prepare for transformer: [1, N, F]
            x_in = x_i.unsqueeze(0)
            pos_in = pos_i.unsqueeze(0) if pos_i is not None else None
            
            # Forward pass
            outputs = self.encoder(x_in, pos_in, edge_index_i)
            
            # Remove batch dim: [N, F]
            s_out = outputs['scalar_features'].squeeze(0)
            v_out = outputs['vector_features'].squeeze(0)
            
            scalar_feats_list.append(s_out)
            vector_feats_list.append(v_out)

        # Now aggregate results to predict CoM and Size
        pred_coms = []
        pred_sizes = []
        
        for i, (scalar_i, vector_i) in enumerate(zip(scalar_feats_list, vector_feats_list)):
            # Reconstruct original inputs for this graph to add residual/CoM
            mask = batch_idx == i
            pos_i = batch.pos[mask]
            
            # CoM branch (SE3 Equivariant)
            # x_mol_c = Mean(x_j(L))
            # "x_j(L)" roughly equals pos_i + vec_i (since vec are displacements)
            updated_pos = pos_i + vector_i
            x_c = updated_pos.mean(dim=0)
            pred_coms.append(x_c)
            
            # Size branch (Invariant)
            # SE(3)-invariant feature max(umlp ({hj(L)})) -> MaxPool(Features) -> MLP
            h_max = scalar_i.max(dim=0)[0] # [hidden]
            logits = self.size_mlp(h_max) # [num_classes]
            class_idx = torch.argmax(logits)
            
            # Clamp index to valid range
            idx_val = min(class_idx.item(), self.num_classes - 1)
            n_mol = self.atom_counts[idx_val]

            pred_sizes.append(torch.tensor(n_mol, device=batch.x.device, dtype=torch.long))
            
        if not pred_coms:
            # Handle completely empty batch (unlikely) - use float32 for positions, long for sizes
            return torch.zeros(0, 3, device=batch.x.device, dtype=torch.float32), torch.zeros(0, device=batch.x.device, dtype=torch.long)

        return torch.stack(pred_coms), torch.stack(pred_sizes)
