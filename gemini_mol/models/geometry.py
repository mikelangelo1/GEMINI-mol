import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional

class GeometricFeatureExtractor(nn.Module):
    def __init__(self, hidden_size: int, max_distance: float = 10.0, num_distance_bins: int = 32):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_distance = max_distance
        self.num_distance_bins = num_distance_bins
        
        self.distance_embedding = nn.Embedding(num_distance_bins, hidden_size)
        
        # We project the exact geometric stats into a latent space
        # Stats: [mean_dist, std_dist, mean_angle, local_volume]
        self.geom_stats_proj = nn.Linear(4, hidden_size)
        
        self.geometric_fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size)
        )

    def _compute_exact_distances(self, positions: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute all-to-all pairwise distances."""
        # positions: [N, 3]
        dist_matrix = torch.cdist(positions, positions, p=2)
        
        # Binning for the embedding layer
        dist_bins = torch.clamp(
            (dist_matrix / self.max_distance * self.num_distance_bins).long(),
            0, self.num_distance_bins - 1
        )
        return dist_matrix, dist_bins

    def _compute_geometric_stats(self, positions: Tensor, edge_index: Tensor) -> Tensor:
        """
        Calculates exact bond angles and local volumes using gather/scatter.
        No Python loops.
        """
        num_nodes = positions.size(0)
        src, dst = edge_index
        
        # 1. Edge Vectors and Distances
        # Vector from src to dst: r_ij
        edge_vecs = positions[dst] - positions[src]
        edge_norms = torch.norm(edge_vecs, dim=-1, keepdim=True) + 1e-8
        edge_unit_vecs = edge_vecs / edge_norms # [E, 3]

        # 2. Exact Bond Angles (Cosine Similarity)
        # For each node, we want the average cosine of angles between all its incident bonds.
        # Sum of unit vectors per node: S_i = sum_{j \in N(i)} v_ij
        # Match dtype with edge_unit_vecs (not positions!) because edge_unit_vecs
        # may be FP16 in autocast context even though positions are FP32
        sum_unit_vecs = torch.zeros(num_nodes, 3, device=edge_unit_vecs.device, dtype=edge_unit_vecs.dtype)
        try:
            sum_unit_vecs.index_add_(0, src, edge_unit_vecs)
        except RuntimeError as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[GEOMETRY DTYPE ERROR]")
            logger.error(f"  positions.dtype: {positions.dtype}")
            logger.error(f"  edge_vecs.dtype: {edge_vecs.dtype}")
            logger.error(f"  edge_unit_vecs.dtype: {edge_unit_vecs.dtype}")
            logger.error(f"  sum_unit_vecs.dtype: {sum_unit_vecs.dtype}")
            logger.error(f"  Error: {e}")
            raise

        # Degree per node - also match edge_unit_vecs dtype
        deg = torch.zeros(num_nodes, 1, device=edge_unit_vecs.device, dtype=edge_unit_vecs.dtype)
        ones_vec = torch.ones(src.size(0), 1, device=edge_unit_vecs.device, dtype=edge_unit_vecs.dtype)
        try:
            deg.index_add_(0, src, ones_vec)
        except RuntimeError as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[GEOMETRY DEG DTYPE ERROR] deg.dtype={deg.dtype}, ones_vec.dtype={ones_vec.dtype}, edge_unit_vecs.dtype={edge_unit_vecs.dtype}")
            raise
        
        # Math: Sum_{j != k} (v_ij · v_ik) = ||Sum v_ij||^2 - Sum ||v_ij||^2
        # Since ||v_ij|| = 1, Sum ||v_ij||^2 = degree
        sum_sq_norm = torch.sum(sum_unit_vecs**2, dim=-1, keepdim=True)
        # Number of pairs is deg * (deg - 1)
        num_pairs = deg * (deg - 1)
        
        # Exact mean cosine of bond angles for each atom
        avg_cos = (sum_sq_norm - deg) / (num_pairs + 1e-8)
        
        # 3. Local Volume (Scalar Triple Product Proxy for Dihedrals)
        # We use the cross product of pairs of edges to find local chirality/volume
        # This implementation uses a 'shuffled' approach to get diverse triplets
        # without O(Deg^3) complexity.
        
        # We calculate the cross product of the unit vectors for 'adjacent' edges in edge_index
        # This captures the 3D spread around the node.
        shifted_src = torch.roll(src, shifts=1, dims=0)
        shifted_vecs = torch.roll(edge_unit_vecs, shifts=1, dims=0)
        
        # Only cross product if they share the same source node
        mask = (src == shifted_src).float().unsqueeze(-1)
        cross_prods = torch.cross(edge_unit_vecs, shifted_vecs, dim=-1) * mask
        
        # Volume = CrossProduct(v1, v2) · v3
        # We approximate this by the norm of the summed cross products per node
        # Match dtype with cross_prods (which inherits from edge_unit_vecs)
        cross_norms = torch.norm(cross_prods, dim=-1, keepdim=True)
        node_volume = torch.zeros(num_nodes, 1, device=cross_norms.device, dtype=cross_norms.dtype)
        try:
            node_volume.index_add_(0, src, cross_norms)
        except RuntimeError as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[GEOMETRY VOLUME DTYPE ERROR] node_volume.dtype={node_volume.dtype}, cross_norms.dtype={cross_norms.dtype}")
            raise

        # 4. Aggregate Distance Stats
        # Match dtype with edge_norms
        mean_dist = torch.zeros(num_nodes, 1, device=edge_norms.device, dtype=edge_norms.dtype)
        try:
            mean_dist.index_add_(0, src, edge_norms)
        except RuntimeError as e:
            import logging
            logger = logging.getLogger(__name__)
            logger.error(f"[GEOMETRY MEANDIST DTYPE ERROR] mean_dist.dtype={mean_dist.dtype}, edge_norms.dtype={edge_norms.dtype}")
            raise
        mean_dist = mean_dist / (deg + 1e-8)

        # Return a combined tensor of exact geometric properties
        return torch.cat([mean_dist, deg, avg_cos, node_volume], dim=-1)

    def forward(self, positions: Tensor, edge_index: Tensor, node_features: Tensor, batch: Optional[Tensor] = None) -> Tensor:
        # Handle 3D inputs [1, N, C] typical in SE3Transformer
        is_batched_3d = False
        if positions.dim() == 3:
            if positions.size(0) == 1:
                positions = positions.squeeze(0)
                is_batched_3d = True
            else:
                # If batch > 1, we assume edge_index matches batch or this implementation needs update
                # For now, SE3Transformer loop guarantees batch=1 per graph
                pass
        
        if node_features.dim() == 3 and is_batched_3d:
            node_features = node_features.squeeze(0)

        # 1. Distance Embeddings
        # We aggregate the distance embeddings of all neighbors for a node
        if edge_index is not None and edge_index.size(1) > 0:
            _, dist_bins = self._compute_exact_distances(positions)

            # Get embeddings for edges in the graph
            src, dst = edge_index
            edge_dist_bins = dist_bins[src, dst]
            edge_dist_embeds = self.distance_embedding(edge_dist_bins) # [E, hidden]

            # Aggregate to nodes - match dtype with edge_dist_embeds (may be FP16 in autocast)
            node_dist_feat = torch.zeros(positions.size(0), self.hidden_size, device=edge_dist_embeds.device, dtype=edge_dist_embeds.dtype)
            try:
                node_dist_feat.index_add_(0, src, edge_dist_embeds)
            except RuntimeError as e:
                import logging
                logger = logging.getLogger(__name__)
                logger.error(f"[GEOMETRY NODE_DIST_FEAT DTYPE ERROR] node_dist_feat.dtype={node_dist_feat.dtype}, edge_dist_embeds.dtype={edge_dist_embeds.dtype}")
                raise

            # 2. Geometric Stats (Angles, Volume, Mean Distances)
            geom_stats = self._compute_geometric_stats(positions, edge_index)
            geom_stats_feat = self.geom_stats_proj(geom_stats)
        else:
            # No edges: use zero features
            # Use node_features dtype which respects autocast (may be FP16)
            ref_dtype = node_features.dtype if node_features is not None else torch.float32
            node_dist_feat = torch.zeros(positions.size(0), self.hidden_size, device=positions.device, dtype=ref_dtype)
            geom_stats_feat = torch.zeros(positions.size(0), self.hidden_size, device=positions.device, dtype=ref_dtype)
        
        # 3. Final Fusion
        # Combine distance context and geometric structural context
        geom_hidden = node_dist_feat + geom_stats_feat
        
        # Residual connection with original node features
        out = self.geometric_fusion(torch.cat([node_features, geom_hidden], dim=-1))
        
        # Restore batch dimension if needed
        if is_batched_3d:
            out = out.unsqueeze(0)
            
        return out