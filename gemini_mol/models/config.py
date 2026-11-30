import torch

class ModelConfig:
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
        # Structural embedding dimensions (determines input sizes)
        embedding_dim: int = 128,             # Categorical embedding dimension
        num_fg_types: int = 26,               # Number of functional group types
        # structural protein features (ENABLED BY DEFAULT)
        use_protein_sidechain: bool = True,
        use_protein_torsion: bool = True,
        max_heavy_atoms: int = 15,
        num_chi_angles: int = 4,
        # structural ligand features (ENABLED BY DEFAULT)
        use_ligand_embeddings: bool = True,   # Use categorical embeddings (Level 0)
        use_ligand_fg: bool = True,           # Use functional group features (Level 2)
        use_ligand_fg_frames: bool = True,    # Use FG local frames (Level 3)
        use_ligand_scaffolds: bool = True,    # Use scaffold decomposition (Level 4)
        # Edge configuration
        num_r_gaussian: int = 20,             # Number of Gaussian RBF centers for distance embeddings
        edge_cutoff: float = 10.0,            # Distance cutoff for edge construction (Angstroms)
        backbone_type: str = 'se3_transformer',  # 'egnn' selects the message-passing EGNN backbone
        egnn_cutoff: float = 3.7,             # LOCAL graph cutoff for EGNN (normalised frame)
        num_knn: int = 32,                    # kNN graph size
    ):
        # Compute node input size from structural features
        # This is now derived, not a parameter!
        node_input_size = embedding_dim  # Base from categorical embeddings
        if use_protein_sidechain or use_protein_torsion:
            node_input_size += hidden_size  # Add protein structural features
        if use_ligand_fg or use_ligand_fg_frames or use_ligand_scaffolds:
            node_input_size += hidden_size  # Add ligand structural features

        # Compute edge input size from edge configuration
        # Edge features = 4 (edge types) + num_r_gaussian (distance embeddings)
        edge_input_size = 4 + num_r_gaussian

        params = {
            "node_input_size": node_input_size,  # Computed from structural features
            "edge_input_size": edge_input_size,  # Computed from edge config
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "vector_size": vector_size,
            "scalar_dim": scalar_dim
        }
        for name, val in params.items():
            if val < 1:
                raise ValueError(f"{name} must be positive, got {val}")

        if not 0.0 <= dropout <= 1.0:
            raise ValueError(f"dropout must be in [0, 1], got {dropout}")

        self.__dict__.update(params)
        self.dropout = dropout
        self.use_checkpointing = use_checkpointing
        self.enable_uncertainty = enable_uncertainty
        self.enable_consistency_loss = enable_consistency_loss
        self.enable_geometric_features = enable_geometric_features
        self.enable_attention = enable_attention
        # structural protein features
        self.use_protein_sidechain = use_protein_sidechain
        self.use_protein_torsion = use_protein_torsion
        self.max_heavy_atoms = max_heavy_atoms
        self.num_chi_angles = num_chi_angles
        # structural ligand features
        self.use_ligand_embeddings = use_ligand_embeddings
        self.use_ligand_fg = use_ligand_fg
        self.use_ligand_fg_frames = use_ligand_fg_frames
        self.use_ligand_scaffolds = use_ligand_scaffolds
        self.num_fg_types = num_fg_types
        self.embedding_dim = embedding_dim
        # Edge configuration
        self.num_r_gaussian = num_r_gaussian
        self.edge_cutoff = edge_cutoff
        self.backbone_type = backbone_type
        self.egnn_cutoff = egnn_cutoff
        self.num_knn = num_knn

        # Log computed dimensions
        import logging
        logger = logging.getLogger(__name__)
        logger.info(
            f"Computed node_input_size = {node_input_size} "
            f"(embedding_dim={embedding_dim} + "
            f"protein={hidden_size if (use_protein_sidechain or use_protein_torsion) else 0} + "
            f"ligand={hidden_size if (use_ligand_fg or use_ligand_fg_frames or use_ligand_scaffolds) else 0})"
        )
        logger.info(
            f"Computed edge_input_size = {edge_input_size} "
            f"(edge_types=4 + num_r_gaussian={num_r_gaussian})"
        )