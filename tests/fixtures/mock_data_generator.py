"""
Mock data generators for testing.

Provides utilities to generate realistic test data for GEMINI-Mol components.
"""

import torch
import numpy as np
from torch_geometric.data import Data, Batch
from typing import List, Dict, Tuple, Optional


class MockMolecularDataGenerator:
    """Generate mock molecular data for testing."""

    @staticmethod
    def generate_protein_ligand_complex(
        num_protein_atoms: int = 50,
        num_ligand_atoms: int = 20,
        interaction_radius: float = 4.0,
        seed: Optional[int] = None
    ) -> Data:
        """
        Generate a mock protein-ligand complex.

        Args:
            num_protein_atoms: Number of protein atoms
            num_ligand_atoms: Number of ligand atoms
            interaction_radius: Radius for protein-ligand interactions
            seed: Random seed for reproducibility

        Returns:
            Data object containing protein-ligand complex
        """
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        # Generate protein atoms in a sphere
        protein_pos = torch.randn(num_protein_atoms, 3) * 5.0

        # Generate ligand atoms near center
        ligand_pos = torch.randn(num_ligand_atoms, 3) * 2.0

        # Atom features (atom types)
        protein_atom_feature = torch.randint(0, 20, (num_protein_atoms,))
        ligand_atom_feature = torch.randint(0, 20, (num_ligand_atoms,))

        # Generate protein edges (kNN)
        protein_edge_index = MockMolecularDataGenerator._generate_knn_edges(
            protein_pos, k=8
        )

        # Generate ligand edges (kNN)
        ligand_edge_index = MockMolecularDataGenerator._generate_knn_edges(
            ligand_pos, k=5
        )

        # Generate interaction edges
        interaction_edge_index = MockMolecularDataGenerator._generate_interaction_edges(
            protein_pos, ligand_pos, interaction_radius
        )

        data = Data(
            protein_pos=protein_pos,
            protein_atom_feature=protein_atom_feature,
            protein_edge_index=protein_edge_index,
            ligand_pos=ligand_pos,
            ligand_atom_feature=ligand_atom_feature,
            ligand_edge_index=ligand_edge_index,
            interaction_edge_index=interaction_edge_index,
        )

        return data

    @staticmethod
    def generate_batch(
        batch_size: int = 4,
        num_protein_atoms: int = 50,
        num_ligand_atoms: int = 20,
        seed: Optional[int] = None
    ) -> Batch:
        """
        Generate a batch of protein-ligand complexes.

        Args:
            batch_size: Number of complexes in batch
            num_protein_atoms: Number of protein atoms per complex
            num_ligand_atoms: Number of ligand atoms per complex
            seed: Random seed

        Returns:
            Batch object
        """
        data_list = []
        for i in range(batch_size):
            complex_seed = seed + i if seed is not None else None
            data = MockMolecularDataGenerator.generate_protein_ligand_complex(
                num_protein_atoms=num_protein_atoms,
                num_ligand_atoms=num_ligand_atoms,
                seed=complex_seed
            )
            data_list.append(data)

        return Batch.from_data_list(data_list)

    @staticmethod
    def _generate_knn_edges(positions: torch.Tensor, k: int = 8) -> torch.Tensor:
        """Generate k-nearest neighbor edges."""
        num_atoms = positions.shape[0]

        # Compute pairwise distances
        diff = positions.unsqueeze(1) - positions.unsqueeze(0)
        distances = torch.norm(diff, dim=-1)

        # Find k nearest neighbors
        _, indices = torch.topk(distances, min(k + 1, num_atoms), largest=False, dim=1)

        # Remove self-loops and create edges
        edges = []
        for i in range(num_atoms):
            for j in indices[i, 1:]:  # Skip first (self)
                edges.append([i, j.item()])

        if len(edges) == 0:
            return torch.zeros(2, 0, dtype=torch.long)

        return torch.tensor(edges, dtype=torch.long).t()

    @staticmethod
    def _generate_interaction_edges(
        protein_pos: torch.Tensor,
        ligand_pos: torch.Tensor,
        radius: float
    ) -> torch.Tensor:
        """Generate protein-ligand interaction edges."""
        # Compute pairwise distances
        diff = protein_pos.unsqueeze(1) - ligand_pos.unsqueeze(0)
        distances = torch.norm(diff, dim=-1)

        # Find interactions within radius
        interactions = (distances < radius).nonzero()

        if len(interactions) == 0:
            return torch.zeros(2, 0, dtype=torch.long)

        return interactions.t()


class MockTrainingDataGenerator:
    """Generate mock training data and logs."""

    @staticmethod
    def generate_training_history(
        num_epochs: int = 100,
        initial_loss: float = 1.0,
        final_loss: float = 0.1,
        noise_level: float = 0.05
    ) -> Dict[str, List]:
        """
        Generate realistic training history.

        Args:
            num_epochs: Number of epochs
            initial_loss: Starting loss value
            final_loss: Final loss value
            noise_level: Noise in loss curves

        Returns:
            Dictionary with training metrics
        """
        epochs = list(range(1, num_epochs + 1))

        # Generate smooth loss curves with noise
        train_loss = []
        val_loss = []

        for i in range(num_epochs):
            progress = i / num_epochs
            base_train_loss = initial_loss * (1 - progress) + final_loss * progress
            base_val_loss = initial_loss * (1 - progress * 0.9) + final_loss * progress * 0.9

            train_loss.append(base_train_loss + np.random.randn() * noise_level)
            val_loss.append(base_val_loss + np.random.randn() * noise_level * 1.5)

        # Generate learning rates
        learning_rates = [0.001 * (0.95 ** i) for i in range(num_epochs)]

        # Generate gradient norms
        grad_norms = [2.0 * np.exp(-i / 20) + np.random.randn() * 0.1 for i in range(num_epochs)]

        return {
            'epochs': epochs,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'learning_rates': learning_rates,
            'grad_norms': grad_norms,
        }

    @staticmethod
    def generate_molecular_properties(num_molecules: int = 1000) -> Dict[str, np.ndarray]:
        """
        Generate realistic molecular properties for testing.

        Args:
            num_molecules: Number of molecules

        Returns:
            Dictionary with molecular properties
        """
        np.random.seed(42)

        return {
            'molecular_weight': np.random.normal(400, 100, num_molecules),
            'logp': np.random.normal(2.5, 1.5, num_molecules),
            'tpsa': np.random.normal(80, 30, num_molecules),
            'hbd': np.random.poisson(3, num_molecules),
            'hba': np.random.poisson(6, num_molecules),
            'rotatable_bonds': np.random.poisson(5, num_molecules),
            'qed_scores': np.random.beta(8, 2, num_molecules),
            'sa_scores': np.random.beta(6, 4, num_molecules),
        }


class MockSMILESGenerator:
    """Generate mock SMILES strings for testing."""

    COMMON_SMILES = [
        'CCO',                    # Ethanol
        'CC(C)O',                 # Isopropanol
        'c1ccccc1',               # Benzene
        'CC(=O)O',                # Acetic acid
        'CC(C)(C)O',              # tert-Butanol
        'c1ccc(O)cc1',            # Phenol
        'CC(=O)Nc1ccc(O)cc1',    # Paracetamol
        'CC(C)Cc1ccc(C(C)C(=O)O)cc1',  # Ibuprofen
        'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',  # Caffeine
        'CC(=O)Oc1ccccc1C(=O)O',  # Aspirin
    ]

    @staticmethod
    def generate_smiles_list(num_molecules: int = 10, seed: Optional[int] = None) -> List[str]:
        """
        Generate list of SMILES strings.

        Args:
            num_molecules: Number of SMILES to generate
            seed: Random seed

        Returns:
            List of SMILES strings
        """
        if seed is not None:
            np.random.seed(seed)

        # Repeat common SMILES to reach desired count
        smiles_list = []
        while len(smiles_list) < num_molecules:
            smiles_list.extend(MockSMILESGenerator.COMMON_SMILES)

        return smiles_list[:num_molecules]


def create_mock_checkpoint(
    epoch: int = 50,
    model_config: Optional[Dict] = None,
    include_optimizer: bool = True
) -> Dict:
    """
    Create a mock checkpoint dictionary.

    Args:
        epoch: Epoch number
        model_config: Model configuration
        include_optimizer: Whether to include optimizer state

    Returns:
        Checkpoint dictionary
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': {},  # Empty for testing
        'loss': 0.3 + np.random.randn() * 0.05,
        'timestamp': '2025-01-15',
    }

    if model_config is not None:
        checkpoint['config'] = model_config

    if include_optimizer:
        checkpoint['optimizer_state_dict'] = {}
        checkpoint['scheduler_state_dict'] = {}

    return checkpoint