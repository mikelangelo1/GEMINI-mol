"""
Example: Using PreGenerationModel for DiffBP-style initialization.

Demonstrates how to use the pre-generation model to predict molecule
center of mass and size before diffusion generation.
"""

import sys
from pathlib import Path

# Add parent directory to path to import gemini_mol
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch_geometric.data import Data, Batch
from gemini_mol.models.pre_generation import PreGenerationModel
from gemini_mol.models.config import ModelConfig
from gemini_mol.core.multi_target_selectivity import ProteinTarget

def create_example_protein_data():
    """Create example protein pocket data."""
    # Simulate a protein pocket with 20 residues
    num_residues = 20
    
    # Random atom positions around origin
    pocket_pos = torch.randn(num_residues, 3) * 5.0
    
    # One-hot encoded residue features (simplified)
    pocket_features = torch.randn(num_residues, 64)
    
    # Create PyG Data object
    protein_data = Data(
        x=pocket_features,
        pos=pocket_pos
    )
    
    return protein_data

def demo_pregeneration_model():
    """Demonstrate pre-generation model usage."""
    print("=" * 70)
    print("Pre-Generation Model Demo")
    print("=" * 70)
    
    # 1. Create model configuration (NEW SOTA system)
    config = ModelConfig(
        hidden_size=256,
        num_layers=6,
        num_heads=8,
        enable_geometric_features=True,
        embedding_dim=128,
        # Use minimal SOTA features for demo
        use_protein_sidechain=False,
        use_protein_torsion=False,
        use_ligand_fg=False,
        use_ligand_fg_frames=False,
        use_ligand_scaffolds=False,
        # Edge configuration
        num_r_gaussian=20,
        edge_cutoff=10.0
    )
    
    print("\n1. Creating PreGenerationModel...")
    # Specify atom count classes (10-45 atoms)
    atom_counts = list(range(10, 46))
    pre_gen_model = PreGenerationModel(config, atom_counts=atom_counts)
    print(f"   Model created with {sum(p.numel() for p in pre_gen_model.parameters())} parameters")
    
    # 2. Create example protein data
    print("\n2. Creating example protein pocket...")
    protein_data = create_example_protein_data()
    print(f"   Pocket size: {protein_data.pos.size(0)} residues")
    
    # 3. Create batch (simulate 3 molecules for the same pocket)
    print("\n3. Creating batch of 3 molecules...")
    batch = Batch.from_data_list([protein_data] * 3)
    
    # 4. Predict CoM and sizes
    print("\n4. Predicting CoM and molecule sizes...")
    pre_gen_model.eval()
    with torch.no_grad():
        predicted_coms, predicted_sizes = pre_gen_model(batch)
    
    print(f"\n   Results:")
    for i in range(3):
        print(f"   Molecule {i+1}:")
        print(f"     - Predicted CoM: {predicted_coms[i].tolist()}")
        print(f"     - Predicted Size: {predicted_sizes[i].item()} atoms")
    
    # 5. Show initialization positions
    print("\n5. Initialized positions (CoM + Gaussian noise):")
    for i in range(2):  # Show first 2 molecules
        com = predicted_coms[i]
        size = predicted_sizes[i].item()
        
        # Initialize as done in GeminiGenerator
        x_init = com + torch.randn(size, 3) * 1.0
        
        print(f"\n   Molecule {i+1} (size={size}):")
        print(f"     CoM: {com.tolist()}")
        print(f"     Sample atom positions (first 3):")
        for j in range(min(3, size)):
            print(f"       Atom {j}: {x_init[j].tolist()}")
    
    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)

if __name__ == "__main__":
    demo_pregeneration_model()
