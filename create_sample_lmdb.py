#!/usr/bin/env python3
"""
Create a simple LMDB file for the sample dataset.

This script creates a minimal LMDB database with dummy data
so we can test the training pipeline with the sample dataset.
"""

import lmdb
import pickle
import torch
import numpy as np
from pathlib import Path
import random

def create_sample_lmdb(sample_data_dir: str = "data_sample", num_samples: int = 50):
    """Create a simple LMDB file with dummy data for training."""
    
    sample_path = Path(sample_data_dir)
    lmdb_path = sample_path / "crossdocked_pocket10_processed.lmdb"
    
    print(f"Creating sample LMDB database...")
    print(f"Location: {lmdb_path}")
    print(f"Samples: {num_samples}")
    
    # Create LMDB environment
    env = lmdb.open(str(lmdb_path), map_size=1024*1024*1024)  # 1GB
    
    try:
        with env.begin(write=True) as txn:
            for i in range(num_samples):
                # Create dummy protein-ligand data
                sample_data = create_dummy_sample(i)
                
                # Create key (using sample index)
                key = f"sample_{i:04d}".encode()
                
                # Serialize data
                value = pickle.dumps(sample_data)
                
                # Store in LMDB
                txn.put(key, value)
                
                if (i + 1) % 10 == 0:
                    print(f"  Created {i + 1}/{num_samples} samples")
        
        print(f"✅ Sample LMDB created successfully!")
        print(f"📁 Location: {lmdb_path}")
        
    finally:
        env.close()

def create_dummy_sample(sample_id: int):
    """Create a dummy protein-ligand sample for training."""
    
    # Random seed for reproducibility
    random.seed(sample_id)
    np.random.seed(sample_id)
    
    # Create dummy protein data
    num_protein_atoms = random.randint(50, 200)
    protein_data = {
        'pos': torch.randn(num_protein_atoms, 3) * 10.0,  # 3D coordinates
        'x': torch.randn(num_protein_atoms, 256),  # Atom features (match model's hidden_size)
        'edge_index': torch.randint(0, num_protein_atoms, (2, num_protein_atoms * 2)),  # Edges
        'batch': torch.zeros(num_protein_atoms, dtype=torch.long),  # Batch index
    }
    
    # Create dummy ligand data
    num_ligand_atoms = random.randint(10, 50)
    ligand_data = {
        'pos': torch.randn(num_ligand_atoms, 3) * 5.0,  # 3D coordinates
        'x': torch.randn(num_ligand_atoms, 256),  # Atom features (match model's hidden_size)
        'edge_index': torch.randint(0, num_ligand_atoms, (2, num_ligand_atoms * 2)),  # Edges
        'batch': torch.zeros(num_ligand_atoms, dtype=torch.long),  # Batch index
    }
    
    # Create combined sample
    sample = {
        'protein': protein_data,
        'ligand': ligand_data,
        'target': torch.randn(1),  # Target value (e.g., binding affinity)
        'sample_id': sample_id,
        'protein_name': f"protein_{sample_id:04d}",
        'ligand_name': f"ligand_{sample_id:04d}",
    }
    
    return sample

def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Create sample LMDB database")
    parser.add_argument(
        "--sample-dir", 
        default="data_sample", 
        help="Sample data directory (default: data_sample)"
    )
    parser.add_argument(
        "--num-samples", 
        type=int, 
        default=50, 
        help="Number of samples to create (default: 50)"
    )
    
    args = parser.parse_args()
    
    create_sample_lmdb(args.sample_dir, args.num_samples)

if __name__ == "__main__":
    main()
