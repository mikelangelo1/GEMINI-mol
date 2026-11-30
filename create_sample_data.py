#!/usr/bin/env python3
"""
Create a small sample dataset from the crossdocked data for quick testing.

This script extracts a subset of the full crossdocked dataset to enable
quick testing of the GEMINI-Mol codebase without processing the entire 3.5GB dataset.
"""

import os
import shutil
import pickle
import torch
import pandas as pd
from pathlib import Path
import random

def create_sample_dataset(
    source_data_dir: str = "data",
    sample_data_dir: str = "data_sample",
    sample_size: int = 1000,
    random_seed: int = 42
):
    """
    Create a sample dataset from the crossdocked data.
    
    Args:
        source_data_dir: Directory containing the full dataset
        sample_data_dir: Directory to save the sample dataset
        sample_size: Number of samples to extract
        random_seed: Random seed for reproducibility
    """
    
    # Set random seed for reproducibility
    random.seed(random_seed)
    
    source_path = Path(source_data_dir)
    sample_path = Path(sample_data_dir)
    
    # Create sample directory
    sample_path.mkdir(exist_ok=True)
    
    print(f"Creating sample dataset with {sample_size} samples...")
    print(f"Source: {source_path}")
    print(f"Target: {sample_path}")
    
    # Copy README
    if (source_path / "README.md").exists():
        shutil.copy2(source_path / "README.md", sample_path / "README.md")
        print("✓ Copied README.md")
    
    # Sample the test list
    if (source_path / "test_list.tsv").exists():
        test_df = pd.read_csv(source_path / "test_list.tsv", sep='\t')
        sample_test_df = test_df.sample(n=min(sample_size, len(test_df)), random_state=random_seed)
        sample_test_df.to_csv(sample_path / "test_list.tsv", sep='\t', index=False)
        print(f"✓ Sampled test_list.tsv ({len(sample_test_df)} samples)")
    
    # Sample the name2id mapping
    if (source_path / "crossdocked_pocket10_name2id.pt").exists():
        name2id = torch.load(source_path / "crossdocked_pocket10_name2id.pt")
        sample_names = random.sample(list(name2id.keys()), min(sample_size, len(name2id)))
        sample_name2id = {name: name2id[name] for name in sample_names}
        torch.save(sample_name2id, sample_path / "crossdocked_pocket10_name2id.pt")
        print(f"✓ Sampled name2id mapping ({len(sample_name2id)} samples)")
    
    # Sample the split data
    if (source_path / "split_by_name.pt").exists():
        split_data = torch.load(source_path / "split_by_name.pt")
        sample_split_data = {}
        
        for split_name, split_names in split_data.items():
            if isinstance(split_names, list):
                # Sample from the list
                sample_split_names = random.sample(split_names, min(sample_size // 3, len(split_names)))
                sample_split_data[split_name] = sample_split_names
            else:
                # Keep as is if it's not a list
                sample_split_data[split_name] = split_names
        
        torch.save(sample_split_data, sample_path / "split_by_name.pt")
        print(f"✓ Sampled split data")
    
    # Sample the ligand size distribution
    if (source_path / "ligand_size_distribution.pkl").exists():
        shutil.copy2(source_path / "ligand_size_distribution.pkl", sample_path / "ligand_size_distribution.pkl")
        print("✓ Copied ligand size distribution")
    
    # Try to sample the LMDB database (this is the largest file)
    if (source_path / "crossdocked_pocket10_processed.lmdb").exists():
        try:
            sample_lmdb_data(source_path, sample_path, sample_names, sample_size)
        except Exception as e:
            print(f"⚠️  Warning: Could not sample LMDB database: {e}")
            print(f"   The sample dataset will work for testing the code structure,")
            print(f"   but you'll need the full LMDB for actual training.")
    
    print(f"\n✅ Sample dataset created successfully!")
    print(f"📁 Location: {sample_path}")
    print(f"📊 Sample size: {sample_size} entries")
    
    # Print usage instructions
    print(f"\n📖 To use the sample dataset:")
    print(f"   python -m gemini_mol.cli.train --data-dir {sample_data_dir}")
    print(f"   python -m gemini_mol.cli.generate --data-dir {sample_data_dir}")

def sample_lmdb_data(source_path: Path, sample_path: Path, sample_names: list, sample_size: int):
    """Sample data from the LMDB database."""
    
    try:
        import lmdb
    except ImportError:
        print("⚠️  Warning: lmdb package not available. Skipping LMDB sampling.")
        return
    
    source_lmdb_path = source_path / "crossdocked_pocket10_processed.lmdb"
    sample_lmdb_path = sample_path / "crossdocked_pocket10_processed.lmdb"
    
    print(f"📦 Sampling LMDB database...")
    print(f"   Source: {source_lmdb_path}")
    print(f"   Target: {sample_lmdb_path}")
    
    # Check if source LMDB is accessible
    if not source_lmdb_path.exists():
        print(f"   ⚠️  Source LMDB not found: {source_lmdb_path}")
        return
    
    # Open source database
    source_env = lmdb.open(str(source_lmdb_path), readonly=True, lock=False)
    
    # Create sample database
    sample_env = lmdb.open(str(sample_lmdb_path), map_size=1024*1024*1024)  # 1GB
    
    try:
        with source_env.begin() as source_txn:
            with sample_env.begin(write=True) as sample_txn:
                # Get all keys from source
                all_keys = list(source_txn.cursor().iternext(values=False))
                
                # Sample keys
                if sample_names:
                    # Use the names we sampled earlier
                    sample_keys = []
                    for name in sample_names:
                        # Find keys that contain this name
                        matching_keys = [key for key in all_keys if name.encode() in key]
                        sample_keys.extend(matching_keys[:5])  # Take up to 5 entries per name
                else:
                    # Random sample
                    sample_keys = random.sample(all_keys, min(sample_size * 2, len(all_keys)))
                
                # Copy sampled data
                copied_count = 0
                for key in sample_keys:
                    try:
                        value = source_txn.get(key)
                        if value is not None:
                            sample_txn.put(key, value)
                            copied_count += 1
                            
                            if copied_count % 10 == 0:
                                print(f"   Copied {copied_count} entries...")
                                
                    except Exception as e:
                        print(f"   Warning: Could not copy key {key}: {e}")
                
                print(f"   ✓ Copied {copied_count} entries from LMDB")
                
    finally:
        source_env.close()
        sample_env.close()

def main():
    """Main function to create sample dataset."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Create a sample dataset for testing")
    parser.add_argument(
        "--source-dir", 
        default="data", 
        help="Source data directory (default: data)"
    )
    parser.add_argument(
        "--sample-dir", 
        default="data_sample", 
        help="Sample data directory (default: data_sample)"
    )
    parser.add_argument(
        "--sample-size", 
        type=int, 
        default=100, 
        help="Number of samples to extract (default: 100)"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42, 
        help="Random seed (default: 42)"
    )
    
    args = parser.parse_args()
    
    create_sample_dataset(
        source_data_dir=args.source_dir,
        sample_data_dir=args.sample_dir,
        sample_size=args.sample_size,
        random_seed=args.seed
    )

if __name__ == "__main__":
    main()
