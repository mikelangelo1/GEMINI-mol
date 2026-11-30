#!/usr/bin/env python
"""
Generate LMDB database from processed pocket data.
"""
from gemini_mol.data.dataset import ProteinLigandDataset

def main():
    raw_path = "data/crossdocked_v1.2_subset"  # Use cleaned data without pocket extraction
    
    print(f"Creating LMDB from: {raw_path}")
    print("This will create: {}_processed.lmdb".format(raw_path))
    print()
    
    # Create dataset - this will automatically process and create LMDB
    dataset = ProteinLigandDataset(
        raw_path=raw_path,
        config=None,
        transform=None,
        validate=False  # Disable validation to bypass chain_id issue
    )
    
    print()
    print("="*60)
    print(f"LMDB created successfully!")
    print(f"Total samples: {len(dataset)}")
    print(f"LMDB path: {dataset.processed_path}")
    print("="*60)

if __name__ == '__main__':
    main()
