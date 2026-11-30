#!/usr/bin/env python3
"""
Prepare ZINC22 training data by sampling molecules and computing properties.

This script:
1. Samples ~200K molecules from ZINC22 .smi.gz files
2. Computes QED and SA scores
3. Creates train/val/test splits
"""

import gzip
import random
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import QED, Descriptors
from rdkit.Contrib.SA_Score import sascorer
from tqdm import tqdm
import argparse

def sample_smiles_from_gz(gz_files, target_count=200000, seed=42):
    """
    Efficiently sample SMILES from multiple .gz files using reservoir sampling.

    Args:
        gz_files: List of .smi.gz file paths
        target_count: Number of molecules to sample
        seed: Random seed

    Returns:
        List of (smiles, zinc_id) tuples
    """
    random.seed(seed)
    reservoir = []
    count = 0

    print(f"Sampling {target_count:,} molecules from {len(gz_files)} files...")

    for gz_file in tqdm(gz_files, desc="Processing files"):
        try:
            with gzip.open(gz_file, 'rt') as f:
                for line in f:
                    count += 1
                    line = line.strip()

                    if not line:
                        continue

                    # ZINC22 format: SMILES ZINC_ID
                    parts = line.split()
                    if len(parts) >= 2:
                        smiles = parts[0]
                        zinc_id = parts[1]

                        # Reservoir sampling
                        if len(reservoir) < target_count:
                            reservoir.append((smiles, zinc_id))
                        else:
                            j = random.randint(0, count - 1)
                            if j < target_count:
                                reservoir[j] = (smiles, zinc_id)

        except Exception as e:
            print(f"Warning: Error reading {gz_file}: {e}")
            continue

    print(f"\nProcessed {count:,} total molecules")
    print(f"Sampled {len(reservoir):,} molecules")

    return reservoir


def compute_properties(smiles_list):
    """
    Compute QED and SA scores for SMILES.

    Args:
        smiles_list: List of (smiles, zinc_id) tuples

    Returns:
        DataFrame with smiles, qed, sa columns
    """
    print(f"\nComputing properties for {len(smiles_list):,} molecules...")

    data = []
    invalid_count = 0

    for smiles, zinc_id in tqdm(smiles_list, desc="Computing properties"):
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            invalid_count += 1
            continue

        try:
            qed = QED.qed(mol)
            sa = sascorer.calculateScore(mol)

            data.append({
                'smiles': smiles,
                'zinc_id': zinc_id,
                'qed': qed,
                'sa': sa
            })

        except Exception as e:
            invalid_count += 1
            continue

    print(f"\nValid molecules: {len(data):,}")
    print(f"Invalid molecules: {invalid_count:,}")

    return pd.DataFrame(data)


def create_splits(df, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    """
    Create train/val/test splits.

    Args:
        df: DataFrame with molecular data
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed

    Returns:
        train_df, val_df, test_df
    """
    # Shuffle
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_df = df[:train_end]
    val_df = df[train_end:val_end]
    test_df = df[val_end:]

    return train_df, val_df, test_df


def main():
    parser = argparse.ArgumentParser(description="Prepare ZINC22 training data")
    parser.add_argument('--source-dir', type=str,
                        default='data/chemprop_source/zinc22',
                        help='Directory containing ZINC22 .smi.gz files')
    parser.add_argument('--output-dir', type=str,
                        default='data/chemprop_training_zinc22',
                        help='Output directory for training data')
    parser.add_argument('--max-molecules', type=int, default=200000,
                        help='Number of molecules to sample')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    print("=" * 60)
    print("ZINC22 Training Data Preparation")
    print("=" * 60)
    print(f"Source: {args.source_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Target molecules: {args.max_molecules:,}")
    print()

    # Find all .smi.gz files
    source_path = Path(args.source_dir)
    gz_files = list(source_path.glob("H*/*.smi.gz"))

    if not gz_files:
        print(f"No .smi.gz files found in {source_path}")
        return

    print(f"Found {len(gz_files)} .smi.gz files")
    print()

    # Sample molecules
    smiles_list = sample_smiles_from_gz(gz_files, args.max_molecules, args.seed)

    # Compute properties
    df = compute_properties(smiles_list)

    if len(df) == 0:
        print("No valid molecules found")
        return

    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    # Print statistics
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    print(f"Total molecules: {len(df):,}")
    print()
    print("QED statistics:")
    print(f"  Mean: {df['qed'].mean():.3f}")
    print(f"  Std:  {df['qed'].std():.3f}")
    print(f"  Min:  {df['qed'].min():.3f}")
    print(f"  Max:  {df['qed'].max():.3f}")
    print()
    print("SA statistics:")
    print(f"  Mean: {df['sa'].mean():.3f}")
    print(f"  Std:  {df['sa'].std():.3f}")
    print(f"  Min:  {df['sa'].min():.3f}")
    print(f"  Max:  {df['sa'].max():.3f}")
    print("=" * 60)
    print()

    # Create splits
    train_df, val_df, test_df = create_splits(df, seed=args.seed)

    print(f"Train set: {len(train_df):,} ({len(train_df)/len(df)*100:.1f}%)")
    print(f"Val set:   {len(val_df):,} ({len(val_df)/len(df)*100:.1f}%)")
    print(f"Test set:  {len(test_df):,} ({len(test_df)/len(df)*100:.1f}%)")
    print()

    # Save splits for QED
    train_df[['smiles', 'qed']].to_csv(output_path / 'qed_train.csv', index=False)
    val_df[['smiles', 'qed']].to_csv(output_path / 'qed_val.csv', index=False)
    test_df[['smiles', 'qed']].to_csv(output_path / 'qed_test.csv', index=False)

    # Save splits for SA
    train_df[['smiles', 'sa']].to_csv(output_path / 'sa_train.csv', index=False)
    val_df[['smiles', 'sa']].to_csv(output_path / 'sa_val.csv', index=False)
    test_df[['smiles', 'sa']].to_csv(output_path / 'sa_test.csv', index=False)

    # Save combined file
    df.to_csv(output_path / 'qed_sa_combined.csv', index=False)

    print("Training data saved to:")
    print(f"   {output_path}/qed_train.csv")
    print(f"   {output_path}/qed_val.csv")
    print(f"   {output_path}/qed_test.csv")
    print(f"   {output_path}/sa_train.csv")
    print(f"   {output_path}/sa_val.csv")
    print(f"   {output_path}/sa_test.csv")
    print(f"   {output_path}/qed_sa_combined.csv")
    print()
    print("=" * 60)
    print("Complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
