#!/usr/bin/env python3
"""
Download and prepare molecular datasets for Chemprop QED/SA training.

Supports:
- QM9 (134K molecules) - automatic download
- ZINC15 (customizable) - manual download with instructions
- PubChem - instructions provided
"""

import argparse
import gzip
import logging
import shutil
import tarfile
from pathlib import Path
from typing import List, Tuple
import urllib.request

import pandas as pd
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def compute_qed_sa(smiles: str) -> Tuple[float, float]:
    """
    Compute QED and SA scores using RDKit.

    Args:
        smiles: SMILES string

    Returns:
        Tuple of (qed_score, sa_score)
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import QED
        from rdkit.Contrib.SA_Score import sascorer

        # Validate SMILES first
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None

        # Sanitize molecule to catch valence errors
        try:
            Chem.SanitizeMol(mol)
        except:
            return None, None

        # Re-canonicalize SMILES to ensure validity
        canonical_smiles = Chem.MolToSmiles(mol)
        mol = Chem.MolFromSmiles(canonical_smiles)
        if mol is None:
            return None, None

        # Compute QED (0-1, higher is better)
        qed_score = QED.qed(mol)

        # Compute SA score (1-10, lower is better/easier)
        sa_score = sascorer.calculateScore(mol)

        return qed_score, sa_score

    except Exception as e:
        logger.debug(f"Error computing QED/SA for {smiles}: {e}")
        return None, None


def download_qm9(output_dir: Path) -> Path:
    """
    Download QM9 dataset (134K molecules).

    Args:
        output_dir: Directory to save dataset

    Returns:
        Path to extracted SDF files
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    url = "http://deepchem.io.s3-website-us-west-1.amazonaws.com/datasets/gdb9.tar.gz"
    tar_path = output_dir / "gdb9.tar.gz"

    logger.info(f"Downloading QM9 dataset from {url}")

    # Download with progress bar
    with urllib.request.urlopen(url) as response:
        total_size = int(response.headers.get('Content-Length', 0))

        with open(tar_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                while True:
                    chunk = response.read(8192)
                    if not chunk:
                        break
                    f.write(chunk)
                    pbar.update(len(chunk))

    logger.info("Extracting QM9 dataset...")
    with tarfile.open(tar_path, 'r:gz') as tar:
        tar.extractall(output_dir)

    logger.info(f"QM9 downloaded to {output_dir}")

    # Find SDF files
    sdf_files = list(output_dir.glob("**/*.sdf"))
    if sdf_files:
        return sdf_files[0].parent

    return output_dir


def extract_smiles_from_sdf(sdf_path: Path) -> List[str]:
    """
    Extract SMILES from SDF file.

    Args:
        sdf_path: Path to SDF file

    Returns:
        List of SMILES strings
    """
    try:
        from rdkit import Chem

        smiles_list = []

        suppl = Chem.SDMolSupplier(str(sdf_path))
        for mol in tqdm(suppl, desc=f"Reading {sdf_path.name}"):
            if mol is not None:
                smiles = Chem.MolToSmiles(mol)
                if smiles:
                    smiles_list.append(smiles)

        return smiles_list

    except Exception as e:
        logger.error(f"Error reading SDF file {sdf_path}: {e}")
        return []


def extract_smiles_from_zinc_sdf_gz(sdf_gz_path: Path, max_molecules: int = None) -> List[str]:
    """
    Extract SMILES from ZINC15 .sdf.gz file.

    Args:
        sdf_gz_path: Path to gzipped SDF file
        max_molecules: Maximum number of molecules to extract

    Returns:
        List of SMILES strings
    """
    try:
        from rdkit import Chem

        smiles_list = []

        logger.info(f"Reading {sdf_gz_path.name}")

        with gzip.open(sdf_gz_path, 'rb') as f:
            suppl = Chem.ForwardSDMolSupplier(f)

            for i, mol in enumerate(suppl):
                if max_molecules and i >= max_molecules:
                    break

                if mol is not None:
                    smiles = Chem.MolToSmiles(mol)
                    if smiles:
                        smiles_list.append(smiles)

                if (i + 1) % 10000 == 0:
                    logger.info(f"  Processed {i+1} molecules, extracted {len(smiles_list)} SMILES")

        return smiles_list

    except Exception as e:
        logger.error(f"Error reading SDF.gz file {sdf_gz_path}: {e}")
        return []


def prepare_training_data(
    smiles_list: List[str],
    output_dir: Path,
    train_split: float = 0.8,
    val_split: float = 0.1
):
    """
    Prepare Chemprop training data from SMILES.

    Args:
        smiles_list: List of SMILES strings
        output_dir: Output directory for CSV files
        train_split: Fraction for training set
        val_split: Fraction for validation set (rest is test)
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Computing QED and SA scores for {len(smiles_list)} molecules...")

    data = []
    for smiles in tqdm(smiles_list, desc="Computing scores"):
        qed, sa = compute_qed_sa(smiles)

        if qed is not None and sa is not None:
            data.append({
                'smiles': smiles,
                'qed': qed,
                'sa': sa
            })

    if not data:
        logger.error("No valid QED/SA scores computed")
        return

    # Create DataFrame
    df = pd.DataFrame(data)

    # Remove duplicates
    df = df.drop_duplicates(subset=['smiles'])

    logger.info(f"Computed scores for {len(df)} unique molecules")
    logger.info(f"   QED range: {df['qed'].min():.3f} - {df['qed'].max():.3f}")
    logger.info(f"   SA range: {df['sa'].min():.3f} - {df['sa'].max():.3f}")

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Split train/val/test
    n_train = int(len(df) * train_split)
    n_val = int(len(df) * val_split)

    df_train = df.iloc[:n_train]
    df_val = df.iloc[n_train:n_train+n_val]
    df_test = df.iloc[n_train+n_val:]

    # Save QED data
    qed_train_path = output_dir / 'qed_train.csv'
    qed_val_path = output_dir / 'qed_val.csv'
    qed_test_path = output_dir / 'qed_test.csv'

    df_train[['smiles', 'qed']].to_csv(qed_train_path, index=False)
    df_val[['smiles', 'qed']].to_csv(qed_val_path, index=False)
    df_test[['smiles', 'qed']].to_csv(qed_test_path, index=False)

    logger.info(f"QED training data: {qed_train_path} ({len(df_train)} samples)")
    logger.info(f"QED validation data: {qed_val_path} ({len(df_val)} samples)")
    logger.info(f"QED test data: {qed_test_path} ({len(df_test)} samples)")

    # Save SA data
    sa_train_path = output_dir / 'sa_train.csv'
    sa_val_path = output_dir / 'sa_val.csv'
    sa_test_path = output_dir / 'sa_test.csv'

    df_train[['smiles', 'sa']].to_csv(sa_train_path, index=False)
    df_val[['smiles', 'sa']].to_csv(sa_val_path, index=False)
    df_test[['smiles', 'sa']].to_csv(sa_test_path, index=False)

    logger.info(f"SA training data: {sa_train_path} ({len(df_train)} samples)")
    logger.info(f"SA validation data: {sa_val_path} ({len(df_val)} samples)")
    logger.info(f"SA test data: {sa_test_path} ({len(df_test)} samples)")

    # Save combined for reference
    combined_path = output_dir / 'qed_sa_combined.csv'
    df.to_csv(combined_path, index=False)
    logger.info(f"Combined data: {combined_path}")

    # Print summary
    print("\n" + "="*60)
    print("Training Data Summary")
    print("="*60)
    print(f"Total molecules: {len(df)}")
    print(f"Training set: {len(df_train)} ({train_split*100:.0f}%)")
    print(f"Validation set: {len(df_val)} ({val_split*100:.0f}%)")
    print(f"Test set: {len(df_test)} ({(1-train_split-val_split)*100:.0f}%)")
    print(f"\nQED statistics:")
    print(f"  Mean: {df['qed'].mean():.3f}")
    print(f"  Std:  {df['qed'].std():.3f}")
    print(f"  Min:  {df['qed'].min():.3f}")
    print(f"  Max:  {df['qed'].max():.3f}")
    print(f"\nSA statistics:")
    print(f"  Mean: {df['sa'].mean():.3f}")
    print(f"  Std:  {df['sa'].std():.3f}")
    print(f"  Min:  {df['sa'].min():.3f}")
    print(f"  Max:  {df['sa'].max():.3f}")
    print("="*60)


def print_zinc15_instructions():
    """Print instructions for downloading ZINC15 data."""
    print("\n" + "="*60)
    print("ZINC15 Download Instructions")
    print("="*60)
    print("\n1. Visit: https://zinc15.docking.org/tranches/home/")
    print("\n2. Select tranches based on your criteria:")
    print("   - Recommended: 'drug-like' tranches")
    print("   - MW: 200-500")
    print("   - LogP: -1 to 5")
    print("   - RBONDS: 0-8")
    print("\n3. Download .sdf.gz files to data/zinc15/")
    print("\n4. Run this script with --source zinc15")
    print("\nExample for quick start (1M molecules):")
    print("  wget https://zinc15.docking.org/tranches/AA/AAAA.sdf.gz -P data/zinc15/")
    print("  wget https://zinc15.docking.org/tranches/AA/AAAB.sdf.gz -P data/zinc15/")
    print("\nFor larger dataset, download multiple tranches.")
    print("="*60 + "\n")


def print_pubchem_instructions():
    """Print instructions for downloading PubChem data."""
    print("\n" + "="*60)
    print("PubChem Download Instructions")
    print("="*60)
    print("\n1. Visit: https://pubchem.ncbi.nlm.nih.gov/")
    print("\n2. Search for 'small molecule' or specific criteria")
    print("\n3. Download results as SDF file:")
    print("   - Click 'Download' → 'SDF'")
    print("   - Save to data/pubchem/")
    print("\n4. Run this script with --source pubchem")
    print("\nNote: PubChem is very large. Consider filtering:")
    print("  - Molecular weight < 500")
    print("  - Drug-like properties")
    print("  - Bioactive compounds only")
    print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare molecular data for Chemprop training"
    )
    parser.add_argument(
        '--source',
        type=str,
        choices=['qm9', 'zinc15', 'pubchem'],
        default='qm9',
        help='Data source (default: qm9)'
    )
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/chemprop_source',
        help='Directory for raw data (default: data/chemprop_source)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/chemprop_training',
        help='Output directory for training CSVs (default: data/chemprop_training)'
    )
    parser.add_argument(
        '--max-molecules',
        type=int,
        default=None,
        help='Maximum molecules to process (default: all)'
    )
    parser.add_argument(
        '--train-split',
        type=float,
        default=0.8,
        help='Training set fraction (default: 0.8)'
    )
    parser.add_argument(
        '--val-split',
        type=float,
        default=0.1,
        help='Validation set fraction (default: 0.1)'
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    if args.source == 'qm9':
        logger.info("Downloading QM9 dataset (134K molecules)...")
        sdf_dir = download_qm9(data_dir / 'qm9')

        # Find all SDF files
        sdf_files = list(sdf_dir.glob("**/*.sdf"))
        logger.info(f"Found {len(sdf_files)} SDF files")

        # Extract SMILES
        all_smiles = []
        for sdf_file in sdf_files:
            smiles = extract_smiles_from_sdf(sdf_file)
            all_smiles.extend(smiles)

            if args.max_molecules and len(all_smiles) >= args.max_molecules:
                all_smiles = all_smiles[:args.max_molecules]
                break

        logger.info(f"Extracted {len(all_smiles)} SMILES from QM9")

        # Prepare training data
        prepare_training_data(all_smiles, output_dir, args.train_split, args.val_split)

    elif args.source == 'zinc15':
        zinc_dir = data_dir / 'zinc15'

        if not zinc_dir.exists() or not list(zinc_dir.glob("*.sdf.gz")):
            print_zinc15_instructions()
            logger.error(f"No ZINC15 .sdf.gz files found in {zinc_dir}")
            logger.error("Please download ZINC15 tranches first (see instructions above)")
            return

        # Process all .sdf.gz files
        sdf_gz_files = list(zinc_dir.glob("*.sdf.gz"))
        logger.info(f"Found {len(sdf_gz_files)} ZINC15 .sdf.gz files")

        all_smiles = []
        for sdf_gz_file in sdf_gz_files:
            max_per_file = args.max_molecules - len(all_smiles) if args.max_molecules else None
            smiles = extract_smiles_from_zinc_sdf_gz(sdf_gz_file, max_per_file)
            all_smiles.extend(smiles)

            if args.max_molecules and len(all_smiles) >= args.max_molecules:
                break

        logger.info(f"Extracted {len(all_smiles)} SMILES from ZINC15")

        # Prepare training data
        prepare_training_data(all_smiles, output_dir, args.train_split, args.val_split)

    elif args.source == 'pubchem':
        pubchem_dir = data_dir / 'pubchem'

        if not pubchem_dir.exists() or not list(pubchem_dir.glob("*.sdf")):
            print_pubchem_instructions()
            logger.error(f"No PubChem .sdf files found in {pubchem_dir}")
            logger.error("Please download PubChem data first (see instructions above)")
            return

        # Process all SDF files
        sdf_files = list(pubchem_dir.glob("*.sdf"))
        logger.info(f"Found {len(sdf_files)} PubChem SDF files")

        all_smiles = []
        for sdf_file in sdf_files:
            smiles = extract_smiles_from_sdf(sdf_file)
            all_smiles.extend(smiles)

            if args.max_molecules and len(all_smiles) >= args.max_molecules:
                all_smiles = all_smiles[:args.max_molecules]
                break

        logger.info(f"Extracted {len(all_smiles)} SMILES from PubChem")

        # Prepare training data
        prepare_training_data(all_smiles, output_dir, args.train_split, args.val_split)


if __name__ == '__main__':
    main()
