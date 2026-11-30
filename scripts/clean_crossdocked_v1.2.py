#!/usr/bin/env python
"""
Clean and filter CrossDocked v1.2 dataset.

Filters by RMSD threshold and extracts protein-ligand pairs.
Adapted for CrossDocked v1.2 format.
"""
import os
import shutil
import gzip
import pickle
import argparse
from tqdm.auto import tqdm

# Update this path based on actual v1.2 structure
# Check the downloaded data for the correct types file location
TYPES_FILENAME = 'types/it2_tt_v1.2_completeset_train0.types'

def main():
    parser = argparse.ArgumentParser(description='Clean and filter CrossDocked v1.2 dataset')
    parser.add_argument('--source', type=str, default='./data/CrossDocked2020_v1.2',
                       help='Source directory containing CrossDocked v1.2')
    parser.add_argument('--dest', type=str, required=True,
                       help='Destination directory for cleaned data')
    parser.add_argument('--rmsd_thr', type=float, default=1.0,
                       help='RMSD threshold (default: 1.0 Angstrom)')
    parser.add_argument('--types_file', type=str, default=None,
                       help='Override types file path (auto-detect if not specified)')
    args = parser.parse_args()

    # Create destination directory (cleanup if exists to ensure fresh start)
    if os.path.exists(args.dest):
        print(f"Warning: Destination {args.dest} exists. Cleaning up...")
        shutil.rmtree(args.dest)
    os.makedirs(args.dest, exist_ok=True)
    
    # Find types file
    if args.types_file:
        types_path = args.types_file
    else:
        # Try common locations for v1.2
        possible_types = [
            os.path.join(args.source, TYPES_FILENAME),
            os.path.join(args.source, 'types/it2_tt_completeset_train0.types'),
            os.path.join(args.source, 'it2_tt_v1.2_completeset_train0.types'),
        ]
        types_path = None
        for path in possible_types:
            if os.path.exists(path):
                types_path = path
                break
        
        if types_path is None:
            print(f"ERROR: Could not find types file. Tried:")
            for p in possible_types:
                print(f"  - {p}")
            print("\nPlease specify with --types_file")
            return
    
    print(f"Using types file: {types_path}")
    print(f"RMSD threshold: {args.rmsd_thr}")
    print(f"Source: {args.source}")
    print(f"Destination: {args.dest}")
    print()

    index = []
    skipped_missing = 0
    skipped_rmsd = 0
    
    with open(types_path, 'r') as f:
        lines = f.readlines()
        
    print(f"Processing {len(lines)} entries...")
    
    for ln in tqdm(lines):
        parts = ln.split()
        if len(parts) < 6:
            continue
            
        _, _, rmsd, protein_fn, ligand_fn, _ = parts[:6]
        rmsd = float(rmsd)
        
        # Filter by RMSD
        if rmsd > args.rmsd_thr:
            skipped_rmsd += 1
            continue

        # Extract ligand ID from filename
        # Format: path/to/ligand_<id>.sdf
        ligand_id = int(ligand_fn[ligand_fn.rfind('_')+1:ligand_fn.rfind('.')])

        # Construct file paths
        protein_fn = protein_fn[:protein_fn.rfind('_')] + '.pdb'
        ligand_raw_fn = ligand_fn[:ligand_fn.rfind('_')] + '.sdf.gz'  # v1.2 uses gzipped SDF
        
        protein_path = os.path.join(args.source, protein_fn)
        ligand_raw_path = os.path.join(args.source, ligand_raw_fn)
        
        # Check if files exist
        if not os.path.exists(protein_path):
            skipped_missing += 1
            continue
        if not os.path.exists(ligand_raw_path):
            skipped_missing += 1
            continue

        # Read ligand from gzipped SDF (extract specific conformer)
        try:
            with gzip.open(ligand_raw_path, 'rt') as f:
                ligand_sdf = f.read().split('$$$$\n')[ligand_id]
        except Exception as e:
            print(f"Error reading {ligand_raw_path}: {e}")
            skipped_missing += 1
            continue
        
        # Save filename includes ligand ID
        ligand_save_fn = ligand_fn[:ligand_fn.rfind('.')] + '.sdf'

        # Create destination paths
        protein_dest = os.path.join(args.dest, protein_fn)
        ligand_dest = os.path.join(args.dest, ligand_save_fn)
        
        # Create directories
        os.makedirs(os.path.dirname(protein_dest), exist_ok=True)
        os.makedirs(os.path.dirname(ligand_dest), exist_ok=True)
        
        # Copy protein file
        shutil.copyfile(protein_path, protein_dest)
        
        # Write ligand SDF
        with open(ligand_dest, 'w') as f:
            f.write(ligand_sdf)

        index.append((protein_fn, ligand_save_fn, rmsd))

    # Save index
    index_path = os.path.join(args.dest, 'index.pkl')
    with open(index_path, 'wb') as f:
        pickle.dump(index, f)

    print()
    print("="*60)
    print("CLEANING COMPLETE")
    print("="*60)
    print(f"Total entries processed: {len(lines)}")
    print(f"Kept (RMSD < {args.rmsd_thr}): {len(index)}")
    print(f"Skipped (RMSD > {args.rmsd_thr}): {skipped_rmsd}")
    print(f"Skipped (missing files): {skipped_missing}")
    print(f"Output directory: {args.dest}")
    print(f"Index file: {index_path}")

if __name__ == '__main__':
    main()
