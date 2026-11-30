#!/usr/bin/env python
"""
Extract binding pockets from protein structures.

Clips proteins to a specified radius around the ligand center of mass.
"""
import os
import argparse
import pickle
from tqdm.auto import tqdm
from Bio.PDB import PDBParser, PDBIO, Select
import numpy as np
from rdkit import Chem

class PocketSelector(Select):
    """Select atoms within radius of ligand center."""
    
    def __init__(self, ligand_center, radius):
        self.ligand_center = np.array(ligand_center)
        self.radius = radius
    
    def accept_atom(self, atom):
        """Accept atom if within radius of ligand center."""
        atom_coord = np.array(atom.get_coord())
        distance = np.linalg.norm(atom_coord - self.ligand_center)
        return distance <= self.radius

def get_ligand_center(sdf_path):
    """Get center of mass of ligand from SDF file."""
    mol = Chem.SDMolSupplier(sdf_path, removeHs=False)[0]
    if mol is None:
        raise ValueError(f"Could not read molecule from {sdf_path}")
    
    conf = mol.GetConformer()
    coords = []
    for i in range(mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(i)
        coords.append([pos.x, pos.y, pos.z])
    
    return np.mean(coords, axis=0)

def extract_pocket(protein_path, ligand_path, output_path, radius):
    """Extract pocket from protein around ligand."""
    # Get ligand center
    ligand_center = get_ligand_center(ligand_path)
    
    # Parse protein
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('protein', protein_path)
    
    # Select pocket atoms
    selector = PocketSelector(ligand_center, radius)
    
    # Write pocket
    io = PDBIO()
    io.set_structure(structure)
    io.save(output_path, selector)

def main():
    parser = argparse.ArgumentParser(description='Extract binding pockets from proteins')
    parser.add_argument('--source', type=str, required=True,
                       help='Source directory with cleaned data')
    parser.add_argument('--dest', type=str, required=True,
                       help='Destination directory for pockets')
    parser.add_argument('--pocket_radius', type=float, default=10.0,
                       help='Pocket radius in Angstroms (default: 10.0)')
    args = parser.parse_args()

    os.makedirs(args.dest, exist_ok=False)
    
    # Load index
    index_path = os.path.join(args.source, 'index.pkl')
    with open(index_path, 'rb') as f:
        index = pickle.load(f)
    
    print(f"Extracting pockets for {len(index)} protein-ligand pairs...")
    print(f"Pocket radius: {args.pocket_radius} Angstroms")
    print()
    
    new_index = []
    failed = 0
    
    for protein_fn, ligand_fn, rmsd in tqdm(index):
        try:
            protein_path = os.path.join(args.source, protein_fn)
            ligand_path = os.path.join(args.source, ligand_fn)
            
            # Create output paths
            protein_dest = os.path.join(args.dest, protein_fn)
            ligand_dest = os.path.join(args.dest, ligand_fn)
            
            os.makedirs(os.path.dirname(protein_dest), exist_ok=True)
            os.makedirs(os.path.dirname(ligand_dest), exist_ok=True)
            
            # Extract pocket
            extract_pocket(protein_path, ligand_path, protein_dest, args.pocket_radius)
            
            # Copy ligand
            import shutil
            shutil.copyfile(ligand_path, ligand_dest)
            
            new_index.append((protein_fn, ligand_fn, rmsd))
            
        except Exception as e:
            print(f"Failed to process {protein_fn}: {e}")
            failed += 1
            continue
    
    # Save new index
    index_path = os.path.join(args.dest, 'index.pkl')
    with open(index_path, 'wb') as f:
        pickle.dump(new_index, f)
    
    print()
    print("="*60)
    print("POCKET EXTRACTION COMPLETE")
    print("="*60)
    print(f"Successfully processed: {len(new_index)}")
    print(f"Failed: {failed}")
    print(f"Output directory: {args.dest}")

if __name__ == '__main__':
    main()
