#!/usr/bin/env python3
"""
Calculate binding site center and bounding box from active site residues.

This script helps determine the --center and --bbox-size parameters for molecule
generation by analyzing specified active site residues in a protein PDB file.

Examples:
    # Calculate center from specific residues
    python calculate_binding_site.py examples/3TOP.pdb --residues A:123 A:145 A:178

    # From a chain (all residues)
    python calculate_binding_site.py examples/1hny.pdb --chain A

    # From residue range
    python calculate_binding_site.py examples/3TOP.pdb --residues A:120-130 A:140-150

    # Include Cα atoms only (recommended for large pockets)
    python calculate_binding_site.py examples/3TOP.pdb --residues A:123 A:145 --atoms CA

    # Add padding to bounding box
    python calculate_binding_site.py examples/3TOP.pdb --residues A:123 --padding 5.0

Output:
    Prints the --center X Y Z and --bbox-size values for use with generate.py
"""

import argparse
import sys
from pathlib import Path
import numpy as np
from typing import List, Tuple, Optional

try:
    from Bio.PDB import PDBParser
except ImportError:
    print("Error: BioPython not installed. Install with: pip install biopython")
    sys.exit(1)


def parse_residue_spec(spec: str) -> List[Tuple[str, int]]:
    """
    Parse residue specification.

    Formats supported:
        - "A:123" -> chain A, residue 123
        - "A:120-130" -> chain A, residues 120-130
        - "123" -> residue 123 (any chain)

    Args:
        spec: Residue specification string

    Returns:
        List of (chain_id, residue_number) tuples
    """
    residues = []

    if ':' in spec:
        chain, res_part = spec.split(':')
        if '-' in res_part:
            # Range: A:120-130
            start, end = map(int, res_part.split('-'))
            residues.extend([(chain, i) for i in range(start, end + 1)])
        else:
            # Single: A:123
            residues.append((chain, int(res_part)))
    else:
        # No chain specified
        if '-' in spec:
            # Range without chain
            start, end = map(int, spec.split('-'))
            residues.extend([(None, i) for i in range(start, end + 1)])
        else:
            # Single residue without chain
            residues.append((None, int(spec)))

    return residues


def get_residue_coords(structure, residue_specs: List[Tuple[str, int]],
                       atom_names: Optional[List[str]] = None) -> np.ndarray:
    """
    Extract coordinates from specified residues.

    Args:
        structure: BioPython structure object
        residue_specs: List of (chain_id, residue_number) tuples
        atom_names: List of atom names to include (e.g., ['CA', 'CB']). If None, include all atoms.

    Returns:
        Nx3 array of coordinates
    """
    coords = []

    for model in structure:
        for chain in model:
            for residue in chain:
                res_id = residue.get_id()[1]
                chain_id = chain.get_id()

                # Check if this residue matches any specification
                for spec_chain, spec_res in residue_specs:
                    if spec_res == res_id and (spec_chain is None or spec_chain == chain_id):
                        # Extract atom coordinates
                        for atom in residue:
                            if atom_names is None or atom.get_name() in atom_names:
                                coords.append(atom.get_coord())
                        break

    if len(coords) == 0:
        raise ValueError(f"No atoms found matching residue specifications: {residue_specs}")

    return np.array(coords)


def get_chain_coords(structure, chain_id: str,
                     atom_names: Optional[List[str]] = None) -> np.ndarray:
    """
    Extract coordinates from all residues in a chain.

    Args:
        structure: BioPython structure object
        chain_id: Chain identifier
        atom_names: List of atom names to include. If None, include all atoms.

    Returns:
        Nx3 array of coordinates
    """
    coords = []

    for model in structure:
        for chain in model:
            if chain.get_id() == chain_id:
                for residue in chain:
                    for atom in residue:
                        if atom_names is None or atom.get_name() in atom_names:
                            coords.append(atom.get_coord())

    if len(coords) == 0:
        raise ValueError(f"No atoms found in chain {chain_id}")

    return np.array(coords)


def calculate_bounding_box(coords: np.ndarray, padding: float = 0.0) -> Tuple[np.ndarray, float]:
    """
    Calculate geometric center and bounding box size.

    Args:
        coords: Nx3 array of coordinates
        padding: Additional padding to add to bounding box (Angstroms)

    Returns:
        Tuple of (center, bbox_size)
            - center: (x, y, z) coordinates
            - bbox_size: maximum dimension + padding
    """
    center = coords.mean(axis=0)

    # Calculate dimensions
    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)
    dimensions = max_coords - min_coords

    # Take maximum dimension and add padding
    bbox_size = dimensions.max() + 2 * padding

    return center, bbox_size


def main():
    parser = argparse.ArgumentParser(
        description="Calculate binding site center from active site residues",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # From specific residues
  %(prog)s protein.pdb --residues A:123 A:145 B:67

  # From residue range
  %(prog)s protein.pdb --residues A:120-130

  # From entire chain
  %(prog)s protein.pdb --chain A

  # Cα atoms only (recommended)
  %(prog)s protein.pdb --residues A:123 A:145 --atoms CA

  # With custom padding
  %(prog)s protein.pdb --residues A:123 --padding 5.0
        """
    )

    parser.add_argument("pdb_file", type=str, help="Path to PDB file")
    parser.add_argument("--residues", type=str, nargs='+',
                       help="Residue specifications (e.g., A:123 A:145 or A:120-130)")
    parser.add_argument("--chain", type=str,
                       help="Use all residues from specified chain")
    parser.add_argument("--atoms", type=str, nargs='+',
                       help="Atom names to include (default: all atoms). Common: CA CB")
    parser.add_argument("--padding", type=float, default=2.0,
                       help="Padding to add to bounding box in Angstroms (default: 2.0)")
    parser.add_argument("--output-format", type=str, choices=['cli', 'python', 'json'],
                       default='cli', help="Output format (default: cli)")

    args = parser.parse_args()

    # Validate inputs
    if not args.residues and not args.chain:
        parser.error("Must specify either --residues or --chain")

    if args.residues and args.chain:
        parser.error("Cannot specify both --residues and --chain")

    # Check file exists
    pdb_path = Path(args.pdb_file)
    if not pdb_path.exists():
        print(f"Error: PDB file not found: {pdb_path}")
        sys.exit(1)

    # Parse PDB file
    print(f"Reading PDB file: {pdb_path}")
    parser_pdb = PDBParser(QUIET=True)
    structure = parser_pdb.get_structure('protein', str(pdb_path))

    # Extract coordinates
    try:
        if args.chain:
            print(f"Extracting coordinates from chain: {args.chain}")
            coords = get_chain_coords(structure, args.chain, atom_names=args.atoms)
            print(f"   Found {len(coords)} atoms")
        else:
            # Parse residue specifications
            residue_specs = []
            for spec in args.residues:
                residue_specs.extend(parse_residue_spec(spec))

            print(f"Extracting coordinates from {len(residue_specs)} residue(s)")
            coords = get_residue_coords(structure, residue_specs, atom_names=args.atoms)
            print(f"   Found {len(coords)} atoms")

    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Calculate bounding box
    center, bbox_size = calculate_bounding_box(coords, padding=args.padding)

    # Output results
    print(f"\nBinding site calculated:")
    print(f"   Center: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f})")
    print(f"   Bounding box size: {bbox_size:.3f} Å")
    print(f"   Padding: {args.padding:.1f} Å")

    print("\n" + "="*70)

    if args.output_format == 'cli':
        print("Use these flags with gemini_mol.cli.generate:")
        print(f"\n--center {center[0]:.3f} {center[1]:.3f} {center[2]:.3f} --bbox-size {bbox_size:.3f}")
        print("\nExample:")
        print(f"python -m gemini_mol.cli.generate \\")
        print(f"  --model-path outputs/best_model.pth \\")
        print(f"  --config configs/gen_standard.yaml \\")
        print(f"  --target-proteins {pdb_path} \\")
        print(f"  --center {center[0]:.3f} {center[1]:.3f} {center[2]:.3f} \\")
        print(f"  --bbox-size {bbox_size:.3f} \\")
        print(f"  --num-molecules 100 \\")
        print(f"  --output-dir generated_molecules")

    elif args.output_format == 'python':
        print("Python dict format:")
        print(f"""
{{
    "center": [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}],
    "bbox_size": {bbox_size:.3f}
}}
""")

    elif args.output_format == 'json':
        import json
        result = {
            "pdb_file": str(pdb_path),
            "center": [float(center[0]), float(center[1]), float(center[2])],
            "bbox_size": float(bbox_size),
            "padding": args.padding,
            "num_atoms": len(coords)
        }
        print(json.dumps(result, indent=2))

    print("="*70)


if __name__ == "__main__":
    main()
