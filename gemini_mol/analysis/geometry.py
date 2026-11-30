import numpy as np
from rdkit import Chem
from scipy.spatial.distance import cdist
from typing import Dict, List, Tuple, Optional, Union

# Constants for stability check
ATOM_ENCODER = {'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'P': 15, 'S': 16, 'Cl': 17}
ATOM_DECODER = {v: k for k, v in ATOM_ENCODER.items()}

# Bond lengths (approximate)
BONDS1 = {'H': {'H': 74, 'C': 109, 'N': 101, 'O': 96, 'F': 92, 'P': 144, 'S': 134, 'Cl': 127},
          'C': {'H': 109, 'C': 154, 'N': 147, 'O': 143, 'F': 135, 'P': 184, 'S': 182, 'Cl': 177},
          'N': {'H': 101, 'C': 147, 'N': 145, 'O': 140, 'F': 136, 'P': 177, 'S': 168, 'Cl': 175},
          'O': {'H': 96, 'C': 143, 'N': 140, 'O': 148, 'F': 142, 'P': 163, 'S': 151, 'Cl': 164},
          'F': {'H': 92, 'C': 135, 'N': 136, 'O': 142, 'F': 142, 'P': 156, 'S': 158, 'Cl': 166},
          'P': {'H': 144, 'C': 184, 'N': 177, 'O': 163, 'F': 156, 'P': 221, 'S': 210, 'Cl': 203},
          'S': {'H': 134, 'C': 182, 'N': 168, 'O': 151, 'F': 158, 'P': 210, 'S': 204, 'Cl': 207},
          'Cl': {'H': 127, 'C': 177, 'N': 175, 'O': 164, 'F': 166, 'P': 203, 'S': 207, 'Cl': 199}}

ALLOWED_BONDS = {'H': 1, 'C': 4, 'N': 3, 'O': 2, 'F': 1, 'P': 5, 'S': 6, 'Cl': 1} # Adjusted S to 6 for sulfates
MARGIN1 = 10

VDW_RADII = {
    1: 1.2, 6: 1.7, 7: 1.55, 8: 1.52, 9: 1.47, 15: 1.8, 16: 1.8, 17: 2.27, 35: 1.85
}

class GeometryValidator:
    """
    Validates geometric viability of generated molecules.
    """

    @staticmethod
    def _get_coords_and_elements(mol: Chem.Mol) -> Tuple[np.ndarray, np.ndarray]:
        """Extract positions and atomic numbers."""
        conf = mol.GetConformer()
        pos = conf.GetPositions()
        elements = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
        return pos, elements

    @staticmethod
    def check_stability(mol: Chem.Mol) -> Dict[str, float]:
        """
        Check if molecule bond lengths are chemically plausible.
        """
        if mol is None: return {'stability_score': 0.0}
        
        pos, elements = GeometryValidator._get_coords_and_elements(mol)
        num_atoms = len(elements)
        if num_atoms < 2: return {'stability_score': 1.0}

        bond_counts = np.zeros(num_atoms, dtype=int)
        
        for i in range(num_atoms):
            for j in range(i + 1, num_atoms):
                p1 = pos[i]
                p2 = pos[j]
                dist = np.linalg.norm(p1 - p2) * 100 # Convert to pm
                
                elem1 = ATOM_DECODER.get(elements[i], 'C')
                elem2 = ATOM_DECODER.get(elements[j], 'C')
                
                # Check if bond exists (distance < bond_length + margin)
                # Fallback to C-C if unknown
                ref_len = BONDS1.get(elem1, {}).get(elem2, 154)
                
                if dist < ref_len + MARGIN1:
                    bond_counts[i] += 1
                    bond_counts[j] += 1

        stable_atoms = 0
        for i, elem_idx in enumerate(elements):
            elem = ATOM_DECODER.get(elem_idx, 'C')
            max_bonds = ALLOWED_BONDS.get(elem, 4)
            if 0 < bond_counts[i] <= max_bonds:
                stable_atoms += 1
            elif bond_counts[i] == 0 and num_atoms == 1:
                stable_atoms += 1
                
        return {
            'stability_score': stable_atoms / num_atoms,
            'stable_atoms': stable_atoms,
            'total_atoms': num_atoms
        }

    @staticmethod
    def check_clashes(mol: Chem.Mol, protein_pdb: Optional[str] = None, tolerance: float = 0.4) -> Dict[str, float]:
        """
        Check for steric clashes (internal and protein-ligand).
        """
        if mol is None: return {}
        
        lig_pos, lig_elems = GeometryValidator._get_coords_and_elements(mol)
        
        # 1. Ligand Internal Clashes (ignore bonded)
        # Get adjacency matrix from RDKit to ignore bonded atoms
        adj = Chem.GetAdjacencyMatrix(mol)
        # Mask bonded and self
        mask = (~adj.astype(bool)) ^ np.eye(len(lig_pos), dtype=bool)
        lig_radii = np.array([VDW_RADII.get(e, 1.5) for e in lig_elems])
        dists = cdist(lig_pos, lig_pos)
        vdw_sums = lig_radii[:, None] + lig_radii[None, :] - tolerance
        clashes = (dists < vdw_sums) & mask
        # Since matrix is symmetric and we want unique pairs, divide by 2
        num_internal_clashes = np.sum(clashes) / 2
        
        result = {'internal_clashes': num_internal_clashes}
        
        # 2. Protein-Ligand Clashes
        if protein_pdb:
            try:
                # Simple PDB parser for coordinates
                prot_pos = []
                prot_elems = []
                with open(protein_pdb, 'r') as f:
                    for line in f:
                        if line.startswith('ATOM') or line.startswith('HETATM'):
                            try:
                                x = float(line[30:38])
                                y = float(line[38:46])
                                z = float(line[46:54])
                                # Simple element parsing
                                elem_sym = line[76:78].strip().title()
                                if not elem_sym: elem_sym = line[12:14].strip()[0] # Fallback to atom name
                                elem_num = ATOM_ENCODER.get(elem_sym, 6)
                                
                                prot_pos.append([x, y, z])
                                prot_elems.append(elem_num)
                            except:
                                continue
                                
                if prot_pos:
                    prot_pos = np.array(prot_pos)
                    prot_elems = np.array(prot_elems)
                    prot_radii = np.array([VDW_RADII.get(e, 1.5) for e in prot_elems])
                    
                    pl_dists = cdist(lig_pos, prot_pos)
                    pl_vdw_sums = lig_radii[:, None] + prot_radii[None, :] - tolerance
                    
                    pl_clashes = pl_dists < pl_vdw_sums
                    result['protein_clashes'] = np.sum(pl_clashes)
            except Exception as e:
                result['protein_clashes_error'] = 1.0
                
        return result
