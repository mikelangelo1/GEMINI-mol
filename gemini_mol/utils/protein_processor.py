"""
 Protein processing module for GEMINI-Mol.

This module contains protein processing functionality that
provide a consistent interface for protein pocket extraction, analysis, 
and data conversion.
"""

import os
import numpy as np
import torch
from typing import Dict, List, Tuple, Optional, Union, Any
from dataclasses import dataclass
import json
import warnings
from pathlib import Path
import logging

try:
    from Bio import PDB
    from Bio.PDB import PDBIO
    from Bio.PDB.PDBExceptions import PDBConstructionWarning
    from Bio.PDB.Selection import unfold_entities
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from easydict import EasyDict
except ImportError as e:
    print(f"Warning: Some dependencies not found: {e}")
    print("Install with: pip install biopython rdkit-pypi")

# Suppress biopython warnings
warnings.simplefilter('ignore', PDBConstructionWarning)

logger = logging.getLogger(__name__)


@dataclass
class PocketResidue:
    """Represents a residue in a protein pocket"""
    residue_id: int
    residue_name: str
    chain_id: str
    coordinates: np.ndarray
    atoms: List[Dict]


@dataclass
class ProteinPocket:
    """Represents a protein binding pocket"""
    pocket_id: str
    center: np.ndarray
    residues: List[PocketResidue]
    volume: Optional[float] = None
    surface_area: Optional[float] = None
    properties: Optional[Dict] = None


class ProteinProcessor:
    """
    Unified protein processor for GEMINI-Mol.
    
    This class provides protein processing functionality from multiple sources
    to maintain consistent interface for protein pocket extraction, analysis,
    and data conversion. It eliminates DRY violations by centralizing all protein
    processing logic.
    """
    
    # Amino acid indices for protein processing
    AMINO_ACID_INDICES = {
        'ALA': 0, 'ARG': 1, 'ASN': 2, 'ASP': 3, 'CYS': 4,
        'GLN': 5, 'GLU': 6, 'GLY': 7, 'HIS': 8, 'ILE': 9,
        'LEU': 10, 'LYS': 11, 'MET': 12, 'PHE': 13, 'PRO': 14,
        'SER': 15, 'THR': 16, 'TRP': 17, 'TYR': 18, 'VAL': 19
    }
    
    def __init__(self, data_dir: str = "./protein_data"):
        """
        Initialize the protein processor.
        
        Args:
            data_dir: Directory containing protein structure files
        """
        self.data_dir = Path(data_dir)
        self.pdb_parser = PDB.PDBParser(QUIET=True)
        self.periodic_table = Chem.GetPeriodicTable() if Chem else None
        
        logger.info(f"Initialized ProteinProcessor with data directory: {self.data_dir}")
    
    def load_protein_pocket(
        self,
        pdb_path: str,
        center: Optional[Union[List[float], Tuple[float, ...], np.ndarray]] = None,
        bbox_size: float = 20.0,
        remove_hydrogens: bool = True,
        max_atoms: int = 1000,
        format_type: str = "auto",
        output_format: str = "gemini_mol"
    ) -> Union[Dict[str, Any], ProteinPocket]:
        """
        Load a protein pocket from PDB file.
        
        Args:
            pdb_path: Path to the PDB file
            center: Center coordinates of the pocket (x, y, z)
            bbox_size: Size of bounding box around center
            remove_hydrogens: Whether to remove hydrogen atoms
            max_atoms: Maximum number of atoms to include
            format_type: File format (auto-detected from extension)
            output_format: Output format ("gemini_mol" or "protein_pocket")
            
        Returns:
            Protein data in the specified format
            
        Raises:
            FileNotFoundError: If pocket file doesn't exist
            ValueError: If unsupported format or invalid data
        """
        
        pdb_path = Path(pdb_path)
        
        if not pdb_path.exists():
            raise FileNotFoundError(f"PDB file not found: {pdb_path}")
        
        # Determine format if not specified
        if format_type == "auto":
            format_type = self._detect_format(str(pdb_path))
        
        if format_type.lower() != "pdb":
            raise ValueError(f"Currently only PDB format is supported, got: {format_type}")
        
        # Load protein pocket
        protein_data = self._load_from_pdb(
            str(pdb_path), center, bbox_size, remove_hydrogens, max_atoms
        )
        
        # Convert to requested output format
        if output_format == "gemini_mol":
            return self._convert_to_gemini_mol_format(protein_data)
        elif output_format == "protein_pocket":
            return self._convert_to_protein_pocket_format(protein_data)
        else:
            raise ValueError(f"Unsupported output format: {output_format}")
    
    def _load_from_pdb(
        self,
        file_path: str,
        center: Optional[Union[List[float], Tuple[float, ...], np.ndarray]] = None,
        bbox_size: float = 20.0,
        remove_hydrogens: bool = True,
        max_atoms: int = 1000
    ) -> Dict[str, Any]:
        """
        Load protein pocket from PDB file.
        
        Args:
            file_path: Path to PDB file
            center: Center coordinates of pocket
            bbox_size: Size of bounding box
            remove_hydrogens: Whether to remove hydrogen atoms
            max_atoms: Maximum number of atoms
            
        Returns:
            Dictionary with protein data
        """
        
        try:
            # Parse PDB structure
            structure = self.pdb_parser.get_structure("protein", file_path)
            model = structure[0]  # Get first model
            
            # Handle center coordinates
            if center is None:
                all_coords = []
                for atom in model.get_atoms():
                    all_coords.append(atom.coord)
                center = np.mean(all_coords, axis=0)
            else:
                center = np.array(center, dtype=np.float32)
            
            # Validate center coordinates
            all_coords = []
            for atom in model.get_atoms():
                all_coords.append(atom.coord)
            
            if len(all_coords) > 0:
                geometric_center = np.mean(all_coords, axis=0)
                # If provided center is too far from geometric center, use geometric center
                if np.linalg.norm(center - geometric_center) > bbox_size:
                    logger.warning(f"Provided center {center} is far from geometric center {geometric_center}")
                    logger.warning(f"Using geometric center instead")
                    center = geometric_center
            
            # Extract protein data
            protein_dict = self._extract_protein_data(
                model, center, bbox_size, remove_hydrogens, max_atoms
            )
            
            # Add metadata
            protein_dict['protein_id'] = Path(file_path).stem
            protein_dict['center'] = center.tolist()
            protein_dict['bbox_size'] = bbox_size
            protein_dict['source_file'] = file_path
            
            return protein_dict
            
        except Exception as e:
            raise ValueError(f"Failed to load protein from {file_path}: {str(e)}")
    
    def _extract_protein_data(
        self,
        model: Any,
        center: np.ndarray,
        bbox_size: float,
        remove_hydrogens: bool,
        max_atoms: int
    ) -> Dict[str, Any]:
        """
        Extract protein data from PDB model.
        
        Args:
            model: PDB model object
            center: Center point of bounding box
            bbox_size: Size of bounding box
            remove_hydrogens: Whether to remove hydrogen atoms
            max_atoms: Maximum number of atoms
            
        Returns:
            Dictionary containing protein data
        """
        
        protein_dict = {
            'element': [],
            'pos': [],
            'is_backbone': [],
            'atom_to_aa_type': [],
            'atom_name': [],
            'residue_name': [],
            'chain_id': []
        }
        
        center_tensor = torch.FloatTensor(center)
        atom_count = 0
        
        # Extract atoms from model
        for chain in model:
            for residue in chain:
                residue_name = residue.get_resname()
                
                # Normalize some residue names
                if residue_name == 'MSE':
                    residue_name = 'MET'
                
                # Skip non-standard residues
                if residue_name not in self.AMINO_ACID_INDICES:
                    continue
                
                for atom in residue:
                    if atom_count >= max_atoms:
                        break
                    
                    # Get atom properties
                    element_symbol = atom.element.capitalize()
                    
                    # Skip hydrogen atoms if requested
                    if remove_hydrogens and element_symbol == 'H':
                        continue
                    
                    # Get atom coordinates
                    x, y, z = atom.get_coord()
                    pos = torch.FloatTensor([x, y, z])
                    
                    # Check if atom is within bounding box
                    if (pos - center_tensor).abs().max() > (bbox_size / 2):
                        continue
                    
                    # Store atom properties
                    protein_dict['element'].append(self.periodic_table.GetAtomicNumber(element_symbol))
                    protein_dict['pos'].append(pos)
                    protein_dict['is_backbone'].append(atom.get_name() in ['N', 'CA', 'C', 'O'])
                    protein_dict['atom_to_aa_type'].append(self.AMINO_ACID_INDICES[residue_name])
                    protein_dict['atom_name'].append(atom.get_name())
                    protein_dict['residue_name'].append(residue_name)
                    protein_dict['chain_id'].append(chain.id)
                    
                    atom_count += 1
                
                if atom_count >= max_atoms:
                    break
            
            if atom_count >= max_atoms:
                break
        
        # Validate extracted atoms
        if len(protein_dict['element']) == 0:
            raise ValueError(f'No atoms found in the bounding box (center={center}, size={bbox_size}).')
        
        # Convert lists to tensors
        protein_dict['element'] = torch.LongTensor(protein_dict['element'])
        protein_dict['pos'] = torch.stack(protein_dict['pos'], dim=0)
        protein_dict['is_backbone'] = torch.BoolTensor(protein_dict['is_backbone'])
        protein_dict['atom_to_aa_type'] = torch.LongTensor(protein_dict['atom_to_aa_type'])
        
        # Create edge indices
        protein_dict['edge_index'] = self._create_edge_indices(protein_dict['pos'])
        
        # Create batch indices
        protein_dict['batch'] = torch.zeros(len(protein_dict['element']), dtype=torch.long)
        
        return protein_dict
    
    def _create_edge_indices(self, positions: torch.Tensor, cutoff: float = 5.0) -> torch.Tensor:
        """
        Create edge indices for protein atoms based on distance cutoff.
        
        Args:
            positions: Atom positions tensor
            cutoff: Distance cutoff for edges
            
        Returns:
            Edge indices tensor
        """
        # Simple distance-based edge creation
        num_atoms = positions.shape[0]
        edges = []
        
        for i in range(num_atoms):
            for j in range(i + 1, num_atoms):
                dist = torch.norm(positions[i] - positions[j])
                if dist <= cutoff:
                    edges.append([i, j])
                    edges.append([j, i])  # Undirected graph
        
        if edges:
            return torch.LongTensor(edges).t()
        else:
            return torch.zeros((2, 0), dtype=torch.long)
    
    def _convert_to_gemini_mol_format(self, protein_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Convert protein data to GEMINI-Mol format.
        
        Args:
            protein_data: Raw protein data
            
        Returns:
            Protein data in GEMINI-Mol format
        """
        num_atoms = len(protein_data['element'])
        
        # GEMINI-Mol expects 'x' to be categorical indices (LongTensor)
        # Specifically, for protein atoms, it expects Amino Acid Type indices (0-20)
        # because ProteinLigandEmbedding uses num_protein_types=21.
        
        # We use atom_to_aa_type which maps each atom to its residue's AA type
        aa_type = protein_data['atom_to_aa_type'].long()
        
        # Create the final protein data structure
        final_protein_data = {
            'x': aa_type,  # Node indices [N]
            'pos': protein_data['pos'],  # Atom positions
            'edge_index': protein_data['edge_index'],  # Edges
            'batch': protein_data['batch'],  # Batch indices
            'protein_id': protein_data['protein_id'],
            'center': protein_data['center'],
            'bbox_size': protein_data['bbox_size'],
            'num_atoms': num_atoms,
            'amino_acid_composition': protein_data.get('residue_name', []),
            
            # Preserve other attributes for downstream models or advanced usage
            'element': protein_data['element'].long(),
            'atom_to_aa_type': aa_type,
            'is_backbone': protein_data['is_backbone'].bool()
        }
        
        return final_protein_data
    
    def _convert_to_protein_pocket_format(self, protein_data: Dict[str, Any]) -> ProteinPocket:
        """
        Convert protein data to ProteinPocket format.
        
        Args:
            protein_data: Raw protein data
            
        Returns:
            ProteinPocket object
        """
        # Group atoms by residue
        residue_groups = {}
        for i in range(len(protein_data['residue_name'])):
            residue_name = protein_data['residue_name'][i]
            chain_id = protein_data['chain_id'][i]
            key = (chain_id, residue_name, i)  # Use index as residue_id
            
            if key not in residue_groups:
                residue_groups[key] = {
                    'atoms': [],
                    'coordinates': []
                }
            
            residue_groups[key]['atoms'].append({
                'name': protein_data['atom_name'][i],
                'element': protein_data['element'][i].item(),
                'is_backbone': protein_data['is_backbone'][i].item()
            })
            residue_groups[key]['coordinates'].append(protein_data['pos'][i].numpy())
        
        # Create PocketResidue objects
        residues = []
        for (chain_id, residue_name, residue_id), data in residue_groups.items():
            pocket_res = PocketResidue(
                residue_id=residue_id,
                residue_name=residue_name,
                chain_id=chain_id,
                coordinates=np.array(data['coordinates']),
                atoms=data['atoms']
            )
            residues.append(pocket_res)
        
        # Create ProteinPocket object
        pocket = ProteinPocket(
            pocket_id=protein_data['protein_id'],
            center=np.array(protein_data['center']),
            residues=residues,
            properties={
                'bbox_size': protein_data['bbox_size'],
                'source_file': protein_data['source_file'],
                'total_atoms': len(protein_data['element'])
            }
        )
        
        return pocket
    
    def calculate_pocket_properties(self, protein_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate additional properties for the protein pocket.
        
        Args:
            protein_data: Protein data dictionary
            
        Returns:
            Dictionary containing pocket properties
        """
        properties = {}
        
        # Basic statistics
        properties['total_atoms'] = len(protein_data['element'])
        properties['unique_residues'] = len(set(protein_data['residue_name']))
        properties['unique_chains'] = len(set(protein_data['chain_id']))
        
        # Calculate pocket dimensions
        if len(protein_data['pos']) > 0:
            positions = protein_data['pos']
            min_coords = torch.min(positions, dim=0)[0]
            max_coords = torch.max(positions, dim=0)[0]
            
            properties['dimensions'] = {
                'min': min_coords.tolist(),
                'max': max_coords.tolist(),
                'span': (max_coords - min_coords).tolist()
            }
            
            # Approximate volume as bounding box volume
            span = max_coords - min_coords
            properties['bounding_box_volume'] = float(torch.prod(span))
        
        # Amino acid composition
        aa_counts = {}
        for aa in protein_data['residue_name']:
            aa_counts[aa] = aa_counts.get(aa, 0) + 1
        properties['amino_acid_composition'] = aa_counts
        
        return properties
    
    def validate_pocket_data(self, protein_data: Dict[str, Any]) -> bool:
        """
        Validate protein pocket data.
        
        Args:
            protein_data: Protein data dictionary
            
        Returns:
            True if data is valid, False otherwise
        """
        required_keys = ['element', 'pos', 'is_backbone', 'atom_to_aa_type', 'edge_index', 'batch']
        
        for key in required_keys:
            if key not in protein_data:
                logger.error(f"Missing required key: {key}")
                return False
        
        # Check tensor shapes
        num_atoms = len(protein_data['element'])
        
        if protein_data['pos'].shape[0] != num_atoms:
            logger.error(f"Position tensor shape mismatch: {protein_data['pos'].shape[0]} != {num_atoms}")
            return False
        
        if protein_data['is_backbone'].shape[0] != num_atoms:
            logger.error(f"Backbone tensor shape mismatch: {protein_data['is_backbone'].shape[0]} != {num_atoms}")
            return False
        
        if protein_data['atom_to_aa_type'].shape[0] != num_atoms:
            logger.error(f"Amino acid type tensor shape mismatch: {protein_data['atom_to_aa_type'].shape[0]} != {num_atoms}")
            return False
        
        if protein_data['batch'].shape[0] != num_atoms:
            logger.error(f"Batch tensor shape mismatch: {protein_data['batch'].shape[0]} != {num_atoms}")
            return False
        
        return True
    
    def _detect_format(self, file_path: str) -> str:
        """
        Auto-detect file format based on extension.
        
        Args:
            file_path: Path to file
            
        Returns:
            Detected format string
        """
        ext = Path(file_path).suffix.lower()
        
        format_map = {
            '.pdb': 'pdb',
            '.mol2': 'mol2',
            '.json': 'json',
            '.xyz': 'xyz'
        }
        
        return format_map.get(ext, 'pdb')


# Convenience functions for backward compatibility
def load_protein_pocket(
    pdb_path: str,
    center: Optional[Union[List[float], Tuple[float, ...], np.ndarray]] = None,
    bbox_size: float = 20.0,
    remove_hydrogens: bool = True,
    max_atoms: int = 1000,
    output_format: str = "gemini_mol"
) -> Union[Dict[str, Any], ProteinPocket]:
    """
    Convenience function to load protein pocket.
    
    Args:
        pdb_path: Path to PDB file
        center: Center coordinates
        bbox_size: Bounding box size
        remove_hydrogens: Whether to remove hydrogens
        max_atoms: Maximum number of atoms
        output_format: Output format
        
    Returns:
        Protein data in specified format
    """
    processor = ProteinProcessor()
    return processor.load_protein_pocket(
        pdb_path, center, bbox_size, remove_hydrogens, max_atoms, output_format=output_format
    )


def pdb_to_pocket_data(
    pdb_path: str,
    center: Union[List[float], Tuple[float, ...], np.ndarray],
    bbox_size: float,
    remove_hydrogens: bool = True,
    max_atoms: int = 1000
) -> Dict[str, Any]:
    """
    Legacy function for backward compatibility.
    
    Args:
        pdb_path: Path to PDB file
        center: Center coordinates
        bbox_size: Bounding box size
        remove_hydrogens: Whether to remove hydrogens
        max_atoms: Maximum number of atoms
        
    Returns:
        Protein data in GEMINI-Mol format
    """
    return load_protein_pocket(
        pdb_path, center, bbox_size, remove_hydrogens, max_atoms, output_format="gemini_mol"
    )
