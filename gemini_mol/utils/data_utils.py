"""
Data utilities for protein-ligand molecular data processing.

This module provides utilities for loading, processing, and managing molecular data,
including protein pocket extraction, dataset management, and data validation.
"""

from __future__ import annotations

import logging
import os
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from Bio import BiopythonWarning
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB.Selection import unfold_entities
from easydict import EasyDict
from rdkit import Chem
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

# Use new modular dataset architecture
from gemini_mol.data import (
    ProteinLigandDataset,
    ProteinLigandData,
    PDBProteinParser,
    parse_sdf_file
)
from gemini_mol.data.parsers.protein import AA_NAME_TO_NUMBER


logger = logging.getLogger(__name__)

# Type aliases
Tensor = torch.Tensor
LongTensor = torch.LongTensor
FloatTensor = torch.FloatTensor
Array = np.ndarray


class DataLoadError(Exception):
    """Custom exception for data loading errors."""
    pass


class DataValidationError(Exception):
    """Custom exception for data validation errors."""
    pass


def torchify_dict(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert numpy arrays in a dictionary to PyTorch tensors.
    
    Args:
        data: Dictionary containing data to convert
        
    Returns:
        Dictionary with numpy arrays converted to PyTorch tensors
    """
    output = {}
    for k, v in data.items():
        if isinstance(v, np.ndarray):
            output[k] = torch.from_numpy(v)
        else:
            output[k] = v
    return output


def validate_pdb_file(pdb_path: str) -> None:
    """
    Validate that a PDB file exists and is readable.
    
    Args:
        pdb_path: Path to the PDB file
        
    Raises:
        DataLoadError: If the file doesn't exist or is not readable
    """
    if not os.path.exists(pdb_path):
        raise DataLoadError(f"PDB file not found: {pdb_path}")
    
    if not os.access(pdb_path, os.R_OK):
        raise DataLoadError(f"PDB file not readable: {pdb_path}")


def validate_bounding_box(center: Array, bbox_size: float) -> None:
    """
    Validate bounding box parameters.
    
    Args:
        center: Center point of the bounding box
        bbox_size: Size of the bounding box
        
    Raises:
        DataValidationError: If parameters are invalid
    """
    if not isinstance(center, (list, tuple, np.ndarray)) or len(center) != 3:
        raise DataValidationError("Center must be a 3D point (list, tuple, or numpy array)")
    
    if bbox_size <= 0:
        raise DataValidationError("Bounding box size must be positive")
    
    if bbox_size > 100:
        logger.warning(f"Large bounding box size: {bbox_size}. This may include too many atoms.")


def pdb_to_pocket_data(
    pdb_path: str,
    center: Union[List[float], Tuple[float, ...], Array],
    bbox_size: float,
    remove_hydrogens: bool = True,
    max_atoms: int = 1000
) -> Dict[str, Any]:
    """
    Extract protein pocket data from a PDB file within a specified bounding box.
    
    
    Args:
        pdb_path: Path to the PDB file
        center: Center point of the bounding box (x, y, z)
        bbox_size: Size of the bounding box
        remove_hydrogens: Whether to remove hydrogen atoms
        max_atoms: Maximum number of atoms to include
        
    Returns:
        Dictionary containing protein data in GEMINI-Mol format
        
    Raises:
        DataLoadError: If the PDB file cannot be loaded
        DataValidationError: If no atoms are found in the bounding box
    """
    try:
        # Use the unified protein processor
        from .protein_processor import ProteinProcessor
        
        processor = ProteinProcessor()
        protein_data = processor.load_protein_pocket(
            pdb_path=pdb_path,
            center=center,
            bbox_size=bbox_size,
            remove_hydrogens=remove_hydrogens,
            max_atoms=max_atoms,
            output_format="gemini_mol"
        )
        
        logger.info(f"Successfully extracted protein data from {pdb_path}")
        return protein_data
        
    except Exception as e:
        raise DataLoadError(f"Failed to extract pocket data from {pdb_path}: {str(e)}")


def _extract_protein_data(
    model: Any,
    center: Array,
    bbox_size: float,
    periodic_table: Any,
    remove_hydrogens: bool,
    max_atoms: int
) -> Dict[str, Any]:
    """
    Extract protein data from a PDB model within the specified bounding box.
    
    Args:
        model: PDB model object
        center: Center point of bounding box
        bbox_size: Size of bounding box
        periodic_table: RDKit periodic table
        remove_hydrogens: Whether to remove hydrogen atoms
        max_atoms: Maximum number of atoms to include
        
    Returns:
        Dictionary containing protein data
    """
    protein_dict = EasyDict({
        'element': [],
        'pos': [],
        'is_backbone': [],
        'atom_to_aa_type': [],
        'atom_name': []
    })
    
    center_tensor = torch.FloatTensor(center)
    atom_count = 0
    
    for atom in unfold_entities(model, 'A'):
        if atom_count >= max_atoms:
            logger.warning(f"Reached maximum atom count ({max_atoms}). Stopping extraction.")
            break
            
        residue = atom.get_parent()
        residue_name = residue.get_resname()
        
        # Normalize some residue names
        if residue_name == 'MSE':
            residue_name = 'MET'
        
        # Skip non-standard residues
        if residue_name not in AA_NAME_TO_NUMBER:
            continue
        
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
        protein_dict['element'].append(periodic_table.GetAtomicNumber(element_symbol))
        protein_dict['pos'].append(pos)
        protein_dict['is_backbone'].append(atom.get_name() in ['N', 'CA', 'C', 'O'])
        protein_dict['atom_to_aa_type'].append(AA_NAME_TO_NUMBER[residue_name])
        protein_dict['atom_name'].append(atom.get_name())
        
        atom_count += 1
    
    # Validate extracted atoms
    if len(protein_dict['element']) == 0:
        raise DataValidationError(
            f'No atoms found in the bounding box (center={center}, size={bbox_size}).'
        )
    
    # Convert lists to tensors
    protein_dict['element'] = torch.LongTensor(protein_dict['element'])
    protein_dict['pos'] = torch.stack(protein_dict['pos'], dim=0)
    protein_dict['is_backbone'] = torch.BoolTensor(protein_dict['is_backbone'])
    protein_dict['atom_to_aa_type'] = torch.LongTensor(protein_dict['atom_to_aa_type'])
    
    return protein_dict


def _create_empty_ligand_dict() -> Dict[str, Any]:
    """
    Create an empty ligand dictionary for pocket-only data.
    
    Returns:
        Dictionary with empty ligand data
    """
    return {
        'element': torch.empty([0,], dtype=torch.long),
        'pos': torch.empty([0, 3], dtype=torch.float),
        'atom_feature': torch.empty([0, 8], dtype=torch.float),
        'bond_index': torch.empty([2, 0], dtype=torch.long),
        'bond_type': torch.empty([0,], dtype=torch.long),
    }


def load_dataset_info(info_path: str) -> EasyDict:
    """
    Load dataset information from a pickle file.
    
    Args:
        info_path: Path to the dataset info file
        
    Returns:
        Dataset information dictionary
        
    Raises:
        DataLoadError: If the file cannot be loaded
    """
    try:
        with open(info_path, 'rb') as f:
            dataset_info = pickle.load(f)
        # Handle integer keys by converting to string keys for EasyDict compatibility
        def convert_int_keys(obj):
            if isinstance(obj, dict):
                converted = {}
                for k, v in obj.items():
                    if isinstance(k, int):
                        converted[str(k)] = convert_int_keys(v)
                    else:
                        converted[k] = convert_int_keys(v)
                return converted
            elif isinstance(obj, list):
                return [convert_int_keys(item) for item in obj]
            else:
                return obj
        
        if isinstance(dataset_info, dict):
            converted_info = convert_int_keys(dataset_info)
            return EasyDict(converted_info)
        return EasyDict(dataset_info)
    except Exception as e:
        raise DataLoadError(f"Failed to load dataset info from {info_path}: {str(e)}")


def load_data(
    config: Dict[str, Any],
    transform: Optional[Any] = None,
    **kwargs
) -> Tuple[ProteinLigandDataset, Dict[str, Subset], Dict[str, DataLoader], EasyDict]:
    """
    Load dataset based on configuration.
    
    Args:
        config: Configuration dictionary
        transform: Optional data transformation pipeline
        **kwargs: Additional keyword arguments
        
    Returns:
        Tuple containing dataset, subsets, dataloaders, and dataset info
        
    Raises:
        DataLoadError: If the dataset cannot be loaded
        NotImplementedError: For unsupported dataset names
    """
    name = config['dataset']['name']
    root = config['dataset']['path']
    info_path = config['dataset']['info']
    
    logger.info(f"Loading dataset '{name}' from {root}")
    
    try:
        # Load dataset information
        dataset_info = load_dataset_info(info_path)
        
        # Create dataset using new modular architecture
        if name == 'pl':
            # Get model config if available
            model_config = config.get('model', None)
            dataset = ProteinLigandDataset(
                raw_path=root,
                config=model_config,
                transform=transform
            )
        else:
            raise NotImplementedError(f'Unknown dataset: {name}')
        
        # Limit dataset size if specified (check multiple locations in config)
        max_samples = config.get('max_samples', None)
        if max_samples is None:
            max_samples = config.get('dataset', {}).get('max_samples', None)
        if max_samples is None:
            max_samples = config.get('training', {}).get('max_samples', None)
        if max_samples is not None and len(dataset) > max_samples:
            logger.info(f"Limiting dataset from {len(dataset)} to {max_samples} samples")
            # Create a subset with the first max_samples samples
            from torch.utils.data import Subset
            dataset = Subset(dataset, list(range(min(max_samples, len(dataset)))))
        
        # Handle dataset splitting
        subsets, dataloaders = _create_data_splits(dataset, config)
        
        logger.info(f"Successfully loaded dataset with {len(dataset)} samples")
        return dataset, subsets, dataloaders, dataset_info
        
    except Exception as e:
        raise DataLoadError(f"Failed to load dataset '{name}': {str(e)}")


def _create_data_splits(
    dataset: ProteinLigandDataset,
    config: Dict[str, Any]
) -> Tuple[Dict[str, Subset], Dict[str, DataLoader]]:
    """
    Create dataset splits and data loaders.
    
    Args:
        dataset: The dataset to split
        config: Configuration dictionary
        
    Returns:
        Tuple of subsets and dataloaders dictionaries
    """
    from torch.utils.data import random_split
    
    # Get total dataset size
    total_size = len(dataset)
    logger.info(f"Total dataset size: {total_size}")
    
    # Create train/validation split (80/20)
    val_size = int(0.2 * total_size)
    train_size = total_size - val_size
    
    logger.info(f"Creating train/val split: {train_size} train, {val_size} val")
    
    # Create random split
    train_dataset, val_dataset = random_split(
        dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # Fixed seed for reproducibility
    )
    
    # Create subsets dictionary
    subsets = {
        'train': train_dataset,
        'val': val_dataset
    }
    
    # Create data loaders
    dataloaders = _create_dataloaders(subsets, config)
    
    logger.info(f"Created splits: {list(subsets.keys())}")
    return subsets, dataloaders


def _create_dataloaders(
    subsets: Dict[str, Subset],
    config: Dict[str, Any]
) -> Dict[str, DataLoader]:
    """
    Create data loaders for dataset subsets.
    
    Args:
        subsets: Dictionary of dataset subsets
        config: Configuration dictionary
        
    Returns:
        Dictionary of data loaders
    """
    follow_batch = []
    collate_exclude_keys = ['ligand_nbh_list']
    
    dataloaders = {}
    
    for split_name, subset in subsets.items():
        dataloaders[split_name] = DataLoader(
            subset,
            batch_size=config['training']['batch_size'],
            shuffle=(split_name == 'train'),
            num_workers=config['training'].get('num_workers', 4),
            pin_memory=config['training'].get('pin_memory', True),
            follow_batch=follow_batch,
            exclude_keys=collate_exclude_keys,
        )
    
    return dataloaders


def validate_molecular_data(data: ProteinLigandData) -> None:
    """
    Validate molecular data for consistency and completeness.
    
    Args:
        data: ProteinLigandData object to validate
        
    Raises:
        DataValidationError: If data is invalid
    """
    # Check required attributes
    required_attrs = [
        'protein_pos', 'protein_element', 'protein_is_backbone',
        'ligand_pos', 'ligand_element'
    ]
    
    for attr in required_attrs:
        if not hasattr(data, attr):
            raise DataValidationError(f"Missing required attribute: {attr}")
    
    # Check tensor shapes
    if len(data.protein_pos) != len(data.protein_element):
        raise DataValidationError("Protein positions and elements have different lengths")
    
    if len(data.ligand_pos) != len(data.ligand_element):
        raise DataValidationError("Ligand positions and elements have different lengths")
    
    # Check for empty data
    if len(data.protein_pos) == 0:
        raise DataValidationError("No protein atoms found")
    
    # Check coordinate dimensions
    if data.protein_pos.shape[1] != 3:
        raise DataValidationError("Protein positions must be 3D coordinates")
    
    if data.ligand_pos.shape[1] != 3:
        raise DataValidationError("Ligand positions must be 3D coordinates")
    
    logger.debug("Molecular data validation passed")


def save_molecular_data(data: ProteinLigandData, filepath: str) -> None:
    """
    Save molecular data to a file.
    
    Args:
        data: ProteinLigandData object to save
        filepath: Path where to save the data
        
    Raises:
        DataLoadError: If the data cannot be saved
    """
    try:
        torch.save(data, filepath)
        logger.info(f"Saved molecular data to {filepath}")
    except Exception as e:
        raise DataLoadError(f"Failed to save molecular data to {filepath}: {str(e)}")


def load_molecular_data(filepath: str) -> ProteinLigandData:
    """
    Load molecular data from a file.
    
    Args:
        filepath: Path to the data file
        
    Returns:
        Loaded ProteinLigandData object
        
    Raises:
        DataLoadError: If the data cannot be loaded
    """
    try:
        data = torch.load(filepath)
        logger.info(f"Loaded molecular data from {filepath}")
        return data
    except Exception as e:
        raise DataLoadError(f"Failed to load molecular data from {filepath}: {str(e)}")


def get_dataset_statistics(dataset: ProteinLigandDataset) -> Dict[str, Any]:
    """
    Compute statistics for a molecular dataset.
    
    Args:
        dataset: The dataset to analyze
        
    Returns:
        Dictionary containing dataset statistics
    """
    stats = {
        'num_samples': len(dataset),
        'protein_atoms': [],
        'ligand_atoms': [],
        'total_atoms': []
    }
    
    logger.info("Computing dataset statistics...")
    
    for i in range(min(1000, len(dataset))):  # Sample first 1000 for efficiency
        try:
            data = dataset[i]
            stats['protein_atoms'].append(len(data.protein_pos))
            stats['ligand_atoms'].append(len(data.ligand_pos))
            stats['total_atoms'].append(len(data.protein_pos) + len(data.ligand_pos))
        except Exception as e:
            logger.warning(f"Error processing sample {i}: {str(e)}")
    
    # Compute summary statistics
    for key in ['protein_atoms', 'ligand_atoms', 'total_atoms']:
        values = stats[key]
        if values:
            stats[f'{key}_mean'] = np.mean(values)
            stats[f'{key}_std'] = np.std(values)
            stats[f'{key}_min'] = np.min(values)
            stats[f'{key}_max'] = np.max(values)
    
    logger.info(f"Dataset statistics computed for {len(stats['protein_atoms'])} samples")
    return stats