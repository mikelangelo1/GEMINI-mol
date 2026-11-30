"""
Configuration management for GEMINI-Mol.

This module provides utilities for loading, validating, and managing configuration
files for the GEMINI-Mol framework.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml
from easydict import EasyDict

logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """Custom exception for configuration errors."""
    pass


def get_default_config() -> EasyDict:
    """
    Get the default configuration for GEMINI-Mol.
    
    Returns:
        Default configuration dictionary
    """
    return EasyDict({
        # Project settings
        'project_name': 'gemini_mol',
        'exp_name': 'molecular_generation',
        'use_wandb': True,
        'device': 'cuda',
        'checkpoint_path': None,
        
        # Model configuration
        'model': {
            'cutoff': 5.0,
            'num_node_types': 10,
            'num_lig_node_types': 5,
            'num_interactions': 3,
            'num_filters': 64,
            'num_gaussians': 50,
            'hidden_channels': 128,
            'basis_emb_size': 8,
            'num_spherical': 7,
            'num_radial': 6,
            'num_flow_layers': 3,
            'bond_config': {
                'num_bond_types': 4,
                'bond_embedding_dim': 64,
                'use_angle_aware_bonds': True,
                'use_distance_aware_bonds': True
            },
            'se3_transformer': {
                'num_layers': 6,
                'scalar_dim': 128,
                'vector_dim': 64,
                'num_heads': 8,
                'dropout': 0.1
            },
            'diffusion': {
                'num_timesteps': 1000,
                'beta_start': 1e-4,
                'beta_end': 0.02,
                'noise_schedule': 'linear'
            }
        },
        
        # Data configuration
        'data': {
            'train_path': 'data/train',
            'val_path': 'data/val',
            'num_workers': 4,
            'max_atoms': 50,
            'num_atom_types': 10,
            'interaction_radius': 4.0,
            'k_nearest_neighbors': 48
        },
        
        # Training configuration
        'training': {
            'num_epochs': 100,
            'batch_size': 32,
            'learning_rate': 1e-4,
            'weight_decay': 1e-6,
            'max_grad_norm': 1.0,
            'checkpoint_interval': 5,
            'val_metric': 'val/total_loss',
            'scheduler': {
                'type': 'cosine',
                'warmup_steps': 1000,
                'max_steps': 100000
            }
        },
        
        # Loss weights
        'loss_weights': {
            'coord_loss': 1.0,
            'element_loss': 1.0,
            'bond_loss': 1.0,
            'consistency_loss': 0.1
        },
        
        # Evaluation configuration
        'evaluation': {
            'generate_mols': True,
            'num_gen_samples': 100,
            'temperature': [1.0, 1.0, 1.0, 1.0],  # node types, coordinates, bonds, angles
            'metrics': ['validity', 'uniqueness', 'novelty', 'diversity']
        },
        
        # Pocket configuration
        'pocket': {
            'max_pocket_size': 100,
            'include_residue_features': True,
            'include_surface_features': True
        },
        
        # Molecule validation
        'validation': {
            'check_valence': True,
            'check_connectivity': True,
            'check_ring_strain': True,
            'drug_likeness_threshold': 0.5
        },
        
        # Logging configuration
        'logging': {
            'level': 'INFO',
            'save_dir': 'logs',
            'log_interval': 100
        }
    })


def load_config(config_path: Union[str, Path]) -> EasyDict:
    """
    Load configuration from a YAML file.
    
    Args:
        config_path: Path to the configuration file
        
    Returns:
        Loaded configuration dictionary
        
    Raises:
        ConfigError: If the configuration file cannot be loaded
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}")
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Convert to EasyDict for easier access
        config = EasyDict(config)
        
        logger.info(f"Loaded configuration from {config_path}")
        return config
        
    except Exception as e:
        raise ConfigError(f"Failed to load configuration from {config_path}: {str(e)}")


def save_config(config: EasyDict, config_path: Union[str, Path]) -> None:
    """
    Save configuration to a YAML file.
    
    Args:
        config: Configuration dictionary to save
        config_path: Path where to save the configuration
        
    Raises:
        ConfigError: If the configuration cannot be saved
    """
    config_path = Path(config_path)
    
    try:
        # Create directory if it doesn't exist
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            yaml.dump(config.toDict(), f, default_flow_style=False, indent=2)
        
        logger.info(f"Saved configuration to {config_path}")
        
    except Exception as e:
        raise ConfigError(f"Failed to save configuration to {config_path}: {str(e)}")


def merge_configs(base_config: EasyDict, override_config: Dict[str, Any]) -> EasyDict:
    """
    Merge a base configuration with override values.
    
    Args:
        base_config: Base configuration dictionary
        override_config: Override configuration dictionary
        
    Returns:
        Merged configuration dictionary
    """
    merged = base_config.copy()
    
    def _merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> None:
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                _merge_dict(base[key], value)
            else:
                base[key] = value
    
    _merge_dict(merged, override_config)
    return EasyDict(merged)


def validate_config(config: EasyDict) -> bool:
    """
    Validate configuration structure and values.
    
    Args:
        config: Configuration dictionary to validate
        
    Returns:
        True if configuration is valid
        
    Raises:
        ConfigError: If configuration is invalid
    """
    required_sections = ['model', 'data', 'training']
    
    # Check required sections
    for section in required_sections:
        if section not in config:
            raise ConfigError(f"Missing required configuration section: {section}")
    
    # Validate model configuration
    if 'num_layers' not in config.model:
        raise ConfigError("Missing 'num_layers' in model configuration")
    
    if 'hidden_channels' not in config.model:
        raise ConfigError("Missing 'hidden_channels' in model configuration")
    
    # Validate data configuration
    if 'batch_size' not in config.training:
        raise ConfigError("Missing 'batch_size' in training configuration")
    
    if 'learning_rate' not in config.training:
        raise ConfigError("Missing 'learning_rate' in training configuration")
    
    # Validate numeric values
    if config.training.batch_size <= 0:
        raise ConfigError("Batch size must be positive")
    
    if config.training.learning_rate <= 0:
        raise ConfigError("Learning rate must be positive")
    
    if config.model.num_layers <= 0:
        raise ConfigError("Number of layers must be positive")
    
    logger.info("Configuration validation passed")
    return True


def create_experiment_config(
    base_config_path: Optional[Union[str, Path]] = None,
    overrides: Optional[Dict[str, Any]] = None
) -> EasyDict:
    """
    Create a complete experiment configuration.
    
    Args:
        base_config_path: Path to base configuration file (optional)
        overrides: Dictionary of configuration overrides (optional)
        
    Returns:
        Complete configuration dictionary
    """
    # Start with default configuration
    if base_config_path:
        config = load_config(base_config_path)
    else:
        config = get_default_config()
    
    # Apply overrides if provided
    if overrides:
        config = merge_configs(config, overrides)
    
    # Validate configuration
    validate_config(config)
    
    return config


def get_model_config(config: EasyDict) -> EasyDict:
    """
    Extract model-specific configuration.
    
    Args:
        config: Full configuration dictionary
        
    Returns:
        Model configuration dictionary
    """
    return config.model


def get_training_config(config: EasyDict) -> EasyDict:
    """
    Extract training-specific configuration.
    
    Args:
        config: Full configuration dictionary
        
    Returns:
        Training configuration dictionary
    """
    return config.training


def get_data_config(config: EasyDict) -> EasyDict:
    """
    Extract data-specific configuration.
    
    Args:
        config: Full configuration dictionary
        
    Returns:
        Data configuration dictionary
    """
    return config.data


def update_config_from_args(config: EasyDict, args: Any) -> EasyDict:
    """
    Update configuration from command line arguments.
    
    Args:
        config: Configuration dictionary
        args: Command line arguments object
        
    Returns:
        Updated configuration dictionary
    """
    updates = {}
    
    # Common argument mappings
    arg_mappings = {
        'batch_size': 'training.batch_size',
        'learning_rate': 'training.learning_rate',
        'num_epochs': 'training.num_epochs',
        'device': 'device',
        'exp_name': 'exp_name',
        'use_wandb': 'use_wandb'
    }
    
    for arg_name, config_path in arg_mappings.items():
        if hasattr(args, arg_name) and getattr(args, arg_name) is not None:
            # Navigate to the correct location in config
            keys = config_path.split('.')
            current = updates
            for key in keys[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            current[keys[-1]] = getattr(args, arg_name)
    
    if updates:
        config = merge_configs(config, updates)
        logger.info("Updated configuration from command line arguments")
    
    return config
