"""
Base evaluator class for GEMINI-Mol evaluation scripts.

This module provides a common base class for all evaluation scripts
to ensure consistent evaluation behavior.
"""

import logging
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path
import time
from datetime import datetime
import warnings
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod

from ..models.se3_gnn_model import create_combined_model, ModelConfig
from .common_utils import (
    VisualizationUtils, FileUtils, DataUtils, ReportUtils, ValidationUtils,
    setup_matplotlib_style, create_output_directories, save_json_data, 
    load_json_data, calculate_statistics, validate_file_exists, validate_model_loaded
)

warnings.filterwarnings('ignore')

# Set up plotting style
VisualizationUtils.setup_publication_style()

logger = logging.getLogger(__name__)


class BaseEvaluator(ABC):
    """
    Base class for all GEMINI-Mol evaluation scripts.
    
    This class provides common functionality for model loading, directory setup,
    result saving, and basic evaluation patterns to eliminate DRY violations.
    """
    
    def __init__(
        self, 
        model_path: str, 
        output_dir: str = "evaluation_results",
        device: Optional[str] = None
    ):
        """
        Initialize the base evaluator.
        
        Args:
            model_path: Path to the trained model checkpoint
            output_dir: Directory to save evaluation results
            device: Device to run evaluation on
        """
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model and checkpoint
        self.model = None
        self.checkpoint = None
        
        # Setup directories and logging
        self.setup_output_dirs()
        self.setup_logging()
        
        logger.info(f"Initialized {self.__class__.__name__} on device: {self.device}")
    
    def setup_output_dirs(self):
        """Setup output directories for results."""
        self.output_dir = create_output_directories(self.output_dir)
        
        logger.info(f"Output directories created: {self.output_dir}")
    
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    @staticmethod
    def infer_config_from_checkpoint(state_dict: Dict[str, Any]) -> ModelConfig:
        """
        Infer ModelConfig from checkpoint state dict by analyzing layer shapes.

        Args:
            state_dict: Model state dict from checkpoint

        Returns:
            Inferred ModelConfig
        """
        # Infer num_layers from SE3 attention layers
        attn_indices = set()
        for k in state_dict:
            if 'se3_branch.attention_layers.' in k:
                idx = int(k.split('se3_branch.attention_layers.')[1].split('.')[0])
                attn_indices.add(idx)
        num_layers = len(attn_indices) if attn_indices else 6

        # Infer hidden_size from SE3 q_proj weight shape [hidden_size, hidden_size]
        hidden_size = 256
        q_key = 'se3_branch.attention_layers.0.q_proj.weight'
        if q_key in state_dict:
            hidden_size = state_dict[q_key].shape[0]

        # Infer embedding_dim from timestep_projection [embedding_dim, 64]
        embedding_dim = 128
        ts_key = 'timestep_projection.0.weight'
        if ts_key in state_dict:
            embedding_dim = state_dict[ts_key].shape[0]

        # Detect structural features by checking for encoder keys
        has_protein_encoder = any('protein_encoder' in k for k in state_dict)
        has_ligand_encoder = any('ligand_encoder' in k for k in state_dict)
        has_aleatoric = any('aleatoric_head' in k for k in state_dict)

        # Infer num_heads from attention layers
        num_heads = 8  # default

        # Infer scalar_dim from molecule_head input
        scalar_dim = 128
        mh_key = 'molecule_head.0.weight'
        if mh_key in state_dict:
            scalar_dim = state_dict[mh_key].shape[1]

        config = ModelConfig(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            vector_size=64,
            scalar_dim=scalar_dim,
            dropout=0.1,
            use_checkpointing=False,
            enable_uncertainty=has_aleatoric,
            enable_consistency_loss=has_aleatoric,
            embedding_dim=embedding_dim,
            use_protein_sidechain=has_protein_encoder,
            use_protein_torsion=has_protein_encoder,
            use_ligand_fg=has_ligand_encoder,
            use_ligand_fg_frames=has_ligand_encoder,
            use_ligand_scaffolds=has_ligand_encoder,
        )

        logger.info(f"Inferred config from checkpoint: hidden_size={hidden_size}, "
                    f"num_layers={num_layers}, embedding_dim={embedding_dim}, "
                    f"protein_encoder={has_protein_encoder}, ligand_encoder={has_ligand_encoder}, "
                    f"uncertainty={has_aleatoric}")

        return config

    def load_real_model(self, model_config: Optional[ModelConfig] = None) -> bool:
        """
        Load the trained model from checkpoint.

        Args:
            model_config: Optional model configuration. If None, config is inferred
                from the checkpoint state dict.

        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            if not self.model_path.exists():
                logger.error(f"Model checkpoint not found: {self.model_path}")
                return False

            # Load checkpoint first so we can infer config
            self.checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)

            # Infer config from checkpoint if none provided
            if model_config is None:
                if 'model_config' in self.checkpoint:
                    model_config = self.checkpoint['model_config']
                    logger.info("Using model config stored in checkpoint")
                else:
                    model_config = self.infer_config_from_checkpoint(
                        self.checkpoint['model_state_dict']
                    )

            # Create and load model
            self.model = create_combined_model(model_config)

            # Load state dict with size-aware flexible loading
            try:
                self.model.load_state_dict(self.checkpoint['model_state_dict'], strict=True)
            except RuntimeError as e:
                logger.warning(f"Strict loading failed: {e}")
                logger.info("Attempting size-aware flexible loading...")

                # Get current model state dict
                model_state = self.model.state_dict()
                checkpoint_state = self.checkpoint['model_state_dict']

                # Filter out incompatible layers
                compatible_state = {}
                for key, value in checkpoint_state.items():
                    if key in model_state:
                        if model_state[key].shape == value.shape:
                            compatible_state[key] = value
                        else:
                            logger.warning(f"Skipping {key}: shape mismatch {value.shape} vs {model_state[key].shape}")
                    else:
                        logger.warning(f"Skipping {key}: not found in current model")

                # Load compatible layers
                missing_keys, unexpected_keys = self.model.load_state_dict(compatible_state, strict=False)
                if missing_keys:
                    logger.warning(f"Missing keys: {len(missing_keys)}")
                if unexpected_keys:
                    logger.warning(f"Unexpected keys: {len(unexpected_keys)}")
                logger.info(f"Loaded {len(compatible_state)} compatible layers out of {len(checkpoint_state)} total")

            self.model.to(self.device)
            self.model.eval()

            logger.info(f"Model loaded successfully: {sum(p.numel() for p in self.model.parameters()):,} parameters")
            if 'loss' in self.checkpoint:
                logger.info(f"Best loss: {self.checkpoint['loss']:.6f}")

            return True

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return False
    
    def save_json_results(self, data: Dict[str, Any], filename: str, subdir: str = "data"):
        """
        Save results to JSON file.
        
        Args:
            data: Data to save
            filename: Output filename
            subdir: Subdirectory to save in (default: "data")
        """
        filepath = self.output_dir / subdir / filename
        save_json_data(data, filepath)
    
    def save_figure(self, fig, filename: str, dpi: int = 300):
        """
        Save matplotlib figure.
        
        Args:
            fig: Matplotlib figure object
            filename: Output filename
            dpi: Figure DPI
        """
        filepath = self.output_dir / "figures" / filename
        VisualizationUtils.save_figure(fig, filepath, dpi=dpi)
    
    def create_summary_report(self, results: Dict[str, Any], title: str = "Evaluation Report"):
        """
        Create a summary report in Markdown format.
        
        Args:
            results: Evaluation results
            title: Report title
        """
        sections = {
            "Results": ReportUtils.format_metric_summary(results)
        }
        
        report_path = self.output_dir / f"{self.__class__.__name__}_Report.md"
        ReportUtils.create_markdown_report(title, sections, report_path)
        return report_path
    
    def validate_model_loaded(self) -> bool:
        """
        Validate that the model is loaded and ready for evaluation.
        
        Returns:
            True if model is ready, False otherwise
        """
        if not validate_model_loaded(self.model, "model"):
            return False
        
        if not validate_file_exists(self.model_path, "model checkpoint"):
            return False
        
        return True
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary containing model information
        """
        if not self.validate_model_loaded():
            return {}
        
        info = {
            'model_path': str(self.model_path),
            'device': str(self.device),
            'total_parameters': sum(p.numel() for p in self.model.parameters()),
            'trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
        }
        
        if self.checkpoint:
            info.update({
                'checkpoint_epoch': self.checkpoint.get('epoch', 'Unknown'),
                'checkpoint_loss': self.checkpoint.get('loss', 'Unknown'),
                'checkpoint_timestamp': self.checkpoint.get('timestamp', 'Unknown')
            })
        
        return info
    
    @abstractmethod
    def run_evaluation(self) -> Dict[str, Any]:
        """
        Run the evaluation. Must be implemented by subclasses.
        
        Returns:
            Dictionary containing evaluation results
        """
        pass
    
    def run(self) -> bool:
        """
        Run the complete evaluation pipeline.
        
        Returns:
            True if evaluation completed successfully, False otherwise
        """
        try:
            logger.info(f"Starting {self.__class__.__name__} evaluation...")
            logger.info("=" * 60)
            
            # Load model
            if not self.load_real_model():
                return False
            
            # Run evaluation
            results = self.run_evaluation()
            
            # Save results
            self.save_json_results(results, f"{self.__class__.__name__.lower()}_results.json")
            
            # Create report
            self.create_summary_report(results, f"{self.__class__.__name__} Results")
            
            logger.info("=" * 60)
            logger.info(f"{self.__class__.__name__} evaluation completed successfully!")
            logger.info(f"Results saved to: {self.output_dir}")
            
            return True
            
        except Exception as e:
            logger.error(f"Evaluation failed: {e}")
            return False


class ModelFactory:
    """
    Factory class for creating GEMINI-Mol models.
    
    This class centralizes model creation to eliminate DRY violations
    in model instantiation across the codebase.
    """
    
    @staticmethod
    def create_default_model() -> ModelConfig:
        """
        Create default model configuration.

        Returns:
            Default ModelConfig instance
        """
        return ModelConfig()

    @staticmethod
    def create_model(config: Optional[ModelConfig] = None) -> Any:
        """
        Create a model instance.

        Args:
            config: Model configuration (uses default if None)

        Returns:
            Model instance
        """
        if config is None:
            config = ModelFactory.create_default_model()

        return create_combined_model(config)

    @staticmethod
    def create_model_from_checkpoint(
        checkpoint_path: str,
        config: Optional[ModelConfig] = None,
        device: Optional[str] = None
    ) -> Optional[Any]:
        """
        Create and load a model from checkpoint.

        If config is None, attempts to infer config from the checkpoint state dict.

        Args:
            checkpoint_path: Path to model checkpoint
            config: Model configuration (inferred from checkpoint if None)
            device: Device to load model on

        Returns:
            Loaded model instance or None if failed
        """
        try:
            device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

            # Infer config from checkpoint if not provided
            if config is None:
                if 'model_config' in checkpoint:
                    config = checkpoint['model_config']
                    logger.info("Using model config stored in checkpoint")
                else:
                    config = BaseEvaluator.infer_config_from_checkpoint(
                        checkpoint['model_state_dict']
                    )

            # Create model
            model = ModelFactory.create_model(config)

            try:
                model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            except RuntimeError as e:
                logger.warning(f"Strict loading failed: {e}")
                logger.info("Attempting size-aware flexible loading...")

                model_state = model.state_dict()
                checkpoint_state = checkpoint['model_state_dict']

                # Filter out incompatible layers
                compatible_state = {}
                for key, value in checkpoint_state.items():
                    if key in model_state:
                        if model_state[key].shape == value.shape:
                            compatible_state[key] = value
                        else:
                            logger.warning(f"Skipping {key}: shape mismatch {value.shape} vs {model_state[key].shape}")
                    else:
                        logger.warning(f"Skipping {key}: not found in current model")

                # Load compatible layers
                missing_keys, unexpected_keys = model.load_state_dict(compatible_state, strict=False)
                if missing_keys:
                    logger.warning(f"Missing keys: {len(missing_keys)}")
                if unexpected_keys:
                    logger.warning(f"Unexpected keys: {len(unexpected_keys)}")
                logger.info(f"Loaded {len(compatible_state)} compatible layers out of {len(checkpoint_state)} total")

            model.to(device)
            model.eval()

            return model

        except Exception as e:
            logger.error(f"Failed to create model from checkpoint: {e}")
            return None


# Common utility functions
def setup_matplotlib_style():
    """Setup common matplotlib style for all plots."""
    VisualizationUtils.setup_publication_style()


def create_output_directories(output_dir: str) -> Path:
    """
    Create standard output directory structure.
    
    Args:
        output_dir: Base output directory
        
    Returns:
        Path to created directory
    """
    return FileUtils.create_output_directories(output_dir)


def save_json_data(data: Dict[str, Any], filepath: Path):
    """
    Save data to JSON file with error handling.
    
    Args:
        data: Data to save
        filepath: Output file path
    """
    FileUtils.save_json_data(data, filepath)


def load_json_data(filepath: Path) -> Optional[Dict[str, Any]]:
    """
    Load data from JSON file with error handling.
    
    Args:
        filepath: Input file path
        
    Returns:
        Loaded data or None if failed
    """
    return FileUtils.load_json_data(filepath)
