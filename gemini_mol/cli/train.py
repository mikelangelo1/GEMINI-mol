#!/usr/bin/env python3
"""
CLI for training GEMINI-Mol models using the TrainingPipeline API.

This is a thin wrapper around api/training_pipeline.py that handles:
- Config file loading
- Dataset creation
- Argument parsing

The actual training logic is in TrainingPipeline for reusability.
"""

import argparse
import yaml
import torch
from pathlib import Path
from easydict import EasyDict
from torch.utils.data import random_split
from torch_geometric.loader import DataLoader
import logging

from ..api.training_pipeline import TrainingPipeline
from ..data import ProteinLigandDataset
from ..data.transforms import Compose, get_transform
from ..utils.common_utils import ValidationUtils, FileUtils

logger = logging.getLogger(__name__)


def load_config_with_includes(config_path: str) -> EasyDict:
    """
    Load YAML config with !include directive support.

    Recursively resolves !include directives in config files.
    """
    def include_constructor(loader, node):
        """Handle !include directive."""
        include_path = loader.construct_scalar(node)
        config_dir = Path(config_path).parent
        include_file = config_dir / include_path

        with open(include_file, 'r') as f:
            return yaml.safe_load(f)

    # Register custom constructor
    yaml.add_constructor('!include', include_constructor, Loader=yaml.SafeLoader)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return EasyDict(config)


def create_dataloaders(config: EasyDict, logger: logging.Logger):
    """
    Create train and validation dataloaders from config.

    Args:
        config: Configuration dictionary
        logger: Logger instance

    Returns:
        Tuple of (train_loader, val_loader)
    """
    logger.info("Loading dataset...")

    dataset_config = config.get('dataset', {})

    # Setup transforms
    transform = None
    transform_configs = config.get('transforms') or dataset_config.get('transform')

    if transform_configs:
        transform_list = [get_transform(t) for t in transform_configs]
        transform = Compose(transform_list)
        logger.info(f"Applied {len(transform_list)} transforms")

    # Get dataset path
    raw_path = dataset_config.get('path') or dataset_config.get('raw_path', 'data/crossdocked_pocket10')

    # Load dataset
    try:
        dataset = ProteinLigandDataset(
            raw_path=raw_path,
            config=config.get('model'),
            transform=transform,
            validate=dataset_config.get('validate', True)
        )
        logger.info(f"Loaded dataset with {len(dataset)} samples")
    except Exception as e:
        logger.error(f"Failed to load dataset from {raw_path}: {e}")
        logger.info("Please ensure the dataset exists and is properly formatted.")
        raise

    # Split dataset
    train_split = dataset_config.get('train_split', 0.8)
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(config.get('training', {}).get('seed', 42))
    )

    logger.info(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    # Create dataloaders
    training_config = config.get('training', {})
    batch_size = training_config.get('batch_size', 8)
    num_workers = training_config.get('num_workers', 4)
    pin_memory = training_config.get('pin_memory', True)
    persistent_workers = training_config.get('persistent_workers', True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers if num_workers > 0 else False
    )

    logger.info(f"Created dataloaders (batch_size={batch_size}, num_workers={num_workers})")

    return train_loader, val_loader


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(
        description="Train GEMINI-Mol model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Required arguments
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file"
    )

    # Optional arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Output directory for checkpoints and logs"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/cpu, default: auto-detect)"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint"
    )

    # Advanced options
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable WandB logging"
    )
    parser.add_argument(
        "--calibrate-uncertainty",
        action="store_true",
        help="Calibrate uncertainty thresholds after training"
    )
    parser.add_argument(
        "--gen-check-every",
        type=int,
        default=0,
        help="Fail-fast monitoring: every N steps, checkpoint + generate molecules "
             "and log %% connected/parsed/aromatic (0 = off)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging"
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)

    # Validate config file
    if not ValidationUtils.validate_file_exists(args.config, "config file"):
        return 1

    # Load configuration with !include support
    logger.info(f"Loading config: {args.config}")
    try:
        config = load_config_with_includes(args.config)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return 1

    # Create output directory
    output_dir = FileUtils.create_output_directories(args.output_dir)
    logger.info(f"Output directory: {output_dir}")

    # Setup device
    if args.device:
        device = torch.device(args.device)
    elif 'hardware' in config and 'device' in config.hardware:
        device = torch.device(config.hardware.device)
    elif 'training' in config and 'device' in config.training:
        device = torch.device(config.training.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    logger.info(f"Using device: {device}")

    # Create dataloaders
    try:
        train_loader, val_loader = create_dataloaders(config, logger)
    except Exception as e:
        logger.error(f"Failed to create dataloaders: {e}")
        return 1

    # Override WandB setting if --no-wandb flag is set
    use_wandb = not args.no_wandb and config.get('training', {}).get('use_wandb', False)

    # Resume from checkpoint if specified
    if args.resume:
        logger.info(f"Resuming from checkpoint: {args.resume}")

    # Create training pipeline using factory method
    logger.info("Initializing training pipeline...")
    try:
        pipeline = TrainingPipeline.from_config(
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            output_dir=output_dir,
            use_wandb=use_wandb,
            calibrate_uncertainty=args.calibrate_uncertainty,
            resume_checkpoint=args.resume,
            gen_check_every=args.gen_check_every,
        )
    except Exception as e:
        logger.error(f"Failed to create training pipeline: {e}")
        if args.debug:
            raise
        return 1

    # Start training
    num_epochs = config.get('training', {}).get('epochs', 100)
    logger.info(f"Starting training for {num_epochs} epochs...")

    try:
        results = pipeline.train(num_epochs=num_epochs)

        logger.info("\n" + "=" * 70)
        logger.info("TRAINING COMPLETED SUCCESSFULLY")
        logger.info("=" * 70)
        logger.info(f"Best model saved to: {output_dir / 'best_model.pth'}")
        logger.info(f"Training history: {output_dir / 'training_history.json'}")

        return 0

    except KeyboardInterrupt:
        logger.warning("\nTraining interrupted by user")
        return 130
    except Exception as e:
        logger.error(f"\nTraining failed: {e}")
        if args.debug:
            raise
        return 1


if __name__ == "__main__":
    exit(main())
