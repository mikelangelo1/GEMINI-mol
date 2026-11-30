"""
High-Level Training Pipeline for GEMINI-Mol

This is the user-facing API that coordinates all components:
- Trainer (core training loop)
- Callbacks (monitoring, checkpointing)
- Logger (W&B, visualization)
- Uncertainty (calibration after training)
"""

import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import torch
from torch.utils.data import DataLoader

# Configure PyTorch CUDA memory allocator to reduce fragmentation
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

from ..engine.trainer import Trainer
from ..engine.callbacks import (
    CallbackList,
    CheckpointCallback,
    EarlyStoppingCallback,
    GenerationValidationCallback,
)
from ..engine.callbacks_integration import CombinedMonitoringCallback
from ..modules.uncertainty.quantifier import UncertaintyCalibrator, UncertaintyQuantifier
from ..core.diffusion import DiffusionScheduler, DiffusionDenoiser

logger = logging.getLogger(__name__)


class TrainingPipeline:
    """
    Training pipeline that coordinates all components.
    """
    # TODO: Migrate parameters to config structure

    def __init__(
        self,
        model: torch.nn.Module,
        diffusion_denoiser: DiffusionDenoiser,
        diffusion_scheduler: DiffusionScheduler,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        output_dir: str = "outputs/",
        device: Optional[torch.device] = None,
        # Config storage
        config: Optional[Dict[str, Any]] = None,
        # Logging options
        use_wandb: bool = False,
        wandb_project: str = "gemini-mol",
        wandb_name: Optional[str] = None,
        use_tensorboard: bool = False,
        create_plots: bool = True,
        plot_every_n_epochs: int = 10,
        # Training options
        max_grad_norm: float = 1.0,
        early_stopping_patience: int = 20,
        # Uncertainty options
        calibrate_uncertainty: bool = False,
        resume_checkpoint: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize training pipeline.

        Args:
            model: GeminiMol model
            diffusion_denoiser: Diffusion denoising module
            diffusion_scheduler: Diffusion scheduler
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            scheduler: Learning rate scheduler (optional)
            output_dir: Output directory
            device: Device
            use_wandb: Whether to log to W&B
            wandb_project: W&B project name
            wandb_name: W&B run name
            use_tensorboard: Whether to log to TensorBoard
            create_plots: Whether to create training plots
            plot_every_n_epochs: Create plots every N epochs
            max_grad_norm: Maximum gradient norm
            early_stopping_patience: Early stopping patience
            calibrate_uncertainty: Whether to calibrate uncertainty after training
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.config = config

        self.model = model
        self.diffusion_denoiser = diffusion_denoiser
        self.diffusion_scheduler = diffusion_scheduler
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.calibrate_uncertainty = calibrate_uncertainty
        self.resume_checkpoint = resume_checkpoint
        self.callbacks = self._create_callbacks(
            use_wandb=use_wandb,
            wandb_project=wandb_project,
            wandb_name=wandb_name,
            use_tensorboard=use_tensorboard,
            create_plots=create_plots,
            plot_every_n_epochs=plot_every_n_epochs,
            early_stopping_patience=early_stopping_patience,
            gen_check_every=int(kwargs.get('gen_check_every', 0)),
        )
        self.trainer = Trainer(
            model=model,
            diffusion_denoiser=diffusion_denoiser,
            diffusion_scheduler=diffusion_scheduler,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=self.device,
            callbacks=self.callbacks,
            scheduler=scheduler,
            max_grad_norm=max_grad_norm,
            use_mixed_precision=kwargs.get('use_mixed_precision', False),
            gradient_accumulation_steps=kwargs.get('gradient_accumulation_steps', 1),
            config=self.config  # Pass config for saving
        )

        logger.info(f"Training pipeline initialized")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Device: {self.device}")

    def _create_callbacks(
        self,
        use_wandb: bool,
        wandb_project: str,
        wandb_name: Optional[str],
        use_tensorboard: bool,
        create_plots: bool,
        plot_every_n_epochs: int,
        early_stopping_patience: int,
        gen_check_every: int = 0,
    ) -> CallbackList:
        """
        Create callbacks for monitoring and logging.

        Uses the new integrated callback system:
        - CombinedMonitoringCallback: Wraps TrainingMonitor + MetricsTracker
        - CheckpointCallback: Model checkpointing
        - EarlyStoppingCallback: Early stopping based on validation loss
        """
        callbacks = CallbackList()
        callbacks.append(CombinedMonitoringCallback(
            output_dir=str(self.output_dir),
            visualize=create_plots,
            use_wandb=use_wandb,
            use_tensorboard=use_tensorboard,
            plot_every_n_epochs=plot_every_n_epochs,
            track_resources=True,
            log_to_file=True,
            log_interval=10
        ))

        callbacks.append(CheckpointCallback(
            output_dir=self.output_dir,
            save_best_only=True,
            monitor='val_loss'
        ))

        if early_stopping_patience > 0:
            callbacks.append(EarlyStoppingCallback(
                monitor='val_loss',
                patience=early_stopping_patience
            ))

        # Fail-fast generation monitoring: checkpoint + generate every N steps
        if gen_check_every and gen_check_every > 0:
            callbacks.append(GenerationValidationCallback(
                output_dir=str(self.output_dir),
                every_n_steps=gen_check_every,
            ))
            logger.info(f"  GenerationValidationCallback (every {gen_check_every} steps)")

        logger.info("Callbacks initialized:")
        logger.info("  CombinedMonitoringCallback (TrainingMonitor + MetricsTracker)")
        logger.info(f"    - Visualization: {create_plots}")
        logger.info(f"    - W&B: {use_wandb}")
        logger.info(f"    - TensorBoard: {use_tensorboard}")
        logger.info("  CheckpointCallback")
        if early_stopping_patience > 0:
            logger.info(f"  EarlyStoppingCallback (patience={early_stopping_patience})")

        return callbacks

    def train(self, num_epochs: int) -> Dict[str, Any]:
        """
        Run the training pipeline.

        Args:
            num_epochs: Number of epochs to train

        Returns:
            Training results dictionary
        """
        logger.info("=" * 70)
        logger.info("STARTING TRAINING PIPELINE")
        logger.info("=" * 70)

        # Resume from checkpoint if specified
        if self.resume_checkpoint:
            logger.info(f"Resuming training from checkpoint: {self.resume_checkpoint}")
            self.trainer.load_checkpoint(Path(self.resume_checkpoint))

        # Train the model
        results = self.trainer.train(num_epochs=num_epochs)

        if self.calibrate_uncertainty and self.val_loader is not None:
            logger.info("\n" + "=" * 70)
            logger.info("CALIBRATING UNCERTAINTY THRESHOLDS")
            logger.info("=" * 70)

            thresholds = self._calibrate_uncertainty()
            results['uncertainty_thresholds'] = thresholds

            # Save thresholds
            import json
            thresholds_path = self.output_dir / "uncertainty_thresholds.json"
            with open(thresholds_path, 'w') as f:
                json.dump({str(k): v for k, v in thresholds.items()}, f, indent=2)

            logger.info(f"Uncertainty thresholds saved: {thresholds_path}")

        logger.info("\n" + "=" * 70)
        logger.info("TRAINING PIPELINE COMPLETED")
        logger.info("=" * 70)

        return results

    def _calibrate_uncertainty(self) -> Dict[int, float]:
        """Calibrate uncertainty thresholds using validation set."""
        quantifier = UncertaintyQuantifier(
            model=self.model,
            diffusion_denoiser=self.diffusion_denoiser,
            num_mc_samples=10
        )

        calibrator = UncertaintyCalibrator(
            uncertainty_quantifier=quantifier,
            diffusion_scheduler=self.diffusion_scheduler,
            k_min=1.0,
            k_max=2.0
        )

        thresholds = calibrator.calibrate(
            val_dataloader=self.val_loader,
            device=self.device,
            max_samples=100  # Calibrate on subset for speed
        )

        return thresholds

    @classmethod
    def from_config(
        cls,
        config,
        train_loader: Optional[DataLoader] = None,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
        **kwargs
    ):
        """
        Create pipeline from configuration dictionary.

        This factory method builds all components (model, diffusion scheduler,
        denoiser, optimizer, scheduler) from config and assembles the pipeline.

        Args:
            config: Configuration dictionary (EasyDict or dict)
            train_loader: Optional training data loader (if None, must be provided via config)
            val_loader: Optional validation data loader
            device: Optional device (defaults to CUDA if available)
            **kwargs: Additional arguments to override config

        Returns:
            TrainingPipeline instance
        """
        from ..models.se3_gnn_model import GeminiMol

        # Config should be a dict/EasyDict (already loaded by caller)
        if isinstance(config, (str, Path)):
            raise ValueError(
                f"from_config() expects a loaded config dict, not a path. "
                f"Got: {config}. Load the config first using yaml.safe_load()"
            )

        device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Build all components using factory method
        components = cls._build_components(config, device)

        model = components['model']
        diffusion_denoiser = components['diffusion_denoiser']
        diffusion_scheduler = components['diffusion_scheduler']
        optimizer = components['optimizer']
        scheduler = components['scheduler']

        training_config = config.get('training', {})

        # Create pipeline
        pipeline = cls(
            model=model,
            diffusion_denoiser=diffusion_denoiser,
            diffusion_scheduler=diffusion_scheduler,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            output_dir=kwargs.get('output_dir', training_config.get('output_dir', 'outputs/')),
            device=device,
            config=config,  # Store full config for saving
            # Logging options
            use_wandb=kwargs.get('use_wandb', config.get('use_wandb', False)),
            wandb_project=kwargs.get('wandb_project', config.get('wandb_project', 'gemini-mol')),
            wandb_name=kwargs.get('wandb_name', config.get('exp_name', None)),
            use_tensorboard=kwargs.get('use_tensorboard', training_config.get('use_tensorboard', False)),
            create_plots=kwargs.get('create_plots', training_config.get('create_plots', True)),
            plot_every_n_epochs=kwargs.get('plot_every_n_epochs', training_config.get('plot_every_n_epochs', 10)),
            # Training options
            max_grad_norm=kwargs.get('max_grad_norm', training_config.get('max_grad_norm', 1.0)),
            early_stopping_patience=kwargs.get('early_stopping_patience', training_config.get('early_stopping_patience', 20)),
            use_mixed_precision=kwargs.get('use_mixed_precision', training_config.get('mixed_precision', False)),
            gradient_accumulation_steps=kwargs.get('gradient_accumulation_steps', training_config.get('gradient_accumulation_steps', 1)),
            # Uncertainty options
            calibrate_uncertainty=kwargs.get('calibrate_uncertainty', False),
            # Resume option
            resume_checkpoint=kwargs.get('resume_checkpoint', None),
            # Fail-fast generation monitoring (0 = off)
            gen_check_every=int(kwargs.get('gen_check_every', 0)),
        )

        return pipeline

    @staticmethod
    def _validate_config(config: Dict[str, Any], inference_mode: bool = False) -> None:
        """
        Validate configuration to prevent silent fallbacks.

        Args:
            config: Configuration dictionary
            inference_mode: Whether validation is for inference (relaxed checks)

        Raises:
            ValueError: If required config keys are missing
        """
        # Required top-level sections
        required_sections = ['model', 'diffusion', 'training']
        for section in required_sections:
            if section not in config:
                raise ValueError(
                    f"Missing required config section: '{section}'. "
                    f"Available sections: {list(config.keys())}"
                )

        model_config = config['model']
        diffusion_config = config['diffusion']
        training_config = config['training']

        # Required model parameters
        required_model_keys = ['hidden_size', 'num_layers', 'num_heads']
        for key in required_model_keys:
            if key not in model_config:
                raise ValueError(
                    f"Missing required model config: '{key}'. "
                    f"Available keys: {list(model_config.keys())}"
                )

        # Required diffusion parameters
        required_diffusion_keys = ['num_timesteps', 'beta_start', 'beta_end', 'noise_schedule']
        for key in required_diffusion_keys:
            if key not in diffusion_config:
                raise ValueError(
                    f"Missing required diffusion config: '{key}'. "
                    f"Available keys: {list(diffusion_config.keys())}"
                )

        # Required training parameters
        if inference_mode:
            required_training_keys = ['batch_size']
        else:
            required_training_keys = ['batch_size', 'epochs', 'learning_rate']

        for key in required_training_keys:
            if key not in training_config:
                raise ValueError(
                    f"Missing required training config: '{key}'. "
                    f"Available keys: {list(training_config.keys())}"
                )

        logger.info("Configuration validation passed - all required keys present")

    @staticmethod
    def _get_with_warning(config: Dict[str, Any], key: str, default: Any, config_name: str) -> Any:
        """
        Get config value with explicit warning when using default.

        Args:
            config: Config dict
            key: Key to lookup
            default: Default value
            config_name: Name of config section for logging

        Returns:
            Config value or default
        """
        if key not in config:
            logger.warning(
                f"FALLBACK: '{key}' not found in {config_name} config. "
                f"Using default value: {default}. "
                f"This may not match your expectations!"
            )
            return default
        return config[key]

    @staticmethod
    def _build_components(config, device: torch.device, inference_mode: bool = False) -> Dict[str, Any]:
        """
        Factory method to build all training components from config.

        This method constructs:
        1. GeminiMol model
        2. DiffusionDenoiser (contains SinusoidalTimestepEmbedding + NoisePredictor)
        3. DiffusionScheduler
        4. Unified optimizer (model + denoiser parameters)
        5. Learning rate scheduler with warmup

        Args:
            config: Configuration dictionary
            device: Device for model placement
            inference_mode: Whether to build components for inference (skips optimizer/scheduler)

        Returns:
            Dictionary containing all components
        """
        from ..models.se3_gnn_model import GeminiMol
        
        # VALIDATE CONFIG FIRST - fail fast on missing required keys
        TrainingPipeline._validate_config(config, inference_mode=inference_mode)

        model_config = config['model']  # No .get() - validated above
        diffusion_config = config['diffusion']
        training_config = config['training']

        # 1. Initialize the Base Model (GeminiMol with SE3 Transformer)

        # SE3 transformer specific config
        se3_config = model_config.get('se3_transformer', {})

        # Get helper for logging
        get = TrainingPipeline._get_with_warning

        # Required parameters (validated above)
        hidden_size = model_config['hidden_size']
        num_layers = model_config['num_layers']
        num_heads = model_config['num_heads']

        # Optional parameters with fallback warnings
        model = GeminiMol(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            vector_size=get(model_config, 'vector_size',
                           se3_config.get('vector_dim', 64), 'model'),
            scalar_dim=get(model_config, 'scalar_dim',
                          se3_config.get('scalar_dim', 128), 'model'),
            dropout=get(model_config, 'dropout',
                       se3_config.get('dropout', 0.1), 'model'),
            use_checkpointing=get(model_config, 'use_checkpointing', True, 'model'),
            enable_uncertainty=get(model_config, 'enable_uncertainty', True, 'model'),
            enable_consistency_loss=get(model_config, 'enable_consistency_loss', True, 'model'),
            enable_geometric_features=get(model_config, 'enable_geometric_features', True, 'model'),
            enable_attention=get(model_config, 'enable_attention', True, 'model'),
            num_fg_types=get(model_config, 'num_fg_types', 26, 'model'),
            # Protein features
            use_protein_sidechain=get(model_config, 'use_protein_sidechain', True, 'model'),
            use_protein_torsion=get(model_config, 'use_protein_torsion', True, 'model'),
            max_heavy_atoms=get(model_config, 'max_heavy_atoms', 15, 'model'),
            num_chi_angles=get(model_config, 'num_chi_angles', 4, 'model'),
            # Ligand features
            use_ligand_embeddings=get(model_config, 'use_ligand_embeddings', True, 'model'),
            use_ligand_fg=get(model_config, 'use_ligand_fg', True, 'model'),
            use_ligand_fg_frames=get(model_config, 'use_ligand_fg_frames', True, 'model'),
            use_ligand_scaffolds=get(model_config, 'use_ligand_scaffolds', True, 'model'),
            # Edge configuration
            num_r_gaussian=get(model_config, 'num_r_gaussian', 20, 'model'),
            edge_cutoff=get(model_config, 'edge_cutoff', 10.0, 'model'),
            # Geometry backbone selection
            backbone_type=get(model_config, 'backbone_type', 'se3_transformer', 'model'),
            egnn_cutoff=get(model_config, 'egnn_cutoff', 3.7, 'model'),
            num_knn=get(model_config, 'num_knn', 32, 'model'),
        ).to(device)

        logger.info(f"GeminiMol initialized: hidden_size={model.config.hidden_size}, "
                   f"num_layers={model.config.num_layers}, checkpointing={model.config.use_checkpointing}")

        # 2. Initialize Diffusion Scheduler

        # Required diffusion parameters (validated above)
        num_timesteps = diffusion_config['num_timesteps']
        beta_start = diffusion_config['beta_start']
        beta_end = diffusion_config['beta_end']
        noise_schedule = diffusion_config['noise_schedule']

        diffusion_scheduler = DiffusionScheduler(
            num_timesteps=num_timesteps,
            beta_start=beta_start,
            beta_end=beta_end,
            schedule_type=noise_schedule,
            device=device
        )

        logger.info(f"DiffusionScheduler initialized: {num_timesteps} timesteps, "
                   f"schedule={noise_schedule}")

        # 3. Initialize DiffusionDenoiser
        #    (contains SinusoidalTimestepEmbedding + NoisePredictor internally)

        hidden_size = model.config.hidden_size
        num_noise_layers = get(diffusion_config, 'num_noise_layers', 3, 'diffusion')
        objective_embedding_dim = get(diffusion_config, 'objective_embedding_dim', 256, 'diffusion')

        diffusion_denoiser = DiffusionDenoiser(
            hidden_size=hidden_size,
            num_timesteps=num_timesteps,
            num_noise_layers=num_noise_layers,
            objective_embedding_dim=objective_embedding_dim
        ).to(device)

        logger.info(f"DiffusionDenoiser initialized: hidden_size={hidden_size}, "
                   f"num_noise_layers={num_noise_layers}, objective_embedding_dim={objective_embedding_dim}")

        # If inference mode, return components without optimizer/scheduler
        if inference_mode:
            return {
                'model': model,
                'diffusion_denoiser': diffusion_denoiser,
                'diffusion_scheduler': diffusion_scheduler,
                'optimizer': None,
                'scheduler': None
            }

        # 4. Optimizer (GeminiMol parameters only)

        # Required training parameters (validated above)
        learning_rate = training_config['learning_rate']

        # Optional training parameters
        weight_decay = get(training_config, 'weight_decay', 1e-6, 'training')

        # Only the model is optimised. Noise/atom-type/bond prediction now lives
        # ENTIRELY inside GeminiMol (equivariant se3_vector + type_head + bond_head);
        # the standalone DiffusionDenoiser is vestigial and its parameters receive no
        # gradients, so it is excluded from the optimizer (ARCHITECTURE_AUDIT.md A1).
        all_parameters = list(model.parameters())

        # Get optimizer config from top level
        optimizer_config = config.get('optimizer', {})
        optimizer_type = get(optimizer_config, 'type', 'adam', 'optimizer').lower()

        if optimizer_type == 'adam':
            optimizer = torch.optim.Adam(
                all_parameters,
                lr=get(optimizer_config, 'lr', learning_rate, 'optimizer'),
                weight_decay=get(optimizer_config, 'weight_decay', weight_decay, 'optimizer'),
                betas=get(optimizer_config, 'betas', (0.9, 0.999), 'optimizer'),
                eps=get(optimizer_config, 'eps', 1e-8, 'optimizer')
            )
        elif optimizer_type == 'adamw':
            optimizer = torch.optim.AdamW(
                all_parameters,
                lr=get(optimizer_config, 'lr', learning_rate, 'optimizer'),
                weight_decay=get(optimizer_config, 'weight_decay', weight_decay, 'optimizer'),
                betas=get(optimizer_config, 'betas', (0.9, 0.999), 'optimizer'),
                eps=get(optimizer_config, 'eps', 1e-8, 'optimizer')
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")

        logger.info(f"Optimizer initialized: {optimizer_type}, lr={optimizer.param_groups[0]['lr']}, "
                   f"weight_decay={optimizer.param_groups[0]['weight_decay']}")

        # 5. Learning Rate Scheduler with Warmup

        scheduler_config = config.get('scheduler', {})  # scheduler is at top level
        scheduler_type = scheduler_config.get('type', 'cosine_annealing').lower()

        scheduler = None
        if scheduler_type in ['cosine', 'cosine_annealing']:
            # Cosine annealing with warmup
            T_max = scheduler_config.get('T_max', training_config.get('epochs', 100))
            eta_min = scheduler_config.get('eta_min', 1e-6)

            base_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=T_max,
                eta_min=eta_min
            )

            warmup_epochs = training_config.get('warmup_epochs', 0)
            if warmup_epochs > 0:
                # Simple linear warmup
                def lr_lambda(epoch):
                    # During warmup: linear from 0 to 1
                    if epoch < warmup_epochs:
                        return float(epoch + 1) / float(warmup_epochs)
                    return 1.0

                warmup = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
                
                # Use SequentialLR to chain them: Warmup -> Cosine
                # Note: SequentialLR arguments are (optimizer, schedulers, milestones)
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    schedulers=[warmup, base_scheduler],
                    milestones=[warmup_epochs]
                )
            else:
                scheduler = base_scheduler

            logger.info(f"Cosine annealing scheduler initialized: T_max={T_max}, "
                       f"eta_min={eta_min}, warmup_epochs={warmup_epochs}")

        elif scheduler_type == 'step':
            step_size = scheduler_config.get('step_size', 30)
            gamma = scheduler_config.get('gamma', 0.1)

            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=step_size,
                gamma=gamma
            )

            logger.info(f"StepLR scheduler initialized: step_size={step_size}, gamma={gamma}")

        elif scheduler_type == 'none' or scheduler_type is None:
            logger.info("No learning rate scheduler")

        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

        # Return all components

        return {
            'model': model,
            'diffusion_denoiser': diffusion_denoiser,
            'diffusion_scheduler': diffusion_scheduler,
            'optimizer': optimizer,
            'scheduler': scheduler
        }


def train_model(
    model: torch.nn.Module,
    diffusion_denoiser: DiffusionDenoiser,
    diffusion_scheduler: DiffusionScheduler,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int,
    output_dir: str = "outputs/",
    **kwargs
) -> Dict[str, Any]:
    """
    Convenience function for training.

    Args:
        model: GeminiMol model
        diffusion_denoiser: Diffusion denoising module
        diffusion_scheduler: Diffusion scheduler
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of epochs
        output_dir: Output directory
        **kwargs: Additional arguments for TrainingPipeline

    Returns:
        Training results
    """
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(diffusion_denoiser.parameters()),
        lr=kwargs.get('lr', 1e-4)
    )

    pipeline = TrainingPipeline(
        model=model,
        diffusion_denoiser=diffusion_denoiser,
        diffusion_scheduler=diffusion_scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        output_dir=output_dir,
        **kwargs
    )

    return pipeline.train(num_epochs=num_epochs)
