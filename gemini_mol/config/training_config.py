"""
Training Configuration.

Defines the configuration for model training.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional, Literal
import yaml
import json


@dataclass
class TrainingConfig:
    """
    Configuration for model training.

    Attributes:
        # Data
        batch_size: Training batch size
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer

        # Optimization
        num_epochs: Number of training epochs
        learning_rate: Initial learning rate
        weight_decay: L2 regularization weight
        gradient_clip_norm: Gradient clipping norm (None to disable)
        gradient_accumulation_steps: Steps to accumulate gradients

        # Learning rate schedule
        scheduler_type: Type of LR scheduler ('cosine', 'step', 'plateau', 'warmup_cosine')
        warmup_epochs: Number of warmup epochs
        scheduler_params: Additional scheduler parameters

        # Mixed precision
        use_mixed_precision: Enable automatic mixed precision (AMP)

        # Validation
        validate_every_n_epochs: Run validation every N epochs
        early_stopping_patience: Early stopping patience (None to disable)
        early_stopping_metric: Metric to monitor for early stopping
        early_stopping_mode: 'min' or 'max' for metric

        # Checkpointing
        save_every_n_epochs: Save checkpoint every N epochs
        keep_n_checkpoints: Number of checkpoints to keep (None for all)
        save_best_only: Only save checkpoints that improve metric

        # Logging
        log_every_n_steps: Log training metrics every N steps
        use_wandb: Enable Weights & Biases logging
        use_tensorboard: Enable TensorBoard logging
        wandb_project: W&B project name
        experiment_name: Name for this experiment

        # Device
        device: Device to train on ('cuda', 'cpu', 'auto')
        distributed: Enable distributed training
        num_gpus: Number of GPUs to use (for distributed)
    """

    # Data
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True

    # Optimization
    num_epochs: int = 100
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    gradient_clip_norm: Optional[float] = 1.0
    gradient_accumulation_steps: int = 1

    # Learning rate schedule
    scheduler_type: Literal['cosine', 'step', 'plateau', 'warmup_cosine', 'none'] = 'cosine'
    warmup_epochs: int = 5
    scheduler_params: Dict[str, Any] = field(default_factory=dict)

    # Mixed precision
    use_mixed_precision: bool = True

    # Validation
    validate_every_n_epochs: int = 1
    early_stopping_patience: Optional[int] = 10
    early_stopping_metric: str = 'val_loss'
    early_stopping_mode: Literal['min', 'max'] = 'min'

    # Checkpointing
    save_every_n_epochs: int = 5
    keep_n_checkpoints: Optional[int] = 5
    save_best_only: bool = False

    # Logging
    log_every_n_steps: int = 10
    use_wandb: bool = False
    use_tensorboard: bool = True
    wandb_project: str = 'gemini-mol'
    experiment_name: Optional[str] = None

    # Device
    device: str = 'auto'
    distributed: bool = False
    num_gpus: int = 1

    def __post_init__(self):
        """Validate configuration."""
        # Validate positive integers
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {self.num_workers}")
        if self.num_epochs < 1:
            raise ValueError(f"num_epochs must be positive, got {self.num_epochs}")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be positive, "
                f"got {self.gradient_accumulation_steps}"
            )
        if self.warmup_epochs < 0:
            raise ValueError(f"warmup_epochs must be non-negative, got {self.warmup_epochs}")
        if self.validate_every_n_epochs < 1:
            raise ValueError(
                f"validate_every_n_epochs must be positive, "
                f"got {self.validate_every_n_epochs}"
            )
        if self.save_every_n_epochs < 1:
            raise ValueError(
                f"save_every_n_epochs must be positive, "
                f"got {self.save_every_n_epochs}"
            )
        if self.log_every_n_steps < 1:
            raise ValueError(
                f"log_every_n_steps must be positive, "
                f"got {self.log_every_n_steps}"
            )
        if self.num_gpus < 1:
            raise ValueError(f"num_gpus must be positive, got {self.num_gpus}")

        # Validate floats
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}"
            )
        if self.weight_decay < 0:
            raise ValueError(
                f"weight_decay must be non-negative, got {self.weight_decay}"
            )
        if self.gradient_clip_norm is not None and self.gradient_clip_norm <= 0:
            raise ValueError(
                f"gradient_clip_norm must be positive or None, "
                f"got {self.gradient_clip_norm}"
            )

        # Validate early stopping
        if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
            raise ValueError(
                f"early_stopping_patience must be positive or None, "
                f"got {self.early_stopping_patience}"
            )

        valid_modes = {'min', 'max'}
        if self.early_stopping_mode not in valid_modes:
            raise ValueError(
                f"early_stopping_mode must be one of {valid_modes}, "
                f"got {self.early_stopping_mode}"
            )

        # Validate scheduler
        valid_schedulers = {'cosine', 'step', 'plateau', 'warmup_cosine', 'none'}
        if self.scheduler_type not in valid_schedulers:
            raise ValueError(
                f"scheduler_type must be one of {valid_schedulers}, "
                f"got {self.scheduler_type}"
            )

        # Validate device
        valid_devices = {'cuda', 'cpu', 'auto'}
        if self.device not in valid_devices:
            raise ValueError(
                f"device must be one of {valid_devices}, got {self.device}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    def to_json(self, path: str) -> None:
        """Save configuration to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'TrainingConfig':
        """Create configuration from dictionary."""
        return cls(**config_dict)

    @classmethod
    def from_yaml(cls, path: str) -> 'TrainingConfig':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_json(cls, path: str) -> 'TrainingConfig':
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def default_debug(cls) -> 'TrainingConfig':
        """Fast configuration for debugging."""
        return cls(
            batch_size=2,
            num_epochs=2,
            num_workers=0,
            validate_every_n_epochs=1,
            save_every_n_epochs=1,
            log_every_n_steps=1,
            use_mixed_precision=False,
            early_stopping_patience=None,
            use_wandb=False,
            use_tensorboard=False
        )

    @classmethod
    def default_small(cls) -> 'TrainingConfig':
        """Configuration for small datasets."""
        return cls(
            batch_size=32,
            num_epochs=100,
            learning_rate=1e-4,
            warmup_epochs=5,
            use_mixed_precision=True,
            early_stopping_patience=10
        )

    @classmethod
    def default_production(cls) -> 'TrainingConfig':
        """Configuration for production training."""
        return cls(
            batch_size=64,
            num_epochs=500,
            learning_rate=5e-5,
            weight_decay=1e-4,
            warmup_epochs=10,
            gradient_accumulation_steps=2,
            use_mixed_precision=True,
            early_stopping_patience=20,
            save_every_n_epochs=10,
            keep_n_checkpoints=10,
            use_wandb=True
        )

    def with_updates(self, **kwargs) -> 'TrainingConfig':
        """Create a new config with updated values."""
        current_dict = self.to_dict()
        current_dict.update(kwargs)
        return self.__class__.from_dict(current_dict)
