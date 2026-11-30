"""
Diffusion Configuration.

Defines the configuration for diffusion model components.
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any, Literal
import yaml
import json


@dataclass(frozen=True)
class DiffusionConfig:
    """
    Configuration for diffusion model components.

    Attributes:
        num_timesteps: Total number of diffusion timesteps T
        beta_start: Starting value for beta schedule
        beta_end: Ending value for beta schedule
        schedule_type: Type of noise schedule ('linear', 'cosine', 'quadratic')
        loss_type: Type of loss function ('mse', 'l1', 'hybrid')
        hybrid_loss_weight: Weight for MSE in hybrid loss (L1 weight is 1 - this)
        predict_epsilon: Whether to predict noise (True) or x_0 (False)
        clip_denoised: Whether to clip predicted x_0 during sampling
        clip_range: Range for clipping [-clip_range, clip_range]
    """

    # Schedule parameters
    num_timesteps: int = 1000
    beta_start: float = 0.0001
    beta_end: float = 0.02
    schedule_type: Literal['linear', 'cosine', 'quadratic'] = 'linear'

    # Loss parameters
    loss_type: Literal['mse', 'l1', 'hybrid'] = 'mse'
    hybrid_loss_weight: float = 0.5

    # Sampling parameters
    predict_epsilon: bool = True
    clip_denoised: bool = False
    clip_range: float = 10.0

    def __post_init__(self):
        """Validate configuration values."""
        # Validate timesteps
        if self.num_timesteps < 1:
            raise ValueError(
                f"num_timesteps must be positive, got {self.num_timesteps}"
            )

        # Validate beta schedule
        if not 0 < self.beta_start < 1:
            raise ValueError(
                f"beta_start must be in (0, 1), got {self.beta_start}"
            )
        if not 0 < self.beta_end < 1:
            raise ValueError(
                f"beta_end must be in (0, 1), got {self.beta_end}"
            )
        if self.beta_start >= self.beta_end:
            raise ValueError(
                f"beta_start must be less than beta_end, "
                f"got {self.beta_start} >= {self.beta_end}"
            )

        # Validate schedule type
        valid_schedules = {'linear', 'cosine', 'quadratic'}
        if self.schedule_type not in valid_schedules:
            raise ValueError(
                f"schedule_type must be one of {valid_schedules}, "
                f"got {self.schedule_type}"
            )

        # Validate loss type
        valid_losses = {'mse', 'l1', 'hybrid'}
        if self.loss_type not in valid_losses:
            raise ValueError(
                f"loss_type must be one of {valid_losses}, "
                f"got {self.loss_type}"
            )

        # Validate hybrid loss weight
        if not 0 <= self.hybrid_loss_weight <= 1:
            raise ValueError(
                f"hybrid_loss_weight must be in [0, 1], "
                f"got {self.hybrid_loss_weight}"
            )

        # Validate clip range
        if self.clip_range <= 0:
            raise ValueError(
                f"clip_range must be positive, got {self.clip_range}"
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
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'DiffusionConfig':
        """Create configuration from dictionary."""
        return cls(**config_dict)

    @classmethod
    def from_yaml(cls, path: str) -> 'DiffusionConfig':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_json(cls, path: str) -> 'DiffusionConfig':
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def default_fast(cls) -> 'DiffusionConfig':
        """Fast diffusion for testing (fewer timesteps)."""
        return cls(
            num_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            schedule_type='linear',
            loss_type='mse'
        )

    @classmethod
    def default_standard(cls) -> 'DiffusionConfig':
        """Standard diffusion configuration."""
        return cls(
            num_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            schedule_type='linear',
            loss_type='mse'
        )

    @classmethod
    def default_cosine(cls) -> 'DiffusionConfig':
        """Cosine schedule for improved quality."""
        return cls(
            num_timesteps=1000,
            beta_start=0.0001,
            beta_end=0.02,
            schedule_type='cosine',
            loss_type='hybrid',
            hybrid_loss_weight=0.7
        )

    def with_updates(self, **kwargs) -> 'DiffusionConfig':
        """
        Create a new config with updated values.

        Since the config is frozen, this creates a new instance.
        """
        current_dict = self.to_dict()
        current_dict.update(kwargs)
        return self.__class__.from_dict(current_dict)
