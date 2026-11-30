"""
Generation Configuration.

Defines the configuration for molecule generation strategies.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional
import yaml
import json


@dataclass
class ObjectiveWeights:
    """Weights for multi-objective optimization."""
    binding_affinity: float = 1.0
    qed: float = 0.5
    sa_score: float = 0.5
    lipinski: float = 0.3

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)

    @classmethod
    def balanced(cls) -> 'ObjectiveWeights':
        """Balanced weights across all objectives."""
        return cls(
            binding_affinity=1.0,
            qed=0.5,
            sa_score=0.5,
            lipinski=0.3
        )

    @classmethod
    def binding_focused(cls) -> 'ObjectiveWeights':
        """Focus on binding affinity."""
        return cls(
            binding_affinity=2.0,
            qed=0.2,
            sa_score=0.2,
            lipinski=0.1
        )

    @classmethod
    def drug_likeness_focused(cls) -> 'ObjectiveWeights':
        """Focus on drug-likeness properties."""
        return cls(
            binding_affinity=0.5,
            qed=1.0,
            sa_score=1.0,
            lipinski=0.8
        )


@dataclass
class GenerationConfig:
    """
    Configuration for molecule generation.

    This config controls the generation strategy and all three main contributions:
    1. Uncertainty-guided rejection sampling
    2. Multi-objective Pareto optimization
    3. Multi-target selectivity control

    Attributes:
        num_molecules: Number of molecules to generate
        num_atoms: Default number of atoms per molecule (if not using pre-generation)
        guidance_scale: Classifier-free guidance scale (w_cfg)

        # Section 3.2: Uncertainty Rejection
        use_uncertainty_rejection: Enable uncertainty-guided rejection sampling
        max_rejection_attempts: Maximum rejection attempts per sample
        num_mc_samples: Number of Monte Carlo samples for epistemic uncertainty

        # Section 3.3: Multi-Objective
        use_multi_objective: Enable multi-objective Pareto optimization
        objective_weights: Weights for different objectives
        gradient_guidance_scale: Scale for property gradient guidance

        # Section 3.4: Multi-Target Selectivity
        use_multi_target: Enable multi-target selectivity control
        target_selectivity_ratio: Desired selectivity ratio R (e.g., 10.0 for 10x)

        # Pre-generation
        use_pre_generation: Use pre-generation for atom count/CoM

        # Surrogate Models
        surrogate_models: Configuration for surrogate models
    """

    # Basic generation parameters
    num_molecules: int = 1
    num_atoms: int = 25
    guidance_scale: float = 1.0  # 1.0 = no CFG (model not trained with cond dropout)

    # D3FG-style fragment generation: sample a real fragment PLAN (drug-like composition) and
    # diffuse fresh geometry, projecting each fragment onto its rigid template every reverse step.
    use_fragments: bool = False
    fragment_plans_path: str = "data/fragment_plans.pkl"
    # Final MMFF force-field relaxation of each reconstructed molecule (0 = off). Snaps bond
    # lengths/angles to physical values (bond-std -> ~0.1A); standard SBDD post-processing.
    relax_iters: int = 0

    # Section 3.2: Uncertainty-Guided Rejection Sampling
    use_uncertainty_rejection: bool = True
    max_rejection_attempts: int = 5
    num_mc_samples: int = 10
    uncertainty_threshold_percentile: float = 70.0

    # Section 3.3: Multi-Objective Pareto Optimization
    use_multi_objective: bool = False
    objective_weights: Optional[ObjectiveWeights] = None
    gradient_guidance_scale: float = 1.0

    # Section 3.4: Multi-Target Selectivity Control
    use_multi_target: bool = False
    target_selectivity_ratio: float = 1.0
    secondary_target: Any = None  # ProteinTarget, set by _config_with_secondary

    # Pre-generation model
    use_pre_generation: bool = False

    # Batched generation: process this many molecules at a time through diffusion
    # to avoid OOM on large pockets. 0 = all at once (original behavior).
    generation_batch_size: int = 10

    # Surrogate model configuration
    surrogate_models: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate configuration."""
        # Validate positive integers
        if self.num_molecules < 1:
            raise ValueError(f"num_molecules must be positive, got {self.num_molecules}")
        if self.num_atoms < 1:
            raise ValueError(f"num_atoms must be positive, got {self.num_atoms}")
        if self.max_rejection_attempts < 1:
            raise ValueError(
                f"max_rejection_attempts must be positive, got {self.max_rejection_attempts}"
            )
        if self.num_mc_samples < 1:
            raise ValueError(f"num_mc_samples must be positive, got {self.num_mc_samples}")

        # Validate floats
        if self.guidance_scale < 0:
            raise ValueError(f"guidance_scale must be non-negative, got {self.guidance_scale}")
        if not 0 <= self.uncertainty_threshold_percentile <= 100:
            raise ValueError(
                f"uncertainty_threshold_percentile must be in [0, 100], "
                f"got {self.uncertainty_threshold_percentile}"
            )
        if self.gradient_guidance_scale < 0:
            raise ValueError(
                f"gradient_guidance_scale must be non-negative, "
                f"got {self.gradient_guidance_scale}"
            )
        if self.target_selectivity_ratio < 0:
            raise ValueError(
                f"target_selectivity_ratio must be non-negative, "
                f"got {self.target_selectivity_ratio}"
            )

        # Validate dependencies
        if self.use_multi_objective and self.objective_weights is None:
            # Auto-create default weights
            object.__setattr__(self, 'objective_weights', ObjectiveWeights.balanced())

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        result = asdict(self)
        if self.objective_weights is not None:
            result['objective_weights'] = self.objective_weights.to_dict()
        return result

    def to_yaml(self, path: str) -> None:
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)

    def to_json(self, path: str) -> None:
        """Save configuration to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'GenerationConfig':
        """Create configuration from dictionary."""
        # Handle objective_weights specially
        if 'objective_weights' in config_dict and isinstance(config_dict['objective_weights'], dict):
            config_dict['objective_weights'] = ObjectiveWeights(**config_dict['objective_weights'])
        return cls(**config_dict)

    @classmethod
    def from_yaml(cls, path: str) -> 'GenerationConfig':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def from_json(cls, path: str) -> 'GenerationConfig':
        """Load configuration from JSON file."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    @classmethod
    def default_binding_only(cls) -> 'GenerationConfig':
        """Configuration for binding affinity optimization only."""
        return cls(
            use_uncertainty_rejection=True,
            use_multi_objective=False,
            use_multi_target=False
        )

    @classmethod
    def default_multi_objective(cls, weights: Optional[ObjectiveWeights] = None) -> 'GenerationConfig':
        """Configuration for multi-objective optimization."""
        return cls(
            use_uncertainty_rejection=True,
            use_multi_objective=True,
            objective_weights=weights or ObjectiveWeights.balanced(),
            use_multi_target=False
        )

    @classmethod
    def default_dual_target(cls, selectivity_ratio: float = 10.0) -> 'GenerationConfig':
        """Configuration for dual-target inhibitor design."""
        return cls(
            use_uncertainty_rejection=True,
            use_multi_objective=False,
            use_multi_target=True,
            target_selectivity_ratio=selectivity_ratio
        )

    @classmethod
    def default_unified(
        cls,
        weights: Optional[ObjectiveWeights] = None,
        selectivity_ratio: float = 10.0
    ) -> 'GenerationConfig':
        """Full GEMINI-Mol configuration with all features enabled."""
        return cls(
            use_uncertainty_rejection=True,
            use_multi_objective=True,
            objective_weights=weights or ObjectiveWeights.balanced(),
            use_multi_target=True,
            target_selectivity_ratio=selectivity_ratio
        )

    def with_updates(self, **kwargs) -> 'GenerationConfig':
        """Create a new config with updated values."""
        current_dict = self.to_dict()
        current_dict.update(kwargs)
        return self.__class__.from_dict(current_dict)
