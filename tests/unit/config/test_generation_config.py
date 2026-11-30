"""
Unit tests for GenerationConfig.
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

# Import directly from config module (avoids importing full gemini_mol package)
from gemini_mol.config.generation_config import GenerationConfig, ObjectiveWeights


class TestObjectiveWeights:
    """Test ObjectiveWeights configuration."""

    def test_default_creation(self):
        """Test default objective weights."""
        weights = ObjectiveWeights()
        assert weights.binding_affinity == 1.0
        assert weights.qed == 0.5

    def test_balanced_preset(self):
        """Test balanced preset."""
        weights = ObjectiveWeights.balanced()
        assert weights.binding_affinity > 0
        assert weights.qed > 0

    def test_binding_focused_preset(self):
        """Test binding-focused preset."""
        weights = ObjectiveWeights.binding_focused()
        assert weights.binding_affinity > weights.qed

    def test_drug_likeness_focused_preset(self):
        """Test drug-likeness-focused preset."""
        weights = ObjectiveWeights.drug_likeness_focused()
        assert weights.qed > weights.binding_affinity


class TestGenerationConfigValidation:
    """Test generation configuration validation."""

    def test_valid_config(self):
        """Test that valid configuration is accepted."""
        config = GenerationConfig(
            num_molecules=10,
            num_atoms=25,
            guidance_scale=3.0
        )
        assert config.num_molecules == 10
        assert config.num_atoms == 25

    def test_negative_num_molecules(self):
        """Test that negative num_molecules raises error."""
        with pytest.raises(ValueError, match="num_molecules must be positive"):
            GenerationConfig(num_molecules=-1)

    def test_negative_guidance_scale(self):
        """Test that negative guidance_scale raises error."""
        with pytest.raises(ValueError, match="guidance_scale must be non-negative"):
            GenerationConfig(guidance_scale=-1.0)

    def test_invalid_percentile(self):
        """Test that invalid percentile raises error."""
        with pytest.raises(ValueError, match="uncertainty_threshold_percentile must be in"):
            GenerationConfig(uncertainty_threshold_percentile=150.0)

    def test_auto_create_objective_weights(self):
        """Test that objective_weights are auto-created when needed."""
        config = GenerationConfig(use_multi_objective=True)
        assert config.objective_weights is not None
        assert isinstance(config.objective_weights, ObjectiveWeights)


class TestGenerationConfigPresets:
    """Test preset configurations."""

    def test_binding_only_preset(self):
        """Test binding-only preset."""
        config = GenerationConfig.default_binding_only()
        assert config.use_uncertainty_rejection is True
        assert config.use_multi_objective is False
        assert config.use_multi_target is False

    def test_multi_objective_preset(self):
        """Test multi-objective preset."""
        config = GenerationConfig.default_multi_objective()
        assert config.use_multi_objective is True
        assert config.objective_weights is not None

    def test_dual_target_preset(self):
        """Test dual-target preset."""
        config = GenerationConfig.default_dual_target(selectivity_ratio=10.0)
        assert config.use_multi_target is True
        assert config.target_selectivity_ratio == 10.0

    def test_unified_preset(self):
        """Test unified preset with all features."""
        config = GenerationConfig.default_unified()
        assert config.use_uncertainty_rejection is True
        assert config.use_multi_objective is True
        assert config.use_multi_target is True


class TestGenerationConfigSerialization:
    """Test configuration serialization."""

    def test_to_dict_with_objective_weights(self):
        """Test conversion to dict with objective weights."""
        weights = ObjectiveWeights.balanced()
        config = GenerationConfig(
            use_multi_objective=True,
            objective_weights=weights
        )
        config_dict = config.to_dict()
        assert 'objective_weights' in config_dict
        assert isinstance(config_dict['objective_weights'], dict)

    def test_from_dict_with_objective_weights(self):
        """Test creation from dict with objective weights."""
        config_dict = {
            'num_molecules': 10,
            'use_multi_objective': True,
            'objective_weights': {
                'binding_affinity': 1.5,
                'qed': 0.8,
                'sa_score': 0.6,
                'lipinski': 0.4
            }
        }
        config = GenerationConfig.from_dict(config_dict)
        assert config.use_multi_objective is True
        assert isinstance(config.objective_weights, ObjectiveWeights)
        assert config.objective_weights.binding_affinity == 1.5
