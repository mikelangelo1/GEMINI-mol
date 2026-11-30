"""
Unit tests for data transforms.

Tests cover:
- Geometric transforms (rotation, translation)
- Normalization
- Feature extraction
- Augmentation
"""

import pytest
import torch
import numpy as np
from torch_geometric.data import Data


class TestGeometricTransforms:
    """Test geometric transformation operations."""

    @pytest.mark.unit
    def test_rotation_preserves_distances(self):
        """Test that rotation preserves pairwise distances."""
        positions = torch.randn(10, 3)

        # Compute original distances
        diff_orig = positions.unsqueeze(1) - positions.unsqueeze(0)
        dist_orig = torch.norm(diff_orig, dim=-1)

        # Apply random rotation
        angle = np.pi / 3
        axis = torch.tensor([0.0, 0.0, 1.0])  # Rotate around z-axis

        # Create rotation matrix (simple z-axis rotation)
        c, s = np.cos(angle), np.sin(angle)
        R = torch.tensor([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ], dtype=torch.float32)

        # Apply rotation
        rotated = positions @ R.t()

        # Compute rotated distances
        diff_rot = rotated.unsqueeze(1) - rotated.unsqueeze(0)
        dist_rot = torch.norm(diff_rot, dim=-1)

        # Distances should be preserved
        assert torch.allclose(dist_orig, dist_rot, atol=1e-5)

    @pytest.mark.unit
    def test_translation_preserves_distances(self):
        """Test that translation preserves pairwise distances."""
        positions = torch.randn(10, 3)
        translation = torch.tensor([5.0, -3.0, 2.0])

        # Original distances
        diff_orig = positions.unsqueeze(1) - positions.unsqueeze(0)
        dist_orig = torch.norm(diff_orig, dim=-1)

        # Translate
        translated = positions + translation

        # Translated distances
        diff_trans = translated.unsqueeze(1) - translated.unsqueeze(0)
        dist_trans = torch.norm(diff_trans, dim=-1)

        # Distances should be preserved
        assert torch.allclose(dist_orig, dist_trans, atol=1e-5)

    @pytest.mark.unit
    def test_centering_transform(self):
        """Test centering positions around origin."""
        positions = torch.randn(20, 3) + 10.0  # Offset from origin

        # Center positions
        centered = positions - positions.mean(dim=0, keepdim=True)

        # Check that mean is at origin
        assert torch.allclose(centered.mean(dim=0), torch.zeros(3), atol=1e-5)

    @pytest.mark.unit
    def test_normalization_transform(self):
        """Test position normalization."""
        positions = torch.randn(15, 3) * 100  # Large scale

        # Normalize to unit sphere
        norms = torch.norm(positions, dim=-1, keepdim=True)
        normalized = positions / (norms + 1e-8)

        # Check norms
        result_norms = torch.norm(normalized, dim=-1)
        assert torch.allclose(result_norms, torch.ones(15), atol=1e-5)


class TestFeatureTransforms:
    """Test feature transformation operations."""

    @pytest.mark.unit
    def test_one_hot_encoding(self):
        """Test one-hot encoding of atom types."""
        atom_types = torch.tensor([0, 1, 2, 5, 10])
        num_classes = 20

        # One-hot encode
        one_hot = torch.zeros(len(atom_types), num_classes)
        one_hot.scatter_(1, atom_types.unsqueeze(1), 1)

        # Verify shape
        assert one_hot.shape == (5, 20)

        # Verify correctness
        assert one_hot[0, 0] == 1
        assert one_hot[1, 1] == 1
        assert one_hot[4, 10] == 1
        assert one_hot.sum() == 5  # One 1 per row

    @pytest.mark.unit
    def test_feature_normalization(self):
        """Test feature normalization."""
        features = torch.randn(20, 10) * 10

        # Normalize
        mean = features.mean(dim=0, keepdim=True)
        std = features.std(dim=0, keepdim=True)
        normalized = (features - mean) / (std + 1e-8)

        # Check statistics
        assert torch.allclose(normalized.mean(dim=0), torch.zeros(10), atol=1e-5)
        assert torch.allclose(normalized.std(dim=0), torch.ones(10), atol=1e-1)

    @pytest.mark.unit
    def test_feature_concatenation(self):
        """Test concatenating multiple features."""
        feat1 = torch.randn(10, 5)
        feat2 = torch.randn(10, 3)
        feat3 = torch.randn(10, 7)

        # Concatenate
        combined = torch.cat([feat1, feat2, feat3], dim=-1)

        assert combined.shape == (10, 15)

    @pytest.mark.unit
    def test_distance_features(self):
        """Test distance-based feature extraction."""
        positions = torch.randn(10, 3)

        # Compute pairwise distances
        diff = positions.unsqueeze(1) - positions.unsqueeze(0)
        distances = torch.norm(diff, dim=-1)

        # Create distance bins
        num_bins = 10
        max_distance = 10.0

        distance_bins = torch.clamp(
            (distances / max_distance * num_bins).long(),
            0, num_bins - 1
        )

        assert distance_bins.shape == (10, 10)
        assert torch.all(distance_bins >= 0)
        assert torch.all(distance_bins < num_bins)


class TestAugmentation:
    """Test data augmentation transforms."""

    @pytest.mark.unit
    def test_random_rotation_different_outputs(self):
        """Test that random rotation produces different outputs."""
        positions = torch.randn(10, 3)

        # Apply rotation twice with different seeds
        torch.manual_seed(42)
        angle1 = torch.rand(1) * 2 * np.pi
        R1 = self._create_random_rotation_matrix(angle1)
        rotated1 = positions @ R1.t()

        torch.manual_seed(43)
        angle2 = torch.rand(1) * 2 * np.pi
        R2 = self._create_random_rotation_matrix(angle2)
        rotated2 = positions @ R2.t()

        # Should be different
        assert not torch.allclose(rotated1, rotated2)

    @pytest.mark.unit
    def test_random_noise_addition(self):
        """Test adding random noise to positions."""
        positions = torch.randn(20, 3)
        noise_level = 0.1

        # Add noise
        noise = torch.randn_like(positions) * noise_level
        noisy_positions = positions + noise

        # Should be different but similar
        assert not torch.allclose(positions, noisy_positions)
        diff = torch.norm(positions - noisy_positions, dim=-1)
        assert diff.mean() < noise_level * 3  # Within reasonable range

    @pytest.mark.unit
    def test_random_atom_masking(self):
        """Test random atom feature masking."""
        features = torch.randint(0, 74, (20,))
        mask_prob = 0.15

        # Create mask
        torch.manual_seed(42)
        mask = torch.rand(20) < mask_prob

        # Mask features
        masked_features = features.clone()
        masked_features[mask] = 0  # Mask token

        # Check that some features are masked
        assert (masked_features == 0).sum() > 0
        assert (masked_features == 0).sum() <= 20

    def _create_random_rotation_matrix(self, angle):
        """Helper to create random rotation matrix."""
        c, s = torch.cos(angle), torch.sin(angle)
        return torch.tensor([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ], dtype=torch.float32)


class TestTransformPipeline:
    """Test composition of multiple transforms."""

    @pytest.mark.unit
    def test_compose_transforms(self):
        """Test composing multiple transforms."""
        data = Data(
            pos=torch.randn(10, 3),
            x=torch.randint(0, 74, (10,)),
        )

        # Define simple transforms
        def center(d):
            d.pos = d.pos - d.pos.mean(dim=0, keepdim=True)
            return d

        def normalize(d):
            norms = torch.norm(d.pos, dim=-1, keepdim=True)
            d.pos = d.pos / (norms.max() + 1e-8)
            return d

        # Apply transforms sequentially
        transformed = center(data)
        transformed = normalize(transformed)

        assert transformed is not None
        assert hasattr(transformed, 'pos')
        assert hasattr(transformed, 'x')

    @pytest.mark.unit
    def test_transform_preserves_data_structure(self):
        """Test that transforms preserve data structure."""
        data = Data(
            pos=torch.randn(15, 3),
            x=torch.randint(0, 74, (15,)),
            edge_index=torch.randint(0, 15, (2, 30)),
        )

        # Simple transform
        def rotate(d):
            R = torch.eye(3)
            d.pos = d.pos @ R.t()
            return d

        transformed = rotate(data)

        assert hasattr(transformed, 'pos')
        assert hasattr(transformed, 'x')
        assert hasattr(transformed, 'edge_index')
        assert transformed.x.shape == data.x.shape
        assert transformed.edge_index.shape == data.edge_index.shape


class TestEdgeCases:
    """Test edge cases in transforms."""

    @pytest.mark.unit
    def test_empty_data_transform(self):
        """Test transform on empty data."""
        data = Data(
            pos=torch.zeros(0, 3),
            x=torch.zeros(0, dtype=torch.long),
        )

        # Simple transform
        def center(d):
            if d.pos.shape[0] > 0:
                d.pos = d.pos - d.pos.mean(dim=0, keepdim=True)
            return d

        transformed = center(data)
        assert transformed.pos.shape[0] == 0

    @pytest.mark.unit
    def test_single_atom_transform(self):
        """Test transform on single atom."""
        data = Data(
            pos=torch.randn(1, 3),
            x=torch.tensor([6]),  # Carbon
        )

        # Center transform
        centered = data.pos - data.pos.mean(dim=0, keepdim=True)

        # Should be at origin
        assert torch.allclose(centered, torch.zeros(1, 3), atol=1e-6)

    @pytest.mark.unit
    def test_nan_handling_in_transform(self):
        """Test handling of NaN values in transforms."""
        data = Data(
            pos=torch.tensor([[1.0, 2.0, 3.0], [float('nan'), 1.0, 2.0]]),
            x=torch.tensor([6, 7]),
        )

        # Check for NaN
        has_nan = torch.isnan(data.pos).any()
        assert has_nan

        # Filter NaN values
        valid_mask = ~torch.isnan(data.pos).any(dim=1)
        clean_data = Data(
            pos=data.pos[valid_mask],
            x=data.x[valid_mask],
        )

        assert clean_data.pos.shape[0] == 1
        assert not torch.isnan(clean_data.pos).any()
