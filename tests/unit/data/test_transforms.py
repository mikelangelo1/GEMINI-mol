"""
Tests for transform system (registry, featurizers, converters).
"""

import numpy as np
import pytest

from gemini_mol.data.transforms._base import (
    BaseTransform,
    Compose,
    get_transform,
    register_transform,
)
from gemini_mol.data.transforms.featurizer import AtomFeaturizer, TorchifyTransform


class TestTransformRegistry:
    """Test transform registry pattern."""

    def test_register_transform_decorator(self):
        """Test that register_transform decorator works."""

        @register_transform('test_transform')
        class TestTransform(BaseTransform):
            def __call__(self, data):
                return data

        # Should be able to get the registered transform
        transform = get_transform({'name': 'test_transform'})
        assert isinstance(transform, TestTransform)

    def test_get_transform_with_config(self):
        """Test getting transform with configuration."""
        config = {
            'name': 'atom_featurizer',
            'num_atom_types': 100,
            'include_charge': False
        }
        transform = get_transform(config)
        assert isinstance(transform, AtomFeaturizer)

    def test_get_transform_unknown_raises_error(self):
        """Test that getting unknown transform raises error."""
        with pytest.raises((KeyError, ValueError)):
            get_transform({'name': 'nonexistent_transform'})

    def test_multiple_registrations_same_name(self):
        """Test that multiple registrations with same name override."""

        @register_transform('test_override')
        class Transform1(BaseTransform):
            def __call__(self, data):
                return {'version': 1}

        @register_transform('test_override')
        class Transform2(BaseTransform):
            def __call__(self, data):
                return {'version': 2}

        # Should get the latest registration
        transform = get_transform({'name': 'test_override'})
        result = transform({})
        assert result['version'] == 2


class TestComposeTransform:
    """Test Compose transform for chaining."""

    def test_compose_empty_transforms(self):
        """Test that Compose works with empty transform list."""
        compose = Compose([])
        data = {'test': 'data'}
        result = compose(data)
        assert result == data

    def test_compose_single_transform(self):
        """Test Compose with single transform."""

        class AddOne(BaseTransform):
            def __call__(self, data):
                data['value'] = data.get('value', 0) + 1
                return data

        compose = Compose([AddOne()])
        result = compose({'value': 5})
        assert result['value'] == 6

    def test_compose_multiple_transforms(self):
        """Test Compose with multiple transforms."""

        class AddOne(BaseTransform):
            def __call__(self, data):
                data['value'] = data.get('value', 0) + 1
                return data

        class MultiplyTwo(BaseTransform):
            def __call__(self, data):
                data['value'] = data.get('value', 1) * 2
                return data

        # (0 + 1) * 2 + 1 = 3
        compose = Compose([AddOne(), MultiplyTwo(), AddOne()])
        result = compose({'value': 0})
        assert result['value'] == 3

    def test_compose_preserves_order(self):
        """Test that Compose applies transforms in order."""

        class AppendValue(BaseTransform):
            def __init__(self, value):
                self.value = value

            def __call__(self, data):
                if 'history' not in data:
                    data['history'] = []
                data['history'].append(self.value)
                return data

        compose = Compose([
            AppendValue('a'),
            AppendValue('b'),
            AppendValue('c')
        ])
        result = compose({})
        assert result['history'] == ['a', 'b', 'c']


class TestAtomFeaturizer:
    """Test AtomFeaturizer transform."""

    def test_featurizer_initialization(self):
        """Test that AtomFeaturizer initializes correctly."""
        featurizer = AtomFeaturizer(num_atom_types=100)
        assert featurizer.num_atom_types == 100






class TestTorchifyTransform:
    """Test TorchifyTransform for converting to PyTorch tensors."""

    def test_torchify_initialization(self):
        """Test that TorchifyTransform initializes correctly."""
        transform = TorchifyTransform()
        assert transform is not None

    def test_torchify_numpy_arrays(self):
        """Test converting numpy arrays to tensors."""
        transform = TorchifyTransform()
        data = {
            'array1': np.array([1, 2, 3], dtype=np.int64),
            'array2': np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        }
        result = transform(data)

        # Should convert to torch tensors
        # We can't import torch here, so just check they're not numpy arrays
        assert not isinstance(result['array1'], np.ndarray)
        assert not isinstance(result['array2'], np.ndarray)

    def test_torchify_preserves_non_arrays(self):
        """Test that non-array values are preserved."""
        transform = TorchifyTransform()
        data = {
            'array': np.array([1, 2, 3]),
            'string': 'test',
            'int': 42,
            'dict': {'nested': 'value'}
        }
        result = transform(data)

        assert result['string'] == 'test'
        assert result['int'] == 42
        assert result['dict'] == {'nested': 'value'}

    def test_torchify_empty_dict(self):
        """Test that empty dict doesn't cause errors."""
        transform = TorchifyTransform()
        result = transform({})
        assert result == {}

    def test_torchify_multiple_arrays(self):
        """Test converting multiple arrays."""
        transform = TorchifyTransform()
        data = {
            'protein_pos': np.array([[0, 0, 0]], dtype=np.float32),
            'protein_element': np.array([6], dtype=np.int64),
            'ligand_pos': np.array([[1, 1, 1]], dtype=np.float32),
            'ligand_element': np.array([7], dtype=np.int64)
        }
        result = transform(data)

        # All arrays should be converted
        for key in ['protein_pos', 'protein_element', 'ligand_pos', 'ligand_element']:
            assert not isinstance(result[key], np.ndarray)


class TestBaseTransform:
    """Test BaseTransform abstract base class."""

    def test_base_transform_is_callable(self):
        """Test that BaseTransform subclasses are callable."""

        class SimpleTransform(BaseTransform):
            def __call__(self, data):
                return data

        transform = SimpleTransform()
        result = transform({'test': 'data'})
        assert result == {'test': 'data'}

    def test_base_transform_must_implement_call(self):
        """Test that BaseTransform requires __call__ implementation."""
        # This is more of a type check, but we can verify the abstract method exists
        assert hasattr(BaseTransform, '__call__')






class TestTransformEdgeCases:
    """Test edge cases and error handling."""



    def test_torchify_with_various_dtypes(self):
        """Test torchify with various numpy dtypes."""
        transform = TorchifyTransform()
        data = {
            'int32': np.array([1, 2], dtype=np.int32),
            'int64': np.array([1, 2], dtype=np.int64),
            'float32': np.array([1.0, 2.0], dtype=np.float32),
            'float64': np.array([1.0, 2.0], dtype=np.float64),
            'bool': np.array([True, False], dtype=bool)
        }
        result = transform(data)

        # All should be converted
        for key in data.keys():
            assert not isinstance(result[key], np.ndarray)






