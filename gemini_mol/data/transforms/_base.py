"""
Base transform classes and registry.

Provides registry pattern for transforms, base class, and composition utilities.
"""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


# Global transform registry
_TRANSFORM_REGISTRY: Dict[str, type] = {}


def register_transform(name: str):
    """
    Decorator to register a transform class.

    Args:
        name: Name to register transform under

    Example:
        >>> @register_transform('my_transform')
        >>> class MyTransform(BaseTransform):
        ...     def __call__(self, data):
        ...         return data
    """
    def decorator(cls):
        if name in _TRANSFORM_REGISTRY:
            logger.warning(f"Overwriting transform '{name}' in registry")
        _TRANSFORM_REGISTRY[name] = cls
        logger.debug(f"Registered transform '{name}': {cls.__name__}")
        return cls
    return decorator


def get_transform(config: Dict) -> Callable:
    """
    Get transform instance from configuration.

    Args:
        config: Configuration dictionary with 'name' or 'type' key

    Returns:
        Instantiated transform

    Raises:
        KeyError: If transform name not in registry
        ValueError: If config is invalid

    Example:
        >>> config = {'name': 'pyg_converter', 'node_input_size': 30}
        >>> transform = get_transform(config)
        >>> config = {'type': 'pyg_converter', 'node_input_size': 30}
        >>> transform = get_transform(config)
    """
    name = config.get('name') or config.get('type')

    if name is None:
        raise ValueError("Transform config must have 'name' or 'type' key")

    if name not in _TRANSFORM_REGISTRY:
        available = ', '.join(_TRANSFORM_REGISTRY.keys())
        raise KeyError(
            f"Transform '{name}' not found in registry. "
            f"Available transforms: {available}"
        )

    transform_cls = _TRANSFORM_REGISTRY[name]

    # Create instance with config (excluding 'name' and 'type' keys)
    kwargs = {k: v for k, v in config.items() if k not in ('name', 'type')}
    return transform_cls(**kwargs)


def list_transforms() -> List[str]:
    """Get list of registered transform names."""
    return sorted(_TRANSFORM_REGISTRY.keys())


class BaseTransform(ABC):
    """
    Abstract base class for all transforms.

    All transforms should inherit from this class and implement __call__.
    Transforms can be composed using the Compose class.
    """

    @abstractmethod
    def __call__(self, data: Any) -> Any:
        """
        Apply transform to data.

        Args:
            data: Input data (type depends on transform)

        Returns:
            Transformed data
        """
        pass

    def __repr__(self) -> str:
        """String representation of transform."""
        return f"{self.__class__.__name__}()"


class Compose(BaseTransform):
    """
    Compose multiple transforms into a pipeline.

    Applies transforms sequentially in the order they are provided.

    Example:
        >>> transform = Compose([
        ...     AtomFeaturizer(),
        ...     EdgeFeaturizer(),
        ...     PyGConverter()
        ... ])
        >>> data = transform(raw_data)
    """

    def __init__(self, transforms: List[BaseTransform]):
        """
        Initialize composed transform.

        Args:
            transforms: List of transforms to apply in order
        """
        self.transforms = transforms

    def __call__(self, data: Any) -> Any:
        """
        Apply all transforms sequentially.

        Args:
            data: Input data

        Returns:
            Data after all transforms applied
        """
        for transform in self.transforms:
            data = transform(data)
        return data

    def __repr__(self) -> str:
        """String representation showing all transforms."""
        transform_strs = [repr(t) for t in self.transforms]
        return f"Compose([\n  " + ",\n  ".join(transform_strs) + "\n])"


class Identity(BaseTransform):
    """
    Identity transform (no-op).

    Returns data unchanged. Useful for testing and as a placeholder.
    """

    def __call__(self, data: Any) -> Any:
        """Return data unchanged."""
        return data


# Register identity transform
register_transform('identity')(Identity)
