"""
Storage module for GEMINI-Mol datasets.

Provides LMDB-based storage backend for efficient molecular data access.
"""

from .lmdb_storage import LMDBStorage

__all__ = [
    'LMDBStorage',
]
