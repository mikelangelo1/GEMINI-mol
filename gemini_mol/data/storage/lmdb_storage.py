"""
LMDB storage backend for molecular datasets.

Provides a clean abstraction over LMDB database operations with proper
connection management, error handling, and batch operations.
"""

import os
import pickle
import lmdb
import torch
import logging
import sys
import types
import io
from typing import Any, Dict, List, Optional, Tuple
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)


class CustomUnpickler(pickle.Unpickler):
    """
    Custom unpickler that handles legacy module paths silently.

    This unpickler automatically remaps old module paths (e.g., 'utils.data')
    to new paths (e.g., 'gemini_mol.data.types') without logging warnings.
    """

    def find_class(self, module, name):
        """Remap legacy module paths to current paths."""

        # Handle legacy 'utils.data' module
        if module == 'utils.data':
            if name == 'ProteinLigandData':
                from gemini_mol.data.types import ProteinLigandData
                return ProteinLigandData

        # Handle legacy 'utils' module - create dummy module if needed
        elif module == 'utils':
            if 'utils' not in sys.modules:
                utils_module = types.ModuleType('utils')
                sys.modules['utils'] = utils_module

            # Try to get attribute from dummy utils module
            try:
                return getattr(sys.modules['utils'], name)
            except AttributeError:
                # If attribute doesn't exist, try to find it in gemini_mol
                # This handles cases where utils.X maps to gemini_mol.Y
                pass

        # Default behavior for all other modules
        return super().find_class(module, name)


class LMDBStorage:
    """
    Manages LMDB database connections and operations.

    This class encapsulates all LMDB-specific logic for storing and retrieving
    molecular data, providing a clean interface for dataset classes.

    Responsibilities:
    - Establish and manage database connections (read-only and writable)
    - Load individual data items by index
    - Write batches of data efficiently
    - Manage database keys
    - Handle name-to-index mappings
    - Silently handle legacy pickle formats from old datasets

    Example:
        >>> storage = LMDBStorage(
        ...     processed_path="data/processed.lmdb",
        ...     name2id_path="data/name2id.pt"
        ... )
        >>> storage.connect()
        >>> data = storage.load(0)
        >>> storage.close()
    """

    def __init__(
        self,
        processed_path: str,
        name2id_path: str,
        map_size: int = 10 * (1024**3)  # 10GB default
    ):
        """
        Initialize LMDB storage.

        Args:
            processed_path: Path to LMDB database file
            name2id_path: Path to name-to-index mapping file
            map_size: Maximum size of database in bytes (default: 10GB)
        """
        self.processed_path = processed_path
        self.name2id_path = name2id_path
        self.map_size = map_size

        # Connection state
        self.db: Optional[lmdb.Environment] = None
        self.keys: Optional[List[bytes]] = None
        self.name2id: Optional[Dict[Tuple[str, str], int]] = None

    def connect(self) -> None:
        """
        Establish read-only LMDB connection.

        Opens the database in read-only mode with optimized settings for
        fast random access. Loads all keys for indexed access.

        Raises:
            RuntimeError: If connection already exists
            FileNotFoundError: If database file doesn't exist
        """
        if self.db is not None:
            raise RuntimeError("Database connection already established")

        if not os.path.exists(self.processed_path):
            raise FileNotFoundError(
                f"LMDB database not found at {self.processed_path}. "
                "Run dataset processing first."
            )

        logger.debug(f"Connecting to LMDB database at {self.processed_path}")

        self.db = lmdb.open(
            self.processed_path,
            map_size=self.map_size,
            create=False,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

        # Load all keys for indexed access
        with self.db.begin() as txn:
            self.keys = list(txn.cursor().iternext(values=False))

        logger.debug(f"Connected to database with {len(self.keys)} entries")

    def close(self) -> None:
        """
        Close LMDB connection and clean up resources.

        Safe to call multiple times - no-op if already closed.
        """
        if self.db is not None:
            self.db.close()
            self.db = None
            self.keys = None
            logger.debug("Database connection closed")

    def load(self, idx: int) -> Any:
        """
        Load a single data item by index.

        Automatically establishes connection if not already connected.
        Handles pickle deserialization with custom unpickler for backward
        compatibility with legacy data formats.

        Args:
            idx: Index of item to load

        Returns:
            Deserialized data object

        Raises:
            IndexError: If idx is out of range
            ValueError: If deserialization fails
        """
        if self.db is None:
            self.connect()

        if idx < 0 or idx >= len(self.keys):
            raise IndexError(
                f"Index {idx} out of range for dataset with {len(self.keys)} items"
            )

        key = self.keys[idx]
        raw_data = self.db.begin().get(key)

        try:
            # First attempt: standard pickle loading
            data = pickle.loads(raw_data)
        except (ModuleNotFoundError, AttributeError):
            # Second attempt: use custom unpickler for legacy formats
            # This silently handles old module paths like 'utils.data'
            data = CustomUnpickler(io.BytesIO(raw_data)).load()

        return data

    def write_batch(
        self,
        data_list: List[Any],
        show_progress: bool = True
    ) -> int:
        """
        Write a batch of data items to database.

        Opens database in write mode, serializes all items with pickle,
        and writes them with integer keys starting from 0.

        Args:
            data_list: List of data objects to write
            show_progress: Whether to show progress bar

        Returns:
            Number of items written

        Raises:
            RuntimeError: If database already exists (prevents overwriting)
            ValueError: If data_list is empty
        """
        if os.path.exists(self.processed_path):
            raise RuntimeError(
                f"Database already exists at {self.processed_path}. "
                "Delete it first to reprocess."
            )

        if not data_list:
            raise ValueError("Cannot write empty data_list")

        logger.info(f"Writing {len(data_list)} items to {self.processed_path}")

        # Open database in write mode
        db = lmdb.open(
            self.processed_path,
            map_size=self.map_size,
            create=True,
            subdir=False,
            readonly=False
        )

        # Write all items in a single transaction for efficiency
        with db.begin(write=True, buffers=True) as txn:
            iterator = enumerate(data_list)
            if show_progress:
                iterator = enumerate(tqdm(data_list, desc='Writing to LMDB'))

            for i, data in iterator:
                txn.put(
                    key=str(i).encode(),
                    value=pickle.dumps(data)
                )

        db.close()
        logger.info(f"Successfully wrote {len(data_list)} items")

        return len(data_list)

    def load_name2id(self) -> Dict[Tuple[str, str], int]:
        """
        Load name-to-index mapping.

        Returns:
            Dictionary mapping (protein_file, ligand_file) tuples to indices

        Raises:
            FileNotFoundError: If mapping file doesn't exist
        """
        if not os.path.exists(self.name2id_path):
            raise FileNotFoundError(
                f"Name-to-ID mapping not found at {self.name2id_path}. "
                "Run precompute_name2id() first."
            )

        self.name2id = torch.load(self.name2id_path)
        logger.debug(f"Loaded name2id mapping with {len(self.name2id)} entries")

        return self.name2id

    def save_name2id(self, name2id: Dict[Tuple[str, str], int]) -> None:
        """
        Save name-to-index mapping.

        Args:
            name2id: Dictionary mapping (protein_file, ligand_file) tuples to indices
        """
        torch.save(name2id, self.name2id_path)
        self.name2id = name2id
        logger.info(f"Saved name2id mapping with {len(name2id)} entries to {self.name2id_path}")

    def __len__(self) -> int:
        """
        Get number of items in database.

        Returns:
            Number of items

        Raises:
            RuntimeError: If not connected to database
        """
        if self.db is None:
            self.connect()

        return len(self.keys)

    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False
