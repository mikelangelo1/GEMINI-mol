"""
Unit tests for LMDBStorage.
"""

import os
import shutil
import tempfile
from dataclasses import dataclass

import pytest

from gemini_mol.data.storage.lmdb_storage import LMDBStorage


@dataclass
class MockData:
    """Mock data object for testing."""
    value: int
    name: str


class TestLMDBStorageBasic:
    """Test basic LMDB storage operations."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for test databases."""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir)

    @pytest.fixture
    def storage_paths(self, temp_dir):
        """Generate storage paths."""
        return {
            'processed': os.path.join(temp_dir, 'test.lmdb'),
            'name2id': os.path.join(temp_dir, 'name2id.pt')
        }

    def test_initialization(self, storage_paths):
        """Test storage initialization."""
        storage = LMDBStorage(
            processed_path=storage_paths['processed'],
            name2id_path=storage_paths['name2id']
        )
        assert storage.processed_path == storage_paths['processed']
        assert storage.name2id_path == storage_paths['name2id']
        assert storage.db is None
        assert storage.keys is None

    def test_write_batch(self, storage_paths):
        """Test writing batch of data."""
        storage = LMDBStorage(
            processed_path=storage_paths['processed'],
            name2id_path=storage_paths['name2id']
        )

        # Create test data
        data_list = [
            MockData(value=i, name=f"item_{i}")
            for i in range(10)
        ]

        # Write batch
        num_written = storage.write_batch(data_list, show_progress=False)
        assert num_written == 10

        # Verify database exists
        assert os.path.exists(storage_paths['processed'])

    def test_write_batch_empty_list(self, storage_paths):
        """Test that writing empty list raises error."""
        storage = LMDBStorage(
            processed_path=storage_paths['processed'],
            name2id_path=storage_paths['name2id']
        )

        with pytest.raises(ValueError, match="Cannot write empty data_list"):
            storage.write_batch([])

    def test_write_batch_existing_database(self, storage_paths):
        """Test that writing to existing database raises error."""
        storage = LMDBStorage(
            processed_path=storage_paths['processed'],
            name2id_path=storage_paths['name2id']
        )

        # Write first batch
        data_list = [MockData(value=0, name="item_0")]
        storage.write_batch(data_list, show_progress=False)

        # Try to write again - should fail
        with pytest.raises(RuntimeError, match="Database already exists"):
            storage.write_batch(data_list, show_progress=False)


class TestLMDBStorageConnection:
    """Test database connection management."""

    @pytest.fixture
    def populated_storage(self, tmp_path):
        """Create and populate a test database."""
        processed_path = tmp_path / "test.lmdb"
        name2id_path = tmp_path / "name2id.pt"

        storage = LMDBStorage(
            processed_path=str(processed_path),
            name2id_path=str(name2id_path)
        )

        # Write test data
        data_list = [
            MockData(value=i, name=f"item_{i}")
            for i in range(5)
        ]
        storage.write_batch(data_list, show_progress=False)

        return storage

    def test_connect(self, populated_storage):
        """Test database connection."""
        populated_storage.connect()
        assert populated_storage.db is not None
        assert populated_storage.keys is not None
        assert len(populated_storage.keys) == 5
        populated_storage.close()

    def test_connect_nonexistent_database(self, tmp_path):
        """Test connecting to nonexistent database raises error."""
        storage = LMDBStorage(
            processed_path=str(tmp_path / "nonexistent.lmdb"),
            name2id_path=str(tmp_path / "name2id.pt")
        )

        with pytest.raises(FileNotFoundError, match="LMDB database not found"):
            storage.connect()

    def test_double_connect(self, populated_storage):
        """Test that double connection raises error."""
        populated_storage.connect()

        with pytest.raises(RuntimeError, match="already established"):
            populated_storage.connect()

        populated_storage.close()

    def test_close(self, populated_storage):
        """Test database closure."""
        populated_storage.connect()
        populated_storage.close()

        assert populated_storage.db is None
        assert populated_storage.keys is None

    def test_close_when_not_connected(self, populated_storage):
        """Test that closing when not connected is safe."""
        # Should not raise
        populated_storage.close()


class TestLMDBStorageDataAccess:
    """Test data loading operations."""

    @pytest.fixture
    def populated_storage(self, tmp_path):
        """Create and populate a test database."""
        processed_path = tmp_path / "test.lmdb"
        name2id_path = tmp_path / "name2id.pt"

        storage = LMDBStorage(
            processed_path=str(processed_path),
            name2id_path=str(name2id_path)
        )

        # Write test data
        data_list = [
            MockData(value=i, name=f"item_{i}")
            for i in range(10)
        ]
        storage.write_batch(data_list, show_progress=False)

        return storage

    def test_load(self, populated_storage):
        """Test loading single item."""
        data = populated_storage.load(0)
        assert isinstance(data, MockData)
        assert data.value == 0
        assert data.name == "item_0"

        # Test another index
        data = populated_storage.load(5)
        assert data.value == 5
        assert data.name == "item_5"

        populated_storage.close()

    def test_load_auto_connect(self, populated_storage):
        """Test that load automatically connects."""
        # Don't connect manually
        assert populated_storage.db is None

        # Load should auto-connect
        data = populated_storage.load(0)
        assert populated_storage.db is not None
        assert data.value == 0

        populated_storage.close()

    def test_load_out_of_range(self, populated_storage):
        """Test that loading out of range raises error."""
        with pytest.raises(IndexError, match="out of range"):
            populated_storage.load(100)

        populated_storage.close()

    def test_load_negative_index(self, populated_storage):
        """Test that negative index raises error."""
        with pytest.raises(IndexError, match="out of range"):
            populated_storage.load(-1)

        populated_storage.close()

    def test_len(self, populated_storage):
        """Test __len__ method."""
        assert len(populated_storage) == 10
        populated_storage.close()


class TestLMDBStorageName2ID:
    """Test name-to-ID mapping operations."""

    @pytest.fixture
    def storage(self, tmp_path):
        """Create storage instance."""
        return LMDBStorage(
            processed_path=str(tmp_path / "test.lmdb"),
            name2id_path=str(tmp_path / "name2id.pt")
        )

    def test_save_and_load_name2id(self, storage):
        """Test saving and loading name2id mapping."""
        # Create test mapping
        name2id = {
            ('protein1.pdb', 'ligand1.sdf'): 0,
            ('protein2.pdb', 'ligand2.sdf'): 1,
            ('protein3.pdb', 'ligand3.sdf'): 2,
        }

        # Save
        storage.save_name2id(name2id)
        assert os.path.exists(storage.name2id_path)

        # Load
        loaded = storage.load_name2id()
        assert loaded == name2id

    def test_load_nonexistent_name2id(self, storage):
        """Test that loading nonexistent mapping raises error."""
        with pytest.raises(FileNotFoundError, match="Name-to-ID mapping not found"):
            storage.load_name2id()


class TestLMDBStorageContextManager:
    """Test context manager functionality."""

    @pytest.fixture
    def populated_storage(self, tmp_path):
        """Create and populate a test database."""
        processed_path = tmp_path / "test.lmdb"
        name2id_path = tmp_path / "name2id.pt"

        storage = LMDBStorage(
            processed_path=str(processed_path),
            name2id_path=str(name2id_path)
        )

        # Write test data
        data_list = [MockData(value=i, name=f"item_{i}") for i in range(5)]
        storage.write_batch(data_list, show_progress=False)

        return storage

    def test_context_manager(self, populated_storage):
        """Test using storage as context manager."""
        # Before entering context
        assert populated_storage.db is None

        # Use as context manager
        with populated_storage as storage:
            assert storage.db is not None
            data = storage.load(0)
            assert data.value == 0

        # After exiting context
        assert populated_storage.db is None

    def test_context_manager_with_exception(self, populated_storage):
        """Test that context manager closes even with exception."""
        try:
            with populated_storage as storage:
                assert storage.db is not None
                raise ValueError("Test exception")
        except ValueError:
            pass

        # Should still be closed
        assert populated_storage.db is None
