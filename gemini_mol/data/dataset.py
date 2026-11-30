"""
Protein-ligand dataset implementation.

"""

import os
import pickle
import logging
from typing import Optional, Callable, Dict, Tuple
from tqdm.auto import tqdm

import torch
from torch.utils.data import Dataset

from .storage import LMDBStorage
from .parsers import PDBProteinParser, parse_sdf_file
from .validators import ProteinValidator, LigandValidator
from .types import ProteinLigandData

logger = logging.getLogger(__name__)


class ProteinLigandDataset(Dataset):
    """
    Clean protein-ligand dataset with modular components.

    Architecture:
    - LMDBStorage: Handles database operations
    - Parsers: Extract data from raw files (PDBProteinParser, parse_sdf_file)
    - Validators: Ensure data quality
    - Transforms: Apply preprocessing pipeline

    This implementation reduces the monolithic 630-line __getitem__ to ~10 lines
    by properly separating concerns.

    Example:
        >>> from gemini_mol.config import ModelConfig
        >>> config = ModelConfig.default_medium()
        >>> dataset = ProteinLigandDataset(
        ...     raw_path="data/crossdocked_pocket10",
        ...     config=config
        ... )
        >>> data = dataset[0]  # Clean, simple access

    Args:
        raw_path: Path to raw molecular data files
        config: ModelConfig with architecture parameters
        transform: Optional transform pipeline to apply
        validate: Whether to validate data during processing (default: True)
    """

    def __init__(
        self,
        raw_path: str,
        config: Optional['ModelConfig'] = None,
        transform: Optional[Callable] = None,
        validate: bool = True
    ):
        super().__init__()

        self.raw_path = raw_path.rstrip('/')
        self.config = config
        self.transform = transform
        self.validate = validate

        # Set up paths
        self.index_path = os.path.join(self.raw_path, 'index.pkl')
        processed_dir = os.path.dirname(self.raw_path)
        basename = os.path.basename(self.raw_path)
        self.processed_path = os.path.join(processed_dir, f"{basename}_processed.lmdb")
        self.name2id_path = os.path.join(processed_dir, f"{basename}_name2id.pt")

        # Initialize storage
        self.storage = LMDBStorage(
            processed_path=self.processed_path,
            name2id_path=self.name2id_path
        )

        # Initialize validators if needed
        if validate:
            self.protein_validator = ProteinValidator()
            self.ligand_validator = LigandValidator()
        else:
            self.protein_validator = None
            self.ligand_validator = None

        # Process raw data if LMDB doesn't exist
        if not os.path.exists(self.processed_path):
            # Only require index.pkl if we need to process
            if not os.path.exists(self.index_path):
                raise FileNotFoundError(
                    f"Index file not found: {self.index_path}. "
                    "Please ensure the dataset is properly set up."
                )
            logger.info(f"Processing raw data from {self.raw_path}")
            self._process()
            self._precompute_name2id()
        else:
            logger.info(f"Using existing processed data at {self.processed_path}")

        # Load name-to-index mapping
        try:
            self.name2id = self.storage.load_name2id()
        except FileNotFoundError:
            logger.warning("name2id mapping not found, creating...")
            self._precompute_name2id()
            self.name2id = self.storage.load_name2id()

    def _process(self) -> None:
        """
        Process raw molecular data and store in LMDB.

        This is the two-phase processing pattern:
        - Phase 1: Parse and validate once during processing
        - Phase 2: Fast loading from LMDB during training

        All heavy computation (parsing, validation) happens here,
        so __getitem__ can be fast and simple.
        """
        # Load index file
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(
                f"Index file not found: {self.index_path}. "
                "Please ensure the dataset is properly set up."
            )

        with open(self.index_path, 'rb') as f:
            index = pickle.load(f)

        logger.info(f"Processing {len(index)} protein-ligand pairs...")

        data_list = []
        num_skipped = 0
        error_summary = {}

        # Process each molecular pair
        for i, entry in enumerate(tqdm(index, desc='Processing')):
            # Handle different index formats
            if isinstance(entry, (list, tuple)):
                if len(entry) >= 2:
                    pocket_fn, ligand_fn = entry[0], entry[1]
                else:
                    num_skipped += 1
                    continue
            else:
                num_skipped += 1
                continue

            # Skip if protein file not specified
            if pocket_fn is None:
                num_skipped += 1
                continue

            try:
                # Parse protein
                protein_path = os.path.join(self.raw_path, pocket_fn)
                protein_parser = PDBProteinParser(protein_path)
                protein_dict = protein_parser.to_dict_atom()

                # Parse ligand
                ligand_path = os.path.join(self.raw_path, ligand_fn)
                ligand_dict = parse_sdf_file(ligand_path)

                # Validate if requested
                if self.validate:
                    # Validate protein
                    prot_valid = self.protein_validator.validate(protein_dict)
                    if not prot_valid.is_valid:
                        raise ValueError(f"Protein validation failed: {prot_valid.errors}")

                    # Validate ligand
                    lig_valid = self.ligand_validator.validate(ligand_dict)
                    if not lig_valid.is_valid:
                        raise ValueError(f"Ligand validation failed: {lig_valid.errors}")

                    # Log warnings if any
                    if prot_valid.warnings:
                        logger.debug(f"Protein warnings for {pocket_fn}: {prot_valid.warnings}")
                    if lig_valid.warnings:
                        logger.debug(f"Ligand warnings for {ligand_fn}: {lig_valid.warnings}")

                # Create ProteinLigandData instance
                # For now, create a simple dictionary - in Phase 2D we'll use proper dataclass
                data = {
                    'protein': protein_dict,
                    'ligand': ligand_dict,
                    'protein_filename': pocket_fn,
                    'ligand_filename': ligand_fn,
                    'id': i
                }

                data_list.append(data)

            except Exception as e:
                num_skipped += 1
                error_type = type(e).__name__
                error_summary[error_type] = error_summary.get(error_type, 0) + 1

                if num_skipped <= 10:  # Log first 10 errors
                    logger.warning(f"Skipping {ligand_fn}: {error_type}: {e}")

        # Write to LMDB
        logger.info(f"Writing {len(data_list)} samples to LMDB...")
        self.storage.write_batch(data_list, show_progress=True)

        # Log summary
        logger.info(
            f"Processing complete: {len(data_list)} samples processed, "
            f"{num_skipped} skipped"
        )
        if error_summary:
            logger.info(f"Error summary: {error_summary}")

    def _precompute_name2id(self) -> None:
        """
        Create name-to-index mapping for looking up samples by filename.

        This allows efficient lookup of samples by (protein_file, ligand_file) tuple.
        """
        logger.info("Building name-to-ID mapping...")

        name2id = {}
        for i in tqdm(range(len(self)), desc='Indexing'):
            try:
                data = self.storage.load(i)

                # Extract filenames
                if isinstance(data, dict):
                    protein_fn = data.get('protein_filename')
                    ligand_fn = data.get('ligand_filename')
                elif hasattr(data, 'protein_filename'):
                    protein_fn = data.protein_filename
                    ligand_fn = data.ligand_filename
                else:
                    continue

                if protein_fn and ligand_fn:
                    name = (protein_fn, ligand_fn)
                    name2id[name] = i

            except Exception as e:
                logger.debug(f"Error indexing sample {i}: {e}")
                continue

        # Save mapping
        self.storage.save_name2id(name2id)
        logger.info(f"Indexed {len(name2id)} samples")

    def __len__(self) -> int:
        """Get total number of molecular pairs in dataset."""
        return len(self.storage)

    def __getitem__(self, idx: int):
        """
        Load and transform a single sample.

        Clean 4-step process:
        1. Load from LMDB (handled by storage)
        2. (Validation already done during processing)
        3. Apply transforms (if provided)
        4. Return

        This is the key improvement: from 630 lines to ~10 lines!

        Args:
            idx: Index of sample to load

        Returns:
            Processed molecular data (format depends on transforms)
        """
        # Step 1: Load from LMDB
        data = self.storage.load(idx)

        # Step 2: Apply transforms
        if self.transform is not None:
            data = self.transform(data)

        return data

    def get_by_name(self, protein_fn: str, ligand_fn: str):
        """
        Look up sample by filename.

        Args:
            protein_fn: Protein filename
            ligand_fn: Ligand filename

        Returns:
            Sample data

        Raises:
            KeyError: If name not found in dataset
        """
        name = (protein_fn, ligand_fn)
        if name not in self.name2id:
            raise KeyError(f"Sample not found: {name}")

        idx = self.name2id[name]
        return self[idx]

    def __repr__(self) -> str:
        """String representation of dataset."""
        return (
            f"ProteinLigandDataset(\n"
            f"  raw_path='{self.raw_path}',\n"
            f"  num_samples={len(self)},\n"
            f"  validate={self.validate},\n"
            f"  transform={self.transform}\n"
            f")"
        )
