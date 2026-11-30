"""
Molecular parsers for GEMINI-Mol.

This module provides clean, focused parsers for protein and ligand files.
Parsers return structured dictionaries with numpy arrays, following the
two-phase processing pattern:
  1. Parse raw files → structured dicts (this module)
  2. Transform dicts → PyTorch tensors (transforms module)
"""

from .protein import PDBProteinParser
from .ligand import parse_sdf_file

__all__ = [
    'PDBProteinParser',
    'parse_sdf_file',
]
