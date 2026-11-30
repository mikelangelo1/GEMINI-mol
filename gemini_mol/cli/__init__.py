"""
CLI module for GEMINI-Mol.

This module provides command-line interfaces for training, evaluation and
generation of GEMINI-Mol models.
"""

from .train import main as train_main
from .evaluate import main as evaluate_main
from .generate import main as generate_main

__all__ = [
    'train_main',
    'evaluate_main', 
    'generate_main',
]