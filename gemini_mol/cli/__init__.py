"""
CLI module for GEMINI-Mol.

This module provides command-line interfaces for training, evaluation,
generation, and visualization of GEMINI-Mol models.
"""

from .train import main as train_main
from .evaluate import main as evaluate_main
from .generate import main as generate_main
from .visualize import main as visualize_main

__all__ = [
    'train_main',
    'evaluate_main', 
    'generate_main',
    'visualize_main'
]