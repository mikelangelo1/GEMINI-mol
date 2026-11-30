"""
Visualization module for GEMINI-Mol.

This module provides comprehensive visualization tools for molecular generation
and drug discovery research, including journal-ready figures
and DrugFlow-inspired analysis methodology.
"""

# Original visualizers
from .nature_visualizer import NatureVisualizer, create_nature_visualization_suite
from .molecular_renderer import MolecularRenderer, create_molecular_visualization_suite
from .performance_analyzer import PerformanceAnalyzer, create_performance_analysis_suite
from .drug_discovery_analyzer import DrugDiscoveryAnalyzer, create_drug_discovery_analysis_suite
from .training_analyzer import TrainingAnalyzer, create_training_analysis_suite
from .publication_generator import PublicationGenerator, create_publication_package

# New DrugFlow-inspired visualizers
from .statistical_analyzer import StatisticalAnalyzer
from .distribution_analyzer import DistributionAnalyzer
from .pareto_visualizer import ParetoVisualizer
from .selectivity_visualizer import SelectivityVisualizer
from .uncertainty_visualizer import UncertaintyVisualizer
from .molecule_grid_visualizer import MoleculeGridVisualizer
from .plot_utils import (
    setup_publication_style,
    save_publication_figure,
    create_significance_heatmap,
    create_violin_plot,
    create_multi_panel_figure,
    NATURE_COLORS
)

# Master visualizer
from .master_visualizer import MasterVisualizer, create_comprehensive_visualization_suite, create_publication_ready_suite

__all__ = [
    # Original visualizers
    'NatureVisualizer',
    'create_nature_visualization_suite',
    'MolecularRenderer',
    'create_molecular_visualization_suite',
    'PerformanceAnalyzer',
    'create_performance_analysis_suite',
    'DrugDiscoveryAnalyzer',
    'create_drug_discovery_analysis_suite',
    'TrainingAnalyzer',
    'create_training_analysis_suite',
    'PublicationGenerator',
    'create_publication_package',

    # New DrugFlow-inspired visualizers
    'StatisticalAnalyzer',
    'DistributionAnalyzer',
    'ParetoVisualizer',
    'SelectivityVisualizer',
    'UncertaintyVisualizer',
    'MoleculeGridVisualizer',

    # Plot utilities
    'setup_publication_style',
    'save_publication_figure',
    'create_significance_heatmap',
    'create_violin_plot',
    'create_multi_panel_figure',
    'NATURE_COLORS',

    # Master visualizer
    'MasterVisualizer',
    'create_comprehensive_visualization_suite',
    'create_publication_ready_suite'
]
