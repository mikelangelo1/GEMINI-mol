"""
Master Visualizer for GEMINI-Mol - Complete Nature Journal Standard Visualization Suite

This module provides a unified interface to all visualization capabilities,
allowing users to generate comprehensive publication-ready figures with a single
function call. It integrates all specialized visualizers into a cohesive system.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from datetime import datetime
import json

from .nature_visualizer import NatureVisualizer
from .molecular_renderer import MolecularRenderer
from .performance_analyzer import PerformanceAnalyzer
from .drug_discovery_analyzer import DrugDiscoveryAnalyzer
from .training_analyzer import TrainingAnalyzer
from .publication_generator import PublicationGenerator

# New DrugFlow-inspired visualizers
from .statistical_analyzer import StatisticalAnalyzer
from .distribution_analyzer import DistributionAnalyzer
from .pareto_visualizer import ParetoVisualizer
from .selectivity_visualizer import SelectivityVisualizer
from .uncertainty_visualizer import UncertaintyVisualizer
from .plot_utils import setup_publication_style

logger = logging.getLogger(__name__)

class MasterVisualizer:
    """
    Master visualizer that coordinates all visualization capabilities.
    
    This class provides a unified interface to generate comprehensive
    publication-ready visualizations for GEMINI-Mol research, including:
    - Journal-ready figures at 300 DPI
    - Molecular structure visualizations
    - Performance analysis charts
    - Drug discovery assessments
    - Training analysis plots
    - Complete publication packages
    """
    
    def __init__(self, output_dir: Union[str, Path] = "comprehensive_figures"):
        """
        Initialize the master visualizer.
        
        Args:
            output_dir: Base directory for all generated figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize all specialized visualizers
        self.nature_visualizer = NatureVisualizer(self.output_dir / "nature_figures")
        self.molecular_renderer = MolecularRenderer(self.output_dir / "molecular_figures")
        self.performance_analyzer = PerformanceAnalyzer(self.output_dir / "performance_figures")
        self.drug_discovery_analyzer = DrugDiscoveryAnalyzer(self.output_dir / "drug_discovery_figures")
        self.training_analyzer = TrainingAnalyzer(self.output_dir / "training_figures")
        self.publication_generator = PublicationGenerator(self.output_dir / "publication_figures")

        # Initialize new DrugFlow-inspired visualizers
        self.statistical_analyzer = StatisticalAnalyzer(n_bootstrap=20, bootstrap_size=500)
        self.distribution_analyzer = DistributionAnalyzer(self.output_dir / "distribution_analysis")
        self.pareto_visualizer = ParetoVisualizer(self.output_dir / "pareto_analysis")
        self.selectivity_visualizer = SelectivityVisualizer(self.output_dir / "selectivity_analysis")
        self.uncertainty_visualizer = UncertaintyVisualizer(self.output_dir / "uncertainty_analysis")

        # Setup publication style
        setup_publication_style()

        logger.info(f"Master visualizer initialized with output directory: {self.output_dir}")

    def generate_comprehensive_research_analysis(self,
                                                research_data: Dict[str, Any],
                                                analysis_name: str = "gemini_mol_research") -> Dict[str, Path]:
        """
        Generate comprehensive research analysis for GEMINI-Mol paper.

        Creates the full figure set for a paper submission,
        following DrugFlow-inspired methodology.

        Args:
            research_data: Dictionary containing all research data with keys:
                - 'distribution_learning': Distribution comparison data
                - 'multi_objective': Pareto frontier and multi-objective data
                - 'selectivity': Multi-target selectivity data
                - 'uncertainty': Uncertainty quantification data
                - 'performance': Overall performance comparisons
                - 'molecules': Generated molecule data
            analysis_name: Name for this research analysis

        Returns:
            Dictionary mapping figure names to output paths
        """
        logger.info(f"Starting comprehensive research analysis: {analysis_name}")

        all_paths = {}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 1. Distribution Learning Analysis (DrugFlow-inspired)
        logger.info("Generating distribution learning analysis...")
        try:
            dist_data = research_data.get('distribution_learning', {})

            # Bond distance distributions
            if 'bond_distances' in dist_data:
                for bond_type, data in dist_data['bond_distances'].items():
                    path = self.distribution_analyzer.plot_bond_distance_distribution(
                        samples=data['samples'],
                        reference=data['reference'],
                        bond_type=bond_type,
                        methods=data.get('baseline_methods')
                    )
                    all_paths[f'dist_bond_{bond_type}'] = path

            # Molecular property distributions
            if 'molecular_properties' in dist_data:
                for prop_name, data in dist_data['molecular_properties'].items():
                    path = self.distribution_analyzer.plot_molecular_property_distribution(
                        samples=data['samples'],
                        reference=data['reference'],
                        property_name=prop_name,
                        methods=data.get('baseline_methods')
                    )
                    all_paths[f'dist_property_{prop_name}'] = path

            # PCA embeddings (FCD visualization)
            if 'embeddings' in dist_data:
                path = self.distribution_analyzer.plot_pca_embeddings(
                    samples_embeddings=dist_data['embeddings']['samples'],
                    reference_embeddings=dist_data['embeddings']['reference'],
                    methods=dist_data['embeddings'].get('baseline_methods')
                )
                all_paths['dist_pca_embeddings'] = path

            # Distribution metrics table
            if 'metrics' in dist_data:
                results = self.distribution_analyzer.create_comprehensive_distribution_table(
                    samples_metrics=dist_data['metrics']['samples'],
                    reference_metrics=dist_data['metrics']['reference'],
                    methods=dist_data['metrics'].get('baseline_methods')
                )
                all_paths['dist_metrics_table'] = results['json_path']

        except Exception as e:
            logger.error(f"Failed to generate distribution learning analysis: {e}")

        # 2. Multi-Objective Pareto Analysis
        logger.info("Generating multi-objective Pareto analysis...")
        try:
            pareto_data = research_data.get('multi_objective', {})

            # 2D Pareto frontier
            if 'objectives_2d' in pareto_data:
                path = self.pareto_visualizer.plot_pareto_frontier_2d(
                    objectives=pareto_data['objectives_2d']['values'],
                    objective_names=pareto_data['objectives_2d']['names'],
                    minimize=pareto_data['objectives_2d'].get('minimize', (True, True)),
                    weights=pareto_data['objectives_2d'].get('weight_configs')
                )
                all_paths['pareto_frontier_2d'] = path

            # 3D Pareto frontier
            if 'objectives_3d' in pareto_data:
                path = self.pareto_visualizer.plot_pareto_frontier_3d(
                    objectives=pareto_data['objectives_3d']['values'],
                    objective_names=pareto_data['objectives_3d']['names'],
                    minimize=pareto_data['objectives_3d'].get('minimize', (True, True, True))
                )
                all_paths['pareto_frontier_3d'] = path

            # Objective trade-off matrix
            if 'all_objectives' in pareto_data:
                path = self.pareto_visualizer.plot_objective_tradeoff(
                    objectives=pareto_data['all_objectives']['values'],
                    objective_names=pareto_data['all_objectives']['names']
                )
                all_paths['pareto_tradeoff'] = path

            # Weight sensitivity analysis
            if 'weight_sensitivity' in pareto_data:
                path = self.pareto_visualizer.plot_weight_sensitivity(
                    weight_configs=pareto_data['weight_sensitivity']['configs'],
                    objective_names=pareto_data['weight_sensitivity']['objective_names']
                )
                all_paths['pareto_weight_sensitivity'] = path

            # Pareto metrics
            if 'objectives_2d' in pareto_data:
                metrics = self.pareto_visualizer.calculate_pareto_metrics(
                    objectives=pareto_data['objectives_2d']['values'],
                    minimize=pareto_data['objectives_2d'].get('minimize')
                )
                all_paths['pareto_metrics'] = self.output_dir / f"pareto_metrics_{timestamp}.json"
                with open(all_paths['pareto_metrics'], 'w') as f:
                    json.dump(metrics, f, indent=2)

        except Exception as e:
            logger.error(f"Failed to generate Pareto analysis: {e}")

        # 3. Multi-Target Selectivity Analysis
        logger.info("Generating multi-target selectivity analysis...")
        try:
            selectivity_data = research_data.get('selectivity', {})

            # Selectivity ratio distribution
            if 'selectivity_ratios' in selectivity_data:
                path = self.selectivity_visualizer.plot_selectivity_ratio_distribution(
                    selectivity_ratios=selectivity_data['selectivity_ratios']['values'],
                    target_selectivity=selectivity_data['selectivity_ratios']['target'],
                    primary_target=selectivity_data['selectivity_ratios']['primary_target'],
                    secondary_target=selectivity_data['selectivity_ratios']['secondary_target'],
                    methods=selectivity_data['selectivity_ratios'].get('baseline_methods')
                )
                all_paths['selectivity_distribution'] = path

            # Temperature control analysis
            if 'temperature_control' in selectivity_data:
                path = self.selectivity_visualizer.plot_temperature_control_analysis(
                    temperature_diffs=selectivity_data['temperature_control']['temp_diffs'],
                    selectivity_ratios=selectivity_data['temperature_control']['selectivity_ratios'],
                    primary_target=selectivity_data['temperature_control']['primary_target'],
                    secondary_target=selectivity_data['temperature_control']['secondary_target']
                )
                all_paths['selectivity_temperature'] = path

            # Dual-target affinity heatmap
            if 'dual_target_affinities' in selectivity_data:
                path = self.selectivity_visualizer.plot_dual_target_affinity_heatmap(
                    primary_affinities=selectivity_data['dual_target_affinities']['primary'],
                    secondary_affinities=selectivity_data['dual_target_affinities']['secondary'],
                    primary_target=selectivity_data['dual_target_affinities']['primary_target'],
                    secondary_target=selectivity_data['dual_target_affinities']['secondary_target'],
                    target_selectivity=selectivity_data['dual_target_affinities'].get('target_selectivity')
                )
                all_paths['selectivity_heatmap'] = path

            # Success rate analysis
            if 'success_rates' in selectivity_data:
                path = self.selectivity_visualizer.plot_selectivity_success_rate(
                    selectivity_targets=selectivity_data['success_rates']['targets'],
                    success_rates=selectivity_data['success_rates']['rates']
                )
                all_paths['selectivity_success_rate'] = path

            # Selectivity summary table
            if 'summary_data' in selectivity_data:
                summary = self.selectivity_visualizer.create_selectivity_summary_table(
                    selectivity_data=selectivity_data['summary_data']
                )
                all_paths['selectivity_summary'] = summary['json_path']
                all_paths['selectivity_latex_table'] = summary['latex_path']

        except Exception as e:
            logger.error(f"Failed to generate selectivity analysis: {e}")

        # 4. Uncertainty Quantification Analysis
        logger.info("Generating uncertainty quantification analysis...")
        try:
            uncertainty_data = research_data.get('uncertainty', {})

            # Uncertainty decomposition
            if 'decomposition' in uncertainty_data:
                path = self.uncertainty_visualizer.plot_uncertainty_decomposition(
                    epistemic=uncertainty_data['decomposition']['epistemic'],
                    aleatoric=uncertainty_data['decomposition']['aleatoric'],
                    labels=uncertainty_data['decomposition'].get('labels'),
                    label_names=uncertainty_data['decomposition'].get('label_names')
                )
                all_paths['uncertainty_decomposition'] = path

            # Rejection sampling analysis
            if 'rejection_sampling' in uncertainty_data:
                path = self.uncertainty_visualizer.plot_rejection_sampling_analysis(
                    accepted_uncertainty=uncertainty_data['rejection_sampling']['accepted'],
                    rejected_uncertainty=uncertainty_data['rejection_sampling']['rejected'],
                    uncertainty_type=uncertainty_data['rejection_sampling'].get('type', 'Total'),
                    threshold=uncertainty_data['rejection_sampling'].get('threshold')
                )
                all_paths['uncertainty_rejection'] = path

            # Uncertainty vs property correlations
            if 'property_correlations' in uncertainty_data:
                for prop_name, data in uncertainty_data['property_correlations'].items():
                    path = self.uncertainty_visualizer.plot_uncertainty_vs_property(
                        uncertainty=data['uncertainty'],
                        property_values=data['property_values'],
                        property_name=prop_name,
                        uncertainty_type=data.get('uncertainty_type', 'Total'),
                        accepted_mask=data.get('accepted_mask')
                    )
                    all_paths[f'uncertainty_vs_{prop_name}'] = path

            # Rejection effectiveness
            if 'effectiveness' in uncertainty_data:
                path = self.uncertainty_visualizer.plot_rejection_effectiveness(
                    rejection_rates=uncertainty_data['effectiveness']['rejection_rates'],
                    property_improvements=uncertainty_data['effectiveness']['improvements'],
                    property_name=uncertainty_data['effectiveness']['property_name'],
                    methods=uncertainty_data['effectiveness'].get('baseline_methods')
                )
                all_paths['uncertainty_effectiveness'] = path

            # Uncertainty evolution
            if 'evolution' in uncertainty_data:
                path = self.uncertainty_visualizer.plot_uncertainty_evolution(
                    timesteps=uncertainty_data['evolution']['timesteps'],
                    uncertainty_values=uncertainty_data['evolution']['values'],
                    uncertainty_type=uncertainty_data['evolution'].get('type', 'Total')
                )
                all_paths['uncertainty_evolution'] = path

            # Calibration curve
            if 'calibration' in uncertainty_data:
                path = self.uncertainty_visualizer.plot_calibration_curve(
                    predicted_uncertainties=uncertainty_data['calibration']['predicted'],
                    actual_errors=uncertainty_data['calibration']['actual']
                )
                all_paths['uncertainty_calibration'] = path

            # Uncertainty summary table
            if 'summary_data' in uncertainty_data:
                summary = self.uncertainty_visualizer.create_uncertainty_summary_table(
                    uncertainty_data=uncertainty_data['summary_data']
                )
                all_paths['uncertainty_summary'] = summary['json_path']

        except Exception as e:
            logger.error(f"Failed to generate uncertainty analysis: {e}")

        # 5. Generate comprehensive research summary
        try:
            summary_path = self._generate_research_summary(all_paths, analysis_name, timestamp,
                                                          research_data)
            all_paths['research_summary'] = summary_path
        except Exception as e:
            logger.error(f"Failed to generate research summary: {e}")

        logger.info(f"Comprehensive research analysis completed. Generated {len(all_paths)} figures.")
        return all_paths

    def generate_complete_analysis(self, evaluation_data: Dict[str, Any],
                                 analysis_name: str = "complete_analysis") -> Dict[str, Path]:
        """
        Generate a complete analysis with all visualization types.
        
        Args:
            evaluation_data: Dictionary containing all evaluation data
            analysis_name: Name for this analysis run
            
        Returns:
            Dictionary mapping analysis types to output paths
        """
        logger.info(f"Starting complete analysis: {analysis_name}")
        
        all_paths = {}
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 1. Generate the journal-ready figure set
        logger.info("Generating journal-ready figures...")
        try:
            nature_paths = self.nature_visualizer.generate_all_figures(
                evaluation_data.get('nature_data', {})
            )
            all_paths.update({f"nature_{k}": v for k, v in nature_paths.items()})
        except Exception as e:
            logger.error(f"Failed to generate Nature visualizations: {e}")
        
        # 2. Generate molecular structure visualizations
        logger.info("Generating molecular structure visualizations...")
        try:
            mol_data = evaluation_data.get('molecular_data', {})
            molecules = mol_data.get('molecules', [])
            if molecules:
                gallery_path = self.molecular_renderer.create_molecular_gallery(molecules)
                all_paths['molecular_gallery'] = gallery_path
            else:
                logger.info("No molecule structures provided — skipping molecular gallery")
        except Exception as e:
            logger.error(f"Failed to generate molecular visualizations: {e}")

        # 3. Generate performance analysis
        logger.info("Generating performance analysis...")
        try:
            perf_data = evaluation_data.get('performance_data', {})
            if perf_data.get('model_metrics') or perf_data.get('model_results'):
                perf_path = self.performance_analyzer.create_benchmark_summary(perf_data)
                all_paths['performance_benchmark'] = perf_path
            else:
                logger.info("No performance data provided — skipping performance analysis")
        except Exception as e:
            logger.error(f"Failed to generate performance analysis: {e}")

        # 4. Generate drug discovery analysis
        logger.info("Generating drug discovery analysis...")
        try:
            dd_data = evaluation_data.get('drug_discovery_data', {})
            dl_data = dd_data.get('drug_likeness', {})
            if dl_data:
                dl_path = self.drug_discovery_analyzer.create_drug_likeness_assessment(dl_data)
                all_paths['drug_discovery_likeness'] = dl_path
            else:
                logger.info("No drug-likeness data provided — skipping drug discovery analysis")
        except Exception as e:
            logger.error(f"Failed to generate drug discovery analysis: {e}")

        # 5. Generate training analysis
        logger.info("Generating training analysis...")
        try:
            training_data = evaluation_data.get('training_data', {})
            training_metrics = training_data.get('training_metrics', {})
            if training_metrics.get('epochs'):
                train_path = self.training_analyzer.create_training_convergence_analysis(training_metrics)
                all_paths['training_convergence'] = train_path
            else:
                logger.info("No training metrics provided — skipping training analysis")
        except Exception as e:
            logger.error(f"Failed to generate training analysis: {e}")
        
        # 6. Generate publication package
        logger.info("Generating publication package...")
        try:
            publication_paths = self.publication_generator.create_publication_package(
                evaluation_data.get('publication_data', {}),
                f"{analysis_name}_{timestamp}"
            )
            all_paths.update({f"publication_{k}": v for k, v in publication_paths.items()})
        except Exception as e:
            logger.error(f"Failed to generate publication package: {e}")
        
        # 7. Generate analysis summary
        try:
            summary_path = self._generate_analysis_summary(all_paths, analysis_name, timestamp)
            all_paths['analysis_summary'] = summary_path
        except Exception as e:
            logger.error(f"Failed to generate analysis summary: {e}")
        
        logger.info(f"Complete analysis finished. Generated {len(all_paths)} figures.")
        return all_paths
    
    def generate_publication_ready_figures(self, research_data: Dict[str, Any],
                                         publication_name: str = "gemini_mol_publication") -> Dict[str, Path]:
        """
        Generate publication-ready figures specifically for journal submission.
        
        Args:
            research_data: Dictionary containing research data
            publication_name: Name for the publication
            
        Returns:
            Dictionary mapping figure types to output paths
        """
        logger.info(f"Generating publication-ready figures: {publication_name}")
        
        # Prepare publication data
        publication_data = {
            'main_figure': {
                'architecture': research_data.get('model_architecture', {}),
                'training': research_data.get('training_metrics', {}),
                'performance': research_data.get('performance_comparison', {}),
                'properties': research_data.get('molecular_properties', {}),
                'multitarget': research_data.get('multi_target_analysis', {}),
                'druglikeness': research_data.get('drug_likeness_assessment', {}),
                'chemicalspace': research_data.get('chemical_space_analysis', {}),
                'statistics': research_data.get('statistical_summary', {})
            },
            'supplementary': {
                'admet_analysis': research_data.get('admet_analysis', {}),
                'scaffold_diversity': research_data.get('scaffold_diversity', {}),
                'parameter_analysis': research_data.get('parameter_analysis', {}),
                'gradient_flow': research_data.get('gradient_flow', {}),
                'learning_rate': research_data.get('learning_rate_analysis', {}),
                'loss_landscape': research_data.get('loss_landscape', {}),
                'computational_efficiency': research_data.get('computational_efficiency', {}),
                'ablation_study': research_data.get('ablation_study', {}),
                'error_analysis': research_data.get('error_analysis', {})
            },
            'legend': {
                'elements': research_data.get('legend_elements', [
                    {'label': 'GEMINI-Mol', 'color': '#1f77b4', 'marker': 'o'},
                    {'label': 'GraphVAE', 'color': '#ff7f0e', 'marker': 's'},
                    {'label': 'JT-VAE', 'color': '#2ca02c', 'marker': '^'},
                    {'label': 'MolGAN', 'color': '#d62728', 'marker': 'd'}
                ])
            }
        }
        
        # Generate publication package
        publication_paths = self.publication_generator.create_publication_package(
            publication_data, publication_name
        )
        
        logger.info(f"Publication-ready figures generated: {len(publication_paths)} figures")
        return publication_paths
    
    def generate_custom_analysis(self, analysis_config: Dict[str, Any]) -> Dict[str, Path]:
        """
        Generate custom analysis based on configuration.
        
        Args:
            analysis_config: Dictionary with analysis configuration
            
        Returns:
            Dictionary mapping analysis types to output paths
        """
        logger.info("Generating custom analysis...")
        
        all_paths = {}
        
        # Process each analysis type based on configuration
        for analysis_type, config in analysis_config.items():
            try:
                if analysis_type == 'nature_visualizations' and config.get('enabled', False):
                    paths = self.nature_visualizer.generate_all_figures(config.get('data', {}))
                    all_paths.update({f"nature_{k}": v for k, v in paths.items()})
                
                elif analysis_type == 'molecular_visualizations' and config.get('enabled', False):
                    molecules = config.get('data', {}).get('molecules', [])
                    if molecules:
                        path = self.molecular_renderer.create_molecular_gallery(molecules)
                        all_paths['molecular_gallery'] = path

                elif analysis_type == 'performance_analysis' and config.get('enabled', False):
                    path = self.performance_analyzer.create_benchmark_summary(config.get('data', {}))
                    all_paths['performance_benchmark'] = path

                elif analysis_type == 'drug_discovery_analysis' and config.get('enabled', False):
                    dl_data = config.get('data', {}).get('drug_likeness', config.get('data', {}))
                    path = self.drug_discovery_analyzer.create_drug_likeness_assessment(dl_data)
                    all_paths['drug_discovery_likeness'] = path

                elif analysis_type == 'training_analysis' and config.get('enabled', False):
                    tm = config.get('data', {}).get('training_metrics', config.get('data', {}))
                    path = self.training_analyzer.create_training_convergence_analysis(tm)
                    all_paths['training_convergence'] = path
                
                logger.info(f"Generated {analysis_type}")
                
            except Exception as e:
                logger.error(f"Failed to generate {analysis_type}: {e}")
        
        logger.info(f"Custom analysis completed. Generated {len(all_paths)} figures.")
        return all_paths
    
    def _generate_research_summary(self, all_paths: Dict[str, Path],
                                   analysis_name: str, timestamp: str,
                                   research_data: Dict[str, Any]) -> Path:
        """Generate comprehensive research analysis summary for GEMINI-Mol paper."""
        summary_path = self.output_dir / f"{analysis_name}_{timestamp}_research_summary.md"

        with open(summary_path, 'w') as f:
            f.write(f"# GEMINI-Mol Comprehensive Research Analysis\n\n")
            f.write(f"**Analysis Name**: {analysis_name}\n")
            f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Total Figures**: {len(all_paths)}\n\n")

            f.write("## Research Contributions Visualized\n\n")
            f.write("This analysis covers all three main contributions of GEMINI-Mol:\n\n")
            f.write("1. **Uncertainty-Guided Diffusion with Rejection Sampling**\n")
            f.write("   - Epistemic vs aleatoric uncertainty decomposition\n")
            f.write("   - Rejection sampling effectiveness\n")
            f.write("   - Uncertainty-property correlations\n\n")

            f.write("2. **Multi-Objective Diffusion with Pareto Optimality**\n")
            f.write("   - Pareto frontier visualization (2D and 3D)\n")
            f.write("   - Objective trade-off analysis\n")
            f.write("   - Weight sensitivity analysis\n\n")

            f.write("3. **Multi-Target Selectivity Control**\n")
            f.write("   - Selectivity ratio distributions\n")
            f.write("   - Inverse temperature control\n")
            f.write("   - Dual-target binding affinities\n\n")

            f.write("## Generated Visualizations\n\n")

            # Group figures by analysis type
            figure_groups = {
                'Distribution Learning': [],
                'Pareto Analysis': [],
                'Selectivity Analysis': [],
                'Uncertainty Analysis': [],
                'Other': []
            }

            for fig_name, fig_path in all_paths.items():
                if fig_name.startswith('dist_'):
                    figure_groups['Distribution Learning'].append((fig_name, fig_path))
                elif fig_name.startswith('pareto_'):
                    figure_groups['Pareto Analysis'].append((fig_name, fig_path))
                elif fig_name.startswith('selectivity_'):
                    figure_groups['Selectivity Analysis'].append((fig_name, fig_path))
                elif fig_name.startswith('uncertainty_'):
                    figure_groups['Uncertainty Analysis'].append((fig_name, fig_path))
                else:
                    figure_groups['Other'].append((fig_name, fig_path))

            for group_name, figures in figure_groups.items():
                if figures:
                    f.write(f"### {group_name}\n\n")
                    for fig_name, fig_path in figures:
                        f.write(f"- **{fig_name}**: `{fig_path}`\n")
                    f.write("\n")

            f.write("## Methodology\n\n")
            f.write("All visualizations follow DrugFlow (ICLR 2025) inspired methodology:\n\n")
            f.write("- **Statistical rigor**: Bootstrap sampling, Wasserstein distance, JS divergence\n")
            f.write("- **Publication quality**: 300 DPI, journal-style typography\n")
            f.write("- **Comprehensive metrics**: Distribution learning, Pareto optimality, selectivity control\n\n")

            f.write("## Usage for Paper\n\n")
            f.write("### Main Figures (for primary manuscript):\n")
            f.write("1. Pareto frontier (2D/3D) - demonstrates multi-objective optimization\n")
            f.write("2. Selectivity distribution - shows multi-target control capability\n")
            f.write("3. Uncertainty decomposition - illustrates rejection sampling approach\n")
            f.write("4. Distribution learning PCA - validates generation quality\n\n")

            f.write("### Supplementary Figures:\n")
            f.write("- All property distributions\n")
            f.write("- Detailed statistical comparisons\n")
            f.write("- Method sensitivity analyses\n")
            f.write("- Calibration curves\n\n")

            f.write("## Data Quality Metrics\n\n")
            if 'dist_metrics_table' in all_paths:
                f.write(f"- Distribution metrics: `{all_paths['dist_metrics_table']}`\n")
            if 'pareto_metrics' in all_paths:
                f.write(f"- Pareto metrics: `{all_paths['pareto_metrics']}`\n")
            if 'selectivity_summary' in all_paths:
                f.write(f"- Selectivity summary: `{all_paths['selectivity_summary']}`\n")
            if 'uncertainty_summary' in all_paths:
                f.write(f"- Uncertainty summary: `{all_paths['uncertainty_summary']}`\n")

        logger.info(f"Research summary saved to {summary_path}")
        return summary_path

    def _generate_analysis_summary(self, all_paths: Dict[str, Path],
                                 analysis_name: str, timestamp: str) -> Path:
        """Generate a comprehensive analysis summary."""
        summary_path = self.output_dir / f"{analysis_name}_{timestamp}_summary.md"
        
        with open(summary_path, 'w') as f:
            f.write(f"# GEMINI-Mol Comprehensive Analysis Summary\n\n")
            f.write(f"**Analysis Name**: {analysis_name}\n")
            f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"**Total Figures**: {len(all_paths)}\n\n")
            
            f.write("## Generated Figures\n\n")
            
            # Group figures by type
            figure_groups = {}
            for fig_name, fig_path in all_paths.items():
                fig_type = fig_name.split('_')[0]
                if fig_type not in figure_groups:
                    figure_groups[fig_type] = []
                figure_groups[fig_type].append((fig_name, fig_path))
            
            for fig_type, figures in figure_groups.items():
                f.write(f"### {fig_type.title()} Figures\n")
                for fig_name, fig_path in figures:
                    f.write(f"- **{fig_name}**: `{fig_path}`\n")
                f.write("\n")
            
            f.write("## Usage Instructions\n\n")
            f.write("1. **Main Figures**: Use for primary results presentation\n")
            f.write("2. **Supplementary Figures**: Use for detailed analysis and supporting evidence\n")
            f.write("3. **Publication Figures**: Use for journal submission\n")
            f.write("4. **All figures are publication-ready at 300 DPI**\n")
            f.write("5. **Colors use a colourblind-safe palette**\n\n")
            
            f.write("## File Formats\n\n")
            f.write("- **PNG**: High-resolution raster images (300 DPI)\n")
            f.write("- **PDF**: Vector graphics for publications\n")
            f.write("- **Markdown**: Documentation and summaries\n\n")
            
            f.write("## Quality Assurance\n\n")
            f.write("- All figures render at 300 DPI\n")
            f.write("- Consistent color schemes and typography\n")
            f.write("- Proper legends and annotations\n")
            f.write("- High-resolution output suitable for print\n")
        
        logger.info(f"Analysis summary saved to {summary_path}")
        return summary_path
    
    def get_visualization_capabilities(self) -> Dict[str, List[str]]:
        """
        Get available visualization capabilities.

        Returns:
            Dictionary mapping visualizer types to available functions
        """
        return {
            'nature_visualizer': [
                'create_multi_panel_figure',
                'create_performance_comparison',
                'create_molecular_property_distribution',
                'create_training_curves',
                'create_multi_target_analysis',
                'create_3d_molecular_visualization',
                'create_statistical_summary'
            ],
            'molecular_renderer': [
                'render_3d_molecule',
                'render_protein_ligand_complex',
                'render_2d_molecule',
                'render_pharmacophore',
                'render_binding_site_analysis',
                'create_molecular_gallery'
            ],
            'performance_analyzer': [
                'create_model_comparison_radar',
                'create_performance_heatmap',
                'create_statistical_significance_plot',
                'create_roc_pr_curves',
                'create_performance_distribution',
                'create_computational_efficiency_plot',
                'create_benchmark_summary'
            ],
            'drug_discovery_analyzer': [
                'create_drug_likeness_assessment',
                'create_multi_target_analysis',
                'create_admet_analysis',
                'create_chemical_space_analysis'
            ],
            'training_analyzer': [
                'create_training_convergence_analysis',
                'create_model_architecture_diagram',
                'create_parameter_distribution_analysis',
                'create_gradient_flow_analysis',
                'create_loss_landscape_visualization',
                'create_learning_rate_analysis'
            ],
            'publication_generator': [
                'create_main_figure',
                'create_supplementary_figure',
                'create_figure_legend',
                'create_publication_package'
            ],
            'statistical_analyzer': [
                'wasserstein_distance',
                'jensen_shannon_divergence',
                'compare_distributions',
                'bootstrap_wasserstein',
                'bootstrap_js_divergence',
                'compare_methods_pairwise',
                'calculate_joint_divergence',
                'create_comparison_summary'
            ],
            'distribution_analyzer': [
                'plot_bond_distance_distribution',
                'plot_bond_angle_distribution',
                'plot_molecular_property_distribution',
                'plot_pca_embeddings',
                'create_comprehensive_distribution_table'
            ],
            'pareto_visualizer': [
                'is_pareto_efficient',
                'plot_pareto_frontier_2d',
                'plot_pareto_frontier_3d',
                'plot_objective_tradeoff',
                'plot_weight_sensitivity',
                'calculate_pareto_metrics'
            ],
            'selectivity_visualizer': [
                'plot_selectivity_ratio_distribution',
                'plot_temperature_control_analysis',
                'plot_dual_target_affinity_heatmap',
                'plot_selectivity_success_rate',
                'plot_multi_target_comparison',
                'plot_selectivity_vs_property',
                'create_selectivity_summary_table'
            ],
            'uncertainty_visualizer': [
                'plot_uncertainty_decomposition',
                'plot_rejection_sampling_analysis',
                'plot_uncertainty_vs_property',
                'plot_rejection_effectiveness',
                'plot_uncertainty_evolution',
                'plot_calibration_curve',
                'create_uncertainty_summary_table'
            ]
        }


def create_comprehensive_visualization_suite(evaluation_data: Dict[str, Any],
                                           output_dir: Union[str, Path] = "comprehensive_figures",
                                           analysis_name: str = "complete_analysis") -> Dict[str, Path]:
    """
    Convenience function to create a complete visualization suite.
    
    Args:
        evaluation_data: Dictionary with all evaluation data
        output_dir: Output directory for figures
        analysis_name: Name for this analysis
        
    Returns:
        Dictionary mapping analysis types to output paths
    """
    master_visualizer = MasterVisualizer(output_dir)
    return master_visualizer.generate_complete_analysis(evaluation_data, analysis_name)


def create_publication_ready_suite(research_data: Dict[str, Any],
                                 output_dir: Union[str, Path] = "publication_figures",
                                 publication_name: str = "gemini_mol_publication") -> Dict[str, Path]:
    """
    Convenience function to create publication-ready figures.
    
    Args:
        research_data: Dictionary with research data
        output_dir: Output directory for figures
        publication_name: Name for the publication
        
    Returns:
        Dictionary mapping figure types to output paths
    """
    master_visualizer = MasterVisualizer(output_dir)
    return master_visualizer.generate_publication_ready_figures(research_data, publication_name)


if __name__ == "__main__":
    # Example usage
    sample_evaluation_data = {
        'nature_data': {
            'performance_comparison': {
                'GEMINI-Mol': [0.95, 0.94, 0.89, 0.82],
                'GraphVAE': [0.87, 0.91, 0.84, 0.76],
                'JT-VAE': [0.92, 0.88, 0.86, 0.79],
                'MolGAN': [0.78, 0.85, 0.82, 0.71]
            }
        },
        'molecular_data': {
            'molecules': [
                {
                    'coordinates': np.random.rand(20, 3) * 10,
                    'atom_types': ['C'] * 15 + ['N'] * 3 + ['O'] * 2,
                    'bonds': [(i, i+1) for i in range(19)],
                    'name': 'Sample Molecule 1'
                }
            ]
        },
        'performance_data': {
            'model_metrics': {
                'GEMINI-Mol': {'validity': 0.95, 'uniqueness': 0.94, 'novelty': 0.89, 'drug_likeness': 0.82},
                'GraphVAE': {'validity': 0.87, 'uniqueness': 0.91, 'novelty': 0.84, 'drug_likeness': 0.76}
            }
        }
    }
    
    # Create comprehensive visualization suite
    paths = create_comprehensive_visualization_suite(sample_evaluation_data)
    print(f"Generated {len(paths)} comprehensive visualizations:")
    for analysis_type, path in paths.items():
        print(f"  {analysis_type}: {path}")
