"""
Integrated Evaluator with Visualization Support

This evaluator combines all evaluation metrics and automatically collects
data needed for visualization. It provides a single interface for:
- Model evaluation
- Metrics collection
- Visualization generation

Usage:
    evaluator = IntegratedEvaluator(model, config)

    results = evaluator.evaluate_and_visualize(
        generated_mols=mols,
        reference_mols=training_mols,
        output_dir="evaluation_results"
    )
"""

import logging
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from rdkit import Chem
import torch

from .visualization_metrics import VisualizationMetricsCollector
from ..modules.uncertainty.tracker import UncertaintyTracker
from ..visualization import MasterVisualizer

logger = logging.getLogger(__name__)


class IntegratedEvaluator:
    """
    Integrated evaluator with automatic visualization support.

    Combines evaluation, metrics collection, and visualization into a single workflow.
    """

    def __init__(self,
                 model: Optional[torch.nn.Module] = None,
                 config: Optional[Dict] = None,
                 enable_uncertainty: bool = True,
                 enable_visualization: bool = True):
        """
        Initialize integrated evaluator.

        Args:
            model: Model for evaluation (optional)
            config: Configuration dictionary
            enable_uncertainty: Whether to track uncertainty
            enable_visualization: Whether to generate visualizations
        """
        self.model = model
        self.config = config or {}
        self.enable_uncertainty = enable_uncertainty
        self.enable_visualization = enable_visualization

        # Initialize components
        self.metrics_collector = VisualizationMetricsCollector(collect_embeddings=True)

        self.uncertainty_tracker = None
        if enable_uncertainty and model is not None:
            self.uncertainty_tracker = UncertaintyTracker(
                model=model,
                enable_rejection=self.config.get('enable_rejection_sampling', True),
                rejection_percentile=self.config.get('rejection_percentile', 70.0)
            )

        logger.info(f"Integrated evaluator initialized (uncertainty: {enable_uncertainty}, "
                   f"visualization: {enable_visualization})")

    def evaluate_and_visualize(self,
                              generated_mols: List[Chem.Mol],
                              reference_mols: Optional[List[Chem.Mol]] = None,
                              baseline_methods: Optional[Dict[str, List[Chem.Mol]]] = None,
                              objectives: Optional[Dict[str, np.ndarray]] = None,
                              selectivity_data: Optional[Dict[str, Any]] = None,
                              output_dir: str = "evaluation_results",
                              generate_figures: bool = True) -> Dict[str, Any]:
        """
        Evaluate molecules and generate visualizations.

        Args:
            generated_mols: Generated molecules
            reference_mols: Reference (training) molecules
            baseline_methods: Baseline method molecules
            objectives: Objective values (vina_score, qed, sa, etc.)
            selectivity_data: Selectivity information
            output_dir: Output directory for figures
            generate_figures: Whether to generate visualization figures

        Returns:
            Dictionary with evaluation results and figure paths
        """
        logger.info("=" * 80)
        logger.info("Starting Integrated Evaluation")
        logger.info("=" * 80)

        results = {}

        # 1. Collect uncertainty data
        uncertainties = None
        if self.uncertainty_tracker is not None:
            logger.info("Collecting uncertainty metrics...")
            uncertainties = self.uncertainty_tracker.get_visualization_metrics()
            results['uncertainty_stats'] = self.uncertainty_tracker.get_stats()

        # 2. Compute objectives if not provided
        if objectives is None:
            logger.info("Computing objective values...")
            objectives = self._compute_objectives(generated_mols)

        # 3. Collect visualization metrics
        logger.info("Collecting visualization metrics...")
        vis_metrics = self.metrics_collector.collect_comprehensive_metrics(
            generated_mols=generated_mols,
            reference_mols=reference_mols,
            baseline_methods=baseline_methods,
            uncertainties=uncertainties,
            objectives=objectives,
            selectivity_data=selectivity_data
        )

        results['metrics'] = vis_metrics

        # 4. Generate visualizations
        if generate_figures and self.enable_visualization:
            logger.info("\nGenerating visualizations...")

            visualizer = MasterVisualizer(output_dir)

            figure_paths = visualizer.generate_comprehensive_research_analysis(
                research_data=vis_metrics,
                analysis_name="gemini_mol_evaluation"
            )

            results['figures'] = figure_paths

            logger.info(f"\nGenerated {len(figure_paths)} visualization figures")
            logger.info(f"   Output directory: {output_dir}")

        # 5. Compute summary statistics
        logger.info("\nComputing summary statistics...")
        results['summary'] = self._compute_summary_statistics(
            generated_mols=generated_mols,
            reference_mols=reference_mols,
            objectives=objectives,
            uncertainties=uncertainties
        )

        logger.info("\n" + "=" * 80)
        logger.info("Integrated Evaluation Complete")
        logger.info("=" * 80)

        return results

    def _compute_objectives(self, mols: List[Chem.Mol]) -> Dict[str, np.ndarray]:
        """Compute objective values for molecules."""
        from rdkit.Chem import QED, Descriptors, Crippen

        objectives = {
            'qed': [],
            'sa': [],
            'logp': [],
            'mw': []
        }

        for mol in mols:
            if mol is None:
                continue

            try:
                objectives['qed'].append(QED.qed(mol))
                objectives['sa'].append(self._calculate_sa_score(mol))
                objectives['logp'].append(Crippen.MolLogP(mol))
                objectives['mw'].append(Descriptors.ExactMolWt(mol))
            except Exception as e:
                logger.debug(f"Could not compute objectives: {e}")
                continue

        return {k: np.array(v) for k, v in objectives.items()}

    def _calculate_sa_score(self, mol: Chem.Mol) -> float:
        """Calculate SA score."""
        try:
            from rdkit.Chem import RDConfig, rdMolDescriptors
            import sys
            from pathlib import Path
            sys.path.append(str(Path(RDConfig.RDContribDir) / 'SA_Score'))
            import sascorer
            return sascorer.calculateScore(mol)
        except:
            from rdkit.Chem import rdMolDescriptors
            return rdMolDescriptors.CalcNumRotatableBonds(mol) / 10.0 + 1.0

    def _compute_summary_statistics(self,
                                    generated_mols: List[Chem.Mol],
                                    reference_mols: Optional[List[Chem.Mol]],
                                    objectives: Dict[str, np.ndarray],
                                    uncertainties: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute summary statistics."""
        summary = {
            'n_generated': len(generated_mols),
            'n_valid': sum(1 for m in generated_mols if m is not None),
        }

        # Objective statistics
        if objectives:
            summary['objectives'] = {}
            for obj_name, obj_values in objectives.items():
                summary['objectives'][obj_name] = {
                    'mean': float(np.mean(obj_values)),
                    'std': float(np.std(obj_values)),
                    'min': float(np.min(obj_values)),
                    'max': float(np.max(obj_values))
                }

        # Uncertainty statistics
        if uncertainties:
            summary['uncertainty'] = {
                'mean_epistemic': float(np.mean(uncertainties.get('epistemic', [0]))),
                'mean_aleatoric': float(np.mean(uncertainties.get('aleatoric', [0]))),
                'rejection_rate': float(uncertainties.get('accepted', np.ones(1)).mean()) * 100.0
            }

        # Reference comparison
        if reference_mols is not None:
            summary['n_reference'] = len(reference_mols)

        return summary

    def set_uncertainty_tracker(self, tracker: UncertaintyTracker):
        """Set uncertainty tracker (for integration with generator)."""
        self.uncertainty_tracker = tracker

    def get_uncertainty_tracker(self) -> Optional[UncertaintyTracker]:
        """Get uncertainty tracker."""
        return self.uncertainty_tracker


# Convenience function
def evaluate_and_visualize(
    generated_mols: List[Chem.Mol],
    reference_mols: Optional[List[Chem.Mol]] = None,
    baseline_methods: Optional[Dict[str, List[Chem.Mol]]] = None,
    objectives: Optional[Dict[str, np.ndarray]] = None,
    selectivity_data: Optional[Dict[str, Any]] = None,
    output_dir: str = "evaluation_results",
    model: Optional[torch.nn.Module] = None,
    config: Optional[Dict] = None
) -> Dict[str, Any]:
    """
    Convenience function for evaluation and visualization.

    Args:
        generated_mols: Generated molecules
        reference_mols: Reference molecules
        baseline_methods: Baseline methods
        objectives: Objective values
        selectivity_data: Selectivity data
        output_dir: Output directory
        model: Optional model for uncertainty
        config: Optional configuration

    Returns:
        Evaluation results
    """
    evaluator = IntegratedEvaluator(
        model=model,
        config=config,
        enable_uncertainty=model is not None,
        enable_visualization=True
    )

    return evaluator.evaluate_and_visualize(
        generated_mols=generated_mols,
        reference_mols=reference_mols,
        baseline_methods=baseline_methods,
        objectives=objectives,
        selectivity_data=selectivity_data,
        output_dir=output_dir,
        generate_figures=True
    )
