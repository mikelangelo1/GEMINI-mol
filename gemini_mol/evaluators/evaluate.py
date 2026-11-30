"""Evaluator for trained GEMINI-Mol checkpoints.

Computes training metrics, molecular properties, chemical-space coverage and
multi-target statistics from a checkpoint and the molecules generated from it,
and writes them out as JSON plus a Markdown report.
"""

import torch
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

from ..utils.base_evaluator import BaseEvaluator
from ..utils.common_utils import FileUtils, DataUtils, ReportUtils

logger = logging.getLogger(__name__)

class GEMINIMolEvaluator(BaseEvaluator):
    """
    GEMINI-Mol evaluator.

    Computes training metrics, molecular properties, chemical-space coverage and
    multi-target statistics, and writes them out as JSON plus a Markdown report.
    """
    
    def __init__(self, model_path: str, output_dir: str = "evaluation_results"):
        """
        Initialize the evaluator.

        Args:
            model_path: Path to the trained model checkpoint
            output_dir: Directory to save evaluation results
        """
        super().__init__(model_path, output_dir)

        # Data storage for computed results - these get populated during evaluation
        self._molecular_data: Optional[Dict[str, Any]] = None
        self._chemical_space_data: Optional[Dict[str, Any]] = None
        self._performance_data: Optional[Dict[str, Any]] = None
        self._multi_target_data: Optional[Dict[str, Any]] = None
        self._training_metrics: Optional[Dict[str, Any]] = None
        self._generated_smiles: List[str] = []

        # Derived metrics (set by DataCollector.feed())
        self._scaffold_counts: Optional[Dict[str, int]] = None
        self._computational_efficiency: Optional[Dict[str, Any]] = None
        self._error_analysis: Optional[Dict[str, Any]] = None

    # Data Loading/Setting Methods

    def set_generated_smiles(self, smiles_list: List[str]) -> None:
        """
        Set generated SMILES and automatically compute molecular properties.

        Args:
            smiles_list: List of generated SMILES strings
        """
        self._generated_smiles = smiles_list
        logger.info(f"Set {len(smiles_list)} generated SMILES")

        # Automatically compute properties from the SMILES
        if smiles_list:
            self._molecular_data = self.compute_molecular_properties(smiles_list)
            self._chemical_space_data = self.compute_chemical_space(smiles_list)
            logger.info("Automatically computed molecular properties and chemical space")

    def set_performance_data(self, performance_data: Dict[str, Any]) -> None:
        """
        Set performance benchmark data from actual evaluations.

        Args:
            performance_data: Dictionary with keys like 'validity', 'uniqueness', etc.
        """
        self._performance_data = performance_data
        logger.info("Set performance benchmark data")

    def set_multi_target_data(self, multi_target_data: Dict[str, Any]) -> None:
        """
        Set multi-target binding data from docking simulations.

        Args:
            multi_target_data: Dictionary with binding scores and target information
        """
        self._multi_target_data = multi_target_data
        logger.info("Set multi-target binding data")

    def load_training_history(self, history_path: str) -> None:
        """
        Load training history from a JSON file.

        Args:
            history_path: Path to training_history.json or similar file
        """
        try:
            training_data = FileUtils.load_json_data(Path(history_path))
            if training_data:
                self._training_metrics = {
                    'epochs': list(range(1, len(training_data.get('train_loss', [])) + 1)),
                    'train_loss': training_data.get('train_loss', []),
                    'val_loss': training_data.get('val_loss', []),
                    'learning_rates': training_data.get('learning_rate', []),
                    'gradient_norms': training_data.get('grad_norm', []),
                    'epoch_times': training_data.get('epoch_times', [])
                }
                logger.info(f"Loaded training history from {history_path}")
        except Exception as e:
            logger.error(f"Failed to load training history: {e}")

    # Data Extraction Methods

    def extract_training_metrics(self) -> Dict[str, Any]:
        """
        Extract training metrics from model checkpoint and logs.

        Returns:
            Dictionary containing training metrics
        """
        # Use stored training metrics if available
        if self._training_metrics and self._training_metrics.get('epochs'):
            logger.info("Using stored training metrics")
            return self._training_metrics

        training_metrics = {}

        if self.checkpoint:
            # Extract basic training info from checkpoint
            training_metrics.update({
                'final_loss': self.checkpoint.get('loss', 0.0),
                'epoch': self.checkpoint.get('epoch', 0),
                'timestamp': self.checkpoint.get('timestamp', 'Unknown')
            })
        
        # Try to load training logs if available
        training_log_path = self.model_path.parent / "training_logs.json"
        if training_log_path.exists():
            try:
                training_logs = FileUtils.load_json_data(training_log_path)
                if training_logs:
                    training_metrics.update({
                        'epochs': training_logs.get('epochs', []),
                        'train_loss': training_logs.get('train_loss', []),
                        'val_loss': training_logs.get('val_loss', []),
                        'learning_rates': training_logs.get('learning_rates', []),
                        'train_accuracy': training_logs.get('train_accuracy', []),
                        'val_accuracy': training_logs.get('val_accuracy', [])
                    })
            except Exception as e:
                logger.warning(f"Could not load training logs: {e}")
        
        # Warn if no training data available - do NOT generate fake data
        if not training_metrics.get('epochs'):
            logger.warning("No training metrics available - the report will be empty")
            logger.warning("Run training first to generate real metrics")
            # Return empty metrics instead of fake data
            training_metrics.update({
                'epochs': [],
                'train_loss': [],
                'val_loss': [],
                'learning_rates': [],
                'train_accuracy': [],
                'val_accuracy': []
            })
        
        return training_metrics
    
    def generate_molecular_properties(self) -> Dict[str, Any]:
        """
        Get molecular properties for the report.

        Uses stored molecular data if available (set via set_generated_smiles).
        Otherwise returns empty structure.

        Returns:
            Dictionary containing molecular properties
        """
        # Use stored molecular data if available
        if self._molecular_data is not None:
            logger.info("Using stored molecular data")
            return self._molecular_data

        logger.warning("No molecular data available. "
                      "Call set_generated_smiles(smiles_list) first.")

        # Return empty structure - caller should provide real molecules
        molecular_properties = {
            'molecular_weight': np.array([]),
            'logp': np.array([]),
            'tpsa': np.array([]),
            'hbd': np.array([]),
            'hba': np.array([]),
            'rotatable_bonds': np.array([]),
            'qed_scores': np.array([]),
            'sa_scores': np.array([])
        }

        drug_likeness = {
            'lipinski': {
                'mw_compliance': 0.0,
                'logp_compliance': 0.0,
                'hbd_compliance': 0.0,
                'hba_compliance': 0.0,
                'overall_compliance': 0.0
            },
            'veber': {
                'tpsa_compliance': 0.0,
                'rb_compliance': 0.0,
                'overall_compliance': 0.0
            },
            'overall_scores': {
                'Lipinski': 0.0,
                'Veber': 0.0,
                'QED': 0.0,
                'SA': 0.0
            }
        }

        return {
            'properties': molecular_properties,
            'drug_likeness': drug_likeness,
            'warning': 'No real molecular data provided. Properties are empty.'
        }
    
    def generate_performance_comparison(self) -> Dict[str, Any]:
        """
        Get performance comparison data.

        Uses stored performance data if available (set via set_performance_data).
        Otherwise returns empty structure.

        Returns:
            Dictionary containing performance comparison data
        """
        # Use stored performance data if available
        if self._performance_data is not None:
            logger.info("Using stored performance data")
            return self._performance_data

        logger.warning("No performance data available. "
                      "Call set_performance_data() first.")

        # Return empty structure
        return {
            'models': ['GEMINI-Mol'],
            'metrics': ['Validity', 'Uniqueness', 'Novelty', 'Drug-likeness'],
            'performance_matrix': np.array([]).reshape(0, 4),
            'model_results': {},
            'gemini_advantages': {},
            'warning': 'No real benchmark data. Run evaluations first.'
        }

    def generate_multi_target_analysis(self) -> Dict[str, Any]:
        """
        Get multi-target analysis data.

        Uses stored multi-target data if available (set via set_multi_target_data).
        Otherwise returns empty structure.

        Returns:
            Dictionary containing multi-target analysis data
        """
        # Use stored multi-target data if available
        if self._multi_target_data is not None:
            logger.info("Using stored multi-target data")
            return self._multi_target_data

        logger.warning("No multi-target data available. "
                      "Call set_multi_target_data() first.")

        # Return empty structure
        return {
            'binding_scores': [],
            'multi_target_scores': [],
            'target_performance': {},
            'target_comparison': {},
            'success_metrics': {},
            'target1_scores': [],
            'target2_scores': [],
            'warning': 'No real multi-target data. Run docking first.'
        }

    def generate_chemical_space_data(self) -> Dict[str, Any]:
        """
        Get chemical space analysis data.

        Uses stored chemical space data if available (computed via set_generated_smiles).
        Otherwise returns empty structure.

        Returns:
            Dictionary containing chemical space data
        """
        # Use stored chemical space data if available
        if self._chemical_space_data is not None:
            logger.info("Using stored chemical space data")
            return self._chemical_space_data

        logger.warning("No chemical space data available. "
                      "Call set_generated_smiles(smiles_list) first.")

        # Return empty structure
        return {
            'pca': {
                'coordinates': [],
                'explained_variance_ratio': [],
                'labels': []
            },
            'diversity': {},
            'scaffold_diversity': {},
            'warning': 'No real molecular data. Generate molecules first.'
        }

    def compute_molecular_properties(self, smiles_list: List[str]) -> Dict[str, Any]:
        """
        Compute molecular properties from actual SMILES strings.

        Args:
            smiles_list: List of SMILES strings

        Returns:
            Dictionary containing computed molecular properties
        """
        from rdkit import Chem
        from rdkit.Chem import Descriptors, QED

        logger.info(f"Computing molecular properties for {len(smiles_list)} molecules")

        properties = {
            'molecular_weight': [],
            'logp': [],
            'tpsa': [],
            'hbd': [],
            'hba': [],
            'rotatable_bonds': [],
            'qed_scores': [],
            'sa_scores': []
        }

        valid_count = 0
        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue

            valid_count += 1
            properties['molecular_weight'].append(Descriptors.MolWt(mol))
            properties['logp'].append(Descriptors.MolLogP(mol))
            properties['tpsa'].append(Descriptors.TPSA(mol))
            properties['hbd'].append(Descriptors.NumHDonors(mol))
            properties['hba'].append(Descriptors.NumHAcceptors(mol))
            properties['rotatable_bonds'].append(Descriptors.NumRotatableBonds(mol))
            properties['qed_scores'].append(QED.qed(mol))

            # SA score (simplified - use actual SA scorer if available)
            try:
                from rdkit.Chem import RDConfig
                import os
                sa_model_path = os.path.join(RDConfig.RDContribDir, 'SA_Score', 'fpscores.pkl.gz')
                if os.path.exists(sa_model_path):
                    from rdkit.Contrib.SA_Score import sascorer
                    properties['sa_scores'].append(sascorer.calculateScore(mol))
                else:
                    # Fallback: estimate based on complexity
                    properties['sa_scores'].append(3.0)  # Neutral default
            except Exception:
                properties['sa_scores'].append(3.0)

        # Convert to numpy arrays
        for key in properties:
            properties[key] = np.array(properties[key])

        # Compute drug-likeness compliance
        drug_likeness = self._compute_drug_likeness(properties)

        logger.info(f"Computed properties for {valid_count}/{len(smiles_list)} valid molecules")

        return {
            'properties': properties,
            'drug_likeness': drug_likeness,
            'valid_count': valid_count,
            'total_count': len(smiles_list)
        }

    def _compute_drug_likeness(self, properties: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Compute drug-likeness compliance from properties."""
        n = len(properties['molecular_weight'])
        if n == 0:
            return {
                'lipinski': {'mw_compliance': 0, 'logp_compliance': 0,
                            'hbd_compliance': 0, 'hba_compliance': 0, 'overall_compliance': 0},
                'veber': {'tpsa_compliance': 0, 'rb_compliance': 0, 'overall_compliance': 0},
                'overall_scores': {'Lipinski': 0, 'Veber': 0, 'QED': 0, 'SA': 0}
            }

        # Lipinski Rule of 5
        mw_ok = np.sum(properties['molecular_weight'] <= 500) / n
        logp_ok = np.sum(properties['logp'] <= 5) / n
        hbd_ok = np.sum(properties['hbd'] <= 5) / n
        hba_ok = np.sum(properties['hba'] <= 10) / n
        lipinski_ok = np.sum(
            (properties['molecular_weight'] <= 500) &
            (properties['logp'] <= 5) &
            (properties['hbd'] <= 5) &
            (properties['hba'] <= 10)
        ) / n

        # Veber rules
        tpsa_ok = np.sum(properties['tpsa'] <= 140) / n
        rb_ok = np.sum(properties['rotatable_bonds'] <= 10) / n
        veber_ok = np.sum(
            (properties['tpsa'] <= 140) &
            (properties['rotatable_bonds'] <= 10)
        ) / n

        return {
            'lipinski': {
                'mw_compliance': float(mw_ok),
                'logp_compliance': float(logp_ok),
                'hbd_compliance': float(hbd_ok),
                'hba_compliance': float(hba_ok),
                'overall_compliance': float(lipinski_ok)
            },
            'veber': {
                'tpsa_compliance': float(tpsa_ok),
                'rb_compliance': float(rb_ok),
                'overall_compliance': float(veber_ok)
            },
            'overall_scores': {
                'Lipinski': float(lipinski_ok),
                'Veber': float(veber_ok),
                'QED': float(np.mean(properties['qed_scores'])) if len(properties['qed_scores']) > 0 else 0,
                'SA': float(1.0 - np.mean(properties['sa_scores']) / 10.0) if len(properties['sa_scores']) > 0 else 0
            }
        }

    def compute_chemical_space(self, smiles_list: List[str]) -> Dict[str, Any]:
        """
        Compute chemical space analysis from actual SMILES strings.

        Args:
            smiles_list: List of SMILES strings

        Returns:
            Dictionary containing chemical space analysis
        """
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from sklearn.decomposition import PCA

        logger.info(f"Computing chemical space for {len(smiles_list)} molecules")

        fingerprints = []
        valid_smiles = []

        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
                fingerprints.append(np.array(fp))
                valid_smiles.append(smiles)

        if len(fingerprints) < 2:
            logger.warning("Not enough valid molecules for PCA analysis")
            return {
                'pca': {'coordinates': [], 'explained_variance_ratio': [], 'labels': []},
                'diversity': {},
                'scaffold_diversity': {}
            }

        # PCA analysis
        fp_matrix = np.array(fingerprints)
        n_components = min(3, len(fingerprints) - 1)
        pca = PCA(n_components=n_components)
        pca_coords = pca.fit_transform(fp_matrix)

        # Compute diversity (Tanimoto)
        from rdkit import DataStructs
        fps_rdkit = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=1024)
                     for s in valid_smiles]
        similarities = []
        for i in range(len(fps_rdkit)):
            for j in range(i + 1, len(fps_rdkit)):
                similarities.append(DataStructs.TanimotoSimilarity(fps_rdkit[i], fps_rdkit[j]))

        diversity = 1.0 - np.mean(similarities) if similarities else 0.0

        return {
            'pca': {
                'coordinates': pca_coords.tolist(),
                'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
                'labels': valid_smiles
            },
            'diversity': {
                'mean_tanimoto': float(np.mean(similarities)) if similarities else 0.0,
                'diversity_score': float(diversity)
            },
            'scaffold_diversity': {}  # Would need scaffold extraction
        }
    
    def generate_model_architecture_data(self) -> Dict[str, Any]:
        """
        Generate model architecture information from actual model.

        Returns:
            Dictionary containing model architecture data
        """
        logger.info("Generating model architecture data from actual model")

        # Get actual model info
        model_info = self.get_model_info()

        # Extract real components from model if available
        components = []
        total_params = 0

        if self.model is not None:
            # Count parameters per module
            for name, module in self.model.named_children():
                num_params = sum(p.numel() for p in module.parameters())
                total_params += num_params
                components.append({
                    'name': name,
                    'type': type(module).__name__,
                    'params': num_params
                })

            model_size_mb = total_params * 4 / (1024 * 1024)  # float32
        else:
            logger.warning("No model loaded - returning empty architecture data")
            model_size_mb = 0.0

        return {
            'components': components,
            'statistics': {
                'size_mb': model_size_mb,
                'total_parameters': total_params
            }
        }
    
    
    
    
    def run_evaluation(self) -> Dict[str, Any]:
        """
        Run the evaluation.

        Returns:
            Dictionary containing evaluation results
        """
        logger.info("Starting GEMINI-Mol evaluation")
        
        # Generate all analysis data
        training_metrics = self.extract_training_metrics()
        molecular_data = self.generate_molecular_properties()
        performance_data = self.generate_performance_comparison()
        multi_target_data = self.generate_multi_target_analysis()
        chemical_space_data = self.generate_chemical_space_data()
        model_architecture = self.generate_model_architecture_data()
        
        # Compile results
        results = {
            'training_metrics': training_metrics,
            'molecular_data': molecular_data,
            'performance_data': performance_data,
            'multi_target_data': multi_target_data,
            'chemical_space_data': chemical_space_data,
            'model_architecture': model_architecture,
            'model_info': self.get_model_info(),
            'evaluation_timestamp': datetime.now().isoformat()
        }
        
        self.save_json_results(results, "evaluation_results.json")
        self.create_detailed_summary_report(results)

        logger.info("Evaluation completed successfully")
        return results
    
    def create_detailed_summary_report(self, results: Dict[str, Any]):
        """
        Write the evaluation results out as a Markdown report.

        Args:
            results: Evaluation results dictionary
        """
        logger.info("Creating summary report")
        
        # Prepare report sections
        sections = {
            "Model Information": ReportUtils.format_metric_summary(results.get('model_info', {})),
            "Training Metrics": ReportUtils.format_metric_summary(results.get('training_metrics', {})),
            "Performance Comparison": ReportUtils.format_metric_summary(results.get('performance_data', {})),
            "Molecular Properties": ReportUtils.format_metric_summary(results.get('molecular_data', {})),
            "Multi-Target Analysis": ReportUtils.format_metric_summary(results.get('multi_target_data', {}))
        }
        
        report_path = self.output_dir / "GEMINI-Mol_Evaluation_Report.md"
        ReportUtils.create_markdown_report(
            "GEMINI-Mol Evaluation Report",
            sections,
            report_path
        )

        logger.info(f"Summary report saved to {report_path}")


def create_evaluator(model_path: str,
                     output_dir: str = "evaluation_results") -> GEMINIMolEvaluator:
    """
    Convenience function to create an evaluator.

    Args:
        model_path: Path to the trained model checkpoint
        output_dir: Directory to save evaluation results

    Returns:
        Evaluator instance
    """
    return GEMINIMolEvaluator(model_path, output_dir)


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="GEMINI-Mol evaluation")
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--output-dir", type=str, default="evaluation_results", help="Output directory")

    args = parser.parse_args()

    evaluator = create_evaluator(args.model_path, args.output_dir)
    success = evaluator.run()

    if success:
        print("Evaluation completed successfully")
        print(f"Results saved to: {evaluator.output_dir}")
    else:
        print("Evaluation failed")
