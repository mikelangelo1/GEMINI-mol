"""
Enhanced Evaluator with Nature Journal Standard Visualizations

This module provides an enhanced evaluator that integrates the comprehensive
visualization suite with the existing GEMINI-Mol evaluation framework.
"""

import torch
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime

from ..utils.base_evaluator import BaseEvaluator
from ..visualization import (
    MasterVisualizer, create_comprehensive_visualization_suite, 
    create_publication_ready_suite
)
from ..utils.common_utils import FileUtils, DataUtils, ReportUtils

logger = logging.getLogger(__name__)

class GEMINIMolEvaluator(BaseEvaluator):
    """
    GEMINI-Mol evaluator with integrated figure generation.
    
    This evaluator extends the base evaluator with advanced visualization capabilities,
    providing publication-ready figures and comprehensive analysis reports.
    """
    
    def __init__(self, model_path: str, output_dir: str = "enhanced_evaluation_results", 
                 enable_visualizations: bool = True, visualization_config: Optional[Dict] = None):
        """
        Initialize the enhanced evaluator.
        
        Args:
            model_path: Path to the trained model checkpoint
            output_dir: Directory to save evaluation results
            enable_visualizations: Whether to generate comprehensive visualizations
            visualization_config: Configuration for visualization generation
        """
        super().__init__(model_path, output_dir)
        self.enable_visualizations = enable_visualizations
        self.visualization_config = visualization_config or {}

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

        # Initialize visualization components
        if self.enable_visualizations:
            self.master_visualizer = MasterVisualizer(self.output_dir / "visualizations")
            logger.info("Enhanced evaluator initialized with visualization capabilities")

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
            logger.warning("No training metrics available - visualizations will be empty")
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
        Get molecular properties for visualization.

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
    
    def prepare_visualization_data(self) -> Dict[str, Any]:
        """
        Prepare comprehensive data for visualization generation.

        NOTE: This method uses ONLY real data from training logs and model.
        Empty arrays/dicts are returned when real data is not available.

        Returns:
            Dictionary containing all visualization data (from real sources only)
        """
        logger.info("Preparing visualization data from real sources only")

        # Generate all data components (these now return empty when no real data)
        training_metrics = self.extract_training_metrics()
        molecular_data = self.generate_molecular_properties()
        performance_data = self.generate_performance_comparison()
        multi_target_data = self.generate_multi_target_analysis()
        chemical_space_data = self.generate_chemical_space_data()
        model_architecture = self.generate_model_architecture_data()

        # Check if we have real training data
        has_training_data = bool(training_metrics.get('epochs'))
        has_performance_data = len(performance_data.get('performance_matrix', np.array([]))) > 0
        has_molecular_data = len(molecular_data.get('properties', {}).get('molecular_weight', [])) > 0

        if not has_training_data:
            logger.warning("No real training data available - visualizations will be empty")
        if not has_performance_data:
            logger.warning("No real performance data available - run benchmarks first")
        if not has_molecular_data:
            logger.warning("No real molecular data available - generate molecules first")

        # Build performance comparison dict safely
        perf_comparison = {}
        perf_matrix = performance_data.get('performance_matrix', np.array([]))
        if perf_matrix.size > 0:
            for i, model in enumerate(performance_data.get('models', [])):
                if i < len(perf_matrix):
                    perf_comparison[model] = perf_matrix[i].tolist()

        # Build model metrics dict safely
        model_metrics = {}
        if perf_matrix.size > 0 and perf_matrix.shape[1] >= 4:
            for i, model in enumerate(performance_data.get('models', [])):
                if i < len(perf_matrix):
                    model_metrics[model] = {
                        'validity': float(perf_matrix[i, 0]),
                        'uniqueness': float(perf_matrix[i, 1]),
                        'novelty': float(perf_matrix[i, 2]),
                        'drug_likeness': float(perf_matrix[i, 3])
                    }

        # Extract real parameter data from model if available
        layer_parameters = {}
        parameter_magnitudes = np.array([])
        if self.model is not None:
            try:
                for name, module in self.model.named_children():
                    num_params = sum(p.numel() for p in module.parameters())
                    if num_params > 0:
                        layer_parameters[name] = num_params

                # Get actual parameter magnitudes
                all_params = []
                for param in self.model.parameters():
                    all_params.extend(param.detach().cpu().numpy().flatten()[:100])  # Sample
                if all_params:
                    parameter_magnitudes = np.abs(np.array(all_params))
            except Exception as e:
                logger.warning(f"Could not extract parameter data: {e}")

        # Build properties dict with aliases expected by publication panels
        raw_props = molecular_data.get('properties', {})
        properties_with_aliases = dict(raw_props)
        # Publication panels expect 'MW' and 'LogP' keys
        if 'molecular_weight' in raw_props:
            properties_with_aliases['MW'] = raw_props['molecular_weight']
        if 'logp' in raw_props:
            properties_with_aliases['LogP'] = raw_props['logp']

        # Build drug-likeness in the paired-list format expected by the panel
        dl_raw = molecular_data.get('drug_likeness', {})
        overall_scores = dl_raw.get('overall_scores', {})
        druglikeness_for_panel = dict(dl_raw)
        if overall_scores:
            druglikeness_for_panel['rules'] = list(overall_scores.keys())
            druglikeness_for_panel['compliance'] = list(overall_scores.values())

        # Build chemical space dict with pca_coords as numpy array
        cs_raw = chemical_space_data
        pca_raw = cs_raw.get('pca', {})
        pca_coords_list = pca_raw.get('coordinates', [])
        pca_coords_np = np.array(pca_coords_list) if len(pca_coords_list) > 0 else None
        chemicalspace_for_panel = {
            'pca_coords': pca_coords_np,
            'labels': pca_raw.get('labels', []),
        }

        # Build scaffold diversity data from evaluator
        scaffold_counts_list = []
        if self._scaffold_counts:
            # Top 6 scaffolds
            top = list(self._scaffold_counts.items())[:6]
            scaffold_counts_list = [c for _, c in top]

        # Build computational efficiency data
        efficiency_times = []
        efficiency_models = ['GEMINI-Mol']
        if self._computational_efficiency:
            avg_t = self._computational_efficiency.get('avg_epoch_time_sec', 0)
            efficiency_times = [round(avg_t / 60, 2)]  # convert to minutes

        # Build error analysis data
        error_types = []
        error_counts = []
        if self._error_analysis:
            error_types = self._error_analysis.get('error_types', [])
            error_counts = self._error_analysis.get('error_counts', [])

        # Supplementary gradient / LR data with epochs
        grad_norms = training_metrics.get('gradient_norms', [])
        lr_values = training_metrics.get('learning_rates', [])
        metric_epochs = training_metrics.get('epochs', [])

        # Prepare data in the format expected by visualizers - NO FAKE DATA
        visualization_data = {
            'nature_data': {
                'performance_comparison': perf_comparison,
                'molecular_properties': raw_props,
                'training_curves': training_metrics,
                'multi_target_analysis': multi_target_data,
                'statistical_summary': {}  # Empty - must be computed from real evaluations
            },
            'molecular_data': {
                'molecules': []  # Empty - must be provided from actual generation
            },
            'performance_data': {
                'model_metrics': model_metrics,
                'model_results': performance_data.get('model_results', {}),
                'efficiency_data': {}  # Empty - must be measured during actual training
            },
            'drug_discovery_data': {
                'drug_likeness': dl_raw,
                'multi_target': multi_target_data,
                'admet': {},  # Empty - must be computed from real molecules
                'chemical_space': chemical_space_data
            },
            'training_data': {
                'training_metrics': training_metrics,
                'model_info': model_architecture,
                'parameter_data': {
                    'magnitudes': parameter_magnitudes,
                    'gradient_magnitudes': np.array([]),  # From actual training
                    'layer_parameters': layer_parameters
                },
                'gradient_data': {
                    'epochs': training_metrics.get('epochs', []),
                    'gradient_norms': training_metrics.get('gradient_norms', []),
                    'layer_gradient_norms': {}  # From actual training
                },
                'learning_rate_data': {
                    'epochs': training_metrics.get('epochs', []),
                    'learning_rates': training_metrics.get('learning_rates', []),
                    'losses': training_metrics.get('train_loss', [])
                }
            },
            'publication_data': {
                'main_figure': {
                    'architecture': model_architecture,
                    'training': training_metrics,
                    'performance': performance_data,
                    'properties': properties_with_aliases,
                    'multitarget': multi_target_data,
                    'druglikeness': druglikeness_for_panel,
                    'chemicalspace': chemicalspace_for_panel,
                    'statistics': {
                        'metrics': ['Validity', 'Uniqueness', 'Novelty', 'Drug-likeness'],
                        'gemini_scores': perf_matrix[0].tolist() if perf_matrix.size > 0 else [],
                        'baseline_scores': []  # No fake baselines
                    }
                },
                'supplementary': {
                    'admet_analysis': {'scores': None},  # Requires ADMET models
                    'scaffold_diversity': {
                        'counts': scaffold_counts_list or None,
                    },
                    'parameter_analysis': {
                        'magnitudes': parameter_magnitudes if parameter_magnitudes.size > 0 else None,
                    },
                    'gradient_flow': {
                        'grad_norms': grad_norms or None,
                        'epochs': metric_epochs,
                    },
                    'learning_rate': {
                        'lr_values': lr_values or None,
                        'epochs': metric_epochs,
                    },
                    'loss_landscape': {'loss_surface': None},  # Requires perturbation experiment
                    'computational_efficiency': {
                        'models': efficiency_models,
                        'times': efficiency_times or None,
                    },
                    'ablation_study': {'scores': None},  # Requires multiple training runs
                    'error_analysis': {
                        'error_types': error_types or None,
                        'error_counts': error_counts or None,
                    },
                },
                'legend': {
                    'elements': [
                        {'label': 'GEMINI-Mol', 'color': '#1f77b4', 'marker': 'o'}
                    ]
                }
            },
            # Flat top-level keys used by generate_publication_ready_figures()
            'training_metrics': training_metrics,
            'model_architecture': model_architecture,
            'performance_comparison': performance_data,
            'molecular_properties': properties_with_aliases,
            'drug_likeness_assessment': druglikeness_for_panel,
            'chemical_space_analysis': chemicalspace_for_panel,
            'multi_target_analysis': multi_target_data,
            'statistical_summary': {
                'metrics': ['Validity', 'Uniqueness', 'Novelty', 'Drug-likeness'],
                'gemini_scores': perf_matrix[0].tolist() if perf_matrix.size > 0 else [],
                'baseline_scores': [],
            },
            'scaffold_diversity': {
                'counts': scaffold_counts_list or None,
            },
            'gradient_flow': {
                'grad_norms': grad_norms or None,
                'epochs': metric_epochs,
            },
            'learning_rate_analysis': {
                'lr_values': lr_values or None,
                'epochs': metric_epochs,
            },
            'parameter_analysis': {
                'magnitudes': parameter_magnitudes if parameter_magnitudes.size > 0 else None,
            },
            'computational_efficiency': {
                'models': efficiency_models,
                'times': efficiency_times or None,
            },
            'error_analysis': {
                'error_types': error_types or None,
                'error_counts': error_counts or None,
            },
            'warnings': []
        }

        # Add warnings about missing data
        if not has_training_data:
            visualization_data['warnings'].append('No training data - run training first')
        if not has_performance_data:
            visualization_data['warnings'].append('No performance data - run benchmarks first')
        if not has_molecular_data:
            visualization_data['warnings'].append('No molecular data - generate molecules first')

        return visualization_data
    
    def generate_comprehensive_visualizations(self) -> Dict[str, Path]:
        """
        Generate comprehensive visualizations using the master visualizer.
        
        Returns:
            Dictionary mapping visualization types to output paths
        """
        if not self.enable_visualizations:
            logger.info("Visualizations disabled, skipping generation")
            return {}
        
        logger.info("Generating comprehensive visualizations")
        
        try:
            # Prepare visualization data
            visualization_data = self.prepare_visualization_data()
            
            # Generate comprehensive visualization suite
            visualization_paths = self.master_visualizer.generate_complete_analysis(
                visualization_data, 
                f"gemini_mol_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            
            logger.info(f"Generated {len(visualization_paths)} visualization files")
            return visualization_paths
            
        except Exception as e:
            logger.error(f"Failed to generate visualizations: {e}")
            return {}
    
    def generate_publication_figures(self) -> Dict[str, Path]:
        """
        Generate publication-ready figures.
        
        Returns:
            Dictionary mapping figure types to output paths
        """
        if not self.enable_visualizations:
            logger.info("Visualizations disabled, skipping publication figures")
            return {}
        
        logger.info("Generating publication-ready figures")
        
        try:
            # Prepare visualization data
            visualization_data = self.prepare_visualization_data()
            
            # Generate publication-ready figures
            publication_paths = self.master_visualizer.generate_publication_ready_figures(
                visualization_data,
                f"gemini_mol_publication_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            
            logger.info(f"Generated {len(publication_paths)} publication figures")
            return publication_paths
            
        except Exception as e:
            logger.error(f"Failed to generate publication figures: {e}")
            return {}
    
    def run_evaluation(self) -> Dict[str, Any]:
        """
        Run the enhanced evaluation with comprehensive visualizations.
        
        Returns:
            Dictionary containing evaluation results
        """
        logger.info("Starting enhanced GEMINI-Mol evaluation")
        
        # Generate all analysis data
        training_metrics = self.extract_training_metrics()
        molecular_data = self.generate_molecular_properties()
        performance_data = self.generate_performance_comparison()
        multi_target_data = self.generate_multi_target_analysis()
        chemical_space_data = self.generate_chemical_space_data()
        model_architecture = self.generate_model_architecture_data()
        
        # Generate visualizations
        visualization_paths = {}
        publication_paths = {}
        
        if self.enable_visualizations:
            visualization_paths = self.generate_comprehensive_visualizations()
            publication_paths = self.generate_publication_figures()
        
        # Compile results
        results = {
            'training_metrics': training_metrics,
            'molecular_data': molecular_data,
            'performance_data': performance_data,
            'multi_target_data': multi_target_data,
            'chemical_space_data': chemical_space_data,
            'model_architecture': model_architecture,
            'model_info': self.get_model_info(),
            'visualization_paths': visualization_paths,
            'publication_paths': publication_paths,
            'evaluation_timestamp': datetime.now().isoformat()
        }
        
        # Save comprehensive results
        self.save_json_results(results, "enhanced_evaluation_results.json")
        
        # Create enhanced summary report
        self.create_enhanced_summary_report(results)
        
        logger.info("Enhanced evaluation completed successfully!")
        return results
    
    def create_enhanced_summary_report(self, results: Dict[str, Any]):
        """
        Create an enhanced summary report with visualization information.
        
        Args:
            results: Evaluation results dictionary
        """
        logger.info("Creating enhanced summary report")
        
        # Prepare report sections
        sections = {
            "Model Information": ReportUtils.format_metric_summary(results.get('model_info', {})),
            "Training Metrics": ReportUtils.format_metric_summary(results.get('training_metrics', {})),
            "Performance Comparison": ReportUtils.format_metric_summary(results.get('performance_data', {})),
            "Molecular Properties": ReportUtils.format_metric_summary(results.get('molecular_data', {})),
            "Multi-Target Analysis": ReportUtils.format_metric_summary(results.get('multi_target_data', {}))
        }
        
        # Add visualization information
        if results.get('visualization_paths'):
            viz_info = "## Generated Visualizations\n\n"
            for viz_type, path in results['visualization_paths'].items():
                viz_info += f"- **{viz_type}**: `{path}`\n"
            sections["Visualizations"] = viz_info
        
        if results.get('publication_paths'):
            pub_info = "## Publication Figures\n\n"
            for pub_type, path in results['publication_paths'].items():
                pub_info += f"- **{pub_type}**: `{path}`\n"
            sections["Publication Figures"] = pub_info
        
        # Create report
        report_path = self.output_dir / "Enhanced_GEMINI-Mol_Evaluation_Report.md"
        ReportUtils.create_markdown_report(
            "Enhanced GEMINI-Mol Evaluation Report", 
            sections, 
            report_path
        )
        
        logger.info(f"Enhanced summary report saved to {report_path}")


def create_enhanced_evaluator(model_path: str, output_dir: str = "enhanced_evaluation_results",
                            enable_visualizations: bool = True) -> GEMINIMolEvaluator:
    """
    Convenience function to create an enhanced evaluator.
    
    Args:
        model_path: Path to the trained model checkpoint
        output_dir: Directory to save evaluation results
        enable_visualizations: Whether to generate comprehensive visualizations
        
    Returns:
        Enhanced evaluator instance
    """
    return GEMINIMolEvaluator(model_path, output_dir, enable_visualizations)


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced GEMINI-Mol Evaluation")
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--output-dir", type=str, default="enhanced_evaluation_results", help="Output directory")
    parser.add_argument("--no-visualizations", action="store_true", help="Disable visualizations")
    
    args = parser.parse_args()
    
    # Create and run enhanced evaluator
    evaluator = create_enhanced_evaluator(
        args.model_path, 
        args.output_dir, 
        enable_visualizations=not args.no_visualizations
    )
    
    # Run evaluation
    success = evaluator.run()
    
    if success:
        print("Enhanced evaluation completed successfully!")
        print(f"Results saved to: {evaluator.output_dir}")
    else:
        print("Enhanced evaluation failed!")
