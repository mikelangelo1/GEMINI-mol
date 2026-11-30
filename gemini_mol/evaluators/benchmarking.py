"""
Benchmarking and Ablation Study Framework for GEMINI-Mol

This module provides comprehensive benchmarking against baseline methods and
ablation studies to analyze model components.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import logging
from datetime import datetime
import json

logger = logging.getLogger(__name__)


class ModelType(Enum):
    """Model types for benchmarking."""
    GEMINI_MOL_FULL = "GEMINI-Mol (Full)"
    GEMINI_MOL_SE3_ONLY = "GEMINI-Mol (SE3 Only)"
    GEMINI_MOL_UNIFIED_ONLY = "GEMINI-Mol (Unified Only)"
    GEMINI_MOL_NO_FUSION = "GEMINI-Mol (No Fusion)"
    GEMINI_MOL_NO_GEOMETRIC = "GEMINI-Mol (No Geometric Features)"
    DIFFBP = "DiffBP"
    DIFFSBDD = "DiffSBDD"
    POCKET2MOL = "Pocket2Mol"
    GRAPHBP = "GraphBP"
    LIGATOM = "LigAtom"


@dataclass
class BenchmarkMetrics:
    """Standard metrics for molecular generation benchmarking."""

    # Chemical validity
    validity: float = 0.0  # % of valid molecules
    uniqueness: float = 0.0  # % of unique molecules
    novelty: float = 0.0  # % of novel molecules

    # Molecular properties
    qed_score: float = 0.0  # Quantitative Estimate of Drug-likeness
    sa_score: float = 0.0  # Synthetic Accessibility Score
    logp_mean: float = 0.0  # Lipophilicity
    molecular_weight_mean: float = 0.0

    # Drug-likeness
    lipinski_compliance: float = 0.0  # % passing Lipinski's Rule of Five
    veber_compliance: float = 0.0  # % passing Veber's rules

    # Diversity
    internal_diversity: float = 0.0  # Tanimoto diversity within generated set
    scaffold_diversity: float = 0.0  # Scaffold diversity

    # Binding metrics (if available)
    vina_score_mean: Optional[float] = None  # Docking score
    binding_affinity_mean: Optional[float] = None

    # 3D geometry quality
    strain_energy_mean: Optional[float] = None
    rmsd_to_reference: Optional[float] = None

    # Computational efficiency
    generation_time_per_molecule: float = 0.0  # seconds
    gpu_memory_usage: float = 0.0  # GB

    # Multi-target specific
    multi_target_success_rate: Optional[float] = None  # % with good binding to all targets
    selectivity_ratio: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class AblationConfig:
    """Configuration for ablation study experiments."""

    # Component toggles
    use_se3_branch: bool = True
    use_unified_branch: bool = True
    use_feature_fusion: bool = True
    use_geometric_features: bool = True
    use_uncertainty: bool = True
    use_consistency_loss: bool = True

    # Architecture parameters
    num_layers: int = 6
    hidden_size: int = 256
    num_heads: int = 8
    dropout: float = 0.1

    # Training parameters
    learning_rate: float = 1e-4
    batch_size: int = 32
    num_epochs: int = 100

    def get_name(self) -> str:
        """Get descriptive name for this configuration."""
        components = []
        if self.use_se3_branch and self.use_unified_branch:
            components.append("Combined")
        elif self.use_se3_branch:
            components.append("SE3Only")
        elif self.use_unified_branch:
            components.append("UnifiedOnly")

        if not self.use_feature_fusion:
            components.append("NoFusion")
        if not self.use_geometric_features:
            components.append("NoGeometric")
        if not self.use_uncertainty:
            components.append("NoUncertainty")

        return "_".join(components) if components else "Full"


class BenchmarkingFramework:
    """
    Comprehensive benchmarking framework for GEMINI-Mol.

    Compares against baseline methods and performs ablation studies.
    """

    def __init__(self, output_dir: str = "benchmarking_results"):
        """Initialize benchmarking framework."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.results = {}
        self.baseline_results = {}
        self.ablation_results = {}

        logger.info(f"Benchmarking framework initialized. Output: {self.output_dir}")

    def get_baseline_configs(self) -> Dict[str, Dict]:
        """Get configurations for baseline models."""
        return {
            ModelType.DIFFBP.value: {
                'paper': 'DiffBP: Generative Diffusion of 3D Molecules for Target Protein Binding',
                'year': 2023,
                'method': 'Diffusion-based',
                'se3_equivariant': True,
                'reference_metrics': {
                    'validity': 0.953,  # From paper
                    'uniqueness': 0.998,
                    'novelty': 0.997,
                    'qed_score': 0.58,
                    'vina_score_mean': -7.5
                }
            },
            ModelType.DIFFSBDD.value: {
                'paper': 'DiffSBDD: Structure-based Drug Design with Equivariant Diffusion Models',
                'year': 2022,
                'method': 'Diffusion-based',
                'se3_equivariant': True,
                'reference_metrics': {
                    'validity': 0.84,
                    'uniqueness': 0.99,
                    'vina_score_mean': -6.7
                }
            },
            ModelType.POCKET2MOL.value: {
                'paper': 'Pocket2Mol: Efficient Molecular Sampling Based on 3D Protein Pockets',
                'year': 2022,
                'method': 'Auto-regressive',
                'se3_equivariant': False,
                'reference_metrics': {
                    'validity': 0.844,
                    'uniqueness': 0.995,
                    'novelty': 1.0,
                    'qed_score': 0.53,
                    'vina_score_mean': -6.2
                }
            },
            ModelType.GRAPHBP.value: {
                'paper': 'GraphBP: Molecular Generative Model via Retrosynthetically Prepared Chemical Building Block Assembly',
                'year': 2023,
                'method': 'Graph-based',
                'se3_equivariant': False,
                'reference_metrics': {
                    'validity': 0.97,
                    'uniqueness': 0.96
                }
            },
            ModelType.LIGATOM.value: {
                'paper': 'LigAtom: Target-Aware Molecule Generation',
                'year': 2023,
                'method': 'Auto-regressive',
                'se3_equivariant': False,
                'reference_metrics': {
                    'validity': 0.93,
                    'qed_score': 0.51
                }
            }
        }

    def get_ablation_configs(self) -> List[AblationConfig]:
        """Get all ablation study configurations."""
        configs = []

        # 1. Full model (baseline)
        configs.append(AblationConfig(
            use_se3_branch=True,
            use_unified_branch=True,
            use_feature_fusion=True,
            use_geometric_features=True,
            use_uncertainty=True,
            use_consistency_loss=True
        ))

        # 2. SE3 branch only
        configs.append(AblationConfig(
            use_se3_branch=True,
            use_unified_branch=False,
            use_feature_fusion=False,
            use_geometric_features=True,
            use_uncertainty=True,
            use_consistency_loss=False
        ))

        # 3. Unified branch only
        configs.append(AblationConfig(
            use_se3_branch=False,
            use_unified_branch=True,
            use_feature_fusion=False,
            use_geometric_features=True,
            use_uncertainty=True,
            use_consistency_loss=False
        ))

        # 4. No feature fusion (simple concatenation)
        configs.append(AblationConfig(
            use_se3_branch=True,
            use_unified_branch=True,
            use_feature_fusion=False,
            use_geometric_features=True,
            use_uncertainty=True,
            use_consistency_loss=True
        ))

        # 5. No geometric features
        configs.append(AblationConfig(
            use_se3_branch=True,
            use_unified_branch=True,
            use_feature_fusion=True,
            use_geometric_features=False,
            use_uncertainty=True,
            use_consistency_loss=True
        ))

        # 6. No uncertainty estimation
        configs.append(AblationConfig(
            use_se3_branch=True,
            use_unified_branch=True,
            use_feature_fusion=True,
            use_geometric_features=True,
            use_uncertainty=False,
            use_consistency_loss=True
        ))

        # 7. No consistency loss
        configs.append(AblationConfig(
            use_se3_branch=True,
            use_unified_branch=True,
            use_feature_fusion=True,
            use_geometric_features=True,
            use_uncertainty=True,
            use_consistency_loss=False
        ))

        return configs

    def compute_metrics_from_molecules(self, molecules: List, reference_molecules: Optional[List] = None) -> BenchmarkMetrics:
        """
        Compute comprehensive metrics from generated molecules.

        Args:
            molecules: Generated molecules (RDKit Mol objects or SMILES)
            reference_molecules: Reference molecules for novelty calculation

        Returns:
            BenchmarkMetrics object
        """
        metrics = BenchmarkMetrics()

        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors, QED, AllChem, DataStructs
            from rdkit.Chem.Scaffolds import MurckoScaffold
        except ImportError:
            logger.warning("RDKit not available - returning empty metrics")
            return metrics

        # Convert SMILES to Mol if needed
        if molecules and isinstance(molecules[0], str):
            molecules = [Chem.MolFromSmiles(smi) for smi in molecules]

        # Filter out None molecules
        valid_mols = [mol for mol in molecules if mol is not None]

        if not valid_mols:
            logger.warning("No valid molecules to compute metrics")
            return metrics

        # Validity
        metrics.validity = len(valid_mols) / len(molecules) if molecules else 0.0

        # Uniqueness
        unique_smiles = set(Chem.MolToSmiles(mol) for mol in valid_mols)
        metrics.uniqueness = len(unique_smiles) / len(valid_mols) if valid_mols else 0.0

        # Molecular properties
        qed_scores = [QED.qed(mol) for mol in valid_mols]
        metrics.qed_score = float(np.mean(qed_scores))

        logp_values = [Descriptors.MolLogP(mol) for mol in valid_mols]
        metrics.logp_mean = float(np.mean(logp_values))

        mw_values = [Descriptors.MolWt(mol) for mol in valid_mols]
        metrics.molecular_weight_mean = float(np.mean(mw_values))

        # SA Score (if available)
        try:
            from rdkit.Chem import RDConfig
            import sys
            sys.path.append(f"{RDConfig.RDContribDir}/SA_Score")
            import sascorer
            sa_scores = [sascorer.calculateScore(mol) for mol in valid_mols]
            metrics.sa_score = float(np.mean(sa_scores))
        except:
            logger.debug("SA Score calculation not available")

        # Drug-likeness
        lipinski_pass = sum(1 for mol in valid_mols if self._check_lipinski(mol))
        metrics.lipinski_compliance = lipinski_pass / len(valid_mols) if valid_mols else 0.0

        veber_pass = sum(1 for mol in valid_mols if self._check_veber(mol))
        metrics.veber_compliance = veber_pass / len(valid_mols) if valid_mols else 0.0

        # Internal diversity
        fps = [AllChem.GetMorganFingerprintAsBitVect(mol, 2) for mol in valid_mols]
        if len(fps) > 1:
            similarities = []
            for i in range(len(fps)):
                for j in range(i + 1, len(fps)):
                    sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                    similarities.append(sim)
            metrics.internal_diversity = 1.0 - float(np.mean(similarities))

        # Scaffold diversity
        scaffolds = set()
        for mol in valid_mols:
            try:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
                scaffolds.add(scaffold)
            except:
                pass
        metrics.scaffold_diversity = len(scaffolds) / len(valid_mols) if valid_mols else 0.0

        # Novelty (if reference molecules provided)
        if reference_molecules:
            if isinstance(reference_molecules[0], str):
                reference_molecules = [Chem.MolFromSmiles(smi) for smi in reference_molecules]
            ref_mols = [mol for mol in reference_molecules if mol is not None]

            if ref_mols:
                ref_fps = [AllChem.GetMorganFingerprintAsBitVect(mol, 2) for mol in ref_mols]
                novel_count = 0
                for mol in valid_mols:
                    mol_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2)
                    max_sim = max(DataStructs.TanimotoSimilarity(mol_fp, ref_fp) for ref_fp in ref_fps)
                    if max_sim < 0.4:  # Threshold for novelty
                        novel_count += 1
                metrics.novelty = novel_count / len(valid_mols) if valid_mols else 0.0

        return metrics

    def _check_lipinski(self, mol) -> bool:
        """Check Lipinski's Rule of Five."""
        from rdkit.Chem import Descriptors, Lipinski

        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)

        return mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10

    def _check_veber(self, mol) -> bool:
        """Check Veber's rules."""
        from rdkit.Chem import Descriptors

        tpsa = Descriptors.TPSA(mol)
        rotatable = Descriptors.NumRotatableBonds(mol)

        return tpsa <= 140 and rotatable <= 10

    def run_ablation_study(self,
                          train_func: callable,
                          eval_func: callable,
                          dataset_path: str,
                          configs: Optional[List[AblationConfig]] = None) -> pd.DataFrame:
        """
        Run comprehensive ablation study.

        Args:
            train_func: Function to train model given config
            eval_func: Function to evaluate model
            dataset_path: Path to dataset
            configs: List of ablation configurations (uses default if None)

        Returns:
            DataFrame with ablation results
        """
        if configs is None:
            configs = self.get_ablation_configs()

        results = []

        for i, config in enumerate(configs):
            config_name = config.get_name()
            logger.info(f"Running ablation {i+1}/{len(configs)}: {config_name}")

            try:
                # Train model with this configuration
                model = train_func(config, dataset_path)

                # Evaluate
                eval_results = eval_func(model)

                # Compute metrics
                if 'generated_molecules' in eval_results:
                    metrics = self.compute_metrics_from_molecules(
                        eval_results['generated_molecules'],
                        eval_results.get('reference_molecules')
                    )

                    result_dict = {
                        'config_name': config_name,
                        **config.__dict__,
                        **metrics.to_dict()
                    }
                    results.append(result_dict)
                    self.ablation_results[config_name] = result_dict

            except Exception as e:
                logger.error(f"Ablation experiment {config_name} failed: {e}")
                continue

        # Create DataFrame
        df = pd.DataFrame(results)

        # Save results
        output_file = self.output_dir / f"ablation_study_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"Ablation results saved to {output_file}")

        return df

    def compare_with_baselines(self,
                               gemini_mol_metrics: BenchmarkMetrics,
                               use_reference_values: bool = True) -> pd.DataFrame:
        """
        Compare GEMINI-Mol with baseline methods.

        Args:
            gemini_mol_metrics: Metrics from GEMINI-Mol
            use_reference_values: Use published reference values for baselines

        Returns:
            Comparison DataFrame
        """
        baselines = self.get_baseline_configs()

        comparison_data = []

        # Add GEMINI-Mol results
        comparison_data.append({
            'Model': ModelType.GEMINI_MOL_FULL.value,
            'Year': 2025,
            'Method': 'Dual-branch (SE3 + Unified)',
            'SE3-Equivariant': True,
            **gemini_mol_metrics.to_dict()
        })

        # Add baseline results
        if use_reference_values:
            for model_name, config in baselines.items():
                row = {
                    'Model': model_name,
                    'Year': config['year'],
                    'Method': config['method'],
                    'SE3-Equivariant': config['se3_equivariant'],
                    **config['reference_metrics']
                }
                comparison_data.append(row)

        df = pd.DataFrame(comparison_data)

        # Save comparison
        output_file = self.output_dir / f"baseline_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(output_file, index=False)
        logger.info(f"Baseline comparison saved to {output_file}")

        return df

    def generate_comparison_table(self, df: pd.DataFrame, output_format: str = 'latex') -> str:
        """
        Generate publication-ready comparison table.

        Args:
            df: Comparison DataFrame
            output_format: 'latex', 'markdown', or 'html'

        Returns:
            Formatted table string
        """
        # Select key metrics for publication
        key_metrics = ['Model', 'Year', 'validity', 'uniqueness', 'novelty',
                      'qed_score', 'lipinski_compliance', 'vina_score_mean']

        table_df = df[key_metrics].copy()

        # Format numbers
        for col in ['validity', 'uniqueness', 'novelty', 'qed_score', 'lipinski_compliance']:
            if col in table_df.columns:
                table_df[col] = table_df[col].apply(lambda x: f"{x:.3f}" if pd.notna(x) else "-")

        if 'vina_score_mean' in table_df.columns:
            table_df['vina_score_mean'] = table_df['vina_score_mean'].apply(lambda x: f"{x:.2f}" if pd.notna(x) else "-")

        # Rename columns for publication
        table_df.columns = ['Model', 'Year', 'Valid (%)', 'Unique (%)', 'Novel (%)',
                           'QED', 'Lipinski (%)', 'Vina Score']

        if output_format == 'latex':
            return table_df.to_latex(index=False, escape=False)
        elif output_format == 'markdown':
            return table_df.to_markdown(index=False)
        elif output_format == 'html':
            return table_df.to_html(index=False)
        else:
            return str(table_df)

    def save_results(self, results: Dict, filename: str = "benchmarking_results.json"):
        """Save all benchmarking results to JSON."""
        output_file = self.output_dir / filename
        with open(output_file, 'w') as f:
            # Convert numpy types to native Python
            serializable_results = self._make_serializable(results)
            json.dump(serializable_results, f, indent=2)

        logger.info(f"Results saved to {output_file}")

    def _make_serializable(self, obj):
        """Convert numpy types to native Python for JSON serialization."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        else:
            return obj


def create_benchmarking_report(benchmark_framework: BenchmarkingFramework,
                               gemini_mol_metrics: BenchmarkMetrics,
                               ablation_df: Optional[pd.DataFrame] = None) -> str:
    """
    Create comprehensive benchmarking report for publication.

    Args:
        benchmark_framework: Benchmarking framework instance
        gemini_mol_metrics: GEMINI-Mol metrics
        ablation_df: Ablation study results

    Returns:
        Formatted report string
    """
    report = []
    report.append("=" * 80)
    report.append("GEMINI-Mol Benchmarking Report")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("=" * 80)
    report.append("")

    # GEMINI-Mol Results
    report.append("## GEMINI-Mol Performance")
    report.append("-" * 80)
    report.append(f"Validity:            {gemini_mol_metrics.validity:.3f}")
    report.append(f"Uniqueness:          {gemini_mol_metrics.uniqueness:.3f}")
    report.append(f"Novelty:             {gemini_mol_metrics.novelty:.3f}")
    report.append(f"QED Score:           {gemini_mol_metrics.qed_score:.3f}")
    report.append(f"SA Score:            {gemini_mol_metrics.sa_score:.3f}")
    report.append(f"Lipinski Compliance: {gemini_mol_metrics.lipinski_compliance:.3f}")
    report.append(f"Internal Diversity:  {gemini_mol_metrics.internal_diversity:.3f}")
    report.append("")

    # Baseline Comparison
    report.append("## Baseline Comparison")
    report.append("-" * 80)
    comparison_df = benchmark_framework.compare_with_baselines(gemini_mol_metrics)
    report.append(str(comparison_df))
    report.append("")

    # Ablation Study
    if ablation_df is not None:
        report.append("## Ablation Study Results")
        report.append("-" * 80)
        report.append(str(ablation_df))
        report.append("")

    report.append("=" * 80)

    return "\n".join(report)