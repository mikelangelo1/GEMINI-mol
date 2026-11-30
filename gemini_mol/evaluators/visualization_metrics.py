"""
Visualization Metrics Collection for GEMINI-Mol

This module collects all metrics needed for comprehensive visualization during
training, sampling, and evaluation. It integrates with the visualization module
to ensure all required data is computed and formatted correctly.

Usage:
    metrics_collector = VisualizationMetricsCollector()

    # During generation
    metrics = metrics_collector.collect_generation_metrics(
        generated_mols=mols,
        reference_mols=training_mols,
        uncertainties=uncertainties,
        objectives=objectives,
        ...
    )

    # Use with visualizers
    from gemini_mol.visualization import MasterVisualizer
    visualizer = MasterVisualizer("output")
    visualizer.generate_comprehensive_research_analysis(metrics)
"""

import logging
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED, Crippen, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from pathlib import Path
import torch

logger = logging.getLogger(__name__)


class VisualizationMetricsCollector:
    """
    Collects all metrics needed for GEMINI-Mol visualizations.

    This class integrates with the visualization module to ensure all required
    data is computed during training/sampling/evaluation.
    """

    def __init__(self, collect_embeddings: bool = True):
        """
        Initialize metrics collector.

        Args:
            collect_embeddings: Whether to collect molecular embeddings (for PCA)
        """
        self.collect_embeddings = collect_embeddings
        logger.info("Visualization metrics collector initialized")

    def collect_comprehensive_metrics(self,
                                     generated_mols: List[Chem.Mol],
                                     reference_mols: Optional[List[Chem.Mol]] = None,
                                     baseline_methods: Optional[Dict[str, List[Chem.Mol]]] = None,
                                     uncertainties: Optional[Dict[str, np.ndarray]] = None,
                                     objectives: Optional[Dict[str, np.ndarray]] = None,
                                     selectivity_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Collect all metrics needed for comprehensive visualization.

        Args:
            generated_mols: Generated molecules
            reference_mols: Reference (training) molecules
            baseline_methods: Dict mapping method names to their generated molecules
            uncertainties: Dict with 'epistemic', 'aleatoric', 'total', 'accepted' keys
            objectives: Dict with objective values (e.g., 'vina_score', 'qed', 'sa')
            selectivity_data: Dict with selectivity information

        Returns:
            Dictionary formatted for MasterVisualizer.generate_comprehensive_research_analysis()
        """
        logger.info("Collecting comprehensive metrics for visualization...")

        metrics = {}

        # 1. Distribution Learning Metrics
        if reference_mols is not None:
            logger.info("  Computing distribution learning metrics...")
            metrics['distribution_learning'] = self._collect_distribution_metrics(
                generated_mols, reference_mols, baseline_methods
            )

        # 2. Multi-Objective Metrics
        if objectives is not None:
            logger.info("  Computing multi-objective metrics...")
            metrics['multi_objective'] = self._collect_pareto_metrics(
                generated_mols, objectives
            )

        # 3. Selectivity Metrics
        if selectivity_data is not None:
            logger.info("  Computing selectivity metrics...")
            metrics['selectivity'] = self._collect_selectivity_metrics(
                generated_mols, selectivity_data
            )

        # 4. Uncertainty Metrics
        if uncertainties is not None:
            logger.info("  Computing uncertainty metrics...")
            metrics['uncertainty'] = self._collect_uncertainty_metrics(
                generated_mols, uncertainties, objectives
            )

        logger.info(f"Collected {len(metrics)} metric categories")
        return metrics

    def _collect_distribution_metrics(self,
                                      generated_mols: List[Chem.Mol],
                                      reference_mols: List[Chem.Mol],
                                      baseline_methods: Optional[Dict[str, List[Chem.Mol]]] = None) -> Dict[str, Any]:
        """Collect distribution learning metrics."""

        dist_metrics = {}

        # Bond distances
        logger.info("    Extracting bond distances...")
        dist_metrics['bond_distances'] = {
            'C-C': {
                'samples': self._extract_bond_distances(generated_mols, 'C', 'C', single=True),
                'reference': self._extract_bond_distances(reference_mols, 'C', 'C', single=True)
            },
            'C=C': {
                'samples': self._extract_bond_distances(generated_mols, 'C', 'C', double=True),
                'reference': self._extract_bond_distances(reference_mols, 'C', 'C', double=True)
            },
            'C-N': {
                'samples': self._extract_bond_distances(generated_mols, 'C', 'N', single=True),
                'reference': self._extract_bond_distances(reference_mols, 'C', 'N', single=True)
            }
        }

        # Add baseline methods if provided
        if baseline_methods:
            for bond_type in dist_metrics['bond_distances'].keys():
                atom1, bond_str, atom2 = bond_type.replace('=', '-').split('-')[:3]
                is_double = '=' in bond_type

                dist_metrics['bond_distances'][bond_type]['baseline_methods'] = {
                    method_name: self._extract_bond_distances(
                        method_mols, atom1, atom2,
                        single=not is_double, double=is_double
                    )
                    for method_name, method_mols in baseline_methods.items()
                }

        # Molecular properties
        logger.info("    Computing molecular properties...")
        gen_props = self._compute_molecular_properties(generated_mols)
        ref_props = self._compute_molecular_properties(reference_mols)

        dist_metrics['molecular_properties'] = {}
        for prop_name in ['QED', 'SA', 'logP', 'MW']:
            dist_metrics['molecular_properties'][prop_name] = {
                'samples': gen_props[prop_name],
                'reference': ref_props[prop_name]
            }

            if baseline_methods:
                baseline_props = {
                    method_name: self._compute_molecular_properties(method_mols)[prop_name]
                    for method_name, method_mols in baseline_methods.items()
                }
                dist_metrics['molecular_properties'][prop_name]['baseline_methods'] = baseline_props

        # Molecular embeddings (for PCA/FCD)
        if self.collect_embeddings:
            logger.info("    Computing molecular embeddings...")
            dist_metrics['embeddings'] = {
                'samples': self._compute_embeddings(generated_mols),
                'reference': self._compute_embeddings(reference_mols)
            }

            if baseline_methods:
                dist_metrics['embeddings']['baseline_methods'] = {
                    method_name: self._compute_embeddings(method_mols)
                    for method_name, method_mols in baseline_methods.items()
                }

        # Metrics for distribution table
        dist_metrics['metrics'] = {
            'samples': gen_props,
            'reference': ref_props
        }

        if baseline_methods:
            dist_metrics['metrics']['baseline_methods'] = {
                method_name: self._compute_molecular_properties(method_mols)
                for method_name, method_mols in baseline_methods.items()
            }

        return dist_metrics

    def _collect_pareto_metrics(self,
                                generated_mols: List[Chem.Mol],
                                objectives: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """Collect multi-objective Pareto metrics."""

        pareto_metrics = {}

        # Extract objective values
        # Assume objectives dict contains: 'vina_score', 'qed', 'sa', 'logp', etc.
        available_objectives = list(objectives.keys())

        logger.info(f"    Available objectives: {available_objectives}")

        # 2D objectives (e.g., Vina vs QED)
        if 'vina_score' in objectives and 'qed' in objectives:
            pareto_metrics['objectives_2d'] = {
                'values': np.column_stack([
                    objectives['vina_score'],
                    objectives['qed']
                ]),
                'names': ('Vina Score', 'QED'),
                'minimize': (True, False)  # Minimize Vina, maximize QED
            }

        # 3D objectives (e.g., Vina vs QED vs SA)
        if 'vina_score' in objectives and 'qed' in objectives and 'sa' in objectives:
            pareto_metrics['objectives_3d'] = {
                'values': np.column_stack([
                    objectives['vina_score'],
                    objectives['qed'],
                    objectives['sa']
                ]),
                'names': ('Vina Score', 'QED', 'SA'),
                'minimize': (True, False, False)  # Minimize Vina, maximize QED & SA
            }

        # All objectives for trade-off analysis
        if len(available_objectives) >= 2:
            objective_arrays = [objectives[name] for name in available_objectives]
            pareto_metrics['all_objectives'] = {
                'values': np.column_stack(objective_arrays),
                'names': [self._format_objective_name(name) for name in available_objectives]
            }

        return pareto_metrics

    def _collect_selectivity_metrics(self,
                                     generated_mols: List[Chem.Mol],
                                     selectivity_data: Dict[str, Any]) -> Dict[str, Any]:
        """Collect multi-target selectivity metrics."""

        select_metrics = {}

        # Selectivity ratios
        if 'primary_affinities' in selectivity_data and 'secondary_affinities' in selectivity_data:
            primary = np.array(selectivity_data['primary_affinities'])
            secondary = np.array(selectivity_data['secondary_affinities'])

            # Calculate selectivity ratios (Kd,2/Kd,1)
            # For binding affinities in kcal/mol, convert to Kd ratio
            selectivity_ratios = np.exp(primary - secondary)  # exp(ΔG_1 - ΔG_2) ≈ Kd_2/Kd_1

            select_metrics['selectivity_ratios'] = {
                'values': selectivity_ratios,
                'target': selectivity_data.get('target_selectivity', 10.0),
                'primary_target': selectivity_data.get('primary_target', 'Target 1'),
                'secondary_target': selectivity_data.get('secondary_target', 'Target 2')
            }

            # Temperature control
            if 'temperature_diffs' in selectivity_data:
                select_metrics['temperature_control'] = {
                    'temp_diffs': np.array(selectivity_data['temperature_diffs']),
                    'selectivity_ratios': selectivity_ratios,
                    'primary_target': selectivity_data.get('primary_target', 'Target 1'),
                    'secondary_target': selectivity_data.get('secondary_target', 'Target 2')
                }

            # Dual-target affinities
            select_metrics['dual_target_affinities'] = {
                'primary': primary,
                'secondary': secondary,
                'primary_target': selectivity_data.get('primary_target', 'Target 1'),
                'secondary_target': selectivity_data.get('secondary_target', 'Target 2'),
                'target_selectivity': selectivity_data.get('target_selectivity', 10.0)
            }

        # Success rates (if provided)
        if 'success_rates' in selectivity_data:
            select_metrics['success_rates'] = selectivity_data['success_rates']

        # Summary data
        if 'selectivity_ratios' in select_metrics:
            select_metrics['summary_data'] = {
                'GEMINI-Mol': {
                    'target_pair': f"{selectivity_data.get('primary_target', 'T1')}/{selectivity_data.get('secondary_target', 'T2')}",
                    'selectivity_ratios': selectivity_ratios,
                    'target_selectivity': selectivity_data.get('target_selectivity', 10.0),
                    'tolerance': 0.2
                }
            }

        return select_metrics

    def _collect_uncertainty_metrics(self,
                                     generated_mols: List[Chem.Mol],
                                     uncertainties: Dict[str, np.ndarray],
                                     objectives: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
        """Collect uncertainty quantification metrics."""

        unc_metrics = {}

        # Uncertainty decomposition
        if 'epistemic' in uncertainties and 'aleatoric' in uncertainties:
            accepted = uncertainties.get('accepted', np.ones(len(uncertainties['epistemic']), dtype=bool))

            unc_metrics['decomposition'] = {
                'epistemic': uncertainties['epistemic'],
                'aleatoric': uncertainties['aleatoric'],
                'labels': accepted.astype(int),
                'label_names': {0: 'Rejected', 1: 'Accepted'}
            }

            # Rejection sampling
            total_unc = uncertainties['epistemic'] + uncertainties['aleatoric']

            unc_metrics['rejection_sampling'] = {
                'accepted': total_unc[accepted],
                'rejected': total_unc[~accepted],
                'type': 'Total',
                'threshold': uncertainties.get('threshold', np.percentile(total_unc, 70))
            }

            # Uncertainty vs property correlations
            if objectives is not None:
                unc_metrics['property_correlations'] = {}

                for prop_name in ['qed', 'vina_score', 'sa']:
                    if prop_name in objectives:
                        unc_metrics['property_correlations'][prop_name.upper()] = {
                            'uncertainty': total_unc,
                            'property_values': objectives[prop_name],
                            'uncertainty_type': 'Total',
                            'accepted_mask': accepted
                        }

            # Rejection effectiveness (if improvement data available)
            if 'effectiveness_data' in uncertainties:
                unc_metrics['effectiveness'] = uncertainties['effectiveness_data']

            # Uncertainty evolution (if timestep data available)
            if 'evolution_data' in uncertainties:
                unc_metrics['evolution'] = uncertainties['evolution_data']

            # Calibration data
            if 'predicted_errors' in uncertainties:
                unc_metrics['calibration'] = {
                    'predicted': total_unc,
                    'actual': uncertainties['predicted_errors']
                }

            # Summary data
            unc_metrics['summary_data'] = {
                'GEMINI-Mol': {
                    'epistemic': uncertainties['epistemic'],
                    'aleatoric': uncertainties['aleatoric'],
                    'total': total_unc,
                    'accepted': accepted,
                    'property_improvement': uncertainties.get('property_improvement', 0.0)
                }
            }

        return unc_metrics

    def _extract_bond_distances(self,
                                mols: List[Chem.Mol],
                                atom1: str,
                                atom2: str,
                                single: bool = False,
                                double: bool = False) -> np.ndarray:
        """Extract bond distances of specific type."""
        distances = []

        for mol in mols:
            if mol is None:
                continue

            try:
                conf = mol.GetConformer()

                for bond in mol.GetBonds():
                    begin_atom = mol.GetAtomWithIdx(bond.GetBeginAtomIdx())
                    end_atom = mol.GetAtomWithIdx(bond.GetEndAtomIdx())

                    # Check atom types
                    if not ((begin_atom.GetSymbol() == atom1 and end_atom.GetSymbol() == atom2) or
                            (begin_atom.GetSymbol() == atom2 and end_atom.GetSymbol() == atom1)):
                        continue

                    # Check bond type
                    if single and bond.GetBondType() != Chem.BondType.SINGLE:
                        continue
                    if double and bond.GetBondType() != Chem.BondType.DOUBLE:
                        continue

                    # Calculate distance
                    pos1 = conf.GetAtomPosition(bond.GetBeginAtomIdx())
                    pos2 = conf.GetAtomPosition(bond.GetEndAtomIdx())
                    distance = np.sqrt((pos1.x - pos2.x)**2 + (pos1.y - pos2.y)**2 + (pos1.z - pos2.z)**2)
                    distances.append(distance)

            except Exception as e:
                logger.debug(f"Could not extract bond distances: {e}")
                continue

        return np.array(distances) if distances else np.array([])

    def _compute_molecular_properties(self, mols: List[Chem.Mol]) -> Dict[str, np.ndarray]:
        """Compute molecular properties."""
        properties = {
            'QED': [],
            'SA': [],
            'logP': [],
            'MW': []
        }

        for mol in mols:
            if mol is None:
                continue

            try:
                properties['QED'].append(QED.qed(mol))
                properties['SA'].append(self._calculate_sa_score(mol))
                properties['logP'].append(Crippen.MolLogP(mol))
                properties['MW'].append(Descriptors.ExactMolWt(mol))
            except Exception as e:
                logger.debug(f"Could not compute properties for molecule: {e}")
                continue

        return {k: np.array(v) for k, v in properties.items()}

    def _calculate_sa_score(self, mol: Chem.Mol) -> float:
        """Calculate synthetic accessibility score (1-10, lower is better)."""
        try:
            from rdkit.Chem import RDConfig
            import sys
            sys.path.append(str(Path(RDConfig.RDContribDir) / 'SA_Score'))
            import sascorer
            return sascorer.calculateScore(mol)
        except:
            # Fallback: use complexity as proxy
            return rdMolDescriptors.CalcNumRotatableBonds(mol) / 10.0 + 1.0

    def _compute_embeddings(self, mols: List[Chem.Mol], radius: int = 2, nBits: int = 512) -> np.ndarray:
        """Compute molecular embeddings (Morgan fingerprints)."""
        embeddings = []

        for mol in mols:
            if mol is None:
                continue

            try:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
                arr = np.zeros((nBits,), dtype=np.float32)
                Chem.DataStructs.ConvertToNumpyArray(fp, arr)
                embeddings.append(arr)
            except Exception as e:
                logger.debug(f"Could not compute embedding: {e}")
                continue

        return np.array(embeddings) if embeddings else np.zeros((0, nBits))

    def _format_objective_name(self, name: str) -> str:
        """Format objective name for display."""
        name_map = {
            'vina_score': 'Vina Score',
            'qed': 'QED',
            'sa': 'SA',
            'logp': 'logP',
            'mw': 'MW',
            'binding': 'Binding Affinity',
            'admet': 'ADMET Score'
        }
        return name_map.get(name.lower(), name.title())


# Convenience function
def collect_visualization_metrics(
    generated_mols: List[Chem.Mol],
    reference_mols: Optional[List[Chem.Mol]] = None,
    baseline_methods: Optional[Dict[str, List[Chem.Mol]]] = None,
    uncertainties: Optional[Dict[str, np.ndarray]] = None,
    objectives: Optional[Dict[str, np.ndarray]] = None,
    selectivity_data: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """
    Convenience function to collect visualization metrics.

    Args:
        generated_mols: Generated molecules
        reference_mols: Reference (training) molecules
        baseline_methods: Baseline method molecules
        uncertainties: Uncertainty data
        objectives: Objective values
        selectivity_data: Selectivity data

    Returns:
        Metrics formatted for visualization
    """
    collector = VisualizationMetricsCollector()
    return collector.collect_comprehensive_metrics(
        generated_mols=generated_mols,
        reference_mols=reference_mols,
        baseline_methods=baseline_methods,
        uncertainties=uncertainties,
        objectives=objectives,
        selectivity_data=selectivity_data
    )
