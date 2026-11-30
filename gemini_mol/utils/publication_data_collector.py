"""
PublicationDataCollector — Loads all data needed for publication-quality figures.

Collects training metrics, generation results (including uncertainty and
surrogate scores), and reference SMILES into a single PublicationData
container consumed by PublicationFigureGenerator.

Graceful degradation: missing files produce warnings, never errors.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PublicationData:
    """Container for all data needed by PublicationFigureGenerator."""

    # Figure 1: Training Convergence
    training_metrics: Optional[Dict[str, Any]] = None
    performance_logs: Optional[List[Dict[str, Any]]] = None

    # Figure 2: Uncertainty Calibration
    uncertainty_data: Optional[Dict[str, Any]] = None
    surrogate_predictions: Optional[Dict[str, Any]] = None
    ground_truth_properties: Optional[Dict[str, Any]] = None

    # Figure 3: Generation Quality
    generated_smiles: Optional[List[str]] = None
    reference_smiles: Optional[List[str]] = None
    generated_mols: Optional[List] = None  # RDKit Mol objects (computed lazily)

    # Figure 4: Multi-Objective & Rejection
    per_molecule_scores: Optional[Dict[str, Any]] = None
    rejection_effectiveness: Optional[Dict[str, Any]] = None

    # Figure 5: Drug-Likeness (computed from generated_smiles)
    molecular_properties: Optional[Dict[str, List[float]]] = None

    # Figure 6: Multi-Target (cross-docking data)
    selectivity_data: Optional[Dict[str, Any]] = None
    interaction_data: Optional[Dict[str, Any]] = None

    # Figure 7: Geometry Distributions
    geometry_metrics: Optional[Dict[str, Any]] = None  # per-condition geometry_metrics.json

    # Figure 8: Similarity & Table 2 Metrics
    table2_metrics: Optional[Dict[str, Any]] = None  # per-condition table2_metrics.json

    # Raw generation results (for any additional data)
    raw_generation_results: Optional[Dict[str, Any]] = None

    def has_training_data(self) -> bool:
        return self.training_metrics is not None

    def has_uncertainty_data(self) -> bool:
        return (self.uncertainty_data is not None and
                len(self.uncertainty_data.get('epistemic', [])) > 0)

    def has_surrogate_data(self) -> bool:
        return (self.surrogate_predictions is not None and
                len(self.surrogate_predictions.get('qed_predicted', [])) > 0)

    def has_generation_data(self) -> bool:
        return self.generated_smiles is not None and len(self.generated_smiles) > 0

    def has_reference_data(self) -> bool:
        return self.reference_smiles is not None and len(self.reference_smiles) > 0

    def has_multitarget_data(self) -> bool:
        return self.selectivity_data is not None

    def has_geometry_data(self) -> bool:
        return self.geometry_metrics is not None and len(self.geometry_metrics) > 0

    def has_table2_data(self) -> bool:
        return self.table2_metrics is not None and len(self.table2_metrics) > 0


class PublicationDataCollector:
    """
    Discovers and loads all data needed for publication figures.

    Sources:
        - training_dir: training_history.json, performance.jsonl
        - generation_results_path: generation_results.json (with uncertainty_data, surrogate_scores)
        - reference_smiles_path: text file with one SMILES per line
        - model_path: used to infer training_dir if not provided
        - results_dirs: dict of {label: path} for multi-condition comparison
          (cross-docking scores, geometry metrics, table2 metrics)
    """

    def __init__(
        self,
        training_dir: Optional[str] = None,
        generation_results_path: Optional[str] = None,
        reference_smiles_path: Optional[str] = None,
        model_path: Optional[str] = None,
        results_dirs: Optional[Dict[str, str]] = None,
    ):
        self._model_path = Path(model_path) if model_path else None

        # Infer training_dir from model_path parent if not given
        if training_dir:
            self._training_dir = Path(training_dir)
        elif self._model_path:
            self._training_dir = self._model_path.parent
        else:
            self._training_dir = None

        # Resolve generation results path
        if generation_results_path:
            self._generation_results_path = Path(generation_results_path)
        elif self._training_dir:
            candidates = [
                self._training_dir / "generation_results.json",
                self._training_dir / "molecules" / "generation_results.json",
            ]
            self._generation_results_path = next(
                (c for c in candidates if c.exists()), None
            )
        else:
            self._generation_results_path = None

        self._reference_smiles_path = (
            Path(reference_smiles_path) if reference_smiles_path else None
        )

        # Multi-condition results directories
        self._results_dirs = {k: Path(v) for k, v in (results_dirs or {}).items()}

        logger.info(
            f"PublicationDataCollector: training_dir={self._training_dir}, "
            f"generation={self._generation_results_path}, "
            f"reference={self._reference_smiles_path}, "
            f"results_dirs={list(self._results_dirs.keys()) if self._results_dirs else 'none'}"
        )

    def collect(self) -> PublicationData:
        """Load all available data. Never raises on missing data."""
        data = PublicationData()

        # Load training metrics (Figure 1)
        data.training_metrics = self._load_training_metrics()
        data.performance_logs = self._load_performance_logs()

        # Load generation results (Figures 2-5)
        gen_results = self._load_generation_results()
        if gen_results is not None:
            data.raw_generation_results = gen_results
            data.generated_smiles = self._extract_smiles(gen_results)
            data.uncertainty_data = self._extract_uncertainty(gen_results)
            data.per_molecule_scores = self._extract_surrogate_scores(gen_results)
            data.surrogate_predictions = self._build_surrogate_predictions(gen_results)
            data.rejection_effectiveness = self._extract_rejection_effectiveness(gen_results)

        # Compute ground truth properties from RDKit (for calibration figures)
        if data.generated_smiles:
            data.ground_truth_properties = self._compute_ground_truth(data.generated_smiles)
            data.molecular_properties = self._compute_molecular_properties(data.generated_smiles)
            data.generated_mols = self._smiles_to_mols(data.generated_smiles)

        # Load reference SMILES (Figure 3 comparisons)
        data.reference_smiles = self._load_reference_smiles()

        # Check for multi-target data (Figure 6) — from cross-docking results
        if gen_results is not None:
            data.selectivity_data = gen_results.get('selectivity_data')
            data.interaction_data = gen_results.get('interaction_data')

        # Load multi-condition data (Figures 6-8)
        if self._results_dirs:
            if data.selectivity_data is None:
                data.selectivity_data = self._load_cross_docking_data()
            data.geometry_metrics = self._load_geometry_metrics()
            data.table2_metrics = self._load_table2_metrics()

        self._log_summary(data)
        return data

    # Training Data (Figure 1)

    def _load_training_metrics(self) -> Optional[Dict[str, Any]]:
        if self._training_dir is None:
            logger.warning("No training directory — skipping training metrics")
            return None

        candidates = [
            self._training_dir / "logs" / "training_history.json",
            self._training_dir / "training_history.json",
            self._training_dir / "metrics_history.json",
        ]

        for path in candidates:
            if path.exists():
                try:
                    with open(path) as f:
                        raw = json.load(f)
                    logger.info(f"Loaded training metrics from {path}")
                    return self._normalize_training_metrics(raw)
                except Exception as e:
                    logger.warning(f"Failed to load {path}: {e}")

        logger.warning("No training metrics found")
        return None

    @staticmethod
    def _normalize_training_metrics(raw: Dict[str, Any]) -> Dict[str, Any]:
        train_loss = raw.get("train_loss", [])
        return {
            "epochs": list(range(1, len(train_loss) + 1)),
            "train_loss": train_loss,
            "val_loss": raw.get("val_loss", []),
            "learning_rates": raw.get("learning_rate", raw.get("lr", [])),
            "gradient_norms": raw.get("grad_norm", raw.get("gradient_norms", [])),
            "epoch_times": raw.get("epoch_times", []),
        }

    def _load_performance_logs(self) -> Optional[List[Dict[str, Any]]]:
        if self._training_dir is None:
            return None

        path = self._training_dir / "performance.jsonl"
        if not path.exists():
            logger.warning(f"No performance log at {path}")
            return None

        logs = []
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        logs.append(json.loads(line))
            logger.info(f"Loaded {len(logs)} performance log entries")
        except Exception as e:
            logger.warning(f"Failed to load performance log: {e}")
            return None

        return logs if logs else None

    # Generation Results (Figures 2-5)

    def _load_generation_results(self) -> Optional[Dict[str, Any]]:
        if self._generation_results_path is None:
            logger.warning("No generation results path")
            return None
        if not self._generation_results_path.exists():
            logger.warning(f"Generation results not found: {self._generation_results_path}")
            return None

        try:
            with open(self._generation_results_path) as f:
                data = json.load(f)
            logger.info(f"Loaded generation results from {self._generation_results_path}")
            return data
        except Exception as e:
            logger.warning(f"Failed to load generation results: {e}")
            return None

    @staticmethod
    def _extract_smiles(gen_results: Dict) -> Optional[List[str]]:
        molecules = gen_results.get("molecules", [])
        smiles = [m["smiles"] for m in molecules if "smiles" in m and m["smiles"] != "INVALID"]
        return smiles if smiles else None

    @staticmethod
    def _extract_uncertainty(gen_results: Dict) -> Optional[Dict[str, Any]]:
        unc = gen_results.get("uncertainty_data")
        if unc is None:
            return None

        # Convert lists back to numpy arrays
        result = {}
        for key in ['epistemic', 'aleatoric', 'total', 'accepted']:
            if key in unc and unc[key]:
                result[key] = np.array(unc[key])

        if not result:
            return None

        # Evolution data — handle both old format (values) and new format
        # (epistemic_mean, aleatoric_mean, total_mean)
        if 'evolution_data' in unc and unc['evolution_data'] is not None:
            evo = unc['evolution_data']
            timesteps = evo.get('timesteps', [])
            if timesteps:
                # New format from UncertaintyHandler.generation_data
                if 'total_mean' in evo:
                    total_mean = np.array(evo['total_mean'])
                    result['evolution_data'] = {
                        'timesteps': np.array(timesteps),
                        'values': total_mean,  # 1D array of means
                        'epistemic_mean': np.array(evo.get('epistemic_mean', [])),
                        'aleatoric_mean': np.array(evo.get('aleatoric_mean', [])),
                        'type': 'Total',
                    }
                # Old format (UncertaintyTracker style)
                elif 'values' in evo:
                    result['evolution_data'] = {
                        'timesteps': np.array(timesteps),
                        'values': np.array(evo['values']),
                        'type': evo.get('type', 'Total'),
                    }

        # Effectiveness data
        if 'effectiveness_data' in unc:
            result['effectiveness_data'] = unc['effectiveness_data']

        return result if result else None

    @staticmethod
    def _extract_surrogate_scores(gen_results: Dict) -> Optional[Dict[str, Any]]:
        """Extract per-molecule surrogate scores into parallel arrays."""
        scores_list = gen_results.get("surrogate_scores", [])
        if not scores_list:
            return None

        result = {
            'qed': [],
            'sa': [],
            'binding': [],
            'admet': {},
        }

        for scores in scores_list:
            result['qed'].append(scores.get('qed_predicted', np.nan))
            result['sa'].append(scores.get('sa_predicted', np.nan))
            result['binding'].append(scores.get('binding_affinity', np.nan))
            # Collect ADMET endpoints
            admet = scores.get('admet', {})
            for ep, val in admet.items():
                if ep not in result['admet']:
                    result['admet'][ep] = []
                result['admet'][ep].append(val)

        # Convert to numpy
        result['qed'] = np.array(result['qed'])
        result['sa'] = np.array(result['sa'])
        result['binding'] = np.array(result['binding'])
        for ep in result['admet']:
            result['admet'][ep] = np.array(result['admet'][ep])

        return result

    @staticmethod
    def _build_surrogate_predictions(gen_results: Dict) -> Optional[Dict[str, Any]]:
        """Build surrogate predictions dict for uncertainty calibration (Fig 2)."""
        scores_list = gen_results.get("surrogate_scores", [])
        if not scores_list:
            return None

        qed_predicted = [s.get('qed_predicted', np.nan) for s in scores_list]
        sa_predicted = [s.get('sa_predicted', np.nan) for s in scores_list]

        qed_arr = np.array(qed_predicted)
        if np.all(np.isnan(qed_arr)):
            return None

        return {
            'qed_predicted': qed_arr,
            'sa_predicted': np.array(sa_predicted),
        }

    @staticmethod
    def _extract_rejection_effectiveness(gen_results: Dict) -> Optional[Dict[str, Any]]:
        unc = gen_results.get("uncertainty_data")
        if not unc:
            return None
        return unc.get("effectiveness_data")

    # Ground Truth from RDKit

    @staticmethod
    def _compute_ground_truth(smiles_list: List[str]) -> Optional[Dict[str, Any]]:
        try:
            from rdkit import Chem
            from rdkit.Chem import QED
        except ImportError:
            logger.warning("RDKit not available")
            return None

        qed_values = []
        sa_values = []
        for s in smiles_list:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                try:
                    qed_values.append(QED.qed(mol))
                except Exception:
                    qed_values.append(np.nan)
                try:
                    from gemini_mol.utils.sascorer import compute_sa_score
                    sa_values.append(compute_sa_score(mol))
                except Exception:
                    sa_values.append(np.nan)
            else:
                qed_values.append(np.nan)
                sa_values.append(np.nan)

        return {
            'qed': np.array(qed_values),
            'sa': np.array(sa_values),
        }

    @staticmethod
    def _compute_molecular_properties(smiles_list: List[str]) -> Optional[Dict[str, List[float]]]:
        """Compute a full set of molecular properties from SMILES."""
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors, QED
        except ImportError:
            return None

        props = {
            'mw': [], 'logp': [], 'qed': [], 'tpsa': [],
            'hbd': [], 'hba': [], 'rotatable_bonds': [], 'num_atoms': [],
            'num_rings': [], 'ring_sizes': [],
        }

        for s in smiles_list:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                for k in props:
                    if k != 'ring_sizes':
                        props[k].append(np.nan)
                continue
            try:
                props['mw'].append(Descriptors.MolWt(mol))
                props['logp'].append(Descriptors.MolLogP(mol))
                props['qed'].append(QED.qed(mol))
                props['tpsa'].append(Descriptors.TPSA(mol))
                props['hbd'].append(Descriptors.NumHDonors(mol))
                props['hba'].append(Descriptors.NumHAcceptors(mol))
                props['rotatable_bonds'].append(Descriptors.NumRotatableBonds(mol))
                props['num_atoms'].append(mol.GetNumAtoms())
                ring_info = mol.GetRingInfo()
                ring_sizes = [len(r) for r in ring_info.AtomRings()]
                props['num_rings'].append(len(ring_sizes))
                props['ring_sizes'].extend(ring_sizes)
            except Exception:
                for k in props:
                    if k != 'ring_sizes':
                        props[k].append(np.nan)

        return props

    @staticmethod
    def _smiles_to_mols(smiles_list: List[str]) -> Optional[List]:
        try:
            from rdkit import Chem
        except ImportError:
            return None

        mols = []
        for s in smiles_list:
            mol = Chem.MolFromSmiles(s)
            mols.append(mol)
        return mols

    # Reference SMILES

    def _load_reference_smiles(self) -> Optional[List[str]]:
        if self._reference_smiles_path is None:
            return None
        if not self._reference_smiles_path.exists():
            logger.warning(f"Reference SMILES file not found: {self._reference_smiles_path}")
            return None

        try:
            smiles = []
            with open(self._reference_smiles_path) as f:
                for line in f:
                    s = line.strip()
                    if s and not s.startswith('#'):
                        smiles.append(s)
            logger.info(f"Loaded {len(smiles)} reference SMILES")
            return smiles if smiles else None
        except Exception as e:
            logger.warning(f"Failed to load reference SMILES: {e}")
            return None

    # Multi-Condition Data (Figures 6-8)

    def _load_cross_docking_data(self) -> Optional[Dict[str, Any]]:
        """Load cross-docking scores from all result dirs and build selectivity data."""
        all_docking = {}
        for label, rdir in self._results_dirs.items():
            path = rdir / "docking_scores.json"
            if path.exists():
                try:
                    with open(path) as f:
                        all_docking[label] = json.load(f)
                    logger.info(f"Loaded docking scores for '{label}' from {path}")
                except Exception as e:
                    logger.warning(f"Failed to load docking scores for '{label}': {e}")

        if not all_docking:
            return None

        # Extract target names from first available result
        first = next(iter(all_docking.values()))
        target_names = list(first.get('targets', {}).keys())
        if len(target_names) < 2:
            logger.warning("Need at least 2 targets for selectivity analysis")
            return None

        t1, t2 = target_names[0], target_names[1]

        # Build per-condition arrays
        result = {
            'target_names': [t1, t2],
            'conditions': {},
            'target_info': first.get('targets', {}),
        }

        for label, docking in all_docking.items():
            mols = docking.get('molecules', [])
            vina_t1 = [m.get(f'vina_{t1}') for m in mols]
            vina_t2 = [m.get(f'vina_{t2}') for m in mols]
            gnina_t1 = [m.get(f'gnina_aff_{t1}') for m in mols]
            gnina_t2 = [m.get(f'gnina_aff_{t2}') for m in mols]

            # Selectivity ratios (Vina)
            ratios = []
            for v1, v2 in zip(vina_t1, vina_t2):
                if v1 is not None and v2 is not None and v2 != 0:
                    ratios.append(v1 / v2)

            result['conditions'][label] = {
                'vina_t1': [v for v in vina_t1 if v is not None],
                'vina_t2': [v for v in vina_t2 if v is not None],
                'gnina_t1': [v for v in gnina_t1 if v is not None],
                'gnina_t2': [v for v in gnina_t2 if v is not None],
                'selectivity_ratios': ratios,
                'ddg_values': [
                    (v1 - v2) for v1, v2 in zip(vina_t1, vina_t2)
                    if v1 is not None and v2 is not None
                ],
                'n_molecules': len(mols),
            }

        return result

    def _load_geometry_metrics(self) -> Optional[Dict[str, Any]]:
        """Load geometry_metrics.json from all result dirs."""
        result = {}
        for label, rdir in self._results_dirs.items():
            path = rdir / "geometry_metrics.json"
            if path.exists():
                try:
                    with open(path) as f:
                        result[label] = json.load(f)
                    logger.info(f"Loaded geometry metrics for '{label}'")
                except Exception as e:
                    logger.warning(f"Failed to load geometry metrics for '{label}': {e}")
        return result if result else None

    def _load_table2_metrics(self) -> Optional[Dict[str, Any]]:
        """Load table2_metrics.json from all result dirs."""
        result = {}
        for label, rdir in self._results_dirs.items():
            path = rdir / "table2_metrics.json"
            if path.exists():
                try:
                    with open(path) as f:
                        result[label] = json.load(f)
                    logger.info(f"Loaded Table 2 metrics for '{label}'")
                except Exception as e:
                    logger.warning(f"Failed to load Table 2 metrics for '{label}': {e}")
        return result if result else None

    # Summary

    @staticmethod
    def _log_summary(data: PublicationData):
        parts = []
        if data.has_training_data():
            n = len(data.training_metrics.get('epochs', []))
            parts.append(f"training({n} epochs)")
        if data.has_generation_data():
            parts.append(f"generation({len(data.generated_smiles)} molecules)")
        if data.has_uncertainty_data():
            n = len(data.uncertainty_data.get('epistemic', []))
            parts.append(f"uncertainty({n} samples)")
        if data.has_surrogate_data():
            parts.append("surrogate predictions")
        if data.has_reference_data():
            parts.append(f"reference({len(data.reference_smiles)} SMILES)")
        if data.has_multitarget_data():
            parts.append("multi-target")
        if data.has_geometry_data():
            parts.append(f"geometry({len(data.geometry_metrics)} conditions)")
        if data.has_table2_data():
            parts.append(f"table2({len(data.table2_metrics)} conditions)")

        logger.info(f"Publication data collected: {', '.join(parts) if parts else 'none'}")
