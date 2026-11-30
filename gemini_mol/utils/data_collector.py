"""
DataCollector — Central data provider for evaluate/visualize CLIs.

Auto-discovers training metrics, performance logs, and generation results
from the training directory, then feeds them into GEMINIMolEvaluator's
existing setter methods.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class CollectedData:
    """Container for all data discovered by DataCollector."""

    training_metrics: Optional[Dict[str, Any]] = None
    performance_logs: Optional[List[Dict[str, Any]]] = None
    generated_smiles: Optional[List[str]] = None
    model_path: Optional[Path] = None
    scaffold_counts: Optional[Dict[str, int]] = None
    computational_efficiency: Optional[Dict[str, Any]] = None
    error_analysis: Optional[Dict[str, Any]] = None


class DataCollector:
    """
    Discovers and loads real data from training directories and generation
    results, then feeds it into a GEMINIMolEvaluator instance.

    Graceful degradation: missing files produce warnings, not errors.
    """

    def __init__(
        self,
        training_dir: Optional[str] = None,
        generation_results_path: Optional[str] = None,
        model_path: Optional[str] = None,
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
            # Search common locations
            candidates = [
                self._training_dir / "generation_results.json",
                self._training_dir / "molecules" / "generation_results.json",
            ]
            self._generation_results_path = next(
                (c for c in candidates if c.exists()), None
            )
        else:
            self._generation_results_path = None

        logger.info(
            f"DataCollector initialized: training_dir={self._training_dir}, "
            f"generation_results={self._generation_results_path}"
        )

    # Collect

    def collect(self) -> CollectedData:
        """Discover and load all available data. Never raises on missing data."""
        data = CollectedData(model_path=self._model_path)

        data.training_metrics = self._load_training_metrics()
        data.performance_logs = self._load_performance_logs()
        data.generated_smiles = self._load_generated_smiles()

        # Compute derived metrics
        if data.generated_smiles:
            data.scaffold_counts = self._compute_scaffold_diversity(data.generated_smiles)
            data.error_analysis = self._compute_error_analysis(data.generated_smiles)
        if data.performance_logs:
            data.computational_efficiency = self._compute_computational_efficiency(
                data.performance_logs
            )

        return data

    # Feed into evaluator

    def feed(self, evaluator: Any, data: Optional[CollectedData] = None) -> None:
        """
        Populate a GEMINIMolEvaluator with collected data.

        Args:
            evaluator: GEMINIMolEvaluator instance.
            data: Pre-collected data. If None, collect() is called automatically.
        """
        if data is None:
            data = self.collect()

        # 1. Training metrics — set directly (same format as load_training_history)
        if data.training_metrics:
            evaluator._training_metrics = data.training_metrics
            n_epochs = len(data.training_metrics.get("epochs", []))
            logger.info(f"Fed {n_epochs} epochs of training metrics into evaluator")

        # 2. Generated SMILES — triggers auto-compute of properties + chemical space
        if data.generated_smiles:
            evaluator.set_generated_smiles(data.generated_smiles)
            logger.info(
                f"Fed {len(data.generated_smiles)} generated SMILES into evaluator"
            )

        # 3. Performance data — compute validity/uniqueness from SMILES
        if data.generated_smiles:
            perf = self._compute_performance_from_smiles(data.generated_smiles)
            evaluator.set_performance_data(perf)
            logger.info("Fed computed performance data into evaluator")

        # 4. Derived metrics for supplementary panels
        if data.scaffold_counts is not None:
            evaluator._scaffold_counts = data.scaffold_counts
            logger.info(f"Fed {len(data.scaffold_counts)} scaffold types into evaluator")
        if data.computational_efficiency is not None:
            evaluator._computational_efficiency = data.computational_efficiency
            logger.info("Fed computational efficiency data into evaluator")
        if data.error_analysis is not None:
            evaluator._error_analysis = data.error_analysis
            logger.info("Fed error analysis data into evaluator")

    # Private loaders

    def _load_training_metrics(self) -> Optional[Dict[str, Any]]:
        """Load and normalize training metrics from JSON files."""
        if self._training_dir is None:
            logger.warning("No training directory — skipping training metrics")
            return None

        # Prefer logs/training_history.json, fallback to metrics_history.json
        candidates = [
            self._training_dir / "logs" / "training_history.json",
            self._training_dir / "training_history.json",
            self._training_dir / "metrics_history.json",
        ]

        raw = None
        for path in candidates:
            if path.exists():
                try:
                    with open(path) as f:
                        raw = json.load(f)
                    logger.info(f"Loaded training metrics from {path}")
                    break
                except Exception as e:
                    logger.warning(f"Failed to load {path}: {e}")

        if raw is None:
            logger.warning("No training metrics found in training directory")
            return None

        return self._normalize_training_metrics(raw)

    @staticmethod
    def _normalize_training_metrics(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize heterogeneous key names to evaluator format."""
        train_loss = raw.get("train_loss", [])

        # learning rate: raw may use "lr" or "learning_rate"
        learning_rates = raw.get("learning_rate", raw.get("lr", []))

        # gradient norms
        gradient_norms = raw.get("grad_norm", raw.get("gradient_norms", []))

        return {
            "epochs": list(range(1, len(train_loss) + 1)),
            "train_loss": train_loss,
            "val_loss": raw.get("val_loss", []),
            "learning_rates": learning_rates,
            "gradient_norms": gradient_norms,
            "epoch_times": raw.get("epoch_times", []),
        }

    def _load_performance_logs(self) -> Optional[List[Dict[str, Any]]]:
        """Load per-epoch GPU performance from performance.jsonl."""
        if self._training_dir is None:
            return None

        path = self._training_dir / "performance.jsonl"
        if not path.exists():
            logger.warning(f"No performance log found at {path}")
            return None

        logs: List[Dict[str, Any]] = []
        try:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        logs.append(json.loads(line))
            logger.info(f"Loaded {len(logs)} performance log entries from {path}")
        except Exception as e:
            logger.warning(f"Failed to load performance log: {e}")
            return None

        return logs if logs else None

    def _load_generated_smiles(self) -> Optional[List[str]]:
        """Extract SMILES from generation_results.json."""
        if self._generation_results_path is None or not self._generation_results_path.exists():
            logger.warning("No generation results file — skipping SMILES loading")
            return None

        try:
            with open(self._generation_results_path) as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"Failed to load generation results: {e}")
            return None

        molecules = data.get("molecules", [])
        smiles = [m["smiles"] for m in molecules if "smiles" in m]

        if not smiles:
            logger.warning("Generation results contain no SMILES")
            return None

        logger.info(
            f"Loaded {len(smiles)} SMILES from {self._generation_results_path}"
        )
        return smiles

    # Derived metrics

    @staticmethod
    def _compute_scaffold_diversity(smiles_list: List[str]) -> Optional[Dict[str, int]]:
        """Compute Murcko scaffold counts from SMILES."""
        try:
            from rdkit import Chem
            from rdkit.Chem.Scaffolds import MurckoScaffold
        except ImportError:
            logger.warning("RDKit not available — cannot compute scaffold diversity")
            return None

        scaffold_counts: Dict[str, int] = {}
        for s in smiles_list:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            try:
                core = MurckoScaffold.GetScaffoldForMol(mol)
                scaffold_smi = Chem.MolToSmiles(core)
                scaffold_counts[scaffold_smi] = scaffold_counts.get(scaffold_smi, 0) + 1
            except Exception:
                continue

        if not scaffold_counts:
            return None

        # Sort by count descending
        scaffold_counts = dict(
            sorted(scaffold_counts.items(), key=lambda x: x[1], reverse=True)
        )
        logger.info(f"Computed {len(scaffold_counts)} unique scaffolds")
        return scaffold_counts

    @staticmethod
    def _compute_computational_efficiency(
        perf_logs: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Extract computational efficiency stats from performance.jsonl entries."""
        if not perf_logs:
            return None

        epoch_times = []
        for entry in perf_logs:
            # Try common key names for epoch duration
            t = entry.get("epoch_time") or entry.get("elapsed") or entry.get("time")
            if t is not None:
                try:
                    epoch_times.append(float(t))
                except (TypeError, ValueError):
                    continue

        if not epoch_times:
            # Fall back to estimating from timestamps if present
            logger.warning("No epoch_time found in performance logs")
            return None

        import statistics

        avg_time = statistics.mean(epoch_times)
        total_time = sum(epoch_times)

        return {
            "avg_epoch_time_sec": round(avg_time, 2),
            "total_training_time_sec": round(total_time, 2),
            "num_epochs": len(epoch_times),
            "epoch_times": epoch_times,
        }

    @staticmethod
    def _compute_error_analysis(smiles_list: List[str]) -> Optional[Dict[str, Any]]:
        """Categorize generated SMILES into valid / invalid."""
        try:
            from rdkit import Chem
        except ImportError:
            logger.warning("RDKit not available — cannot compute error analysis")
            return None

        total = len(smiles_list)
        if total == 0:
            return None

        valid = 0
        invalid = 0
        for s in smiles_list:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                valid += 1
            else:
                invalid += 1

        return {
            "total": total,
            "valid": valid,
            "invalid": invalid,
            "validity_rate": round(valid / total, 4) if total else 0.0,
            "error_types": ["Valid", "Invalid"],
            "error_counts": [valid, invalid],
        }

    @staticmethod
    def _compute_performance_from_smiles(smiles_list: List[str]) -> Dict[str, Any]:
        """Compute validity, uniqueness, and novelty from a list of SMILES."""
        import numpy as np

        try:
            from rdkit import Chem
        except ImportError:
            logger.warning("RDKit not available — cannot compute performance metrics")
            return {}

        total = len(smiles_list)
        if total == 0:
            return {}

        valid_smiles = []
        for s in smiles_list:
            mol = Chem.MolFromSmiles(s)
            if mol is not None:
                valid_smiles.append(Chem.MolToSmiles(mol))  # canonical

        validity = len(valid_smiles) / total
        unique_smiles = set(valid_smiles)
        uniqueness = len(unique_smiles) / len(valid_smiles) if valid_smiles else 0.0

        # Compute drug-likeness (Lipinski Ro5 compliance)
        drug_likeness = 0.0
        if valid_smiles:
            from rdkit.Chem import Descriptors
            lipinski_pass = 0
            for s in valid_smiles:
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                mw = Descriptors.MolWt(mol)
                logp = Descriptors.MolLogP(mol)
                hbd = Descriptors.NumHDonors(mol)
                hba = Descriptors.NumHAcceptors(mol)
                if mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10:
                    lipinski_pass += 1
            drug_likeness = lipinski_pass / len(valid_smiles)

        # Build performance matrix in the format expected by the evaluator
        metrics = ["Validity", "Uniqueness", "Novelty", "Drug-likeness"]
        scores = np.array(
            [[validity, uniqueness, 0.0, drug_likeness]]
        )

        return {
            "models": ["GEMINI-Mol"],
            "metrics": metrics,
            "performance_matrix": scores,
            "model_results": {
                "GEMINI-Mol": {
                    "validity": validity,
                    "uniqueness": uniqueness,
                }
            },
            "gemini_advantages": {},
        }
