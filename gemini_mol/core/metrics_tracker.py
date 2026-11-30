"""
Metrics Tracker for GEMINI-Mol

This module handles ALL metrics computation during training/evaluation.
Separate from training loop and visualization.

Design Philosophy:
- Trainer computes losses
- MetricsTracker computes additional metrics
- TrainingMonitor logs/visualizes metrics
"""

import logging
import time
import psutil
import torch
from typing import Dict, List, Optional, Any
from collections import defaultdict
import numpy as np

logger = logging.getLogger(__name__)


class MetricsTracker:
    """
    Tracks and computes training/evaluation metrics.

    This class is responsible for:
    - Computing batch-level metrics
    - Aggregating epoch-level metrics
    - Computing molecular property metrics
    - Tracking resource utilization (GPU, memory, time)
    """

    def __init__(
        self,
        track_molecular_metrics: bool = False,
        track_resource_metrics: bool = True,
        device: Optional[torch.device] = None
    ):
        """
        Initialize metrics tracker.

        Args:
            track_molecular_metrics: Whether to compute molecular properties
            track_resource_metrics: Whether to track GPU/memory usage
            device: PyTorch device
        """
        self.track_molecular = track_molecular_metrics
        self.track_resources = track_resource_metrics
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Batch-level metrics storage
        self.batch_metrics = defaultdict(list)

        # Timers
        self.timers = {}

        # Track whether we've already warned about missing GPU metrics
        self._gpu_metrics_unavailable = False
        self._warned_gpu_metrics = False

        logger.info(f"MetricsTracker initialized (molecular={track_molecular_metrics}, "
                   f"resources={track_resource_metrics})")

    def start_timer(self, name: str):
        """
        Start a named timer.

        Args:
            name: Timer name
        """
        self.timers[name] = time.time()

    def stop_timer(self, name: str) -> float:
        """
        Stop a named timer and return elapsed time.

        Args:
            name: Timer name

        Returns:
            Elapsed time in seconds
        """
        if name not in self.timers:
            return 0.0

        elapsed = time.time() - self.timers[name]
        del self.timers[name]
        return elapsed

    def compute_batch_metrics(
        self,
        batch,
        outputs: Dict[str, torch.Tensor],
        loss: float
    ) -> Dict[str, Any]:
        """
        Compute metrics for a single batch.

        Args:
            batch: Input batch
            outputs: Model outputs
            loss: Computed loss

        Returns:
            Dictionary of metrics
        """
        metrics = {'loss': loss}

        # Add output statistics
        for key, tensor in outputs.items():
            if torch.is_tensor(tensor) and tensor.numel() > 0:
                metrics[f'{key}_mean'] = float(tensor.mean().cpu().item())
                metrics[f'{key}_std'] = float(tensor.std().cpu().item())

        # Add batch size
        if hasattr(batch, 'num_graphs'):
            metrics['batch_size'] = batch.num_graphs
        elif hasattr(batch, 'batch'):
            metrics['batch_size'] = int(batch.batch.max().item()) + 1
        else:
            metrics['batch_size'] = 1

        # Resource metrics
        if self.track_resources:
            resource_metrics = self.get_resource_metrics()
            metrics.update(resource_metrics)

        return metrics

    def accumulate_batch_metrics(self, metrics: Dict[str, Any]):
        """
        Accumulate batch metrics for epoch aggregation.

        Args:
            metrics: Batch metrics
        """
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.batch_metrics[key].append(value)

    def compute_epoch_metrics(self) -> Dict[str, float]:
        """
        Aggregate batch metrics into epoch metrics.

        Returns:
            Dictionary of epoch-level metrics
        """
        epoch_metrics = {}

        for key, values in self.batch_metrics.items():
            if values:
                epoch_metrics[f'{key}_mean'] = float(np.mean(values))
                epoch_metrics[f'{key}_std'] = float(np.std(values))

        return epoch_metrics

    def reset_batch_metrics(self):
        """Reset batch metrics for new epoch."""
        self.batch_metrics = defaultdict(list)

    def get_resource_metrics(self) -> Dict[str, float]:
        """
        Get current resource utilization metrics.

        Returns:
            Dictionary with memory and GPU metrics
        """
        metrics = {}

        # CPU memory
        try:
            process = psutil.Process()
            metrics['cpu_memory_mb'] = process.memory_info().rss / 1024 / 1024
            metrics['cpu_percent'] = process.cpu_percent()
        except Exception:
            # Silently fail - CPU metrics are optional
            pass

        # GPU memory
        if torch.cuda.is_available() and not self._gpu_metrics_unavailable:
            try:
                metrics['gpu_memory_allocated_mb'] = torch.cuda.memory_allocated(self.device) / 1024 / 1024
                metrics['gpu_memory_reserved_mb'] = torch.cuda.memory_reserved(self.device) / 1024 / 1024
                metrics['gpu_utilization'] = torch.cuda.utilization(self.device) if hasattr(torch.cuda, 'utilization') else 0
            except Exception:
                # Mark as unavailable so we don't keep trying
                self._gpu_metrics_unavailable = True
                # Only warn once
                if not self._warned_gpu_metrics:
                    logger.info("Advanced GPU metrics unavailable (pynvml not installed). Basic GPU memory tracking still works.")
                    self._warned_gpu_metrics = True

        return metrics

    def compute_gradient_metrics(self, model: torch.nn.Module) -> Dict[str, float]:
        """
        Compute gradient statistics.

        Args:
            model: PyTorch model

        Returns:
            Dictionary with gradient metrics
        """
        metrics = {}

        # Collect all gradients
        grads = []
        for param in model.parameters():
            if param.grad is not None:
                grads.append(param.grad.detach().flatten())

        if grads:
            all_grads = torch.cat(grads)
            metrics['grad_norm'] = float(torch.norm(all_grads).item())
            metrics['grad_mean'] = float(all_grads.mean().item())
            metrics['grad_std'] = float(all_grads.std().item())
            metrics['grad_max'] = float(all_grads.abs().max().item())

        return metrics

    def compute_molecular_metrics(self, molecules: List[Any]) -> Dict[str, float]:
        """
        Compute molecular property metrics.

        Args:
            molecules: List of RDKit molecules or SMILES strings

        Returns:
            Dictionary with molecular metrics
        """
        if not self.track_molecular:
            return {}

        try:
            from rdkit import Chem
            from rdkit.Chem import QED, Descriptors
        except ImportError:
            logger.warning("RDKit not available. Cannot compute molecular metrics.")
            return {}

        metrics = {
            'num_molecules': len(molecules),
            'valid_molecules': 0,
            'qed_mean': 0.0,
            'qed_std': 0.0,
            'sa_score_mean': 0.0,
            'logp_mean': 0.0,
            'mol_weight_mean': 0.0
        }

        # Convert to RDKit molecules if needed
        rdkit_mols = []
        for mol in molecules:
            if isinstance(mol, str):
                rdkit_mol = Chem.MolFromSmiles(mol)
            else:
                rdkit_mol = mol

            if rdkit_mol is not None:
                rdkit_mols.append(rdkit_mol)

        metrics['valid_molecules'] = len(rdkit_mols)

        if not rdkit_mols:
            return metrics

        # Compute properties
        qed_scores = []
        logp_values = []
        mol_weights = []

        for mol in rdkit_mols:
            try:
                qed_scores.append(QED.qed(mol))
                logp_values.append(Descriptors.MolLogP(mol))
                mol_weights.append(Descriptors.MolWt(mol))
            except Exception as e:
                logger.debug(f"Failed to compute properties for molecule: {e}")

        if qed_scores:
            metrics['qed_mean'] = float(np.mean(qed_scores))
            metrics['qed_std'] = float(np.std(qed_scores))

        if logp_values:
            metrics['logp_mean'] = float(np.mean(logp_values))
            metrics['logp_std'] = float(np.std(logp_values))

        if mol_weights:
            metrics['mol_weight_mean'] = float(np.mean(mol_weights))
            metrics['mol_weight_std'] = float(np.std(mol_weights))

        return metrics

    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of all tracked metrics.

        Returns:
            Summary dictionary
        """
        return {
            'batch_metrics': dict(self.batch_metrics),
            'num_batches': len(next(iter(self.batch_metrics.values()))) if self.batch_metrics else 0
        }


class PerformanceTimer:
    """
    Context manager for timing code blocks.

    Usage:
        tracker = MetricsTracker()
        with PerformanceTimer(tracker, 'forward_pass'):
            output = model(input)
    """

    def __init__(self, tracker: MetricsTracker, name: str):
        """
        Initialize timer.

        Args:
            tracker: MetricsTracker instance
            name: Timer name
        """
        self.tracker = tracker
        self.name = name

    def __enter__(self):
        self.tracker.start_timer(self.name)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = self.tracker.stop_timer(self.name)
        logger.debug(f"{self.name}: {elapsed:.3f}s")
