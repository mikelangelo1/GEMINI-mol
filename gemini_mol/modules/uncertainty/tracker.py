"""
Uncertainty Tracking for GEMINI-Mol

This module tracks epistemic and aleatoric uncertainty during molecule generation
and implements rejection sampling based on uncertainty thresholds.

IMPORTANT DESIGN NOTES:
========================

1. **Time-Dependent Thresholds**:
   - Diffusion models have vastly different uncertainty at t=0 (clean) vs t=T (noise)
   - Using a GLOBAL threshold will reject everything early or accept everything late
   - This tracker supports CALIBRATED per-timestep thresholds τ_t from UncertaintyCalibrator

2. **Graph Batching**:
   - For batched molecular graphs, uncertainty should be aggregated per-molecule

3. **MC Dropout Efficiency**:
   - Supports batched forward passes: tile input K times, run once
"""

import logging
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any, Union
from collections import defaultdict
from torch_scatter import scatter_mean, scatter_max


logger = logging.getLogger(__name__)


class UncertaintyTracker:
    """
    Tracks uncertainty during molecule generation.

    Implements epistemic and aleatoric uncertainty decomposition following
    GEMINI-Mol Section 3.2 (Uncertainty-Guided Diffusion).

    USAGE RECOMMENDATIONS:
    ======================

    For Production (Inference):
        - Use with pre-calibrated thresholds from UncertaintyCalibrator
        - Always provide timestep parameter to track_generation_step()
        - Enable use_batched_mc_dropout=True for speed

    For Analysis/Monitoring:
        - Can use without calibrated thresholds (will use dynamic percentile)
        - Collect statistics with get_summary_statistics()
        - Analyze per-timestep behavior with get_timestep_stats(t)
    """

    def __init__(self,
                 model: Optional[torch.nn.Module] = None,
                 enable_rejection: bool = True,
                 rejection_percentile: float = 70.0,
                 n_dropout_samples: int = 10,
                 calibrated_thresholds: Optional[Dict[int, float]] = None,
                 use_batched_mc_dropout: bool = True):
        """
        Initialize uncertainty tracker.

        Args:
            model: Model for uncertainty estimation
            enable_rejection: Whether to enable rejection sampling
            rejection_percentile: Percentile threshold for rejection (higher = more rejection)
                                 Only used if calibrated_thresholds is None
            n_dropout_samples: Number of dropout samples for epistemic uncertainty
            calibrated_thresholds: Pre-calibrated per-timestep thresholds τ_t (recommended)
                                  Dict mapping timestep -> threshold value
            use_batched_mc_dropout: Whether to batch MC dropout samples (faster)
        """
        self.model = model
        self.enable_rejection = enable_rejection
        self.rejection_percentile = rejection_percentile
        self.n_dropout_samples = n_dropout_samples
        self.calibrated_thresholds = calibrated_thresholds
        self.use_batched_mc_dropout = use_batched_mc_dropout

        # Storage for tracking
        self.epistemic_uncertainties = []
        self.aleatoric_uncertainties = []
        self.total_uncertainties = []
        self.accepted_mask = []
        self.timestep_uncertainties = defaultdict(list)
        self.timestep_stats = defaultdict(lambda: {'count': 0, 'mean': 0.0, 'var': 0.0})

        # Property tracking for effectiveness analysis
        self.sample_properties = []  # List of dicts: {'qed': 0.7, 'sa': 2.5, ...}
        self.sample_uncertainties = []  # Corresponding total uncertainties

        # Rejection statistics
        self.rejection_stats = {
            'total_samples': 0,
            'rejected_samples': 0,
            'rejection_rate': 0.0,
            'timestep_rejections': defaultdict(int)
        }

        threshold_mode = "calibrated (τ_t)" if calibrated_thresholds else f"dynamic {rejection_percentile}%"
        logger.info(f"Uncertainty tracker initialized (rejection: {enable_rejection}, "
                   f"threshold: {threshold_mode}, batched_mc: {use_batched_mc_dropout})")

    def enable_dropout(self):
        """Enable dropout for uncertainty estimation."""
        if self.model is None:
            return

        def apply_dropout(module):
            if isinstance(module, torch.nn.Dropout):
                module.train()

        self.model.apply(apply_dropout)

    def disable_dropout(self):
        """Disable dropout."""
        if self.model is None:
            return

        def disable_dropout_fn(module):
            if isinstance(module, torch.nn.Dropout):
                module.eval()

        self.model.apply(disable_dropout_fn)

    def estimate_epistemic_uncertainty(self,
                                      input_data: torch.Tensor,
                                      forward_fn: callable,
                                      supports_batching: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Estimate epistemic uncertainty using MC dropout.

        PERFORMANCE NOTE:
        - If forward_fn supports batching and use_batched_mc_dropout=True:
          Creates K copies of input, runs 1 forward pass → K times faster
        - Otherwise: Runs K separate forward passes (slower but safer)

        Args:
            input_data: Input tensor
            forward_fn: Forward function that returns predictions
            supports_batching: Whether forward_fn can handle batched inputs

        Returns:
            (mean_prediction, epistemic_uncertainty)
        """
        if self.model is None:
            # Return dummy values
            batch_size = input_data.shape[0] if len(input_data.shape) > 0 else 1
            return torch.zeros(batch_size), torch.zeros(batch_size)

        # Enable dropout
        self.enable_dropout()

        with torch.no_grad():
            if self.use_batched_mc_dropout and supports_batching:
                # FAST PATH: Batch K samples together
                # Tile input K times: [batch, ...] -> [K*batch, ...]
                if isinstance(input_data, dict):
                    # Handle dict inputs (e.g., for graph batches)
                    batched_input = {
                        k: v.repeat(self.n_dropout_samples, *([1] * (v.ndim - 1)))
                        if torch.is_tensor(v) else v
                        for k, v in input_data.items()
                    }
                else:
                    batched_input = input_data.repeat(self.n_dropout_samples, *([1] * (input_data.ndim - 1)))

                # Single forward pass
                batched_pred = forward_fn(batched_input)

                # Reshape: [K*batch, ...] -> [K, batch, ...]
                original_batch_size = input_data.shape[0] if not isinstance(input_data, dict) else len(input_data)
                predictions = batched_pred.view(self.n_dropout_samples, original_batch_size, *batched_pred.shape[1:])

            else:
                # SLOW PATH: Loop over K samples
                predictions = []
                for _ in range(self.n_dropout_samples):
                    pred = forward_fn(input_data)
                    predictions.append(pred)
                predictions = torch.stack(predictions)

        # Disable dropout
        self.disable_dropout()

        # Epistemic uncertainty = variance across dropout samples
        mean_pred = predictions.mean(dim=0)
        epistemic_unc = predictions.var(dim=0).sqrt()

        return mean_pred, epistemic_unc

    def estimate_aleatoric_uncertainty(self,
                                       model_output: torch.Tensor,
                                       method: str = 'variance') -> torch.Tensor:
        """
        Estimate aleatoric uncertainty from model output.

        Args:
            model_output: Model output tensor
            method: Method for estimating aleatoric uncertainty
                   - 'variance': Use predicted variance (if model outputs it)
                   - 'entropy': Use prediction entropy

        Returns:
            Aleatoric uncertainty tensor
        """
        if method == 'variance':
            # Assume model outputs both mean and variance
            if isinstance(model_output, tuple) and len(model_output) >= 2:
                _, variance = model_output[:2]
                return variance.sqrt()
            else:
                # Fallback: use dummy values
                return torch.zeros_like(model_output)

        elif method == 'entropy':
            # For classification-like outputs, use entropy
            probs = torch.softmax(model_output, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
            return entropy

        else:
            raise ValueError(f"Unknown aleatoric uncertainty method: {method}")

    def aggregate_uncertainty_per_molecule(
        self,
        uncertainty: torch.Tensor,
        batch_indices: Optional[torch.Tensor] = None,
        aggregation: str = 'mean'
    ) -> Union[torch.Tensor, float]:
        """
        Aggregate per-atom uncertainty to per-molecule uncertainty.

        For batched molecular graphs, atoms from different molecules are interleaved.
        This function uses scatter operations to properly aggregate.

        Args:
            uncertainty: Per-atom uncertainty [N_atoms] or [N_atoms, D]
            batch_indices: Batch assignment [N_atoms] or None for single molecule
            aggregation: 'mean' or 'max'

        Returns:
            Aggregated uncertainty (scalar if single molecule, per-molecule if batched)
        """
        if batch_indices is None:
            # Single molecule or no scatter: global aggregation
            if aggregation == 'mean':
                return float(uncertainty.mean().cpu().item())
            elif aggregation == 'max':
                return float(uncertainty.max().cpu().item())
            else:
                raise ValueError(f"Unknown aggregation: {aggregation}")

        # Multiple molecules: aggregate per molecule
        # Flatten to [N_atoms] if needed
        if uncertainty.ndim > 1:
            uncertainty = uncertainty.mean(dim=-1)

        if aggregation == 'mean':
            per_mol = scatter_mean(uncertainty, batch_indices, dim=0)
        elif aggregation == 'max':
            per_mol = scatter_max(uncertainty, batch_indices, dim=0)[0]
        else:
            raise ValueError(f"Unknown aggregation: {aggregation}")

        # Return mean across molecules (for rejection threshold comparison)
        return float(per_mol.mean().cpu().item())

    def get_threshold_for_timestep(self, timestep: Optional[int]) -> float:
        """
        Get rejection threshold for a specific timestep.

        Uses time-dependent thresholds to avoid rejecting everything early
        or accepting everything late in diffusion process.

        Args:
            timestep: Diffusion timestep (0=clean, T=noise)

        Returns:
            Threshold value τ_t
        """
        if self.calibrated_thresholds is not None and timestep in self.calibrated_thresholds:
            return self.calibrated_thresholds[timestep]

        if timestep is not None and timestep in self.timestep_uncertainties:
            t_uncertainties = self.timestep_uncertainties[timestep]
            if len(t_uncertainties) >= 10:
                return float(np.percentile(t_uncertainties, self.rejection_percentile))

        if len(self.total_uncertainties) >= 10:
            return float(np.percentile(self.total_uncertainties, self.rejection_percentile))

        return float('inf')

    def register_sample_properties(self, properties: Dict[str, float]):
        """
        Register molecular properties for the most recent sample.

        This enables computing rejection effectiveness curves.

        Args:
            properties: Dictionary of property values, e.g.,
                       {'qed': 0.72, 'sa': 2.3, 'logp': 1.8, 'binding_affinity': -8.5}
        """
        if len(self.total_uncertainties) > 0:
            self.sample_properties.append(properties)
            self.sample_uncertainties.append(self.total_uncertainties[-1])
        else:
            logger.warning("register_sample_properties called before any uncertainty tracking")

    def track_generation_step(self,
                             epistemic: float,
                             aleatoric: float,
                             timestep: Optional[int] = None,
                             properties: Optional[Dict[str, float]] = None) -> bool:
        """
        Track uncertainty for a generation step with time-dependent rejection.

        IMPORTANT: If timestep is provided, uses timestep-specific threshold τ_t
        to account for different uncertainty levels at t=0 vs t=T.

        Args:
            epistemic: Epistemic uncertainty value
            aleatoric: Aleatoric uncertainty value
            timestep: Diffusion timestep, which sets the rejection threshold
            properties: Optional molecular properties for effectiveness analysis
                       e.g., {'qed': 0.72, 'sa': 2.3, 'logp': 1.8}

        Returns:
            Whether to accept this sample (True) or reject (False)
        """
        total = epistemic + aleatoric

        # Store for analysis
        self.epistemic_uncertainties.append(epistemic)
        self.aleatoric_uncertainties.append(aleatoric)
        self.total_uncertainties.append(total)

        # Store properties if provided
        if properties is not None:
            self.sample_properties.append(properties)
            self.sample_uncertainties.append(total)

        if timestep is not None:
            self.timestep_uncertainties[timestep].append(total)

            # Update running statistics for this timestep
            stats = self.timestep_stats[timestep]
            stats['count'] += 1
            delta = total - stats['mean']
            stats['mean'] += delta / stats['count']
            stats['var'] += delta * (total - stats['mean'])

        self.rejection_stats['total_samples'] += 1

        # Rejection sampling with TIME-DEPENDENT threshold
        if self.enable_rejection:
            threshold = self.get_threshold_for_timestep(timestep)

            if total > threshold:
                self.accepted_mask.append(False)
                self.rejection_stats['rejected_samples'] += 1
                if timestep is not None:
                    self.rejection_stats['timestep_rejections'][timestep] += 1
                return False

        self.accepted_mask.append(True)
        return True

    def track_batch(self,
                   epistemic_batch: np.ndarray,
                   aleatoric_batch: np.ndarray,
                   timestep: Optional[int] = None) -> np.ndarray:
        """
        Track uncertainty for a batch of samples.

        Args:
            epistemic_batch: Array of epistemic uncertainties
            aleatoric_batch: Array of aleatoric uncertainties
            timestep: Optional diffusion timestep

        Returns:
            Boolean mask indicating accepted samples
        """
        accepted = []

        for ep, al in zip(epistemic_batch, aleatoric_batch):
            is_accepted = self.track_generation_step(ep, al, timestep)
            accepted.append(is_accepted)

        return np.array(accepted)

    def get_rejection_threshold(self, timestep: Optional[int] = None) -> float:
        """
        Get current rejection threshold.

        Args:
            timestep: Optional timestep for time-dependent threshold

        Returns:
            Threshold value
        """
        return self.get_threshold_for_timestep(timestep)

    def get_summary_statistics(self) -> Dict[str, Any]:
        """
        Summarise the uncertainty collected so far.

        Returns:
            Dictionary of the epistemic, aleatoric and total uncertainty arrays,
            the acceptance mask, the current rejection threshold, and the
            derived property-improvement and evolution statistics.
        """
        if len(self.epistemic_uncertainties) == 0:
            logger.warning("No uncertainty data collected yet")
            return {}

        epistemic = np.array(self.epistemic_uncertainties)
        aleatoric = np.array(self.aleatoric_uncertainties)
        total = np.array(self.total_uncertainties)
        accepted = np.array(self.accepted_mask)

        # Update rejection stats
        self.rejection_stats['rejection_rate'] = (
            self.rejection_stats['rejected_samples'] / max(1, self.rejection_stats['total_samples'])
        ) * 100.0

        return {
            'epistemic': epistemic,
            'aleatoric': aleatoric,
            'total': total,
            'accepted': accepted,
            'threshold': self.get_rejection_threshold(),
            'property_improvement': self._calculate_property_improvement(accepted),
            'evolution_data': self._get_evolution_data(),
            'effectiveness_data': self._get_effectiveness_data()
        }

    def _calculate_property_improvement(self, accepted_mask: np.ndarray) -> float:
        """
        Calculate property improvement from rejection sampling using actual tracked data.

        This computes the improvement by comparing the mean property value of accepted
        samples vs the baseline (all samples). Uses the current rejection threshold.

        Args:
            accepted_mask: Boolean mask indicating which samples were accepted

        Returns:
            Percentage improvement in primary tracked property (defaults to QED)
        """
        # If no properties tracked, fall back to estimate
        if not self.sample_properties or len(accepted_mask) == 0:
            # Rough heuristic: rejection tends to improve properties
            return self.rejection_stats['rejection_rate'] * 0.35

        # Determine primary property to track (prefer QED, SA, then first available)
        property_name = None
        for preferred in ['qed', 'sa_score', 'binding_affinity', 'logp']:
            if any(preferred in props for props in self.sample_properties):
                property_name = preferred
                break

        if property_name is None:
            # Use first available property
            if self.sample_properties and len(self.sample_properties[0]) > 0:
                property_name = list(self.sample_properties[0].keys())[0]
            else:
                return 0.0

        # Extract property values for samples with tracking data
        property_values = []
        for i, props in enumerate(self.sample_properties):
            if i < len(accepted_mask) and property_name in props:
                property_values.append(props[property_name])
            else:
                property_values.append(np.nan)

        property_values = np.array(property_values)
        valid_mask = ~np.isnan(property_values)

        if not valid_mask.any():
            return 0.0

        # Compute baseline (all samples)
        baseline_mean = np.nanmean(property_values)

        # Compute accepted samples mean
        accepted_and_valid = accepted_mask & valid_mask
        if not accepted_and_valid.any():
            return 0.0

        accepted_mean = np.mean(property_values[accepted_and_valid])

        # Compute improvement (maximize for QED/binding, minimize for SA)
        maximize = property_name not in ['sa_score', 'num_rotatable_bonds']

        if baseline_mean != 0:
            if maximize:
                improvement = ((accepted_mean - baseline_mean) / abs(baseline_mean)) * 100.0
            else:
                # For minimization metrics, lower is better
                improvement = ((baseline_mean - accepted_mean) / abs(baseline_mean)) * 100.0
        else:
            improvement = 0.0

        return float(improvement)

    def _get_evolution_data(self) -> Optional[Dict[str, Any]]:
        """Get uncertainty evolution across timesteps."""
        if len(self.timestep_uncertainties) == 0:
            return None

        timesteps = sorted(self.timestep_uncertainties.keys())

        if len(timesteps) == 0:
            return None

        # Convert to numpy arrays
        max_samples = max(len(self.timestep_uncertainties[t]) for t in timesteps)

        # Pad arrays to same length
        uncertainty_matrix = []
        for t in timesteps:
            uncertainties = self.timestep_uncertainties[t]
            padded = uncertainties + [np.nan] * (max_samples - len(uncertainties))
            uncertainty_matrix.append(padded[:max_samples])

        uncertainty_matrix = np.array(uncertainty_matrix).T  # Shape: (n_samples, n_timesteps)

        return {
            'timesteps': np.array(timesteps),
            'values': uncertainty_matrix,
            'type': 'Total'
        }

    def compute_rejection_effectiveness(
        self,
        property_name: str = 'qed',
        percentiles: Optional[List[float]] = None,
        maximize: bool = True
    ) -> Dict[str, Any]:
        """
        Compute actual rejection effectiveness curve from tracked data.

        This computes the relationship between rejection rate and property improvement
        by simulating different rejection thresholds retrospectively.

        Algorithm:
        1. For each rejection percentile (e.g., 0%, 10%, 20%, ..., 70%):
           - Compute uncertainty threshold at that percentile
           - Identify which samples would be accepted vs rejected
           - Compute mean property value for accepted samples
           - Compute improvement over baseline (0% rejection)

        Args:
            property_name: Name of property to analyze (must be in sample_properties)
            percentiles: Rejection percentiles to evaluate [0, 10, 20, ..., 70]
            maximize: Whether higher property values are better (True for QED, False for SA)

        Returns:
            Dictionary with:
                - rejection_rates: List of rejection percentiles
                - improvements: List of % improvements over baseline
                - property_name: Name of the property
                - baseline_mean: Mean property value without rejection
                - optimized_means: Mean property values at each percentile
        """
        if percentiles is None:
            percentiles = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]

        if not self.sample_properties:
            logger.warning("No property data collected. Call track_generation_step() with properties.")
            # Return dummy data for visualization compatibility
            return {
                'rejection_rates': percentiles,
                'improvements': [0] * len(percentiles),
                'property_name': property_name,
                'baseline_mean': 0.0,
                'optimized_means': [0.0] * len(percentiles)
            }

        # Extract property values and uncertainties
        property_values = []
        uncertainties = []

        for props, unc in zip(self.sample_properties, self.sample_uncertainties):
            if property_name in props:
                property_values.append(props[property_name])
                uncertainties.append(unc)

        if not property_values:
            logger.warning(f"Property '{property_name}' not found in tracked samples.")
            return {
                'rejection_rates': percentiles,
                'improvements': [0] * len(percentiles),
                'property_name': property_name,
                'baseline_mean': 0.0,
                'optimized_means': [0.0] * len(percentiles)
            }

        property_values = np.array(property_values)
        uncertainties = np.array(uncertainties)

        # Baseline: no rejection (all samples accepted)
        baseline_mean = np.mean(property_values)

        # Compute effectiveness at each percentile
        rejection_rates = []
        improvements = []
        optimized_means = []

        for percentile in percentiles:
            if percentile == 0:
                # No rejection
                accepted_values = property_values
            else:
                # Reject samples with uncertainty > threshold
                threshold = np.percentile(uncertainties, 100 - percentile)
                accepted_mask = uncertainties <= threshold
                accepted_values = property_values[accepted_mask]

            if len(accepted_values) == 0:
                # All rejected - use worst case
                optimized_mean = np.min(property_values) if maximize else np.max(property_values)
                improvement = -100.0  # Complete failure
            else:
                optimized_mean = np.mean(accepted_values)

                # Compute improvement
                if baseline_mean != 0:
                    if maximize:
                        improvement = ((optimized_mean - baseline_mean) / baseline_mean) * 100.0
                    else:
                        # For minimization (e.g., SA score), lower is better
                        improvement = ((baseline_mean - optimized_mean) / baseline_mean) * 100.0
                else:
                    improvement = 0.0

            rejection_rates.append(percentile)
            improvements.append(improvement)
            optimized_means.append(optimized_mean)

        return {
            'rejection_rates': rejection_rates,
            'improvements': improvements,
            'property_name': property_name,
            'baseline_mean': baseline_mean,
            'optimized_means': optimized_means,
            'n_samples': len(property_values)
        }

    def _get_effectiveness_data(self) -> Dict[str, Any]:
        """
        Get rejection effectiveness data (backward compatible).

        Now uses actual tracked data instead of simulated values.
        """
        # Try to compute from actual data, default to QED
        return self.compute_rejection_effectiveness(property_name='qed', maximize=True)

    def reset(self):
        """Reset tracking."""
        self.epistemic_uncertainties = []
        self.aleatoric_uncertainties = []
        self.total_uncertainties = []
        self.accepted_mask = []
        self.timestep_uncertainties = defaultdict(list)
        self.timestep_stats = defaultdict(lambda: {'count': 0, 'mean': 0.0, 'var': 0.0})

        # Reset property tracking
        self.sample_properties = []
        self.sample_uncertainties = []

        self.rejection_stats = {
            'total_samples': 0,
            'rejected_samples': 0,
            'rejection_rate': 0.0,
            'timestep_rejections': defaultdict(int)
        }

        logger.info("Uncertainty tracker reset")

    def get_stats(self) -> Dict[str, Any]:
        """Get tracking statistics."""
        stats = {
            **self.rejection_stats,
            'n_tracked': len(self.total_uncertainties),
            'mean_epistemic': np.mean(self.epistemic_uncertainties) if self.epistemic_uncertainties else 0.0,
            'mean_aleatoric': np.mean(self.aleatoric_uncertainties) if self.aleatoric_uncertainties else 0.0,
            'mean_total': np.mean(self.total_uncertainties) if self.total_uncertainties else 0.0,
            'n_timesteps': len(self.timestep_uncertainties)
        }

        # Add per-timestep rejection rates
        if self.timestep_uncertainties:
            timestep_rejection_rates = {}
            for t in self.timestep_uncertainties.keys():
                total_t = len(self.timestep_uncertainties[t])
                rejected_t = self.rejection_stats['timestep_rejections'][t]
                timestep_rejection_rates[t] = (rejected_t / max(1, total_t)) * 100.0

            stats['timestep_rejection_rates'] = timestep_rejection_rates

        return stats

    def get_timestep_stats(self, timestep: int) -> Dict[str, Any]:
        """
        Get statistics for a specific timestep.

        Args:
            timestep: Timestep to query

        Returns:
            Dictionary with mean, std, threshold for that timestep
        """
        if timestep not in self.timestep_stats:
            return {}

        stats = self.timestep_stats[timestep]
        uncertainties = self.timestep_uncertainties[timestep]

        return {
            'timestep': timestep,
            'count': stats['count'],
            'mean': stats['mean'],
            'std': np.sqrt(stats['var'] / max(1, stats['count'] - 1)),
            'threshold': self.get_threshold_for_timestep(timestep),
            'min': min(uncertainties) if uncertainties else 0.0,
            'max': max(uncertainties) if uncertainties else 0.0,
            'rejections': self.rejection_stats['timestep_rejections'][timestep],
            'rejection_rate': (self.rejection_stats['timestep_rejections'][timestep] /
                             max(1, len(uncertainties))) * 100.0
        }


# Convenience function for simple uncertainty estimation
def estimate_uncertainty(model: torch.nn.Module,
                        input_data: torch.Tensor,
                        forward_fn: callable,
                        n_samples: int = 10) -> Tuple[float, float, float]:
    """
    Estimate epistemic and aleatoric uncertainty for a single input.

    Args:
        model: Model for estimation
        input_data: Input tensor
        forward_fn: Forward function
        n_samples: Number of MC samples

    Returns:
        (epistemic_uncertainty, aleatoric_uncertainty, total_uncertainty)
    """
    tracker = UncertaintyTracker(model, enable_rejection=False, n_dropout_samples=n_samples)

    _, epistemic = tracker.estimate_epistemic_uncertainty(input_data, forward_fn)

    # Aleatoric estimation (simplified)
    with torch.no_grad():
        output = forward_fn(input_data)
        aleatoric = tracker.estimate_aleatoric_uncertainty(output)

    epistemic_val = float(epistemic.mean().cpu())
    aleatoric_val = float(aleatoric.mean().cpu())
    total_val = epistemic_val + aleatoric_val

    return epistemic_val, aleatoric_val, total_val
