"""
Statistical Analysis Module for GEMINI-Mol

Implements comprehensive statistical analysis including:
- Wasserstein distance calculations
- Jensen-Shannon divergence
- Statistical significance testing (Mann-Whitney U, t-tests)
- Bootstrap sampling for uncertainty quantification
- Distribution comparison metrics

Based on methods from DrugFlow (ICLR 2025) and best practices in
generative model evaluation.
"""

import numpy as np
import scipy.stats as stats
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class DistributionComparison:
    """Results from comparing two distributions."""
    wasserstein: float
    js_divergence: float
    p_value_mannwhitney: float
    p_value_ttest: float
    mean_diff: float
    median_diff: float
    effect_size: float  # Cohen's d


class StatisticalAnalyzer:
    """
    Comprehensive statistical analysis for distribution learning evaluation.

    This class provides methods to compare generated molecule distributions
    against training data distributions, following the evaluation framework
    presented in DrugFlow (ICLR 2025).
    """

    def __init__(self, n_bootstrap: int = 20, bootstrap_size: int = 500):
        """
        Initialize statistical analyzer.

        Args:
            n_bootstrap: Number of bootstrap samples for uncertainty estimation
            bootstrap_size: Size of each bootstrap sample
        """
        self.n_bootstrap = n_bootstrap
        self.bootstrap_size = bootstrap_size
        logger.info(f"Statistical analyzer initialized (bootstrap: {n_bootstrap} x {bootstrap_size})")

    def wasserstein_distance(self,
                            samples: np.ndarray,
                            reference: np.ndarray) -> float:
        """
        Calculate Wasserstein-1 (Earth Mover's) distance between distributions.

        Args:
            samples: Generated samples
            reference: Reference (training) samples

        Returns:
            Wasserstein distance
        """
        return wasserstein_distance(samples.flatten(), reference.flatten())

    def jensen_shannon_divergence(self,
                                  samples: np.ndarray,
                                  reference: np.ndarray,
                                  bins: int = 100) -> float:
        """
        Calculate Jensen-Shannon divergence between distributions.

        Args:
            samples: Generated samples
            reference: Reference samples
            bins: Number of bins for histogram

        Returns:
            JS divergence (0-1, lower is better)
        """
        # Create histograms with same bins
        min_val = min(samples.min(), reference.min())
        max_val = max(samples.max(), reference.max())

        hist_samples, _ = np.histogram(samples, bins=bins, range=(min_val, max_val), density=True)
        hist_reference, _ = np.histogram(reference, bins=bins, range=(min_val, max_val), density=True)

        # Add small epsilon to avoid log(0)
        hist_samples = hist_samples + 1e-10
        hist_reference = hist_reference + 1e-10

        # Normalize
        hist_samples = hist_samples / hist_samples.sum()
        hist_reference = hist_reference / hist_reference.sum()

        return jensenshannon(hist_samples, hist_reference)

    def compare_distributions(self,
                            samples: np.ndarray,
                            reference: np.ndarray,
                            name: str = "distribution") -> DistributionComparison:
        """
        Comprehensive comparison between two distributions.

        Args:
            samples: Generated samples
            reference: Reference samples
            name: Name of the distribution being compared

        Returns:
            DistributionComparison object with all metrics
        """
        # Wasserstein distance
        w_dist = self.wasserstein_distance(samples, reference)

        # Jensen-Shannon divergence
        js_div = self.jensen_shannon_divergence(samples, reference)

        # Mann-Whitney U test (non-parametric)
        u_stat, p_mannwhitney = stats.mannwhitneyu(
            samples.flatten(),
            reference.flatten(),
            alternative='two-sided'
        )

        # T-test (parametric)
        t_stat, p_ttest = stats.ttest_ind(
            samples.flatten(),
            reference.flatten()
        )

        # Mean and median differences
        mean_diff = np.mean(samples) - np.mean(reference)
        median_diff = np.median(samples) - np.median(reference)

        # Cohen's d effect size
        pooled_std = np.sqrt(
            ((len(samples) - 1) * np.var(samples, ddof=1) +
             (len(reference) - 1) * np.var(reference, ddof=1)) /
            (len(samples) + len(reference) - 2)
        )
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0.0

        return DistributionComparison(
            wasserstein=w_dist,
            js_divergence=js_div,
            p_value_mannwhitney=p_mannwhitney,
            p_value_ttest=p_ttest,
            mean_diff=mean_diff,
            median_diff=median_diff,
            effect_size=cohens_d
        )

    def bootstrap_wasserstein(self,
                            samples: np.ndarray,
                            reference: np.ndarray) -> Tuple[float, float]:
        """
        Calculate Wasserstein distance with bootstrap uncertainty estimation.

        Args:
            samples: Generated samples
            reference: Reference samples

        Returns:
            (mean_wasserstein, std_wasserstein)
        """
        w_distances = []

        for _ in range(self.n_bootstrap):
            # Bootstrap sample
            sample_idx = np.random.choice(len(samples), self.bootstrap_size, replace=True)
            ref_idx = np.random.choice(len(reference), self.bootstrap_size, replace=True)

            sample_boot = samples[sample_idx]
            ref_boot = reference[ref_idx]

            w_dist = self.wasserstein_distance(sample_boot, ref_boot)
            w_distances.append(w_dist)

        return np.mean(w_distances), np.std(w_distances)

    def bootstrap_js_divergence(self,
                               samples: np.ndarray,
                               reference: np.ndarray) -> Tuple[float, float]:
        """
        Calculate JS divergence with bootstrap uncertainty estimation.

        Args:
            samples: Generated samples
            reference: Reference samples

        Returns:
            (mean_js, std_js)
        """
        js_divergences = []

        for _ in range(self.n_bootstrap):
            # Bootstrap sample
            sample_idx = np.random.choice(len(samples), self.bootstrap_size, replace=True)
            ref_idx = np.random.choice(len(reference), self.bootstrap_size, replace=True)

            sample_boot = samples[sample_idx]
            ref_boot = reference[ref_idx]

            js_div = self.jensen_shannon_divergence(sample_boot, ref_boot)
            js_divergences.append(js_div)

        return np.mean(js_divergences), np.std(js_divergences)

    def compare_methods_pairwise(self,
                                method_distributions: Dict[str, np.ndarray],
                                metric: str = 'mannwhitney') -> np.ndarray:
        """
        Pairwise comparison of multiple methods using statistical tests.

        Args:
            method_distributions: Dictionary mapping method names to their distributions
            metric: 'mannwhitney' or 'ttest'

        Returns:
            Matrix of p-values (log10 scale for visualization)
        """
        methods = list(method_distributions.keys())
        n_methods = len(methods)
        p_value_matrix = np.ones((n_methods, n_methods))

        for i, method1 in enumerate(methods):
            for j, method2 in enumerate(methods):
                if i == j:
                    p_value_matrix[i, j] = 1.0
                    continue

                dist1 = method_distributions[method1].flatten()
                dist2 = method_distributions[method2].flatten()

                if metric == 'mannwhitney':
                    _, p_val = stats.mannwhitneyu(dist1, dist2, alternative='two-sided')
                elif metric == 'ttest':
                    _, p_val = stats.ttest_ind(dist1, dist2)
                else:
                    raise ValueError(f"Unknown metric: {metric}")

                p_value_matrix[i, j] = p_val

        # Convert to log10 scale for better visualization
        p_value_matrix_log = np.log10(p_value_matrix + 1e-50)

        return p_value_matrix_log

    def calculate_joint_divergence(self,
                                   samples: Dict[str, np.ndarray],
                                   reference: Dict[str, np.ndarray],
                                   bins: int = 10) -> float:
        """
        Calculate joint JS divergence across multiple properties.

        This follows DrugFlow's approach of creating multi-dimensional histograms
        for properties like (QED, SA, logP, Vina efficiency).

        Args:
            samples: Dictionary of property names to sample arrays
            reference: Dictionary of property names to reference arrays
            bins: Number of bins per dimension

        Returns:
            Joint JS divergence
        """
        # Ensure same properties
        assert set(samples.keys()) == set(reference.keys()), "Properties must match"

        properties = list(samples.keys())
        n_properties = len(properties)

        # Create multi-dimensional histogram ranges
        ranges = []
        for prop in properties:
            min_val = min(samples[prop].min(), reference[prop].min())
            max_val = max(samples[prop].max(), reference[prop].max())
            ranges.append((min_val, max_val))

        # Stack data
        sample_data = np.column_stack([samples[prop] for prop in properties])
        reference_data = np.column_stack([reference[prop] for prop in properties])

        # Create histograms
        hist_samples, _ = np.histogramdd(sample_data, bins=bins, range=ranges, density=True)
        hist_reference, _ = np.histogramdd(reference_data, bins=bins, range=ranges, density=True)

        # Flatten and normalize
        hist_samples = hist_samples.flatten() + 1e-10
        hist_reference = hist_reference.flatten() + 1e-10

        hist_samples = hist_samples / hist_samples.sum()
        hist_reference = hist_reference / hist_reference.sum()

        return jensenshannon(hist_samples, hist_reference)

    def create_comparison_summary(self,
                                 samples: Dict[str, np.ndarray],
                                 reference: Dict[str, np.ndarray],
                                 method_name: str = "GEMINI-Mol") -> Dict[str, Any]:
        """
        Create comprehensive comparison summary across all metrics.

        Args:
            samples: Dictionary of metric names to sample arrays
            reference: Dictionary of metric names to reference arrays
            method_name: Name of the method being evaluated

        Returns:
            Dictionary with summary statistics
        """
        summary = {
            'method': method_name,
            'metrics': {},
            'overall': {}
        }

        wasserstein_distances = []
        js_divergences = []

        for metric_name in samples.keys():
            if metric_name not in reference:
                logger.warning(f"Metric {metric_name} not in reference, skipping")
                continue

            comparison = self.compare_distributions(
                samples[metric_name],
                reference[metric_name],
                metric_name
            )

            summary['metrics'][metric_name] = {
                'wasserstein': comparison.wasserstein,
                'js_divergence': comparison.js_divergence,
                'p_value': comparison.p_value_mannwhitney,
                'mean_diff': comparison.mean_diff,
                'effect_size': comparison.effect_size
            }

            wasserstein_distances.append(comparison.wasserstein)
            js_divergences.append(comparison.js_divergence)

        # Overall statistics
        summary['overall'] = {
            'mean_wasserstein': np.mean(wasserstein_distances),
            'mean_js': np.mean(js_divergences),
            'n_metrics': len(samples),
            'n_significant': sum(1 for m in summary['metrics'].values() if m['p_value'] < 0.05)
        }

        logger.info(f"Summary for {method_name}: "
                   f"Wasserstein={summary['overall']['mean_wasserstein']:.4f}, "
                   f"JS={summary['overall']['mean_js']:.4f}")

        return summary


def calculate_categorical_js_divergence(samples_counts: np.ndarray,
                                       reference_counts: np.ndarray) -> float:
    """
    Calculate JS divergence for categorical data (e.g., atom types, bond types).

    Args:
        samples_counts: Count array for samples
        reference_counts: Count array for reference

    Returns:
        JS divergence
    """
    # Normalize to probabilities
    p = (samples_counts + 1e-10) / (samples_counts.sum() + 1e-10 * len(samples_counts))
    q = (reference_counts + 1e-10) / (reference_counts.sum() + 1e-10 * len(reference_counts))

    return jensenshannon(p, q)


if __name__ == "__main__":
    # Example usage
    analyzer = StatisticalAnalyzer(n_bootstrap=20, bootstrap_size=500)

    # Generate sample data
    samples = np.random.normal(0, 1, 1000)
    reference = np.random.normal(0.2, 1.1, 1000)

    # Compare distributions
    comparison = analyzer.compare_distributions(samples, reference, "test_metric")
    print(f"Wasserstein distance: {comparison.wasserstein:.4f}")
    print(f"JS divergence: {comparison.js_divergence:.4f}")
    print(f"P-value (Mann-Whitney): {comparison.p_value_mannwhitney:.4e}")
    print(f"Effect size (Cohen's d): {comparison.effect_size:.4f}")

    # Bootstrap uncertainty
    mean_w, std_w = analyzer.bootstrap_wasserstein(samples, reference)
    print(f"Bootstrap Wasserstein: {mean_w:.4f} ± {std_w:.4f}")
