"""
Uncertainty Quantification Visualization

Implements comprehensive visualization for uncertainty quantification
as described in GEMINI-Mol paper Section 3.2 and experimental results.

Includes:
- Epistemic vs aleatoric uncertainty decomposition
- Rejection sampling effectiveness analysis
- Uncertainty vs molecular property correlations
- Uncertainty distribution comparisons (accepted vs rejected)
- Uncertainty evolution during diffusion
- Calibration plots for uncertainty estimates
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from scipy import stats

from .plot_utils import setup_publication_style, save_publication_figure, NATURE_COLORS

logger = logging.getLogger(__name__)


class UncertaintyVisualizer:
    """
    Comprehensive uncertainty quantification visualization for GEMINI-Mol.

    Visualizes how epistemic and aleatoric uncertainty decomposition
    improves molecular generation quality through rejection sampling.
    """

    def __init__(self, output_dir: Union[str, Path] = "uncertainty_analysis"):
        """
        Initialize uncertainty visualizer.

        Args:
            output_dir: Output directory for figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        setup_publication_style()

        logger.info(f"Uncertainty visualizer initialized: {self.output_dir}")

    def plot_uncertainty_decomposition(self,
                                      epistemic: np.ndarray,
                                      aleatoric: np.ndarray,
                                      labels: Optional[np.ndarray] = None,
                                      label_names: Optional[Dict[int, str]] = None,
                                      save_name: str = "uncertainty_decomposition") -> Path:
        """
        Plot epistemic vs aleatoric uncertainty scatter plot.

        Args:
            epistemic: Array of epistemic uncertainty values
            aleatoric: Array of aleatoric uncertainty values
            labels: Optional labels for coloring points (e.g., accepted/rejected)
            label_names: Optional mapping from label values to names
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 9))

        if labels is not None:
            # Color by labels
            unique_labels = np.unique(labels)
            colors = [NATURE_COLORS['orange'], NATURE_COLORS['blue'],
                     NATURE_COLORS['green'], NATURE_COLORS['red']]

            for idx, label in enumerate(unique_labels):
                mask = labels == label
                label_name = label_names.get(label, f"Class {label}") if label_names else f"Class {label}"
                ax.scatter(epistemic[mask], aleatoric[mask],
                          c=colors[idx % len(colors)], s=50, alpha=0.6,
                          label=label_name, edgecolors='k', linewidth=0.5)
        else:
            # Density-based coloring
            from scipy.stats import gaussian_kde
            xy = np.vstack([epistemic, aleatoric])
            z = gaussian_kde(xy)(xy)

            scatter = ax.scatter(epistemic, aleatoric, c=z, s=50,
                               alpha=0.6, cmap='viridis',
                               edgecolors='k', linewidth=0.5)
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Point Density', fontsize=11, fontweight='bold')

        # Add diagonal line (equal uncertainty)
        lims = [
            np.min([ax.get_xlim(), ax.get_ylim()]),
            np.max([ax.get_xlim(), ax.get_ylim()])
        ]
        ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=2, label='Equal uncertainty')

        # Calculate correlation
        corr = np.corrcoef(epistemic, aleatoric)[0, 1]
        ax.text(0.05, 0.95, f'Correlation: {corr:.3f}',
               transform=ax.transAxes, fontsize=11, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Labels and styling
        ax.set_xlabel('Epistemic Uncertainty (Model)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Aleatoric Uncertainty (Data)', fontsize=13, fontweight='bold')
        ax.set_title('Uncertainty Decomposition',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_rejection_sampling_analysis(self,
                                        accepted_uncertainty: np.ndarray,
                                        rejected_uncertainty: np.ndarray,
                                        uncertainty_type: str = "Total",
                                        threshold: Optional[float] = None,
                                        save_name: str = "rejection_sampling") -> Path:
        """
        Plot uncertainty distributions for accepted vs rejected samples.

        Args:
            accepted_uncertainty: Uncertainty values for accepted samples
            rejected_uncertainty: Uncertainty values for rejected samples
            uncertainty_type: Type of uncertainty ("Total", "Epistemic", "Aleatoric")
            threshold: Optional rejection threshold line
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))

        # Top: Overlapping histograms
        bins = np.linspace(
            min(accepted_uncertainty.min(), rejected_uncertainty.min()),
            max(accepted_uncertainty.max(), rejected_uncertainty.max()),
            50
        )

        ax1.hist(rejected_uncertainty, bins=bins, alpha=0.6,
                color=NATURE_COLORS['red'], edgecolor='black',
                label=f'Rejected (n={len(rejected_uncertainty)})', density=True)
        ax1.hist(accepted_uncertainty, bins=bins, alpha=0.6,
                color=NATURE_COLORS['green'], edgecolor='black',
                label=f'Accepted (n={len(accepted_uncertainty)})', density=True)

        # Add threshold line if provided
        if threshold is not None:
            ax1.axvline(threshold, color='black', linestyle='--',
                       linewidth=2.5, label=f'Threshold: {threshold:.3f}')

        # Calculate statistics
        accept_mean = np.mean(accepted_uncertainty)
        reject_mean = np.mean(rejected_uncertainty)

        ax1.axvline(accept_mean, color=NATURE_COLORS['green'], linestyle=':',
                   linewidth=2, alpha=0.7, label=f'Accept mean: {accept_mean:.3f}')
        ax1.axvline(reject_mean, color=NATURE_COLORS['red'], linestyle=':',
                   linewidth=2, alpha=0.7, label=f'Reject mean: {reject_mean:.3f}')

        ax1.set_xlabel(f'{uncertainty_type} Uncertainty', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Density', fontsize=12, fontweight='bold')
        ax1.set_title('Rejection Sampling: Uncertainty Distribution',
                     fontsize=14, fontweight='bold')
        ax1.legend(loc='best', frameon=True, shadow=True, fontsize=9)
        ax1.grid(True, alpha=0.3, linestyle='--')

        # Bottom: Box plots for comparison
        data = [accepted_uncertainty, rejected_uncertainty]
        labels_box = ['Accepted', 'Rejected']
        colors_box = [NATURE_COLORS['green'], NATURE_COLORS['red']]

        bp = ax2.boxplot(data, labels=labels_box, patch_artist=True,
                        widths=0.6, showfliers=True)

        for patch, color in zip(bp['boxes'], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # Statistical test
        u_stat, p_value = stats.mannwhitneyu(accepted_uncertainty, rejected_uncertainty)
        ax2.text(0.5, 0.95, f'Mann-Whitney U p-value: {p_value:.2e}',
                transform=ax2.transAxes, fontsize=11,
                verticalalignment='top', horizontalalignment='center',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

        ax2.set_ylabel(f'{uncertainty_type} Uncertainty', fontsize=12, fontweight='bold')
        ax2.set_title('Statistical Comparison', fontsize=14, fontweight='bold')
        ax2.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_uncertainty_vs_property(self,
                                    uncertainty: np.ndarray,
                                    property_values: np.ndarray,
                                    property_name: str,
                                    uncertainty_type: str = "Total",
                                    accepted_mask: Optional[np.ndarray] = None,
                                    save_name: Optional[str] = None) -> Path:
        """
        Plot uncertainty vs molecular property correlation.

        Args:
            uncertainty: Array of uncertainty values
            property_values: Array of property values
            property_name: Name of property (e.g., "QED", "SA", "Vina Score")
            uncertainty_type: Type of uncertainty
            accepted_mask: Optional boolean mask for accepted samples
            save_name: Optional save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        if accepted_mask is not None:
            # Plot rejected samples
            ax.scatter(uncertainty[~accepted_mask], property_values[~accepted_mask],
                      c=NATURE_COLORS['red'], s=40, alpha=0.4,
                      label=f'Rejected (n={(~accepted_mask).sum()})',
                      edgecolors='none')
            # Plot accepted samples
            ax.scatter(uncertainty[accepted_mask], property_values[accepted_mask],
                      c=NATURE_COLORS['green'], s=50, alpha=0.7,
                      label=f'Accepted (n={accepted_mask.sum()})',
                      edgecolors='k', linewidth=0.5)
        else:
            # Density-based coloring
            from scipy.stats import gaussian_kde
            xy = np.vstack([uncertainty, property_values])
            z = gaussian_kde(xy)(xy)

            scatter = ax.scatter(uncertainty, property_values, c=z, s=50,
                               alpha=0.6, cmap='plasma',
                               edgecolors='k', linewidth=0.5)
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Point Density', fontsize=11, fontweight='bold')

        # Calculate and plot correlation
        corr = np.corrcoef(uncertainty, property_values)[0, 1]

        # Fit trend line
        z_fit = np.polyfit(uncertainty, property_values, 1)
        p = np.poly1d(z_fit)
        x_fit = np.linspace(uncertainty.min(), uncertainty.max(), 100)
        ax.plot(x_fit, p(x_fit), 'b--', linewidth=2.5,
               label=f'Linear fit (r={corr:.3f})', alpha=0.8)

        # Add correlation text
        ax.text(0.05, 0.95, f'Pearson r: {corr:.3f}',
               transform=ax.transAxes, fontsize=11, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Labels and styling
        ax.set_xlabel(f'{uncertainty_type} Uncertainty', fontsize=13, fontweight='bold')
        ax.set_ylabel(property_name, fontsize=13, fontweight='bold')
        ax.set_title(f'{uncertainty_type} Uncertainty vs {property_name}',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_name = save_name or f"uncertainty_vs_{property_name.lower().replace(' ', '_')}"
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_rejection_effectiveness(self,
                                    rejection_rates: List[float],
                                    property_improvements: List[float],
                                    property_name: str,
                                    methods: Optional[Dict[str, Tuple[List[float], List[float]]]] = None,
                                    save_name: str = "rejection_effectiveness") -> Path:
        """
        Plot rejection sampling effectiveness (rejection rate vs property improvement).

        Args:
            rejection_rates: List of rejection rates (0-100%)
            property_improvements: Corresponding property improvements
            property_name: Name of property being improved
            methods: Optional dict of baseline methods
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        # Plot GEMINI-Mol
        ax.plot(rejection_rates, property_improvements,
               marker='o', color=NATURE_COLORS['orange'],
               linewidth=2.5, markersize=8, label='GEMINI-Mol',
               alpha=0.8)

        # Plot baseline methods if provided
        if methods:
            colors = [NATURE_COLORS['blue'], NATURE_COLORS['green'],
                     NATURE_COLORS['red'], NATURE_COLORS['purple']]
            markers = ['s', '^', 'D', 'v']

            for idx, (method_name, (rates, improvements)) in enumerate(methods.items()):
                ax.plot(rates, improvements,
                       marker=markers[idx % len(markers)],
                       color=colors[idx % len(colors)],
                       linewidth=2.5, markersize=8,
                       label=method_name, alpha=0.8)

        # Add reference line (no improvement)
        ax.axhline(0, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)

        # Labels and styling
        ax.set_xlabel('Rejection Rate (%)', fontsize=13, fontweight='bold')
        ax.set_ylabel(f'{property_name} Improvement (%)', fontsize=13, fontweight='bold')
        ax.set_title('Rejection Sampling Effectiveness',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True, fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_uncertainty_evolution(self,
                                  timesteps: np.ndarray,
                                  uncertainty_values: np.ndarray,
                                  uncertainty_type: str = "Total",
                                  percentiles: Tuple[int, int, int] = (25, 50, 75),
                                  save_name: str = "uncertainty_evolution") -> Path:
        """
        Plot uncertainty evolution during diffusion timesteps.

        Args:
            timesteps: Array of diffusion timesteps
            uncertainty_values: 2D array (n_samples, n_timesteps) of uncertainties
            uncertainty_type: Type of uncertainty
            percentiles: Percentiles to plot (default: quartiles)
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 7))

        # Calculate percentiles across samples at each timestep
        p_low, p_mid, p_high = percentiles

        low = np.percentile(uncertainty_values, p_low, axis=0)
        mid = np.percentile(uncertainty_values, p_mid, axis=0)
        high = np.percentile(uncertainty_values, p_high, axis=0)
        mean = np.mean(uncertainty_values, axis=0)

        # Plot median
        ax.plot(timesteps, mid, color=NATURE_COLORS['orange'],
               linewidth=3, label=f'{p_mid}th percentile (median)', alpha=0.9)

        # Plot mean
        ax.plot(timesteps, mean, color=NATURE_COLORS['blue'],
               linewidth=2.5, linestyle='--', label='Mean', alpha=0.8)

        # Fill between percentiles
        ax.fill_between(timesteps, low, high, color=NATURE_COLORS['orange'],
                       alpha=0.3, label=f'{p_low}-{p_high}th percentile range')

        # Labels and styling
        ax.set_xlabel('Diffusion Timestep', fontsize=13, fontweight='bold')
        ax.set_ylabel(f'{uncertainty_type} Uncertainty', fontsize=13, fontweight='bold')
        ax.set_title(f'Uncertainty Evolution During Diffusion',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_calibration_curve(self,
                              predicted_uncertainties: np.ndarray,
                              actual_errors: np.ndarray,
                              n_bins: int = 10,
                              save_name: str = "calibration_curve") -> Path:
        """
        Plot uncertainty calibration curve.

        Args:
            predicted_uncertainties: Predicted uncertainty values
            actual_errors: Actual prediction errors
            n_bins: Number of bins for calibration
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 9))

        # Bin uncertainties
        bin_edges = np.percentile(predicted_uncertainties, np.linspace(0, 100, n_bins + 1))
        bin_centers = []
        bin_errors = []

        for i in range(n_bins):
            mask = (predicted_uncertainties >= bin_edges[i]) & \
                   (predicted_uncertainties < bin_edges[i + 1])

            if mask.sum() > 0:
                bin_centers.append(predicted_uncertainties[mask].mean())
                bin_errors.append(actual_errors[mask].mean())

        bin_centers = np.array(bin_centers)
        bin_errors = np.array(bin_errors)

        # Plot calibration curve
        ax.scatter(bin_centers, bin_errors, s=100, c=NATURE_COLORS['orange'],
                  edgecolors='k', linewidth=1.5, label='Observed',
                  zorder=3, alpha=0.8)

        # Plot perfect calibration line
        lims = [
            min(bin_centers.min(), bin_errors.min()),
            max(bin_centers.max(), bin_errors.max())
        ]
        ax.plot(lims, lims, 'k--', linewidth=2, label='Perfect calibration',
               alpha=0.7)

        # Add error bars
        for i in range(len(bin_centers)):
            mask = (predicted_uncertainties >= bin_edges[i]) & \
                   (predicted_uncertainties < bin_edges[i + 1])
            if mask.sum() > 0:
                std_error = actual_errors[mask].std() / np.sqrt(mask.sum())
                ax.errorbar(bin_centers[i], bin_errors[i], yerr=std_error,
                          color=NATURE_COLORS['orange'], alpha=0.6,
                          capsize=5, capthick=2)

        # Calculate calibration metrics
        calibration_error = np.mean(np.abs(bin_centers - bin_errors))
        ax.text(0.05, 0.95, f'Mean Calibration Error: {calibration_error:.4f}',
               transform=ax.transAxes, fontsize=11, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7))

        # Labels and styling
        ax.set_xlabel('Predicted Uncertainty', fontsize=13, fontweight='bold')
        ax.set_ylabel('Observed Error', fontsize=13, fontweight='bold')
        ax.set_title('Uncertainty Calibration',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def create_uncertainty_summary_table(self,
                                        uncertainty_data: Dict[str, Dict[str, Any]],
                                        save_name: str = "uncertainty_summary") -> Dict[str, Any]:
        """
        Create comprehensive uncertainty analysis summary table.

        Args:
            uncertainty_data: Dict mapping method names to uncertainty metrics
                Example: {
                    "GEMINI-Mol": {
                        "epistemic": np.array([...]),
                        "aleatoric": np.array([...]),
                        "total": np.array([...]),
                        "accepted": np.array([True, False, ...]),
                        "property_improvement": 25.3
                    }
                }
            save_name: Save name

        Returns:
            Dictionary with summary statistics and path to saved file
        """
        summary = {}

        for method_name, data in uncertainty_data.items():
            total = data['total']
            accepted_mask = data.get('accepted', np.ones(len(total), dtype=bool))

            summary[method_name] = {
                'mean_epistemic': float(np.mean(data.get('epistemic', [0]))),
                'std_epistemic': float(np.std(data.get('epistemic', [0]))),
                'mean_aleatoric': float(np.mean(data.get('aleatoric', [0]))),
                'std_aleatoric': float(np.std(data.get('aleatoric', [0]))),
                'mean_total': float(np.mean(total)),
                'std_total': float(np.std(total)),
                'rejection_rate': float((~accepted_mask).sum() / len(accepted_mask) * 100),
                'property_improvement': float(data.get('property_improvement', 0.0)),
                'n_samples': int(len(total)),
                'n_accepted': int(accepted_mask.sum())
            }

        # Save as JSON
        import json
        json_path = self.output_dir / f"{save_name}.json"
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Uncertainty summary saved to {json_path}")

        summary['json_path'] = json_path
        return summary


if __name__ == "__main__":
    # Example usage
    visualizer = UncertaintyVisualizer("test_uncertainty")

    # Generate synthetic uncertainty data
    n_samples = 500
    epistemic = np.random.gamma(2, 0.1, n_samples)
    aleatoric = np.random.gamma(2, 0.05, n_samples)
    total = epistemic + aleatoric

    # Simulate rejection sampling (reject high uncertainty)
    threshold = np.percentile(total, 70)
    accepted = total < threshold

    # Plot uncertainty decomposition
    path1 = visualizer.plot_uncertainty_decomposition(
        epistemic, aleatoric,
        labels=accepted.astype(int),
        label_names={0: "Rejected", 1: "Accepted"}
    )
    print(f"Uncertainty decomposition saved to: {path1}")

    # Plot rejection sampling
    path2 = visualizer.plot_rejection_sampling_analysis(
        total[accepted], total[~accepted],
        uncertainty_type="Total",
        threshold=threshold
    )
    print(f"Rejection sampling analysis saved to: {path2}")

    # Plot uncertainty vs property
    qed_values = 1.0 - 0.3 * (total / total.max()) + np.random.normal(0, 0.1, n_samples)
    qed_values = np.clip(qed_values, 0, 1)

    path3 = visualizer.plot_uncertainty_vs_property(
        total, qed_values, "QED",
        uncertainty_type="Total",
        accepted_mask=accepted
    )
    print(f"Uncertainty vs property saved to: {path3}")

    print("Uncertainty visualizer test completed!")
