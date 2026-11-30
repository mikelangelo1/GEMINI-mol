"""
Multi-Target Selectivity Visualization

Implements comprehensive visualization for multi-target selectivity control
as described in GEMINI-Mol paper Section 3.4 and experimental results.

Includes:
- Selectivity ratio distributions (Kd,2/Kd,1)
- Inverse temperature control analysis (β1 - β2 vs selectivity)
- Dual-target binding affinity heatmaps
- Success rate analysis for selectivity targets
- Multi-target binding distribution comparisons
- Target-specific property analysis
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


class SelectivityVisualizer:
    """
    Comprehensive multi-target selectivity visualization for GEMINI-Mol.

    Visualizes how well the model can generate molecules with controlled
    selectivity towards primary vs secondary targets using inverse temperature
    control.
    """

    def __init__(self, output_dir: Union[str, Path] = "selectivity_analysis"):
        """
        Initialize selectivity visualizer.

        Args:
            output_dir: Output directory for figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        setup_publication_style()

        logger.info(f"Selectivity visualizer initialized: {self.output_dir}")

    def plot_selectivity_ratio_distribution(self,
                                           selectivity_ratios: np.ndarray,
                                           target_selectivity: float,
                                           primary_target: str,
                                           secondary_target: str,
                                           methods: Optional[Dict[str, np.ndarray]] = None,
                                           save_name: str = "selectivity_ratio_dist") -> Path:
        """
        Plot selectivity ratio distribution (Kd,2/Kd,1).

        Args:
            selectivity_ratios: Array of selectivity ratios
            target_selectivity: Target selectivity value (e.g., 10 for 10-fold)
            primary_target: Name of primary target
            secondary_target: Name of secondary target
            methods: Optional dict of baseline methods
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 7))

        # Plot GEMINI-Mol distribution
        ax.hist(selectivity_ratios, bins=50, alpha=0.7,
               color=NATURE_COLORS['orange'], edgecolor='black',
               label=f'GEMINI-Mol (n={len(selectivity_ratios)})', density=True)

        # Plot baseline methods if provided
        if methods:
            colors = [NATURE_COLORS['blue'], NATURE_COLORS['green'],
                     NATURE_COLORS['red'], NATURE_COLORS['purple']]
            for idx, (method_name, method_ratios) in enumerate(methods.items()):
                ax.hist(method_ratios, bins=50, alpha=0.5,
                       color=colors[idx % len(colors)], edgecolor='black',
                       label=f'{method_name} (n={len(method_ratios)})',
                       density=True, histtype='step', linewidth=2)

        # Add target selectivity line
        ax.axvline(target_selectivity, color='red', linestyle='--',
                  linewidth=2.5, label=f'Target: {target_selectivity}-fold')

        # Calculate success rate (within 20% of target)
        tolerance = 0.2
        lower = target_selectivity * (1 - tolerance)
        upper = target_selectivity * (1 + tolerance)
        success_rate = np.sum((selectivity_ratios >= lower) &
                             (selectivity_ratios <= upper)) / len(selectivity_ratios) * 100

        ax.axvspan(lower, upper, alpha=0.2, color='green',
                  label=f'±20% target zone\n(success: {success_rate:.1f}%)')

        # Labels and styling
        ax.set_xlabel(f'Selectivity Ratio (K$_{{d,{secondary_target}}}$/K$_{{d,{primary_target}}}$)',
                     fontsize=13, fontweight='bold')
        ax.set_ylabel('Density', fontsize=13, fontweight='bold')
        ax.set_title(f'Selectivity Distribution: {primary_target} over {secondary_target}',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True, fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')

        # Add statistics text box
        stats_text = f'Mean: {np.mean(selectivity_ratios):.2f}\n'
        stats_text += f'Median: {np.median(selectivity_ratios):.2f}\n'
        stats_text += f'Std: {np.std(selectivity_ratios):.2f}'
        ax.text(0.98, 0.97, stats_text, transform=ax.transAxes,
               fontsize=10, verticalalignment='top', horizontalalignment='right',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_temperature_control_analysis(self,
                                         temperature_diffs: np.ndarray,
                                         selectivity_ratios: np.ndarray,
                                         primary_target: str,
                                         secondary_target: str,
                                         save_name: str = "temperature_control") -> Path:
        """
        Plot inverse temperature control (β1 - β2) vs selectivity.

        Args:
            temperature_diffs: Array of β1 - β2 values
            selectivity_ratios: Corresponding selectivity ratios
            primary_target: Primary target name
            secondary_target: Secondary target name
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        # Scatter plot with density-based coloring
        from scipy.stats import gaussian_kde

        # Calculate point density for coloring
        xy = np.vstack([temperature_diffs, selectivity_ratios])
        z = gaussian_kde(xy)(xy)

        scatter = ax.scatter(temperature_diffs, selectivity_ratios,
                           c=z, s=50, alpha=0.6, cmap='viridis',
                           edgecolors='k', linewidth=0.5)

        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, label='Point Density')
        cbar.set_label('Point Density', fontsize=11, fontweight='bold')

        # Fit and plot trend line
        if len(temperature_diffs) > 10:
            z_fit = np.polyfit(temperature_diffs, selectivity_ratios, 2)
            p = np.poly1d(z_fit)
            x_fit = np.linspace(temperature_diffs.min(), temperature_diffs.max(), 100)
            ax.plot(x_fit, p(x_fit), 'r--', linewidth=2.5,
                   label='Polynomial fit', alpha=0.8)

            # Calculate correlation
            corr = np.corrcoef(temperature_diffs, selectivity_ratios)[0, 1]
            ax.text(0.05, 0.95, f'Correlation: {corr:.3f}',
                   transform=ax.transAxes, fontsize=11, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Labels and styling
        ax.set_xlabel(r'$\beta_1 - \beta_2$ (Temperature Difference)',
                     fontsize=13, fontweight='bold')
        ax.set_ylabel(f'Selectivity Ratio (K$_{{d,{secondary_target}}}$/K$_{{d,{primary_target}}}$)',
                     fontsize=13, fontweight='bold')
        ax.set_title(f'Inverse Temperature Control: {primary_target}/{secondary_target}',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_dual_target_affinity_heatmap(self,
                                         primary_affinities: np.ndarray,
                                         secondary_affinities: np.ndarray,
                                         primary_target: str,
                                         secondary_target: str,
                                         target_selectivity: Optional[float] = None,
                                         save_name: str = "dual_target_heatmap") -> Path:
        """
        Plot 2D heatmap of dual-target binding affinities.

        Args:
            primary_affinities: Binding affinities to primary target
            secondary_affinities: Binding affinities to secondary target
            primary_target: Primary target name
            secondary_target: Secondary target name
            target_selectivity: Optional target selectivity line
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 9))

        # Create 2D histogram
        hist, xedges, yedges = np.histogram2d(
            primary_affinities, secondary_affinities,
            bins=50, density=True
        )

        # Plot heatmap
        im = ax.imshow(hist.T, origin='lower', aspect='auto',
                      extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
                      cmap='YlOrRd', interpolation='gaussian')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, label='Density')
        cbar.set_label('Density', fontsize=11, fontweight='bold')

        # Add scatter points on top
        ax.scatter(primary_affinities, secondary_affinities,
                  c='blue', s=10, alpha=0.3, edgecolors='none')

        # Add diagonal line (equal affinity)
        lims = [
            np.min([ax.get_xlim(), ax.get_ylim()]),
            np.max([ax.get_xlim(), ax.get_ylim()])
        ]
        ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=2, label='Equal affinity')

        # Add target selectivity line if provided
        if target_selectivity is not None:
            x_range = np.linspace(*ax.get_xlim(), 100)
            # For selectivity S, Kd,2/Kd,1 = S, so binding affinity relationship
            # depends on the affinity definition (higher = better or lower = better)
            # Assuming negative binding energy (lower = better binding)
            ax.plot(x_range, x_range - np.log10(target_selectivity), 'r--',
                   linewidth=2.5, label=f'{target_selectivity}-fold selectivity',
                   alpha=0.8)

        # Labels and styling
        ax.set_xlabel(f'{primary_target} Binding Affinity (kcal/mol)',
                     fontsize=13, fontweight='bold')
        ax.set_ylabel(f'{secondary_target} Binding Affinity (kcal/mol)',
                     fontsize=13, fontweight='bold')
        ax.set_title(f'Dual-Target Binding Affinity Distribution',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_selectivity_success_rate(self,
                                     selectivity_targets: List[float],
                                     success_rates: Dict[str, List[float]],
                                     tolerance: float = 0.2,
                                     save_name: str = "selectivity_success_rate") -> Path:
        """
        Plot success rates across different selectivity targets.

        Args:
            selectivity_targets: List of target selectivity values (e.g., [5, 10, 50, 100])
            success_rates: Dict mapping method names to success rate lists
            tolerance: Tolerance for success (default: 20%)
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 7))

        # Plot each method
        colors = [NATURE_COLORS['orange'], NATURE_COLORS['blue'],
                 NATURE_COLORS['green'], NATURE_COLORS['red']]
        markers = ['o', 's', '^', 'D']

        for idx, (method_name, rates) in enumerate(success_rates.items()):
            color = colors[idx % len(colors)]
            marker = markers[idx % len(markers)]

            ax.plot(selectivity_targets, rates, marker=marker,
                   color=color, linewidth=2.5, markersize=8,
                   label=method_name, alpha=0.8)

        # Add reference lines
        ax.axhline(50, color='gray', linestyle=':', linewidth=1.5, alpha=0.5)
        ax.text(selectivity_targets[0], 52, '50% success',
               fontsize=9, color='gray')

        # Labels and styling
        ax.set_xlabel('Target Selectivity (fold)', fontsize=13, fontweight='bold')
        ax.set_ylabel(f'Success Rate (%) [±{int(tolerance*100)}% tolerance]',
                     fontsize=13, fontweight='bold')
        ax.set_title('Selectivity Control Success Rate',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True, fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim([0, 105])

        # Use log scale for x-axis if targets span large range
        if max(selectivity_targets) / min(selectivity_targets) > 10:
            ax.set_xscale('log')
            ax.set_xticks(selectivity_targets)
            ax.set_xticklabels([str(int(x)) for x in selectivity_targets])

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_multi_target_comparison(self,
                                    target_affinities: Dict[str, np.ndarray],
                                    target_names: List[str],
                                    primary_target: str,
                                    save_name: str = "multi_target_comparison") -> Path:
        """
        Plot violin comparison of affinities across multiple targets.

        Args:
            target_affinities: Dict mapping target names to affinity arrays
            target_names: Ordered list of target names
            primary_target: Name of primary target (highlighted)
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(12, 7))

        # Prepare data
        data = [target_affinities[target] for target in target_names]
        positions = range(len(target_names))

        # Create violin plot
        parts = ax.violinplot(data, positions=positions,
                             showmeans=True, showmedians=True, showextrema=True)

        # Color violins - highlight primary target
        for i, pc in enumerate(parts['bodies']):
            if target_names[i] == primary_target:
                pc.set_facecolor(NATURE_COLORS['orange'])
                pc.set_alpha(0.9)
            else:
                pc.set_facecolor(NATURE_COLORS['blue'])
                pc.set_alpha(0.6)
            pc.set_edgecolor('black')
            pc.set_linewidth(1.5)

        # Add box plots on top for quartile info
        bp = ax.boxplot(data, positions=positions, widths=0.15,
                       patch_artist=False, showcaps=False,
                       whiskerprops=dict(linewidth=1.5, color='black'),
                       medianprops=dict(linewidth=2, color='red'))

        # Labels and styling
        ax.set_xticks(positions)
        ax.set_xticklabels(target_names, rotation=45, ha='right', fontsize=11)
        ax.set_ylabel('Binding Affinity (kcal/mol)', fontsize=13, fontweight='bold')
        ax.set_title('Multi-Target Binding Affinity Distribution',
                    fontsize=15, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor=NATURE_COLORS['orange'], alpha=0.9,
                 edgecolor='black', label=f'Primary: {primary_target}'),
            Patch(facecolor=NATURE_COLORS['blue'], alpha=0.6,
                 edgecolor='black', label='Secondary targets')
        ]
        ax.legend(handles=legend_elements, loc='best', frameon=True, shadow=True)

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_selectivity_vs_property(self,
                                    selectivity_ratios: np.ndarray,
                                    property_values: np.ndarray,
                                    property_name: str,
                                    primary_target: str,
                                    secondary_target: str,
                                    save_name: Optional[str] = None) -> Path:
        """
        Plot selectivity ratio vs molecular property (e.g., QED, SA, MW).

        Args:
            selectivity_ratios: Array of selectivity ratios
            property_values: Array of property values
            property_name: Name of property (e.g., "QED", "SA", "MW")
            primary_target: Primary target name
            secondary_target: Secondary target name
            save_name: Optional save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        # Scatter plot with density coloring
        from scipy.stats import gaussian_kde
        xy = np.vstack([property_values, selectivity_ratios])
        z = gaussian_kde(xy)(xy)

        scatter = ax.scatter(property_values, selectivity_ratios,
                           c=z, s=50, alpha=0.6, cmap='plasma',
                           edgecolors='k', linewidth=0.5)

        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Point Density', fontsize=11, fontweight='bold')

        # Calculate correlation
        corr = np.corrcoef(property_values, selectivity_ratios)[0, 1]
        ax.text(0.05, 0.95, f'Pearson r: {corr:.3f}',
               transform=ax.transAxes, fontsize=11, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Labels and styling
        ax.set_xlabel(property_name, fontsize=13, fontweight='bold')
        ax.set_ylabel(f'Selectivity Ratio (K$_{{d,{secondary_target}}}$/K$_{{d,{primary_target}}}$)',
                     fontsize=13, fontweight='bold')
        ax.set_title(f'Selectivity vs {property_name}',
                    fontsize=15, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_name = save_name or f"selectivity_vs_{property_name.lower()}"
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def create_selectivity_summary_table(self,
                                        selectivity_data: Dict[str, Dict[str, Any]],
                                        save_name: str = "selectivity_summary") -> Dict[str, Any]:
        """
        Create comprehensive selectivity summary table.

        Args:
            selectivity_data: Dict mapping method names to selectivity metrics
                Example: {
                    "GEMINI-Mol": {
                        "target_pair": "ABL1/SRC",
                        "selectivity_ratios": np.array([...]),
                        "target_selectivity": 10,
                        "tolerance": 0.2
                    }
                }
            save_name: Save name

        Returns:
            Dictionary with summary statistics and path to saved file
        """
        summary = {}

        for method_name, data in selectivity_data.items():
            ratios = data['selectivity_ratios']
            target = data['target_selectivity']
            tolerance = data.get('tolerance', 0.2)

            # Calculate success rate
            lower = target * (1 - tolerance)
            upper = target * (1 + tolerance)
            success_rate = np.sum((ratios >= lower) & (ratios <= upper)) / len(ratios) * 100

            # Calculate statistics
            summary[method_name] = {
                'target_pair': data['target_pair'],
                'target_selectivity': target,
                'mean_selectivity': float(np.mean(ratios)),
                'median_selectivity': float(np.median(ratios)),
                'std_selectivity': float(np.std(ratios)),
                'success_rate': float(success_rate),
                'n_molecules': int(len(ratios)),
                'within_2x': float(np.sum((ratios >= target/2) & (ratios <= target*2)) / len(ratios) * 100),
                'within_5x': float(np.sum((ratios >= target/5) & (ratios <= target*5)) / len(ratios) * 100)
            }

        # Save as JSON
        import json
        json_path = self.output_dir / f"{save_name}.json"
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Selectivity summary saved to {json_path}")

        # Save as LaTeX table
        latex_path = self.output_dir / f"{save_name}.tex"
        with open(latex_path, 'w') as f:
            f.write("\\begin{table}[h]\n")
            f.write("\\centering\n")
            f.write("\\caption{Multi-Target Selectivity Results}\n")
            f.write("\\label{tab:selectivity}\n")
            f.write("\\begin{tabular}{lcccccc}\n")
            f.write("\\toprule\n")
            f.write("Method & Target Pair & Target & Mean ± Std & Success (\\%) & Within 2x (\\%) & Within 5x (\\%) \\\\\n")
            f.write("\\midrule\n")

            for method, stats in summary.items():
                f.write(f"{method} & {stats['target_pair']} & {stats['target_selectivity']:.0f} & ")
                f.write(f"{stats['mean_selectivity']:.2f} ± {stats['std_selectivity']:.2f} & ")
                f.write(f"{stats['success_rate']:.1f} & {stats['within_2x']:.1f} & {stats['within_5x']:.1f} \\\\\n")

            f.write("\\bottomrule\n")
            f.write("\\end{tabular}\n")
            f.write("\\end{table}\n")

        logger.info(f"LaTeX table saved to {latex_path}")

        summary['json_path'] = json_path
        summary['latex_path'] = latex_path
        return summary


if __name__ == "__main__":
    # Example usage
    visualizer = SelectivityVisualizer("test_selectivity")

    # Generate synthetic selectivity data
    n_samples = 500
    target_selectivity = 10.0

    # GEMINI-Mol: centered around target with some variance
    gemini_ratios = np.random.lognormal(np.log(target_selectivity), 0.5, n_samples)

    # Baseline: random selectivity
    baseline_ratios = np.random.lognormal(np.log(5), 1.0, n_samples)

    # Plot selectivity distribution
    path = visualizer.plot_selectivity_ratio_distribution(
        gemini_ratios,
        target_selectivity=10.0,
        primary_target="ABL1",
        secondary_target="SRC",
        methods={"Baseline": baseline_ratios}
    )
    print(f"Selectivity distribution saved to: {path}")

    # Plot temperature control
    temp_diffs = np.random.uniform(-2, 2, n_samples)
    path2 = visualizer.plot_temperature_control_analysis(
        temp_diffs,
        gemini_ratios,
        "ABL1",
        "SRC"
    )
    print(f"Temperature control saved to: {path2}")

    # Create summary table
    summary = visualizer.create_selectivity_summary_table({
        "GEMINI-Mol": {
            "target_pair": "ABL1/SRC",
            "selectivity_ratios": gemini_ratios,
            "target_selectivity": 10.0,
            "tolerance": 0.2
        },
        "Baseline": {
            "target_pair": "ABL1/SRC",
            "selectivity_ratios": baseline_ratios,
            "target_selectivity": 10.0,
            "tolerance": 0.2
        }
    })
    print(f"Summary: {summary}")
