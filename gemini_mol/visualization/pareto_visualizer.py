"""
Multi-Objective Pareto Frontier Visualization

Implements comprehensive visualization for multi-objective optimization results
as described in GEMINI-Mol paper Section 3.3 and experimental results.

Includes:
- Pareto frontier visualization (2D and 3D)
- Trade-off curves between objectives
- Hypervolume indicator plots
- Dominated vs non-dominated classification
- Weight sensitivity analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import logging

from .plot_utils import setup_publication_style, save_publication_figure, NATURE_COLORS

logger = logging.getLogger(__name__)


class ParetoVisualizer:
    """
    Comprehensive Pareto frontier visualization for multi-objective molecular generation.
    """

    def __init__(self, output_dir: Union[str, Path] = "pareto_analysis"):
        """
        Initialize Pareto visualizer.

        Args:
            output_dir: Output directory for figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        setup_publication_style()

        logger.info(f"Pareto visualizer initialized: {self.output_dir}")

    def is_pareto_efficient(self, objectives: np.ndarray, minimize: List[bool] = None) -> np.ndarray:
        """
        Identify Pareto-efficient solutions.

        Args:
            objectives: Array of shape (n_samples, n_objectives)
            minimize: List indicating whether each objective should be minimized

        Returns:
            Boolean array indicating Pareto-efficient points
        """
        if minimize is None:
            minimize = [True] * objectives.shape[1]

        # Convert maximization to minimization
        adjusted_obj = objectives.copy()
        for i, is_min in enumerate(minimize):
            if not is_min:
                adjusted_obj[:, i] = -adjusted_obj[:, i]

        is_efficient = np.ones(objectives.shape[0], dtype=bool)
        for i, obj in enumerate(adjusted_obj):
            if is_efficient[i]:
                # Check if any other point dominates this one
                is_efficient[is_efficient] = np.any(adjusted_obj[is_efficient] < obj, axis=1)
                is_efficient[i] = True

        return is_efficient

    def plot_pareto_frontier_2d(self,
                               objectives: np.ndarray,
                               objective_names: Tuple[str, str],
                               minimize: Tuple[bool, bool] = (True, True),
                               weights: Optional[Dict[str, np.ndarray]] = None,
                               save_name: str = "pareto_frontier_2d") -> Path:
        """
        Plot 2D Pareto frontier.

        Args:
            objectives: Array of shape (n_samples, 2) with two objectives
            objective_names: Names of the two objectives
            minimize: Whether each objective should be minimized
            weights: Optional dict of weight settings -> objectives arrays
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        # Identify Pareto-efficient points
        is_pareto = self.is_pareto_efficient(objectives, list(minimize))

        # Plot dominated points
        dominated = ~is_pareto
        ax.scatter(objectives[dominated, 0], objectives[dominated, 1],
                  c='lightgray', s=50, alpha=0.5, label='Dominated', edgecolors='k', linewidth=0.5)

        # Plot Pareto-efficient points
        ax.scatter(objectives[is_pareto, 0], objectives[is_pareto, 1],
                  c=NATURE_COLORS['orange'], s=100, alpha=0.8, label='Pareto Optimal',
                  edgecolors='k', linewidth=1.5, marker='*')

        # Draw Pareto frontier line
        pareto_points = objectives[is_pareto]
        pareto_sorted_idx = np.argsort(pareto_points[:, 0])
        pareto_sorted = pareto_points[pareto_sorted_idx]

        ax.plot(pareto_sorted[:, 0], pareto_sorted[:, 1],
               'r--', linewidth=2, alpha=0.7, label='Pareto Frontier')

        # Plot different weight settings if provided
        if weights is not None:
            colors = ['blue', 'green', 'purple', 'brown']
            markers = ['o', 's', '^', 'D']
            for idx, (weight_label, weight_obj) in enumerate(weights.items()):
                color = colors[idx % len(colors)]
                marker = markers[idx % len(markers)]
                ax.scatter(weight_obj[:, 0], weight_obj[:, 1],
                          c=color, s=60, alpha=0.7, label=weight_label,
                          marker=marker, edgecolors='k', linewidth=0.5)

        # Labels and styling
        ax.set_xlabel(f"{objective_names[0]} {'↓' if minimize[0] else '↑'}",
                     fontsize=13, fontweight='bold')
        ax.set_ylabel(f"{objective_names[1]} {'↓' if minimize[1] else '↑'}",
                     fontsize=13, fontweight='bold')
        ax.set_title('Pareto Frontier: Multi-Objective Optimization',
                    fontsize=15, fontweight='bold')
        ax.legend(loc='best', frameon=True, shadow=True, fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_pareto_frontier_3d(self,
                               objectives: np.ndarray,
                               objective_names: Tuple[str, str, str],
                               minimize: Tuple[bool, bool, bool] = (True, True, True),
                               save_name: str = "pareto_frontier_3d") -> Path:
        """
        Plot 3D Pareto frontier.

        Args:
            objectives: Array of shape (n_samples, 3) with three objectives
            objective_names: Names of the three objectives
            minimize: Whether each objective should be minimized
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')

        # Identify Pareto-efficient points
        is_pareto = self.is_pareto_efficient(objectives, list(minimize))

        # Plot dominated points
        dominated = ~is_pareto
        ax.scatter(objectives[dominated, 0], objectives[dominated, 1], objectives[dominated, 2],
                  c='lightgray', s=30, alpha=0.3, label='Dominated')

        # Plot Pareto-efficient points
        ax.scatter(objectives[is_pareto, 0], objectives[is_pareto, 1], objectives[is_pareto, 2],
                  c=NATURE_COLORS['orange'], s=100, alpha=0.9, label='Pareto Optimal',
                  edgecolors='k', linewidth=1.5, marker='*')

        # Labels
        ax.set_xlabel(f"{objective_names[0]} {'↓' if minimize[0] else '↑'}",
                     fontsize=12, fontweight='bold')
        ax.set_ylabel(f"{objective_names[1]} {'↓' if minimize[1] else '↑'}",
                     fontsize=12, fontweight='bold')
        ax.set_zlabel(f"{objective_names[2]} {'↓' if minimize[2] else '↑'}",
                     fontsize=12, fontweight='bold')
        ax.set_title('3D Pareto Frontier: Multi-Objective Optimization',
                    fontsize=14, fontweight='bold')
        ax.legend(loc='best', frameon=True)

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_objective_tradeoff(self,
                               objectives: np.ndarray,
                               objective_names: List[str],
                               save_name: str = "objective_tradeoff") -> Path:
        """
        Plot pairwise trade-off matrix for all objectives.

        Args:
            objectives: Array of shape (n_samples, n_objectives)
            objective_names: List of objective names
            save_name: Save name

        Returns:
            Path to saved figure
        """
        n_objectives = objectives.shape[1]
        fig, axes = plt.subplots(n_objectives, n_objectives, figsize=(4*n_objectives, 4*n_objectives))

        for i in range(n_objectives):
            for j in range(n_objectives):
                ax = axes[i, j] if n_objectives > 1 else axes

                if i == j:
                    # Diagonal: histogram
                    ax.hist(objectives[:, i], bins=30, color=NATURE_COLORS['blue'],
                           alpha=0.7, edgecolor='black')
                    ax.set_ylabel('Count', fontsize=10)
                else:
                    # Off-diagonal: scatter plot
                    ax.scatter(objectives[:, j], objectives[:, i],
                              c=NATURE_COLORS['blue'], s=20, alpha=0.5)

                    # Add correlation coefficient
                    corr = np.corrcoef(objectives[:, j], objectives[:, i])[0, 1]
                    ax.text(0.05, 0.95, f'r={corr:.2f}', transform=ax.transAxes,
                           fontsize=9, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

                # Labels
                if i == n_objectives - 1:
                    ax.set_xlabel(objective_names[j], fontsize=11, fontweight='bold')
                if j == 0:
                    ax.set_ylabel(objective_names[i], fontsize=11, fontweight='bold')

                ax.grid(True, alpha=0.3)

        plt.suptitle('Objective Trade-off Analysis', fontsize=16, fontweight='bold', y=0.995)
        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_weight_sensitivity(self,
                               weight_configs: Dict[str, Dict[str, Any]],
                               objective_names: List[str],
                               save_name: str = "weight_sensitivity") -> Path:
        """
        Plot sensitivity to different weight configurations.

        Args:
            weight_configs: Dict mapping weight labels to {"weights": [...], "objectives": [...], "pareto_pct": float}
            objective_names: Names of objectives
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(1, len(objective_names) + 1, figsize=(6*(len(objective_names)+1), 5))

        weight_labels = list(weight_configs.keys())
        x_pos = np.arange(len(weight_labels))

        # Plot average objective values for each weight config
        for idx, obj_name in enumerate(objective_names):
            obj_values = [np.mean(weight_configs[w]["objectives"][:, idx]) for w in weight_labels]
            obj_stds = [np.std(weight_configs[w]["objectives"][:, idx]) for w in weight_labels]

            axes[idx].bar(x_pos, obj_values, yerr=obj_stds, capsize=5,
                         color=NATURE_COLORS['blue'], alpha=0.7, edgecolor='black')
            axes[idx].set_xticks(x_pos)
            axes[idx].set_xticklabels(weight_labels, rotation=45, ha='right')
            axes[idx].set_ylabel(obj_name, fontsize=11, fontweight='bold')
            axes[idx].set_title(f'{obj_name} vs Weights', fontsize=12, fontweight='bold')
            axes[idx].grid(axis='y', alpha=0.3)

        # Plot Pareto optimality percentage
        pareto_pcts = [weight_configs[w]["pareto_pct"] for w in weight_labels]
        axes[-1].bar(x_pos, pareto_pcts, color=NATURE_COLORS['orange'],
                    alpha=0.7, edgecolor='black')
        axes[-1].set_xticks(x_pos)
        axes[-1].set_xticklabels(weight_labels, rotation=45, ha='right')
        axes[-1].set_ylabel('Pareto Optimal %', fontsize=11, fontweight='bold')
        axes[-1].set_title('Pareto Optimality Rate', fontsize=12, fontweight='bold')
        axes[-1].grid(axis='y', alpha=0.3)
        axes[-1].set_ylim([0, 100])

        plt.suptitle('Weight Configuration Sensitivity Analysis',
                    fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def calculate_pareto_metrics(self,
                                objectives: np.ndarray,
                                minimize: Optional[List[bool]] = None) -> Dict[str, float]:
        """
        Calculate comprehensive Pareto frontier metrics.

        Args:
            objectives: Array of objectives
            minimize: Whether each objective should be minimized

        Returns:
            Dictionary of metrics
        """
        if minimize is None:
            minimize = [True] * objectives.shape[1]

        is_pareto = self.is_pareto_efficient(objectives, minimize)
        n_pareto = is_pareto.sum()
        pareto_percentage = 100 * n_pareto / len(objectives)

        # Hypervolume (simple estimate - for reference point use worst values)
        ref_point = np.array([objectives[:, i].max() if minimize[i] else objectives[:, i].min()
                             for i in range(objectives.shape[1])])

        # Spacing metric (uniformity of Pareto front)
        pareto_points = objectives[is_pareto]
        if len(pareto_points) > 1:
            from scipy.spatial.distance import cdist
            distances = cdist(pareto_points, pareto_points)
            np.fill_diagonal(distances, np.inf)
            min_distances = distances.min(axis=1)
            spacing = np.std(min_distances)
        else:
            spacing = 0.0

        metrics = {
            'n_pareto': int(n_pareto),
            'pareto_percentage': float(pareto_percentage),
            'spacing': float(spacing),
            'n_total': int(len(objectives))
        }

        logger.info(f"Pareto metrics: {pareto_percentage:.1f}% optimal ({n_pareto}/{len(objectives)})")

        return metrics


if __name__ == "__main__":
    # Example usage
    visualizer = ParetoVisualizer("test_pareto")

    # Generate synthetic multi-objective data
    n_samples = 500
    obj1 = np.random.uniform(-10, 0, n_samples)  # Vina score (minimize)
    obj2 = np.random.uniform(0, 1, n_samples)    # QED (maximize)
    objectives = np.column_stack([obj1, obj2])

    # Add some correlation
    objectives[:, 1] = objectives[:, 1] - 0.3 * objectives[:, 0]/10

    # Plot
    path = visualizer.plot_pareto_frontier_2d(
        objectives,
        ("Vina Score", "QED"),
        minimize=(True, False)
    )
    print(f"Saved to: {path}")

    # Calculate metrics
    metrics = visualizer.calculate_pareto_metrics(objectives, [True, False])
    print(f"Metrics: {metrics}")
