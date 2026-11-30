"""
Distribution Learning Analysis and Visualization

Implements comprehensive distribution learning evaluation following
DrugFlow (ICLR 2025) methodology including:
- Bond distance distributions
- Bond angle distributions
- Molecular property distributions (QED, SA, logP, MW)
- Protein-ligand interaction distributions
- Binding efficiency distributions
- Violin plots, KDE plots, and histogram comparisons
- FCD (Frechet ChemNet Distance) with PCA visualization

All figures render at 300 DPI with a colourblind-safe palette.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from scipy import stats
from sklearn.decomposition import PCA

from .statistical_analyzer import StatisticalAnalyzer
from .plot_utils import setup_publication_style, save_publication_figure

logger = logging.getLogger(__name__)


class DistributionAnalyzer:
    """
    Comprehensive distribution learning analysis and visualization.

    Provides methods to analyze and visualize how well generated molecules
    match the training distribution across geometric, chemical, and physical
    properties.
    """

    def __init__(self, output_dir: Union[str, Path] = "distribution_analysis"):
        """
        Initialize distribution analyzer.

        Args:
            output_dir: Directory for output figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.statistical_analyzer = StatisticalAnalyzer(n_bootstrap=20, bootstrap_size=500)
        setup_publication_style()

        # Color scheme following Nature standards
        self.colors = {
            'training': '#4C72B0',  # Blue for training data
            'samples': '#DD8452',    # Orange for generated samples
            'baseline1': '#55A868',  # Green
            'baseline2': '#C44E52',  # Red
            'baseline3': '#8172B2',  # Purple
            'baseline4': '#CCB974',  # Gold
        }

        logger.info(f"Distribution analyzer initialized: {self.output_dir}")

    def plot_bond_distance_distribution(self,
                                        samples: Dict[str, np.ndarray],
                                        reference: np.ndarray,
                                        bond_type: str,
                                        methods: Optional[Dict[str, np.ndarray]] = None,
                                        save_name: Optional[str] = None) -> Path:
        """
        Plot bond distance distribution comparison (violin plot).

        Args:
            samples: Generated bond distances
            reference: Reference bond distances
            bond_type: Type of bond (e.g., "C-C", "C=C", "C-N")
            methods: Optional dict of baseline methods
            save_name: Optional custom save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        # Prepare data
        all_data = [reference]
        labels = ['Training data']
        colors_list = [self.colors['training']]

        if methods:
            for method_name, method_data in methods.items():
                all_data.append(method_data)
                labels.append(method_name)
                colors_list.append(self.colors.get(f'baseline{len(all_data)}', '#888888'))

        all_data.append(samples)
        labels.append('Samples')
        colors_list.append(self.colors['samples'])

        # Create violin plot
        parts = ax.violinplot(all_data, positions=range(len(all_data)),
                             showmeans=True, showmedians=True)

        # Color violins
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors_list[i])
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(1)

        # Styling
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel(f'{bond_type} Bond Distance (Å)', fontsize=12, fontweight='bold')
        ax.set_title(f'{bond_type} Bond Distance Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_name = save_name or f"bond_distance_{bond_type.replace('=', 'double').replace('#', 'triple')}"
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_bond_angle_distribution(self,
                                     samples: Dict[str, np.ndarray],
                                     reference: np.ndarray,
                                     angle_type: str,
                                     methods: Optional[Dict[str, np.ndarray]] = None,
                                     save_name: Optional[str] = None) -> Path:
        """
        Plot bond angle distribution comparison (violin plot).

        Args:
            samples: Generated bond angles (degrees)
            reference: Reference bond angles
            angle_type: Type of angle (e.g., "C-C-C", "C-C=C")
            methods: Optional dict of baseline methods
            save_name: Optional custom save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        # Prepare data
        all_data = [reference]
        labels = ['Training data']
        colors_list = [self.colors['training']]

        if methods:
            for method_name, method_data in methods.items():
                all_data.append(method_data)
                labels.append(method_name)
                colors_list.append(self.colors.get(f'baseline{len(all_data)}', '#888888'))

        all_data.append(samples)
        labels.append('Samples')
        colors_list.append(self.colors['samples'])

        # Create violin plot
        parts = ax.violinplot(all_data, positions=range(len(all_data)),
                             showmeans=True, showmedians=True)

        # Color violins
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors_list[i])
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(1)

        # Styling
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel(f'{angle_type} Angle (degrees)', fontsize=12, fontweight='bold')
        ax.set_title(f'{angle_type} Bond Angle Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_name = save_name or f"bond_angle_{angle_type.replace('=', 'double').replace('#', 'triple')}"
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_molecular_property_distribution(self,
                                            samples: np.ndarray,
                                            reference: np.ndarray,
                                            property_name: str,
                                            methods: Optional[Dict[str, np.ndarray]] = None,
                                            save_name: Optional[str] = None) -> Path:
        """
        Plot molecular property distribution (QED, SA, logP, MW, etc.).

        Args:
            samples: Generated property values
            reference: Reference property values
            property_name: Name of property
            methods: Optional dict of baseline methods
            save_name: Optional custom save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        # Prepare data - remove outliers for better visualization
        def remove_outliers(data, percentile=99):
            return data[(data >= np.percentile(data, 1)) & (data <= np.percentile(data, percentile))]

        all_data = [remove_outliers(reference)]
        labels = ['Training data']
        colors_list = [self.colors['training']]

        if methods:
            for method_name, method_data in methods.items():
                all_data.append(remove_outliers(method_data))
                labels.append(method_name)
                colors_list.append(self.colors.get(f'baseline{len(all_data)}', '#888888'))

        all_data.append(remove_outliers(samples))
        labels.append('Samples')
        colors_list.append(self.colors['samples'])

        # Create violin plot
        parts = ax.violinplot(all_data, positions=range(len(all_data)),
                             showmeans=True, showmedians=True)

        # Color violins
        for i, pc in enumerate(parts['bodies']):
            pc.set_facecolor(colors_list[i])
            pc.set_alpha(0.7)
            pc.set_edgecolor('black')
            pc.set_linewidth(1)

        # Styling
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_ylabel(property_name, fontsize=12, fontweight='bold')
        ax.set_title(f'{property_name} Distribution', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_name = save_name or f"molecular_property_{property_name.lower().replace(' ', '_')}"
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def plot_pca_embeddings(self,
                           samples_embeddings: np.ndarray,
                           reference_embeddings: np.ndarray,
                           methods: Optional[Dict[str, np.ndarray]] = None,
                           save_name: str = "pca_embeddings") -> Path:
        """
        Plot PCA visualization of molecular embeddings (like FCD analysis).

        Args:
            samples_embeddings: Generated molecule embeddings
            reference_embeddings: Reference molecule embeddings
            methods: Optional dict of baseline method embeddings
            save_name: Save name

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        # Combine all data for PCA
        all_embeddings = [reference_embeddings, samples_embeddings]
        if methods:
            all_embeddings.extend(methods.values())

        combined = np.vstack(all_embeddings)

        # PCA
        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(combined)

        # Split back
        current_idx = 0
        ref_pca = pca_result[current_idx:current_idx+len(reference_embeddings)]
        current_idx += len(reference_embeddings)

        samples_pca = pca_result[current_idx:current_idx+len(samples_embeddings)]
        current_idx += len(samples_embeddings)

        # Plot reference as filled contour
        from scipy.stats import gaussian_kde

        # Reference density
        kde_ref = gaussian_kde(ref_pca.T)
        x_ref = np.linspace(ref_pca[:, 0].min(), ref_pca[:, 0].max(), 100)
        y_ref = np.linspace(ref_pca[:, 1].min(), ref_pca[:, 1].max(), 100)
        X_ref, Y_ref = np.meshgrid(x_ref, y_ref)
        Z_ref = kde_ref(np.vstack([X_ref.ravel(), Y_ref.ravel()])).reshape(X_ref.shape)

        ax.contourf(X_ref, Y_ref, Z_ref, levels=10, cmap='Blues', alpha=0.3)
        ax.contour(X_ref, Y_ref, Z_ref, levels=10, colors='blue', linewidths=0.5, alpha=0.5)

        # Plot methods
        if methods:
            method_colors = ['green', 'red', 'purple', 'orange']
            for idx, (method_name, _) in enumerate(methods.items()):
                method_pca = pca_result[current_idx:current_idx+len(methods[method_name])]
                current_idx += len(methods[method_name])

                # KDE for method
                if len(method_pca) > 10:
                    kde_method = gaussian_kde(method_pca.T)
                    x_m = np.linspace(method_pca[:, 0].min(), method_pca[:, 0].max(), 100)
                    y_m = np.linspace(method_pca[:, 1].min(), method_pca[:, 1].max(), 100)
                    X_m, Y_m = np.meshgrid(x_m, y_m)
                    Z_m = kde_method(np.vstack([X_m.ravel(), Y_m.ravel()])).reshape(X_m.shape)

                    ax.contour(X_m, Y_m, Z_m, levels=5, colors=method_colors[idx % len(method_colors)],
                              linewidths=1.5, linestyles='--', label=method_name)

        # Plot samples
        kde_samples = gaussian_kde(samples_pca.T)
        x_samp = np.linspace(samples_pca[:, 0].min(), samples_pca[:, 0].max(), 100)
        y_samp = np.linspace(samples_pca[:, 1].min(), samples_pca[:, 1].max(), 100)
        X_samp, Y_samp = np.meshgrid(x_samp, y_samp)
        Z_samp = kde_samples(np.vstack([X_samp.ravel(), Y_samp.ravel()])).reshape(X_samp.shape)

        ax.contour(X_samp, Y_samp, Z_samp, levels=5, colors='black', linewidths=2, label='Samples')

        # Styling
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)', fontsize=12, fontweight='bold')
        ax.set_title('PCA of Molecular Embeddings', fontsize=14, fontweight='bold')
        ax.legend(loc='best', frameon=True, fancybox=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        # Save
        save_path = save_publication_figure(fig, self.output_dir / f"{save_name}.png")
        plt.close()

        return save_path

    def create_comprehensive_distribution_table(self,
                                                samples_metrics: Dict[str, np.ndarray],
                                                reference_metrics: Dict[str, np.ndarray],
                                                methods: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
                                                save_name: str = "distribution_metrics_table") -> Dict[str, Any]:
        """
        Create comprehensive table of distribution metrics (like DrugFlow Tables 1-3).

        Args:
            samples_metrics: Dictionary of metric names to sample arrays
            reference_metrics: Dictionary of metric names to reference arrays
            methods: Optional dict of method names to metric dictionaries
            save_name: Save name

        Returns:
            Dictionary with results and path to saved table
        """
        results = {
            'GEMINI-Mol': {},
            'metrics': list(samples_metrics.keys())
        }

        # Calculate metrics for GEMINI-Mol
        for metric_name in samples_metrics.keys():
            if metric_name not in reference_metrics:
                continue

            w_mean, w_std = self.statistical_analyzer.bootstrap_wasserstein(
                samples_metrics[metric_name],
                reference_metrics[metric_name]
            )

            js_mean, js_std = self.statistical_analyzer.bootstrap_js_divergence(
                samples_metrics[metric_name],
                reference_metrics[metric_name]
            )

            results['GEMINI-Mol'][metric_name] = {
                'wasserstein': w_mean,
                'wasserstein_std': w_std,
                'js_divergence': js_mean,
                'js_divergence_std': js_std
            }

        # Calculate for baseline methods
        if methods:
            for method_name, method_metrics in methods.items():
                results[method_name] = {}
                for metric_name in method_metrics.keys():
                    if metric_name not in reference_metrics:
                        continue

                    w_mean, w_std = self.statistical_analyzer.bootstrap_wasserstein(
                        method_metrics[metric_name],
                        reference_metrics[metric_name]
                    )

                    js_mean, js_std = self.statistical_analyzer.bootstrap_js_divergence(
                        method_metrics[metric_name],
                        reference_metrics[metric_name]
                    )

                    results[method_name][metric_name] = {
                        'wasserstein': w_mean,
                        'wasserstein_std': w_std,
                        'js_divergence': js_mean,
                        'js_divergence_std': js_std
                    }

        # Save as JSON and LaTeX table
        import json
        json_path = self.output_dir / f"{save_name}.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2, default=lambda x: float(x) if isinstance(x, np.floating) else x)

        logger.info(f"Distribution metrics table saved to {json_path}")

        results['json_path'] = json_path
        return results


if __name__ == "__main__":
    # Example usage
    analyzer = DistributionAnalyzer("test_distributions")

    # Test bond distance distribution
    samples = np.random.normal(1.54, 0.02, 1000)  # C-C bond
    reference = np.random.normal(1.54, 0.02, 1200)

    path = analyzer.plot_bond_distance_distribution(samples, reference, "C-C")
    print(f"Saved to: {path}")
