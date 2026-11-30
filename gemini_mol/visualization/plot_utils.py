"""
Publication-Ready Plotting Utilities for GEMINI-Mol

Provides standardized plotting functions, color schemes, and styles
following common journal figure requirements and practice from
ML/Chemistry publications.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import logging

logger = logging.getLogger(__name__)

# Colorblind-friendly palette
NATURE_COLORS = {
    'blue': '#0173B2',
    'orange': '#DE8F05',
    'green': '#029E73',
    'red': '#CC78BC',
    'purple': '#CA9161',
    'brown': '#949494',
    'pink': '#ECE133',
    'grey': '#56B4E9'
}

# Color schemes for different visualization types
COLOR_SCHEMES = {
    'categorical': ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                   '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'],
    'sequential_blue': ['#f7fbff', '#deebf7', '#c6dbef', '#9ecae1', '#6baed6',
                        '#4292c6', '#2171b5', '#08519c', '#08306b'],
    'diverging': ['#b2182b', '#d6604d', '#f4a582', '#fddbc7', '#f7f7f7',
                  '#d1e5f0', '#92c5de', '#4393c3', '#2166ac'],
    'heatmap': 'viridis'
}


def setup_publication_style():
    """
    Set up matplotlib for publication-quality figures.

    Follows journal figure guidelines:
    - Font: Arial or Helvetica
    - Font size: 8pt for small text, 10-12pt for labels
    - Line width: 1-1.5pt
    - DPI: 300-600 for print
    """
    # Font settings
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10

    # Line settings
    plt.rcParams['lines.linewidth'] = 1.5
    plt.rcParams['axes.linewidth'] = 1.0
    plt.rcParams['grid.linewidth'] = 0.5

    # Figure settings
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 300
    plt.rcParams['savefig.bbox'] = 'tight'
    plt.rcParams['savefig.pad_inches'] = 0.1

    # Axes settings
    plt.rcParams['axes.spines.top'] = False
    plt.rcParams['axes.spines.right'] = False
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    plt.rcParams['grid.linestyle'] = '--'

    # Legend settings
    plt.rcParams['legend.frameon'] = True
    plt.rcParams['legend.framealpha'] = 0.8
    plt.rcParams['legend.fancybox'] = True

    logger.info("Publication style set up")


def save_publication_figure(fig: plt.Figure,
                           save_path: Path,
                           dpi: int = 300,
                           formats: List[str] = ['png', 'pdf']) -> Path:
    """
    Save figure in publication-ready formats.

    Args:
        fig: Matplotlib figure
        save_path: Path to save (without extension)
        dpi: DPI for raster formats
        formats: List of formats to save

    Returns:
        Path to primary saved file
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove extension if provided
    save_path = save_path.with_suffix('')

    saved_paths = []
    for fmt in formats:
        output_path = save_path.with_suffix(f'.{fmt}')
        fig.savefig(output_path, dpi=dpi, bbox_inches='tight',
                   facecolor='white', edgecolor='none')
        saved_paths.append(output_path)
        logger.debug(f"Saved {fmt} to {output_path}")

    return saved_paths[0]


def create_significance_heatmap(p_value_matrix: np.ndarray,
                               method_names: List[str],
                               metric_name: str,
                               ax: Optional[plt.Axes] = None) -> plt.Axes:
    """
    Create statistical significance heatmap (like DrugFlow Figures 12-14).

    Args:
        p_value_matrix: Matrix of log10(p-values)
        method_names: List of method names
        metric_name: Name of the metric
        ax: Optional axes to plot on

    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 7))

    # Plot heatmap
    im = ax.imshow(p_value_matrix, cmap='RdYlGn', aspect='auto',
                   vmin=-50, vmax=0, interpolation='nearest')

    # Set ticks
    ax.set_xticks(np.arange(len(method_names)))
    ax.set_yticks(np.arange(len(method_names)))
    ax.set_xticklabels(method_names, rotation=45, ha='right')
    ax.set_yticklabels(method_names)

    # Add text annotations
    for i in range(len(method_names)):
        for j in range(len(method_names)):
            if i == j:
                text = ax.text(j, i, '1',
                             ha="center", va="center", color="black", fontsize=9)
            else:
                p_val = p_value_matrix[i, j]
                if p_val > -2:  # p > 0.01
                    label = f'>{10**p_val:.2f}' if p_val > -5 else f'<10^{{{int(p_val)}}}'
                else:
                    label = f'<10^{{{int(p_val)}}}'
                text = ax.text(j, i, label,
                             ha="center", va="center", color="white" if p_val < -10 else "black",
                             fontsize=8)

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, label='log₁₀(p-value)')
    cbar.set_label('log₁₀(p-value)', fontsize=11, fontweight='bold')

    # Title
    ax.set_title(f'Statistical Significance: {metric_name}',
                fontsize=13, fontweight='bold', pad=15)

    plt.tight_layout()
    return ax


def create_violin_plot(data_dict: Dict[str, np.ndarray],
                       ylabel: str,
                       title: str,
                       colors: Optional[Dict[str, str]] = None,
                       ax: Optional[plt.Axes] = None,
                       show_outliers: bool = False) -> plt.Axes:
    """
    Create publication-quality violin plot.

    Args:
        data_dict: Dictionary mapping labels to data arrays
        ylabel: Y-axis label
        title: Plot title
        colors: Optional color dictionary
        ax: Optional axes
        show_outliers: Whether to show outliers

    Returns:
        Axes object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))

    labels = list(data_dict.keys())
    data = list(data_dict.values())

    # Remove outliers if requested
    if not show_outliers:
        data = [d[(d >= np.percentile(d, 1)) & (d <= np.percentile(d, 99))] for d in data]

    # Create violin plot
    parts = ax.violinplot(data, positions=range(len(labels)),
                         showmeans=True, showmedians=True, showextrema=True)

    # Color violins
    if colors is None:
        colors = {label: COLOR_SCHEMES['categorical'][i % len(COLOR_SCHEMES['categorical'])]
                 for i, label in enumerate(labels)}

    for i, pc in enumerate(parts['bodies']):
        color = colors.get(labels[i], COLOR_SCHEMES['categorical'][i % len(COLOR_SCHEMES['categorical'])])
        pc.set_facecolor(color)
        pc.set_alpha(0.7)
        pc.set_edgecolor('black')
        pc.set_linewidth(1.2)

    # Styling
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    plt.tight_layout()
    return ax


def create_multi_panel_figure(n_rows: int, n_cols: int,
                              figsize: Optional[Tuple[float, float]] = None,
                              sharex: bool = False,
                              sharey: bool = False) -> Tuple[plt.Figure, np.ndarray]:
    """
    Create multi-panel figure with consistent styling.

    Args:
        n_rows: Number of rows
        n_cols: Number of columns
        figsize: Optional figure size
        sharex: Share x-axis
        sharey: Share y-axis

    Returns:
        (figure, axes_array)
    """
    if figsize is None:
        figsize = (5 * n_cols, 4 * n_rows)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize,
                            sharex=sharex, sharey=sharey,
                            constrained_layout=True)

    # Ensure axes is always 2D array
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    # Add panel labels (A, B, C, ...)
    for idx, ax in enumerate(axes.flat):
        label = chr(65 + idx)  # A, B, C, ...
        ax.text(-0.1, 1.05, label, transform=ax.transAxes,
               fontsize=16, fontweight='bold', va='top')

    return fig, axes


def add_distribution_comparison(ax: plt.Axes,
                                samples: np.ndarray,
                                reference: np.ndarray,
                                xlabel: str,
                                bins: int = 50,
                                alpha: float = 0.6):
    """
    Add overlapping histogram/KDE comparison to axes.

    Args:
        ax: Axes to plot on
        samples: Generated samples
        reference: Reference data
        xlabel: X-axis label
        bins: Number of bins
        alpha: Transparency
    """
    # Plot histograms
    ax.hist(reference, bins=bins, alpha=alpha, color=NATURE_COLORS['blue'],
           label='Training data', density=True, edgecolor='black', linewidth=0.5)
    ax.hist(samples, bins=bins, alpha=alpha, color=NATURE_COLORS['orange'],
           label='Samples', density=True, edgecolor='black', linewidth=0.5)

    # Add KDE
    from scipy.stats import gaussian_kde
    if len(reference) > 10:
        kde_ref = gaussian_kde(reference)
        x_range = np.linspace(reference.min(), reference.max(), 200)
        ax.plot(x_range, kde_ref(x_range), color=NATURE_COLORS['blue'],
               linewidth=2, linestyle='--', alpha=0.8)

    if len(samples) > 10:
        kde_samp = gaussian_kde(samples)
        x_range = np.linspace(samples.min(), samples.max(), 200)
        ax.plot(x_range, kde_samp(x_range), color=NATURE_COLORS['orange'],
               linewidth=2, linestyle='--', alpha=0.8)

    ax.set_xlabel(xlabel, fontsize=11, fontweight='bold')
    ax.set_ylabel('Density', fontsize=11, fontweight='bold')
    ax.legend(loc='best', frameon=True)
    ax.grid(True, alpha=0.3)


def format_table_for_latex(results_dict: Dict[str, Dict[str, float]],
                          metrics: List[str],
                          save_path: Path,
                          caption: str = "",
                          label: str = "") -> Path:
    """
    Format results as LaTeX table.

    Args:
        results_dict: Dictionary of method -> metric -> value
        metrics: List of metric names
        save_path: Path to save .tex file
        caption: Table caption
        label: Table label

    Returns:
        Path to saved file
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    methods = list(results_dict.keys())

    with open(save_path, 'w') as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        if caption:
            f.write(f"\\caption{{{caption}}}\n")
        if label:
            f.write(f"\\label{{{label}}}\n")

        # Header
        f.write("\\begin{tabular}{l" + "c" * len(metrics) + "}\n")
        f.write("\\toprule\n")
        f.write("Method & " + " & ".join(metrics) + " \\\\\n")
        f.write("\\midrule\n")

        # Data rows
        for method in methods:
            values = [f"{results_dict[method].get(m, 0.0):.3f}" for m in metrics]

            # Bold best value in each column
            for i, m in enumerate(metrics):
                col_values = [results_dict[meth].get(m, float('inf')) for meth in methods]
                if results_dict[method].get(m, float('inf')) == min(col_values):
                    values[i] = f"\\textbf{{{values[i]}}}"

            f.write(f"{method} & " + " & ".join(values) + " \\\\\n")

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")

    logger.info(f"LaTeX table saved to {save_path}")
    return save_path


if __name__ == "__main__":
    # Test setup
    setup_publication_style()

    # Test violin plot
    data = {
        'Method A': np.random.normal(0, 1, 100),
        'Method B': np.random.normal(0.5, 1.2, 100),
        'Method C': np.random.normal(-0.2, 0.8, 100)
    }

    fig, ax = plt.subplots(figsize=(8, 6))
    create_violin_plot(data, 'Score', 'Test Violin Plot', ax=ax)
    save_publication_figure(fig, Path('test_violin.png'))
    plt.close()

    print("Plot utilities test completed")
