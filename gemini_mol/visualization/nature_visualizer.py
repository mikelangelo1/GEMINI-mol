"""
Nature Journal Standard Visualizations for GEMINI-Mol

This module provides publication-quality visualization tools specifically designed
to render at 300 DPI with journal-style typography.

Features:
- High-resolution figures (300+ DPI)
- Consistent color schemes and typography
- Multi-panel figure layouts
- Statistical annotations and confidence intervals
- 3D molecular structure rendering
- Performance comparison charts
- Drug-likeness assessment plots
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle
import seaborn as sns
import pandas as pd
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings
from datetime import datetime
import logging

# 3D molecular visualization
try:
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    HAS_3D = True
except ImportError:
    HAS_3D = False
    warnings.warn("3D plotting not available. Install matplotlib with 3D support.")

# Molecular structure handling
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw, Descriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False
    warnings.warn("RDKit not available. Molecular structure visualization will be limited.")

logger = logging.getLogger(__name__)

class NatureVisualizer:
    """
    Figure toolkit for GEMINI-Mol results.
    
    This class provides comprehensive visualization capabilities designed to meet
    journal figure requirements, including formatting, color schemes,
    statistical annotations, and multi-panel layouts.
    """
    
    def __init__(self, output_dir: Union[str, Path] = "nature_figures"):
        """
        Initialize the Nature visualizer.
        
        Args:
            output_dir: Directory to save generated figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Colorblind-friendly palette
        self.colors = {
            'primary': '#1f77b4',      # Nature blue
            'secondary': '#ff7f0e',    # Nature orange
            'accent': '#2ca02c',       # Nature green
            'warning': '#d62728',      # Nature red
            'neutral': '#9467bd',      # Nature purple
            'light': '#8c564b',        # Nature brown
            'dark': '#2C3E50',         # Dark blue-gray
            'light_gray': '#E8E8E8',   # Light gray
            'medium_gray': '#B0B0B0',  # Medium gray
            'dark_gray': '#606060'     # Dark gray
        }
        
        # Typography settings
        self.font_settings = {
            'family': 'Arial',
            'size': 12,
            'weight': 'normal'
        }
        
        # Setup matplotlib for Nature standards
        self._setup_nature_style()
        
    def _setup_nature_style(self):
        """Configure matplotlib for 300 DPI journal-style output."""
        plt.rcParams.update({
            'font.family': self.font_settings['family'],
            'font.size': self.font_settings['size'],
            'font.weight': self.font_settings['weight'],
            'axes.linewidth': 1.0,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.grid': True,
            'grid.alpha': 0.3,
            'grid.linewidth': 0.5,
            'xtick.major.size': 4,
            'xtick.minor.size': 2,
            'ytick.major.size': 4,
            'ytick.minor.size': 2,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'legend.frameon': True,
            'legend.fancybox': False,
            'legend.shadow': False,
            'legend.numpoints': 1,
            'legend.scatterpoints': 1,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1,
            'axes.titlesize': 14,
            'axes.labelsize': 12,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 10,
            'figure.titlesize': 16
        })
        
        # Set color palette
        sns.set_palette([self.colors['primary'], self.colors['secondary'], 
                        self.colors['accent'], self.colors['warning'], 
                        self.colors['neutral'], self.colors['light']])
    
    def create_multi_panel_figure(self, rows: int, cols: int, 
                                 figsize: Tuple[float, float] = (12, 8),
                                 title: Optional[str] = None) -> Tuple[plt.Figure, np.ndarray]:
        """
        Create a multi-panel figure at journal figure sizes.
        
        Args:
            rows: Number of rows
            cols: Number of columns
            figsize: Figure size in inches
            title: Optional figure title
            
        Returns:
            Tuple of (figure, axes array)
        """
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        
        # Handle single subplot case
        if rows == 1 and cols == 1:
            axes = np.array([axes])
        elif rows == 1 or cols == 1:
            axes = axes.reshape(-1)
        else:
            axes = axes.flatten()
        
        # Add figure title if provided
        if title:
            fig.suptitle(title, fontsize=16, fontweight='bold', y=0.95)
        
        return fig, axes
    
    def add_statistical_annotation(self, ax: plt.Axes, x1: float, x2: float, 
                                 y: float, text: str, height: float = 0.05):
        """
        Add statistical significance annotation between two groups.
        
        Args:
            ax: Matplotlib axis
            x1, x2: X positions of the two groups
            y: Y position for the annotation
            text: Annotation text (e.g., "***", "**", "*")
            height: Height of the annotation bracket
        """
        # Draw bracket
        bracket_height = y + height
        ax.plot([x1, x1, x2, x2], [y, bracket_height, bracket_height, y], 
                'k-', linewidth=1)
        
        # Add text
        ax.text((x1 + x2) / 2, bracket_height + 0.01, text, 
                ha='center', va='bottom', fontweight='bold')
    
    def create_performance_comparison(self, data: Dict[str, List[float]], 
                                    output_name: str = "performance_comparison",
                                    title: str = "Model Performance Comparison") -> Path:
        """
        Create a comprehensive performance comparison chart.
        
        Args:
            data: Dictionary with model names as keys and metric lists as values
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = self.create_multi_panel_figure(2, 2, figsize=(16, 12), title=title)
        
        models = list(data.keys())
        metrics = ['Validity', 'Uniqueness', 'Novelty', 'Drug-likeness']
        
        # Calculate means and standard errors
        means = {model: [np.mean(data[model])] for model in models}
        stds = {model: [np.std(data[model])] for model in models}
        
        # Create bar plots for each metric
        x_pos = np.arange(len(models))
        width = 0.35
        
        for i, metric in enumerate(metrics):
            ax = axes[i]
            
            # Extract data for this metric (assuming data structure)
            metric_data = [data[model][i] if len(data[model]) > i else data[model][0] for model in models]
            metric_means = [np.mean(metric_data)]
            metric_stds = [np.std(metric_data)]
            
            # Create bar plot
            bars = ax.bar(x_pos, metric_means, width, 
                         yerr=metric_stds, capsize=5,
                         color=[self.colors['primary'], self.colors['secondary'], 
                               self.colors['accent'], self.colors['warning'], 
                               self.colors['neutral']][:len(models)],
                         alpha=0.8, edgecolor='black', linewidth=0.5)
            
            # Add value labels on bars
            for bar, mean_val in zip(bars, metric_means):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{mean_val:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax.set_xlabel('Model')
            ax.set_ylabel(metric)
            ax.set_title(f'{metric} Comparison')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(models, rotation=45, ha='right')
            ax.set_ylim(0, 1.1)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Performance comparison saved to {output_path}")
        return output_path
    
    def create_molecular_property_distribution(self, properties: Dict[str, List[float]],
                                             output_name: str = "molecular_properties",
                                             title: str = "Molecular Property Distributions") -> Path:
        """
        Create molecular property distribution plots with drug-likeness guidelines.
        
        Args:
            properties: Dictionary with property names and values
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = self.create_multi_panel_figure(2, 3, figsize=(18, 12), title=title)
        
        # Drug-likeness guidelines
        guidelines = {
            'molecular_weight': {'threshold': 500, 'label': 'Lipinski Rule (500 Da)'},
            'logp': {'threshold': 5, 'label': 'Lipinski Rule (5.0)'},
            'tpsa': {'threshold': 140, 'label': 'Rule of 5 (140 Å²)'},
            'hbd': {'threshold': 5, 'label': 'Lipinski Rule (5)'},
            'hba': {'threshold': 10, 'label': 'Lipinski Rule (10)'},
            'rotatable_bonds': {'threshold': 10, 'label': 'Rule of 5 (10)'}
        }
        
        property_names = list(properties.keys())
        colors = [self.colors['primary'], self.colors['secondary'], self.colors['accent'],
                 self.colors['warning'], self.colors['neutral'], self.colors['light']]
        
        for i, (prop_name, prop_data) in enumerate(properties.items()):
            if i >= 6:  # Limit to 6 subplots
                break
                
            ax = axes[i]
            
            # Create histogram
            n, bins, patches = ax.hist(prop_data, bins=30, alpha=0.7, 
                                     color=colors[i], edgecolor='black', linewidth=0.5)
            
            # Add guideline if available
            if prop_name in guidelines:
                threshold = guidelines[prop_name]['threshold']
                label = guidelines[prop_name]['label']
                ax.axvline(threshold, color=self.colors['warning'], 
                          linestyle='--', linewidth=2, label=label)
                ax.legend()
            
            # Calculate and display statistics
            mean_val = np.mean(prop_data)
            std_val = np.std(prop_data)
            compliance = np.mean(np.array(prop_data) < threshold) if prop_name in guidelines else None
            
            # Add statistics text
            stats_text = f'Mean: {mean_val:.1f}\nStd: {std_val:.1f}'
            if compliance is not None:
                stats_text += f'\nCompliance: {compliance:.1%}'
            
            ax.text(0.7, 0.8, stats_text, transform=ax.transAxes, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
                   fontsize=9, verticalalignment='top')
            
            ax.set_xlabel(prop_name.replace('_', ' ').title())
            ax.set_ylabel('Frequency')
            ax.set_title(f'{prop_name.replace("_", " ").title()} Distribution')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Molecular properties saved to {output_path}")
        return output_path
    
    def create_training_curves(self, training_data: Dict[str, List[float]],
                             output_name: str = "training_curves",
                             title: str = "Training Progress and Convergence") -> Path:
        """
        Create training curves with convergence analysis.
        
        Args:
            training_data: Dictionary with training metrics
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = self.create_multi_panel_figure(2, 2, figsize=(12, 9), title=title)

        # Add panel labels A-D
        panel_labels = ['A', 'B', 'C', 'D']
        for ax, label in zip(axes, panel_labels):
            ax.text(-0.12, 1.08, label, transform=ax.transAxes,
                    fontsize=16, fontweight='bold', va='bottom', ha='right')

        epochs = training_data.get('epochs', list(range(1, len(training_data.get('train_loss', [])) + 1)))
        train_loss = training_data.get('train_loss', [])
        val_loss = training_data.get('val_loss', [])
        learning_rates = training_data.get('learning_rates', [])

        # Training and validation loss
        ax1 = axes[0]
        ax1.plot(epochs, train_loss, 'o-', color=self.colors['primary'],
                linewidth=2, markersize=4, label='Training Loss')
        ax1.plot(epochs, val_loss, 's-', color=self.colors['secondary'],
                linewidth=2, markersize=4, label='Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Learning rate schedule
        ax2 = axes[1]
        ax2.plot(epochs, learning_rates, '^-', color=self.colors['accent'],
                linewidth=2, markersize=4)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)

        # Loss convergence (log scale)
        ax3 = axes[2]
        ax3.semilogy(epochs, train_loss, 'o-', color=self.colors['primary'],
                    linewidth=2, markersize=4, label='Training Loss')
        ax3.semilogy(epochs, val_loss, 's-', color=self.colors['secondary'],
                    linewidth=2, markersize=4, label='Validation Loss')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss (log scale)')
        ax3.set_title('Loss Convergence (Log Scale)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # Overfitting analysis
        ax4 = axes[3]
        if len(train_loss) == len(val_loss):
            loss_diff = np.array(val_loss) - np.array(train_loss)
            ax4.plot(epochs, loss_diff, 'o-', color=self.colors['warning'],
                    linewidth=2, markersize=4)
            ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Validation Loss - Training Loss')
            ax4.set_title('Overfitting Analysis')
            ax4.grid(True, alpha=0.3)

        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training curves saved to {output_path}")
        return output_path
    
    def create_multi_target_analysis(self, multi_target_data: Dict[str, Any],
                                   output_name: str = "multi_target_analysis",
                                   title: str = "Multi-Target Inhibitor Analysis") -> Path:
        """
        Create multi-target analysis visualizations.
        
        Args:
            multi_target_data: Dictionary with multi-target analysis data
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = self.create_multi_panel_figure(2, 3, figsize=(18, 12), title=title)
        
        # Extract data
        binding_scores = multi_target_data.get('binding_scores', [])
        multi_target_scores = multi_target_data.get('multi_target_scores', [])
        molecular_weights = multi_target_data.get('molecular_weights', [])
        logp_values = multi_target_data.get('logp_values', [])
        target_names = multi_target_data.get('target_names', ['Target 1', 'Target 2'])
        
        # 1. Binding score distribution
        ax1 = axes[0]
        ax1.hist(binding_scores, bins=20, alpha=0.7, color=self.colors['primary'], 
                edgecolor='black', linewidth=0.5)
        ax1.axvline(0.7, color=self.colors['warning'], linestyle='--', 
                   linewidth=2, label='High Affinity Threshold')
        ax1.set_xlabel('Binding Score')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Target Binding Score Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Multi-target score distribution
        ax2 = axes[1]
        ax2.hist(multi_target_scores, bins=20, alpha=0.7, color=self.colors['accent'], 
                edgecolor='black', linewidth=0.5)
        ax2.axvline(0.5, color=self.colors['warning'], linestyle='--', 
                   linewidth=2, label='Multi-Target Threshold')
        ax2.set_xlabel('Multi-Target Score')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Multi-Target Interaction Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Drug-likeness space (MW vs LogP)
        ax3 = axes[2]
        scatter = ax3.scatter(molecular_weights, logp_values, c=binding_scores, 
                            cmap='viridis', alpha=0.6, s=50)
        ax3.set_xlabel('Molecular Weight (Da)')
        ax3.set_ylabel('LogP')
        ax3.set_title('Drug-Likeness Space')
        ax3.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax3)
        cbar.set_label('Binding Score')
        
        # Add Lipinski rule boundaries
        ax3.axvline(500, color=self.colors['warning'], linestyle='--', alpha=0.7)
        ax3.axhline(5, color=self.colors['warning'], linestyle='--', alpha=0.7)
        
        # 4. Target-specific performance
        ax4 = axes[3]
        target_scores = multi_target_data.get('target_specific_scores', {})
        if target_scores:
            target_names = list(target_scores.keys())
            avg_scores = [np.mean(scores) for scores in target_scores.values()]
            bars = ax4.bar(target_names, avg_scores, 
                          color=[self.colors['primary'], self.colors['secondary']][:len(target_names)],
                          alpha=0.8, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, score in zip(bars, avg_scores):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax4.set_xlabel('Target')
        ax4.set_ylabel('Average Binding Score')
        ax4.set_title('Target-Specific Performance')
        ax4.grid(True, alpha=0.3)
        
        # 5. Multi-target vs single-target comparison
        ax5 = axes[4]
        single_target_molecules = multi_target_data.get('single_target_count', 0)
        multi_target_molecules = multi_target_data.get('multi_target_count', 0)
        
        categories = ['Single-Target', 'Multi-Target']
        counts = [single_target_molecules, multi_target_molecules]
        colors = [self.colors['light_gray'], self.colors['accent']]
        
        bars = ax5.bar(categories, counts, color=colors, alpha=0.8, 
                      edgecolor='black', linewidth=0.5)
        
        # Add value labels
        for bar, count in zip(bars, counts):
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                    f'{count}', ha='center', va='bottom', fontweight='bold')
        
        ax5.set_ylabel('Number of Molecules')
        ax5.set_title('Single vs Multi-Target Molecules')
        ax5.grid(True, alpha=0.3)
        
        # 6. Success rate analysis
        ax6 = axes[5]
        success_metrics = multi_target_data.get('success_metrics', {})
        if success_metrics:
            metrics_names = list(success_metrics.keys())
            success_rates = list(success_metrics.values())
            
            bars = ax6.bar(metrics_names, success_rates, 
                          color=self.colors['primary'], alpha=0.8,
                          edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, rate in zip(bars, success_rates):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{rate:.1%}', ha='center', va='bottom', fontweight='bold')
        
        ax6.set_ylabel('Success Rate')
        ax6.set_title('Multi-Target Success Metrics')
        ax6.set_ylim(0, 1)
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Multi-target analysis saved to {output_path}")
        return output_path
    
    def create_3d_molecular_visualization(self, coordinates: np.ndarray,
                                        bonds: Optional[List[Tuple[int, int]]] = None,
                                        atom_types: Optional[List[str]] = None,
                                        output_name: str = "3d_molecule",
                                        title: str = "3D Molecular Structure") -> Path:
        """
        Create 3D molecular structure visualization.
        
        Args:
            coordinates: Nx3 array of atomic coordinates
            bonds: List of bond tuples (atom1_idx, atom2_idx)
            atom_types: List of atom type labels
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        if not HAS_3D:
            logger.warning("3D plotting not available. Skipping 3D visualization.")
            return None
        
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Extract coordinates
        x, y, z = coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
        
        # Plot atoms
        if atom_types:
            # Color atoms by type
            unique_types = list(set(atom_types))
            colors = [self.colors['primary'], self.colors['secondary'], 
                     self.colors['accent'], self.colors['warning'], 
                     self.colors['neutral']]
            
            for i, atom_type in enumerate(unique_types):
                mask = [at == atom_type for at in atom_types]
                ax.scatter(x[mask], y[mask], z[mask], 
                          c=colors[i % len(colors)], s=100, 
                          label=atom_type, alpha=0.8)
        else:
            ax.scatter(x, y, z, c=self.colors['primary'], s=100, alpha=0.8)
        
        # Plot bonds
        if bonds:
            bond_coords = []
            for bond in bonds:
                i, j = bond
                bond_coords.append([coordinates[i], coordinates[j]])
            
            bond_collection = Line3DCollection(bond_coords, 
                                             colors=self.colors['dark_gray'],
                                             linewidths=2, alpha=0.6)
            ax.add_collection3d(bond_collection)
        
        # Set labels and title
        ax.set_xlabel('X (Å)')
        ax.set_ylabel('Y (Å)')
        ax.set_zlabel('Z (Å)')
        ax.set_title(title)
        
        # Set equal aspect ratio
        max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
        mid_x = (x.max()+x.min()) * 0.5
        mid_y = (y.max()+y.min()) * 0.5
        mid_z = (z.max()+z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Add legend if atom types are provided
        if atom_types:
            ax.legend()
        
        # Set viewing angle
        ax.view_init(elev=20, azim=45)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"3D molecular visualization saved to {output_path}")
        return output_path
    
    def create_statistical_summary(self, statistical_data: Dict[str, Dict[str, float]],
                                 output_name: str = "statistical_summary",
                                 title: str = "Statistical Analysis Summary") -> Path:
        """
        Create statistical summary with confidence intervals.
        
        Args:
            statistical_data: Dictionary with statistical metrics
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = self.create_multi_panel_figure(2, 2, figsize=(16, 12), title=title)
        
        # Extract metrics
        metrics = list(statistical_data.keys())
        means = [statistical_data[metric].get('mean', 0) for metric in metrics]
        stds = [statistical_data[metric].get('std', 0) for metric in metrics]
        ci_lows = [statistical_data[metric].get('ci_95', [0, 0])[0] for metric in metrics]
        ci_highs = [statistical_data[metric].get('ci_95', [0, 0])[1] for metric in metrics]
        
        # 1. Mean values with error bars
        ax1 = axes[0]
        x_pos = np.arange(len(metrics))
        bars = ax1.bar(x_pos, means, yerr=stds, capsize=5,
                      color=self.colors['primary'], alpha=0.8,
                      edgecolor='black', linewidth=0.5)
        
        # Add value labels
        for bar, mean_val in zip(bars, means):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + stds[bar.get_x()] + 0.01,
                    f'{mean_val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax1.set_xlabel('Metrics')
        ax1.set_ylabel('Mean Value')
        ax1.set_title('Mean Values with Standard Deviation')
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels([m.replace('_', ' ').title() for m in metrics], rotation=45, ha='right')
        ax1.grid(True, alpha=0.3)
        
        # 2. Confidence intervals
        ax2 = axes[1]
        y_pos = np.arange(len(metrics))
        ax2.errorbar(means, y_pos, xerr=[np.array(means) - np.array(ci_lows), 
                                        np.array(ci_highs) - np.array(means)],
                    fmt='o', capsize=5, capthick=2, markersize=8,
                    color=self.colors['secondary'], ecolor=self.colors['warning'])
        
        ax2.set_xlabel('Value')
        ax2.set_ylabel('Metrics')
        ax2.set_title('95% Confidence Intervals')
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([m.replace('_', ' ').title() for m in metrics])
        ax2.grid(True, alpha=0.3)
        
        # 3. Coefficient of variation
        ax3 = axes[2]
        cv = [std/mean if mean > 0 else 0 for mean, std in zip(means, stds)]
        bars = ax3.bar(x_pos, cv, color=self.colors['accent'], alpha=0.8,
                      edgecolor='black', linewidth=0.5)
        
        # Add value labels
        for bar, cv_val in zip(bars, cv):
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{cv_val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax3.set_xlabel('Metrics')
        ax3.set_ylabel('Coefficient of Variation')
        ax3.set_title('Coefficient of Variation (CV = σ/μ)')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels([m.replace('_', ' ').title() for m in metrics], rotation=45, ha='right')
        ax3.grid(True, alpha=0.3)
        
        # 4. Summary statistics table
        ax4 = axes[3]
        ax4.axis('off')
        
        # Create table data
        table_data = []
        for metric in metrics:
            stats = statistical_data[metric]
            table_data.append([
                metric.replace('_', ' ').title(),
                f"{stats.get('mean', 0):.3f}",
                f"{stats.get('std', 0):.3f}",
                f"[{stats.get('ci_95', [0, 0])[0]:.3f}, {stats.get('ci_95', [0, 0])[1]:.3f}]"
            ])
        
        table = ax4.table(cellText=table_data,
                         colLabels=['Metric', 'Mean', 'Std Dev', '95% CI'],
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 2)
        
        # Style the table
        for i in range(len(table_data) + 1):
            for j in range(4):
                cell = table[(i, j)]
                if i == 0:  # Header
                    cell.set_facecolor(self.colors['light_gray'])
                    cell.set_text_props(weight='bold')
                else:
                    cell.set_facecolor('white')
        
        ax4.set_title('Statistical Summary Table')
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Statistical summary saved to {output_path}")
        return output_path
    
    def create_publication_figure(self, figure_type: str, data: Dict[str, Any], 
                                output_name: Optional[str] = None,
                                title: Optional[str] = None) -> Path:
        """
        Create a publication-ready figure based on type.
        
        Args:
            figure_type: Type of figure to create
            data: Data for the figure
            output_name: Output filename (without extension)
            title: Figure title
            
        Returns:
            Path to saved figure
        """
        if output_name is None:
            output_name = f"{figure_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        if title is None:
            title = figure_type.replace('_', ' ').title()
        
        if figure_type == 'performance_comparison':
            return self.create_performance_comparison(data, output_name, title)
        elif figure_type == 'molecular_properties':
            return self.create_molecular_property_distribution(data, output_name, title)
        elif figure_type == 'training_curves':
            return self.create_training_curves(data, output_name, title)
        elif figure_type == 'multi_target_analysis':
            return self.create_multi_target_analysis(data, output_name, title)
        elif figure_type == 'statistical_summary':
            return self.create_statistical_summary(data, output_name, title)
        elif figure_type == '3d_molecule':
            return self.create_3d_molecular_visualization(
                data.get('coordinates'), data.get('bonds'), 
                data.get('atom_types'), output_name, title)
        else:
            raise ValueError(f"Unknown figure type: {figure_type}")
    
    def generate_all_figures(self, evaluation_data: Dict[str, Any]) -> Dict[str, Path]:
        """
        Generate all standard figures for a complete evaluation.
        
        Args:
            evaluation_data: Complete evaluation data dictionary
            
        Returns:
            Dictionary mapping figure types to output paths
        """
        figure_paths = {}
        
        # Generate each type of figure
        figure_types = [
            'performance_comparison',
            'molecular_properties', 
            'training_curves',
            'multi_target_analysis',
            'statistical_summary'
        ]
        
        for fig_type in figure_types:
            if fig_type in evaluation_data:
                try:
                    path = self.create_publication_figure(fig_type, evaluation_data[fig_type])
                    figure_paths[fig_type] = path
                except Exception as e:
                    logger.error(f"Failed to create {fig_type}: {e}")
        
        # Generate 3D molecular visualizations if coordinates are available
        if 'molecular_structures' in evaluation_data:
            structures = evaluation_data['molecular_structures']
            for i, structure in enumerate(structures[:5]):  # Limit to 5 structures
                try:
                    path = self.create_3d_molecular_visualization(
                        structure.get('coordinates'),
                        structure.get('bonds'),
                        structure.get('atom_types'),
                        f"3d_molecule_{i+1}",
                        f"3D Molecular Structure {i+1}"
                    )
                    figure_paths[f'3d_molecule_{i+1}'] = path
                except Exception as e:
                    logger.error(f"Failed to create 3D structure {i+1}: {e}")
        
        logger.info(f"Generated {len(figure_paths)} figures")
        return figure_paths


def create_nature_visualization_suite(evaluation_data: Dict[str, Any], 
                                    output_dir: Union[str, Path] = "nature_figures") -> Dict[str, Path]:
    """
    Create the complete journal-ready figure suite.
    
    Args:
        evaluation_data: Complete evaluation data
        output_dir: Output directory for figures
        
    Returns:
        Dictionary mapping figure types to output paths
    """
    visualizer = NatureVisualizer(output_dir)
    return visualizer.generate_all_figures(evaluation_data)


if __name__ == "__main__":
    # Example usage
    sample_data = {
        'performance_comparison': {
            'GEMINI-Mol': [0.95, 0.94, 0.89, 0.82],
            'GraphVAE': [0.87, 0.91, 0.84, 0.76],
            'JT-VAE': [0.92, 0.88, 0.86, 0.79],
            'MolGAN': [0.78, 0.85, 0.82, 0.71]
        },
        'molecular_properties': {
            'molecular_weight': np.random.normal(400, 100, 1000),
            'logp': np.random.normal(2.5, 1.5, 1000),
            'tpsa': np.random.normal(80, 30, 1000),
            'hbd': np.random.poisson(3, 1000),
            'hba': np.random.poisson(6, 1000),
            'rotatable_bonds': np.random.poisson(5, 1000)
        },
        'training_curves': {
            'epochs': list(range(1, 11)),
            'train_loss': [0.894, 0.895, 0.892, 0.892, 0.895, 0.891, 0.904, 0.905, 0.898, 0.892],
            'val_loss': [0.901, 0.898, 0.890, 0.893, 0.896, 0.889, 0.907, 0.908, 0.900, 0.894],
            'learning_rates': [0.001] * 4 + [0.0005] * 6
        }
    }
    
    # Create visualizations
    paths = create_nature_visualization_suite(sample_data)
    print(f"Generated {len(paths)} figures:")
    for fig_type, path in paths.items():
        print(f"  {fig_type}: {path}")
