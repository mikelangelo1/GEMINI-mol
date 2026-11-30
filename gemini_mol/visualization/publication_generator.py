"""
Publication-Ready Figure Generator for GEMINI-Mol

This module provides comprehensive publication-ready figure generation capabilities
to journal requirements, including legends, annotations, formatting,
and multi-panel figure layouts suitable for high-impact publications.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
import seaborn as sns
import pandas as pd
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings
from datetime import datetime
import logging
from PIL import Image
import io

logger = logging.getLogger(__name__)

class PublicationGenerator:
    """
    Publication-ready figure generator.
    
    This class provides comprehensive publication figure generation capabilities:
    - Multi-panel figure layouts
    - Professional legends and annotations
    - Consistent formatting and styling
    - High-resolution output
    - Figure assembly and composition
    - Publication-ready exports
    """
    
    def __init__(self, output_dir: Union[str, Path] = "publication_figures"):
        """
        Initialize the publication generator.
        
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
        
        # Setup matplotlib for Nature standards
        self._setup_nature_style()
        
    def _setup_nature_style(self):
        """Configure matplotlib for 300 DPI journal-style output."""
        plt.rcParams.update({
            'font.family': 'Arial',
            'font.size': 12,
            'font.weight': 'normal',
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
    
    def create_main_figure(self, figure_data: Dict[str, Any],
                         output_name: str = "main_figure",
                         title: str = "GEMINI-Mol: Main Results") -> Path:
        """
        Create the main publication figure with multiple panels.
        
        Args:
            figure_data: Dictionary with figure data
            output_name: Output filename (without extension)
            title: Figure title
            
        Returns:
            Path to saved figure
        """
        fig = plt.figure(figsize=(20, 16))
        
        # Create a complex layout with multiple panels
        gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
        
        # Panel A: Model Architecture
        ax_a = fig.add_subplot(gs[0, 0])
        self._create_architecture_panel(ax_a, figure_data.get('architecture', {}))
        self._add_panel_label(ax_a, 'a', 'Model Architecture')
        
        # Panel B: Training Curves
        ax_b = fig.add_subplot(gs[0, 1])
        self._create_training_panel(ax_b, figure_data.get('training', {}))
        self._add_panel_label(ax_b, 'b', 'Training Progress')
        
        # Panel C: Performance Comparison
        ax_c = fig.add_subplot(gs[0, 2:])
        self._create_performance_panel(ax_c, figure_data.get('performance', {}))
        self._add_panel_label(ax_c, 'c', 'Performance Comparison')
        
        # Panel D: Molecular Properties
        ax_d = fig.add_subplot(gs[1, :2])
        self._create_properties_panel(ax_d, figure_data.get('properties', {}))
        self._add_panel_label(ax_d, 'd', 'Molecular Properties')
        
        # Panel E: Multi-Target Analysis
        ax_e = fig.add_subplot(gs[1, 2:])
        self._create_multitarget_panel(ax_e, figure_data.get('multitarget', {}))
        self._add_panel_label(ax_e, 'e', 'Multi-Target Analysis')
        
        # Panel F: Drug-likeness Assessment
        ax_f = fig.add_subplot(gs[2, :2])
        self._create_druglikeness_panel(ax_f, figure_data.get('druglikeness', {}))
        self._add_panel_label(ax_f, 'f', 'Drug-likeness Assessment')
        
        # Panel G: Chemical Space
        ax_g = fig.add_subplot(gs[2, 2:])
        self._create_chemicalspace_panel(ax_g, figure_data.get('chemicalspace', {}))
        self._add_panel_label(ax_g, 'g', 'Chemical Space Analysis')
        
        # Panel H: Statistical Summary
        ax_h = fig.add_subplot(gs[3, :])
        self._create_statistical_panel(ax_h, figure_data.get('statistics', {}))
        self._add_panel_label(ax_h, 'h', 'Statistical Summary')
        
        # Add main title
        fig.suptitle(title, fontsize=20, fontweight='bold', y=0.95)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Main publication figure saved to {output_path}")
        return output_path
    
    def _add_panel_label(self, ax: plt.Axes, label: str, title: str):
        """Add panel label and title."""
        ax.text(-0.1, 1.1, label.upper(), transform=ax.transAxes, 
               fontsize=16, fontweight='bold', va='bottom', ha='right')
        ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    
    def _create_architecture_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create model architecture panel."""
        default_colors = [
            self.colors['light_gray'], self.colors['primary'],
            self.colors['secondary'], self.colors['accent'],
            self.colors['warning'], self.colors['neutral'],
            self.colors['light'],
        ]
        components = data.get('components', [
            {'name': 'Input', 'params': 0, 'color': self.colors['light_gray']},
            {'name': 'SE3 Trans', 'params': 2048, 'color': self.colors['primary']},
            {'name': 'Graph Conv', 'params': 1024, 'color': self.colors['secondary']},
            {'name': 'Attention', 'params': 512, 'color': self.colors['accent']},
            {'name': 'Output', 'params': 256, 'color': self.colors['warning']}
        ])

        y_positions = np.linspace(0.9, 0.1, len(components))

        for i, component in enumerate(components):
            y_pos = y_positions[i]
            color = component.get('color', default_colors[i % len(default_colors)])

            # Draw component box
            rect = Rectangle((0.1, y_pos - 0.08), 0.8, 0.16,
                           facecolor=color, alpha=0.7,
                           edgecolor='black', linewidth=1, transform=ax.transAxes)
            ax.add_patch(rect)
            
            # Add component name
            ax.text(0.5, y_pos, component['name'], ha='center', va='center',
                   fontweight='bold', fontsize=9, transform=ax.transAxes)
            
            # Add parameter count
            if component['params'] > 0:
                param_text = f"{component['params']/1000:.1f}K" if component['params'] >= 1000 else str(component['params'])
                ax.text(0.5, y_pos - 0.03, f"{param_text} params", ha='center', va='center',
                       fontsize=7, style='italic', transform=ax.transAxes)
            
            # Draw arrows
            if i < len(components) - 1:
                arrow_y_start = y_pos - 0.08
                arrow_y_end = y_positions[i+1] + 0.08
                ax.arrow(0.5, arrow_y_start, 0, arrow_y_end - arrow_y_start,
                        head_width=0.02, head_length=0.02, fc='black', ec='black',
                        transform=ax.transAxes)
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _create_training_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create training progress panel."""
        train_loss = data.get('train_loss')
        val_loss = data.get('val_loss')

        if train_loss is None or val_loss is None:
            logger.warning("Training loss data not provided - showing empty training panel")
            ax.text(0.5, 0.5, 'Training data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            return

        epochs = data.get('epochs', list(range(1, len(train_loss) + 1)))

        ax.plot(epochs, train_loss, 'o-', color=self.colors['primary'],
               linewidth=2, markersize=2, label='Training', alpha=0.8)
        ax.plot(epochs, val_loss, 's-', color=self.colors['secondary'],
               linewidth=2, markersize=2, label='Validation', alpha=0.8)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    def _create_performance_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create performance comparison panel."""
        performance_matrix = data.get('performance_matrix')

        if performance_matrix is None:
            logger.warning("Performance matrix not provided - showing empty performance panel")
            ax.text(0.5, 0.5, 'Performance data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            return

        models = data.get('models', ['GEMINI-Mol', 'GraphVAE', 'JT-VAE', 'MolGAN'])
        metrics = data.get('metrics', ['Validity', 'Uniqueness', 'Novelty', 'Drug-likeness'])
        
        im = ax.imshow(performance_matrix, cmap='RdYlBu_r', aspect='auto')
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(metrics)))
        ax.set_yticks(np.arange(len(models)))
        ax.set_xticklabels(metrics)
        ax.set_yticklabels(models)
        
        # Add text annotations
        for i in range(len(models)):
            for j in range(len(metrics)):
                text = ax.text(j, i, f'{performance_matrix[i, j]:.3f}',
                             ha="center", va="center", color="black", fontweight='bold')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Performance Score', rotation=270, labelpad=20)
    
    def _create_properties_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create molecular properties panel."""
        properties = data.get('properties')

        if properties is None:
            logger.warning("Molecular properties not provided - showing empty properties panel")
            ax.text(0.5, 0.5, 'Molecular properties not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_xlabel('Molecular Weight (Da)')
            ax.set_ylabel('LogP')
            return

        # Create scatter plot of MW vs LogP
        mw_data = properties.get('MW', [])
        logp_data = properties.get('LogP', [])

        if len(mw_data) > 0 and len(logp_data) > 0:
            ax.scatter(mw_data, logp_data, alpha=0.6, s=20, color=self.colors['primary'])
            
            # Add Lipinski boundaries
            ax.axvline(500, color=self.colors['warning'], linestyle='--', alpha=0.7, label='Lipinski MW')
            ax.axhline(5, color=self.colors['warning'], linestyle='--', alpha=0.7, label='Lipinski LogP')
            
            ax.set_xlabel('Molecular Weight (Da)')
            ax.set_ylabel('LogP')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
    
    def _create_multitarget_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create multi-target analysis panel."""
        binding_scores = data.get('binding_scores')
        multi_target_scores = data.get('multi_target_scores')

        if binding_scores is None or multi_target_scores is None:
            logger.warning("Multi-target scores not provided - showing empty multi-target panel")
            ax.text(0.5, 0.5, 'Multi-target data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_xlabel('Binding Score')
            ax.set_ylabel('Multi-Target Score')
            return

        ax.scatter(binding_scores, multi_target_scores, alpha=0.6, s=20,
                  c=binding_scores, cmap='viridis')
        
        # Add thresholds
        ax.axvline(0.7, color=self.colors['warning'], linestyle='--', alpha=0.7, label='High Affinity')
        ax.axhline(0.5, color=self.colors['warning'], linestyle='--', alpha=0.7, label='Multi-Target')
        
        ax.set_xlabel('Binding Score')
        ax.set_ylabel('Multi-Target Score')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    def _create_druglikeness_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create drug-likeness assessment panel."""
        compliance = data.get('compliance')

        if compliance is None:
            logger.warning("Drug-likeness compliance not provided - showing empty panel")
            ax.text(0.5, 0.5, 'Drug-likeness data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_ylabel('Compliance Rate')
            ax.set_ylim(0, 1.1)
            return

        rules = data.get('rules', ['Lipinski', 'Veber', 'QED', 'SA'])

        bars = ax.bar(rules, compliance, color=[self.colors['primary'], self.colors['secondary'],
                                               self.colors['accent'], self.colors['warning']],
                     alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # Add value labels
        for bar, comp in zip(bars, compliance):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{comp:.2f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel('Compliance Rate')
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3)
    
    def _create_chemicalspace_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create chemical space analysis panel."""
        pca_coords = data.get('pca_coords')

        if pca_coords is None:
            logger.warning("PCA coordinates not provided - showing empty chemical space panel")
            ax.text(0.5, 0.5, 'Chemical space data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            return

        labels = data.get('labels', ['Generated'] * len(pca_coords))

        if len(pca_coords) > 0:
            unique_labels = list(set(labels))
            colors = [self.colors['primary'], self.colors['secondary'], 
                     self.colors['accent'], self.colors['warning']][:len(unique_labels)]
            
            for i, label in enumerate(unique_labels):
                mask = [l == label for l in labels]
                ax.scatter(pca_coords[mask, 0], pca_coords[mask, 1], 
                          c=colors[i], alpha=0.6, s=20, label=label)
            
            ax.set_xlabel('PC1')
            ax.set_ylabel('PC2')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
    
    def _create_statistical_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create statistical summary panel."""
        gemini_scores = data.get('gemini_scores')
        baseline_scores = data.get('baseline_scores')

        if not gemini_scores:
            logger.warning("Statistical scores not provided - showing empty statistics panel")
            ax.text(0.5, 0.5, 'Statistical data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_ylabel('Performance Score')
            return

        metrics = data.get('metrics', ['Validity', 'Uniqueness', 'Novelty', 'Drug-likeness'])

        x = np.arange(len(metrics))

        if baseline_scores:
            # Side-by-side bars
            width = 0.35
            bars1 = ax.bar(x - width/2, gemini_scores, width, label='GEMINI-Mol',
                          color=self.colors['primary'], alpha=0.8, edgecolor='black', linewidth=0.5)
            bars2 = ax.bar(x + width/2, baseline_scores, width, label='Baseline',
                          color=self.colors['light_gray'], alpha=0.8, edgecolor='black', linewidth=0.5)
            all_bars = [bars1, bars2]
        else:
            # Single model — full-width bars
            width = 0.5
            bars1 = ax.bar(x, gemini_scores, width, label='GEMINI-Mol',
                          color=self.colors['primary'], alpha=0.8, edgecolor='black', linewidth=0.5)
            all_bars = [bars1]

        # Add value labels
        for bars in all_bars:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.2f}', ha='center', va='bottom', fontweight='bold', fontsize=8)

        ax.set_ylabel('Performance Score')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend(fontsize=10)
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3)
    
    def create_supplementary_figure(self, supplementary_data: Dict[str, Any],
                                  output_name: str = "supplementary_figure",
                                  title: str = "Supplementary Results") -> Path:
        """
        Create supplementary figure with additional results.
        
        Args:
            supplementary_data: Dictionary with supplementary data
            output_name: Output filename (without extension)
            title: Figure title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(3, 3, figsize=(18, 16))
        fig.suptitle(title, fontsize=18, fontweight='bold')
        
        # Create various supplementary panels
        panel_configs = [
            (0, 0, 'ADMET Analysis', self._create_admet_panel),
            (0, 1, 'Scaffold Diversity', self._create_scaffold_panel),
            (0, 2, 'Parameter Analysis', self._create_parameter_panel),
            (1, 0, 'Gradient Flow', self._create_gradient_panel),
            (1, 1, 'Learning Rate', self._create_lr_panel),
            (1, 2, 'Loss Landscape', self._create_landscape_panel),
            (2, 0, 'Computational Efficiency', self._create_efficiency_panel),
            (2, 1, 'Ablation Study', self._create_ablation_panel),
            (2, 2, 'Error Analysis', self._create_error_panel)
        ]
        
        for row, col, panel_title, panel_func in panel_configs:
            ax = axes[row, col]
            panel_data = supplementary_data.get(panel_title.lower().replace(' ', '_'), {})
            panel_func(ax, panel_data)
            ax.set_title(panel_title, fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Supplementary figure saved to {output_path}")
        return output_path
    
    def _create_admet_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create ADMET analysis panel."""
        admet_scores = data.get('scores')

        if admet_scores is None:
            logger.warning("ADMET scores not provided - showing empty ADMET panel")
            ax.text(0.5, 0.5, 'ADMET data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_ylabel('Score')
            ax.set_ylim(0, 1)
            return

        admet_names = data.get('names', ['Absorption', 'Distribution', 'Metabolism', 'Excretion', 'Toxicity'])

        bars = ax.bar(admet_names, admet_scores, color=self.colors['primary'], alpha=0.7)
        ax.set_ylabel('Score')
        ax.set_ylim(0, 1)
        ax.tick_params(axis='x', rotation=45)
    
    def _create_scaffold_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create scaffold diversity panel."""
        scaffold_counts = data.get('counts')

        if not scaffold_counts:
            ax.text(0.5, 0.5, 'Scaffold data not available\n(requires generated molecules)',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_ylabel('Count')
            return

        scaffold_names = [f'Scaffold {i+1}' for i in range(len(scaffold_counts))]

        bars = ax.bar(scaffold_names, scaffold_counts, color=self.colors['secondary'], alpha=0.7)
        ax.set_ylabel('Count')
        ax.tick_params(axis='x', rotation=45)
    
    def _create_parameter_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create parameter analysis panel."""
        param_magnitudes = data.get('magnitudes')

        if param_magnitudes is None:
            logger.warning("Parameter magnitudes not provided - showing empty parameter panel")
            ax.text(0.5, 0.5, 'Parameter data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_xlabel('Parameter Magnitude')
            ax.set_ylabel('Frequency')
            return

        ax.hist(param_magnitudes, bins=30, alpha=0.7, color=self.colors['accent'])
        ax.set_xlabel('Parameter Magnitude')
        ax.set_ylabel('Frequency')
        ax.set_yscale('log')
    
    def _create_gradient_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create gradient flow panel."""
        grad_norms = data.get('grad_norms')

        if grad_norms is None:
            logger.warning("Gradient norms not provided - showing empty gradient panel")
            ax.text(0.5, 0.5, 'Gradient data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Gradient Norm')
            return

        epochs = data.get('epochs', list(range(1, len(grad_norms) + 1)))

        ax.plot(epochs, grad_norms, color=self.colors['warning'], linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Gradient Norm')
        ax.set_yscale('log')
    
    def _create_lr_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create learning rate panel."""
        lr_values = data.get('lr_values')

        if lr_values is None:
            logger.warning("Learning rate values not provided - showing empty LR panel")
            ax.text(0.5, 0.5, 'Learning rate data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Learning Rate')
            return

        epochs = data.get('epochs', list(range(1, len(lr_values) + 1)))

        ax.plot(epochs, lr_values, color=self.colors['neutral'], linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Learning Rate')
        ax.set_yscale('log')
    
    def _create_landscape_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create loss landscape panel."""
        loss_surface = data.get('loss_surface')

        if loss_surface is None:
            logger.warning("Loss landscape data not provided - showing empty landscape panel")
            ax.text(0.5, 0.5, 'Loss landscape data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_xlabel('Parameter 1')
            ax.set_ylabel('Parameter 2')
            return

        # Assume loss_surface is a dict with x, y, and Z
        x = loss_surface.get('x', np.linspace(-1, 1, 50))
        y = loss_surface.get('y', np.linspace(-1, 1, 50))
        Z = loss_surface.get('Z')

        if Z is None:
            logger.warning("Loss landscape Z values not provided - showing empty panel")
            ax.text(0.5, 0.5, 'Loss landscape data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_xlabel('Parameter 1')
            ax.set_ylabel('Parameter 2')
            return

        X, Y = np.meshgrid(x, y)

        contour = ax.contourf(X, Y, Z, levels=20, cmap='viridis', alpha=0.8)
        ax.contour(X, Y, Z, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        ax.set_xlabel('Parameter 1')
        ax.set_ylabel('Parameter 2')
    
    def _create_efficiency_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create computational efficiency panel."""
        times = data.get('times')

        if not times:
            ax.text(0.5, 0.5, 'Efficiency data not available\n(requires training logs)',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_ylabel('Training Time (min)')
            return

        models = data.get('models', [f'Model {i+1}' for i in range(len(times))])

        bars = ax.bar(models, times, color=self.colors['light'], alpha=0.7)
        ax.set_ylabel('Training Time (min)')
        ax.tick_params(axis='x', rotation=45)
    
    def _create_ablation_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create ablation study panel."""
        scores = data.get('scores')

        if scores is None:
            logger.warning("Ablation scores not provided - showing empty ablation panel")
            ax.text(0.5, 0.5, 'Ablation data not available',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_ylabel('Performance')
            ax.set_ylim(0, 1)
            return

        components = data.get('components', ['Full Model', 'w/o SE3', 'w/o Attention', 'w/o Graph'])

        bars = ax.bar(components, scores, color=self.colors['primary'], alpha=0.7)
        ax.set_ylabel('Performance')
        ax.set_ylim(0, 1)
        ax.tick_params(axis='x', rotation=45)
    
    def _create_error_panel(self, ax: plt.Axes, data: Dict[str, Any]):
        """Create error analysis panel."""
        error_counts = data.get('error_counts')

        if not error_counts:
            ax.text(0.5, 0.5, 'Error analysis not available\n(requires generated molecules)',
                   ha='center', va='center', transform=ax.transAxes,
                   fontsize=10, style='italic')
            ax.set_ylabel('Count')
            return

        error_types = data.get('error_types', [f'Type {i+1}' for i in range(len(error_counts))])

        bars = ax.bar(error_types, error_counts, color=self.colors['warning'], alpha=0.7)
        ax.set_ylabel('Count')
        ax.tick_params(axis='x', rotation=45)
    
    def create_figure_legend(self, legend_data: Dict[str, Any],
                           output_name: str = "figure_legend") -> Path:
        """
        Create a standalone figure legend.
        
        Args:
            legend_data: Dictionary with legend information
            output_name: Output filename (without extension)
            
        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Create legend elements
        legend_elements = legend_data.get('elements', [
            {'label': 'GEMINI-Mol', 'color': self.colors['primary'], 'marker': 'o'},
            {'label': 'GraphVAE', 'color': self.colors['secondary'], 'marker': 's'},
            {'label': 'JT-VAE', 'color': self.colors['accent'], 'marker': '^'},
            {'label': 'MolGAN', 'color': self.colors['warning'], 'marker': 'd'}
        ])
        
        # Create dummy plots for legend
        for element in legend_elements:
            ax.plot([], [], marker=element['marker'], color=element['color'], 
                   linestyle='-', linewidth=2, markersize=8, label=element['label'])
        
        # Create legend
        legend = ax.legend(loc='center', fontsize=14, frameon=True, 
                          fancybox=False, shadow=False, ncol=2)
        legend.get_frame().set_facecolor('white')
        legend.get_frame().set_edgecolor('black')
        legend.get_frame().set_linewidth(1)
        
        ax.axis('off')
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Figure legend saved to {output_path}")
        return output_path
    
    def create_publication_package(self, all_data: Dict[str, Any],
                                 package_name: str = "publication_package") -> Dict[str, Path]:
        """
        Create a complete publication package with all figures.
        
        Args:
            all_data: Dictionary with all figure data
            package_name: Base name for the package
            
        Returns:
            Dictionary mapping figure types to output paths
        """
        paths = {}
        
        # Create main figure
        try:
            main_path = self.create_main_figure(all_data.get('main_figure', {}), 
                                              f"{package_name}_main")
            paths['main_figure'] = main_path
        except Exception as e:
            logger.error(f"Failed to create main figure: {e}")
        
        # Create supplementary figure
        try:
            supp_path = self.create_supplementary_figure(all_data.get('supplementary', {}), 
                                                       f"{package_name}_supplementary")
            paths['supplementary_figure'] = supp_path
        except Exception as e:
            logger.error(f"Failed to create supplementary figure: {e}")
        
        # Create figure legend
        try:
            legend_path = self.create_figure_legend(all_data.get('legend', {}), 
                                                  f"{package_name}_legend")
            paths['figure_legend'] = legend_path
        except Exception as e:
            logger.error(f"Failed to create figure legend: {e}")
        
        # Create publication summary
        try:
            summary_path = self._create_publication_summary(all_data, package_name)
            paths['publication_summary'] = summary_path
        except Exception as e:
            logger.error(f"Failed to create publication summary: {e}")
        
        logger.info(f"Generated {len(paths)} publication figures")
        return paths
    
    def _create_publication_summary(self, all_data: Dict[str, Any], package_name: str) -> Path:
        """Create a publication summary document."""
        summary_path = self.output_dir / f"{package_name}_summary.md"
        
        with open(summary_path, 'w') as f:
            f.write(f"# GEMINI-Mol Publication Package\n\n")
            f.write(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            f.write("## Figure Descriptions\n\n")
            f.write("### Main Figure\n")
            f.write("- **Panel A**: Model Architecture - Overview of GEMINI-Mol components\n")
            f.write("- **Panel B**: Training Progress - Loss curves and convergence\n")
            f.write("- **Panel C**: Performance Comparison - Benchmark against published baselines\n")
            f.write("- **Panel D**: Molecular Properties - Drug-likeness space analysis\n")
            f.write("- **Panel E**: Multi-Target Analysis - Dual inhibitor capabilities\n")
            f.write("- **Panel F**: Drug-likeness Assessment - Compliance with medicinal chemistry rules\n")
            f.write("- **Panel G**: Chemical Space Analysis - PCA visualization of molecular diversity\n")
            f.write("- **Panel H**: Statistical Summary - Comprehensive performance metrics\n\n")
            
            f.write("### Supplementary Figure\n")
            f.write("- ADMET property analysis\n")
            f.write("- Scaffold diversity assessment\n")
            f.write("- Parameter distribution analysis\n")
            f.write("- Gradient flow analysis\n")
            f.write("- Learning rate scheduling\n")
            f.write("- Loss landscape visualization\n")
            f.write("- Computational efficiency comparison\n")
            f.write("- Ablation study results\n")
            f.write("- Error analysis\n\n")
            
            f.write("## File Formats\n")
            f.write("- **PNG**: High-resolution images for presentations\n")
            f.write("- **PDF**: Vector graphics for publications\n")
            f.write("- **Markdown**: Figure descriptions and metadata\n\n")
            
            f.write("## Usage Instructions\n")
            f.write("1. Use main figure for primary results presentation\n")
            f.write("2. Use supplementary figure for detailed analysis\n")
            f.write("3. Use figure legend for consistent labeling\n")
            f.write("4. All figures are publication-ready at 300 DPI\n")
            f.write("5. Colors use a colourblind-safe palette\n")
        
        logger.info(f"Publication summary saved to {summary_path}")
        return summary_path


def create_publication_package(all_data: Dict[str, Any],
                             output_dir: Union[str, Path] = "publication_figures") -> Dict[str, Path]:
    """
    Convenience function to create a complete publication package.
    
    Args:
        all_data: Dictionary with all figure data
        output_dir: Output directory for figures
        
    Returns:
        Dictionary mapping figure types to output paths
    """
    generator = PublicationGenerator(output_dir)
    return generator.create_publication_package(all_data)


if __name__ == "__main__":
    # Example usage
    sample_publication_data = {
        'main_figure': {
            'architecture': {
                'components': [
                    {'name': 'Input', 'params': 0, 'color': '#E8E8E8'},
                    {'name': 'SE3 Trans', 'params': 2048, 'color': '#1f77b4'},
                    {'name': 'Graph Conv', 'params': 1024, 'color': '#ff7f0e'},
                    {'name': 'Attention', 'params': 512, 'color': '#2ca02c'},
                    {'name': 'Output', 'params': 256, 'color': '#d62728'}
                ]
            },
            'training': {
                'epochs': list(range(1, 101)),
                'train_loss': [1.0 - 0.01*i + 0.001*np.random.randn() for i in range(100)],
                'val_loss': [1.0 - 0.009*i + 0.002*np.random.randn() for i in range(100)]
            },
            'performance': {
                'models': ['GEMINI-Mol', 'GraphVAE', 'JT-VAE', 'MolGAN'],
                'metrics': ['Validity', 'Uniqueness', 'Novelty', 'Drug-likeness'],
                'performance_matrix': np.random.rand(4, 4)
            }
        },
        'supplementary': {
            'admet_analysis': {'scores': [0.85, 0.82, 0.78, 0.80, 0.75]},
            'scaffold_diversity': {'counts': [45, 32, 28, 20, 15, 10]},
            'parameter_analysis': {'magnitudes': np.random.lognormal(0, 1, 1000)}
        },
        'legend': {
            'elements': [
                {'label': 'GEMINI-Mol', 'color': '#1f77b4', 'marker': 'o'},
                {'label': 'GraphVAE', 'color': '#ff7f0e', 'marker': 's'},
                {'label': 'JT-VAE', 'color': '#2ca02c', 'marker': '^'},
                {'label': 'MolGAN', 'color': '#d62728', 'marker': 'd'}
            ]
        }
    }
    
    # Create publication package
    paths = create_publication_package(sample_publication_data)
    print(f"Generated {len(paths)} publication figures:")
    for fig_type, path in paths.items():
        print(f"  {fig_type}: {path}")
