"""
Training Analysis and Model Architecture Visualizations for GEMINI-Mol

This module provides comprehensive training analysis and model architecture
visualization tools for deep learning training runs.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings
from datetime import datetime
import logging
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

class TrainingAnalyzer:
    """
    Comprehensive training analysis and model architecture visualization toolkit.
    
    This class provides advanced training analysis capabilities including:
    - Training convergence analysis
    - Model architecture visualization
    - Gradient flow analysis
    - Learning rate scheduling
    - Loss landscape visualization
    - Parameter distribution analysis
    """
    
    def __init__(self, output_dir: Union[str, Path] = "training_figures"):
        """
        Initialize the training analyzer.
        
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
    
    def create_training_convergence_analysis(self, training_data: Dict[str, Any],
                                           output_name: str = "training_convergence",
                                           title: str = "Training Convergence Analysis") -> Path:
        """
        Create comprehensive training convergence analysis plots.
        
        Args:
            training_data: Dictionary with training metrics
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        epochs = training_data.get('epochs', list(range(1, 101)))
        train_loss = training_data.get('train_loss', [])
        val_loss = training_data.get('val_loss', [])
        learning_rates = training_data.get('learning_rates', [])
        train_accuracy = training_data.get('train_accuracy', [])
        val_accuracy = training_data.get('val_accuracy', [])
        
        # 1. Training and validation loss
        ax1 = axes[0, 0]
        ax1.plot(epochs, train_loss, 'o-', color=self.colors['primary'], 
                linewidth=2, markersize=3, label='Training Loss', alpha=0.8)
        ax1.plot(epochs, val_loss, 's-', color=self.colors['secondary'], 
                linewidth=2, markersize=3, label='Validation Loss', alpha=0.8)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Learning rate schedule
        ax2 = axes[0, 1]
        ax2.plot(epochs, learning_rates, '^-', color=self.colors['accent'], 
                linewidth=2, markersize=3)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.set_title('Learning Rate Schedule')
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3)
        
        # 3. Loss convergence (log scale)
        ax3 = axes[0, 2]
        ax3.semilogy(epochs, train_loss, 'o-', color=self.colors['primary'], 
                    linewidth=2, markersize=3, label='Training Loss')
        ax3.semilogy(epochs, val_loss, 's-', color=self.colors['secondary'], 
                    linewidth=2, markersize=3, label='Validation Loss')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss (log scale)')
        ax3.set_title('Loss Convergence (Log Scale)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Training and validation accuracy
        ax4 = axes[1, 0]
        if train_accuracy and val_accuracy:
            ax4.plot(epochs, train_accuracy, 'o-', color=self.colors['primary'], 
                    linewidth=2, markersize=3, label='Training Accuracy', alpha=0.8)
            ax4.plot(epochs, val_accuracy, 's-', color=self.colors['secondary'], 
                    linewidth=2, markersize=3, label='Validation Accuracy', alpha=0.8)
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Accuracy')
            ax4.set_title('Training and Validation Accuracy')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        # 5. Overfitting analysis
        ax5 = axes[1, 1]
        if len(train_loss) == len(val_loss):
            loss_diff = np.array(val_loss) - np.array(train_loss)
            ax5.plot(epochs, loss_diff, 'o-', color=self.colors['warning'], 
                    linewidth=2, markersize=3)
            ax5.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax5.set_xlabel('Epoch')
            ax5.set_ylabel('Validation Loss - Training Loss')
            ax5.set_title('Overfitting Analysis')
            ax5.grid(True, alpha=0.3)
        
        # 6. Training efficiency
        ax6 = axes[1, 2]
        if len(train_loss) > 1:
            # Calculate loss improvement rate
            loss_improvement = np.diff(train_loss)
            ax6.plot(epochs[1:], loss_improvement, 'o-', color=self.colors['neutral'], 
                    linewidth=2, markersize=3)
            ax6.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            ax6.set_xlabel('Epoch')
            ax6.set_ylabel('Loss Improvement')
            ax6.set_title('Training Efficiency')
            ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Training convergence analysis saved to {output_path}")
        return output_path
    
    def create_model_architecture_diagram(self, model_info: Dict[str, Any],
                                        output_name: str = "model_architecture",
                                        title: str = "GEMINI-Mol Model Architecture") -> Path:
        """
        Create a model architecture diagram.
        
        Args:
            model_info: Dictionary with model architecture information
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=(16, 12))
        
        # Define architecture components
        components = model_info.get('components', [
            {'name': 'Input Layer', 'type': 'input', 'params': 0},
            {'name': 'SE3 Transformer', 'type': 'transformer', 'params': 2048000},
            {'name': 'Graph Convolution', 'type': 'conv', 'params': 1024000},
            {'name': 'Attention Pooling', 'type': 'attention', 'params': 512000},
            {'name': 'Output Heads', 'type': 'output', 'params': 256000},
        ])
        
        # Component colors
        component_colors = {
            'input': self.colors['light_gray'],
            'transformer': self.colors['primary'],
            'conv': self.colors['secondary'],
            'attention': self.colors['accent'],
            'output': self.colors['warning']
        }
        
        # Draw architecture
        y_positions = np.linspace(0.9, 0.1, len(components))
        box_width = 0.15
        box_height = 0.08
        
        for i, component in enumerate(components):
            y_pos = y_positions[i]
            color = component_colors.get(component['type'], self.colors['neutral'])
            
            # Draw component box
            rect = plt.Rectangle((0.4, y_pos - box_height/2), box_width, box_height,
                               facecolor=color, alpha=0.7, edgecolor='black', linewidth=1)
            ax.add_patch(rect)
            
            # Add component name
            ax.text(0.475, y_pos, component['name'], ha='center', va='center',
                   fontweight='bold', fontsize=10)
            
            # Add parameter count
            params = component['params']
            if params > 0:
                if params >= 1e6:
                    param_text = f"{params/1e6:.1f}M"
                elif params >= 1e3:
                    param_text = f"{params/1e3:.1f}K"
                else:
                    param_text = f"{params}"
                ax.text(0.475, y_pos - 0.03, f"{param_text} params", ha='center', va='center',
                       fontsize=8, style='italic')
            
            # Draw arrows between components
            if i < len(components) - 1:
                arrow_y_start = y_pos - box_height/2
                arrow_y_end = y_positions[i+1] + box_height/2
                ax.arrow(0.475, arrow_y_start, 0, arrow_y_end - arrow_y_start,
                        head_width=0.01, head_length=0.01, fc='black', ec='black')
        
        # Add model statistics
        total_params = sum(comp['params'] for comp in components)
        model_stats = model_info.get('statistics', {})
        
        stats_text = f"Total Parameters: {total_params/1e6:.1f}M\n"
        stats_text += f"Model Size: {model_stats.get('size_mb', 0):.1f} MB\n"
        stats_text += f"FLOPs: {model_stats.get('flops', 0)/1e9:.1f} GFLOPs"
        
        ax.text(0.7, 0.5, stats_text, ha='left', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8),
               fontsize=10)
        
        # Set plot properties
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.axis('off')
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Model architecture diagram saved to {output_path}")
        return output_path
    
    def create_parameter_distribution_analysis(self, parameter_data: Dict[str, Any],
                                             output_name: str = "parameter_distribution",
                                             title: str = "Parameter Distribution Analysis") -> Path:
        """
        Create parameter distribution analysis plots.
        
        Args:
            parameter_data: Dictionary with parameter distribution data
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # 1. Parameter magnitude distribution
        ax1 = axes[0, 0]
        param_magnitudes = parameter_data.get('magnitudes', [])
        if param_magnitudes:
            ax1.hist(param_magnitudes, bins=50, alpha=0.7, color=self.colors['primary'], 
                    edgecolor='black', linewidth=0.5)
            ax1.set_xlabel('Parameter Magnitude')
            ax1.set_ylabel('Frequency')
            ax1.set_title('Parameter Magnitude Distribution')
            ax1.set_yscale('log')
            ax1.grid(True, alpha=0.3)
        
        # 2. Gradient magnitude distribution
        ax2 = axes[0, 1]
        grad_magnitudes = parameter_data.get('gradient_magnitudes', [])
        if grad_magnitudes:
            ax2.hist(grad_magnitudes, bins=50, alpha=0.7, color=self.colors['secondary'], 
                    edgecolor='black', linewidth=0.5)
            ax2.set_xlabel('Gradient Magnitude')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Gradient Magnitude Distribution')
            ax2.set_yscale('log')
            ax2.grid(True, alpha=0.3)
        
        # 3. Layer-wise parameter count
        ax3 = axes[1, 0]
        layer_params = parameter_data.get('layer_parameters', {})
        if layer_params:
            layers = list(layer_params.keys())
            param_counts = list(layer_params.values())
            
            bars = ax3.bar(layers, param_counts, color=self.colors['accent'], 
                          alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, count in zip(bars, param_counts):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + max(param_counts)*0.01,
                        f'{count/1e3:.1f}K', ha='center', va='bottom', fontweight='bold')
            
            ax3.set_ylabel('Parameter Count')
            ax3.set_title('Layer-wise Parameter Distribution')
            ax3.tick_params(axis='x', rotation=45)
            ax3.grid(True, alpha=0.3)
        
        # 4. Parameter update ratio
        ax4 = axes[1, 1]
        update_ratios = parameter_data.get('update_ratios', [])
        if update_ratios:
            ax4.hist(update_ratios, bins=30, alpha=0.7, color=self.colors['warning'], 
                    edgecolor='black', linewidth=0.5)
            ax4.set_xlabel('Update Ratio (|Δθ|/|θ|)')
            ax4.set_ylabel('Frequency')
            ax4.set_title('Parameter Update Ratio Distribution')
            ax4.set_yscale('log')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Parameter distribution analysis saved to {output_path}")
        return output_path
    
    def create_gradient_flow_analysis(self, gradient_data: Dict[str, Any],
                                    output_name: str = "gradient_flow_analysis",
                                    title: str = "Gradient Flow Analysis") -> Path:
        """
        Create gradient flow analysis plots.
        
        Args:
            gradient_data: Dictionary with gradient flow data
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # 1. Gradient norm over time
        ax1 = axes[0, 0]
        epochs = gradient_data.get('epochs', [])
        grad_norms = gradient_data.get('gradient_norms', [])
        if epochs and grad_norms:
            ax1.plot(epochs, grad_norms, 'o-', color=self.colors['primary'], 
                    linewidth=2, markersize=3)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Gradient Norm')
            ax1.set_title('Gradient Norm Over Training')
            ax1.set_yscale('log')
            ax1.grid(True, alpha=0.3)
        
        # 2. Layer-wise gradient norms
        ax2 = axes[0, 1]
        layer_grad_norms = gradient_data.get('layer_gradient_norms', {})
        if layer_grad_norms:
            layers = list(layer_grad_norms.keys())
            norms = list(layer_grad_norms.values())
            
            bars = ax2.bar(layers, norms, color=self.colors['secondary'], 
                          alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, norm in zip(bars, norms):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + max(norms)*0.01,
                        f'{norm:.2f}', ha='center', va='bottom', fontweight='bold')
            
            ax2.set_ylabel('Gradient Norm')
            ax2.set_title('Layer-wise Gradient Norms')
            ax2.tick_params(axis='x', rotation=45)
            ax2.grid(True, alpha=0.3)
        
        # 3. Gradient variance
        ax3 = axes[1, 0]
        grad_variance = gradient_data.get('gradient_variance', [])
        if grad_variance and epochs:
            ax3.plot(epochs, grad_variance, 's-', color=self.colors['accent'], 
                    linewidth=2, markersize=3)
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Gradient Variance')
            ax3.set_title('Gradient Variance Over Training')
            ax3.set_yscale('log')
            ax3.grid(True, alpha=0.3)
        
        # 4. Gradient clipping analysis
        ax4 = axes[1, 1]
        clipping_events = gradient_data.get('clipping_events', [])
        if clipping_events and epochs:
            ax4.plot(epochs, clipping_events, '^-', color=self.colors['warning'], 
                    linewidth=2, markersize=3)
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Clipping Events')
            ax4.set_title('Gradient Clipping Events')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Gradient flow analysis saved to {output_path}")
        return output_path
    
    def create_loss_landscape_visualization(self, loss_landscape_data: Dict[str, Any],
                                          output_name: str = "loss_landscape",
                                          title: str = "Loss Landscape Visualization") -> Path:
        """
        Create loss landscape visualization.
        
        Args:
            loss_landscape_data: Dictionary with loss landscape data
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # 1. 2D Loss landscape
        ax1 = axes[0]
        x_coords = loss_landscape_data.get('x_coords')
        y_coords = loss_landscape_data.get('y_coords')
        loss_values = loss_landscape_data.get('loss_values')

        if x_coords is None or y_coords is None or loss_values is None:
            logger.warning("Loss landscape data not provided - showing empty loss landscape panel")
            ax1.text(0.5, 0.5, 'Loss landscape data not available',
                    ha='center', va='center', transform=ax1.transAxes,
                    fontsize=10, style='italic')
            ax1.set_xlabel('Parameter Direction 1')
            ax1.set_ylabel('Parameter Direction 2')
            ax1.set_title('2D Loss Landscape')
        elif len(x_coords) > 0 and len(y_coords) > 0 and loss_values.size > 0:
            X, Y = np.meshgrid(x_coords, y_coords)
            contour = ax1.contourf(X, Y, loss_values, levels=20, cmap='viridis', alpha=0.8)
            ax1.contour(X, Y, loss_values, levels=20, colors='black', alpha=0.3, linewidths=0.5)
            
            # Add colorbar
            cbar = plt.colorbar(contour, ax=ax1)
            cbar.set_label('Loss Value')
            
            ax1.set_xlabel('Parameter Direction 1')
            ax1.set_ylabel('Parameter Direction 2')
            ax1.set_title('2D Loss Landscape')
        
        # 2. Training trajectory
        ax2 = axes[1]
        trajectory_x = loss_landscape_data.get('trajectory_x', [])
        trajectory_y = loss_landscape_data.get('trajectory_y', [])
        trajectory_loss = loss_landscape_data.get('trajectory_loss', [])
        
        if trajectory_x and trajectory_y and trajectory_loss:
            # Plot trajectory
            ax2.plot(trajectory_x, trajectory_y, 'o-', color=self.colors['primary'], 
                    linewidth=2, markersize=4, alpha=0.8)
            
            # Color points by loss value
            scatter = ax2.scatter(trajectory_x, trajectory_y, c=trajectory_loss, 
                                cmap='viridis', s=100, alpha=0.8, edgecolors='black')
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax2)
            cbar.set_label('Loss Value')
            
            ax2.set_xlabel('Parameter Direction 1')
            ax2.set_ylabel('Parameter Direction 2')
            ax2.set_title('Training Trajectory')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Loss landscape visualization saved to {output_path}")
        return output_path
    
    def create_learning_rate_analysis(self, lr_data: Dict[str, Any],
                                    output_name: str = "learning_rate_analysis",
                                    title: str = "Learning Rate Analysis") -> Path:
        """
        Create learning rate analysis plots.
        
        Args:
            lr_data: Dictionary with learning rate data
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        epochs = lr_data.get('epochs', [])
        learning_rates = lr_data.get('learning_rates', [])
        
        # 1. Learning rate schedule
        ax1 = axes[0, 0]
        if epochs and learning_rates:
            ax1.plot(epochs, learning_rates, 'o-', color=self.colors['primary'], 
                    linewidth=2, markersize=3)
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Learning Rate')
            ax1.set_title('Learning Rate Schedule')
            ax1.set_yscale('log')
            ax1.grid(True, alpha=0.3)
        
        # 2. Learning rate vs loss
        ax2 = axes[0, 1]
        losses = lr_data.get('losses', [])
        if learning_rates and losses:
            ax2.scatter(learning_rates, losses, alpha=0.6, s=50, color=self.colors['secondary'])
            ax2.set_xlabel('Learning Rate')
            ax2.set_ylabel('Loss')
            ax2.set_title('Learning Rate vs Loss')
            ax2.set_xscale('log')
            ax2.grid(True, alpha=0.3)
        
        # 3. Learning rate sensitivity
        ax3 = axes[1, 0]
        lr_sensitivity = lr_data.get('sensitivity', {})
        if lr_sensitivity:
            lr_values = list(lr_sensitivity.keys())
            performance = list(lr_sensitivity.values())
            
            ax3.plot(lr_values, performance, 's-', color=self.colors['accent'], 
                    linewidth=2, markersize=4)
            ax3.set_xlabel('Learning Rate')
            ax3.set_ylabel('Performance')
            ax3.set_title('Learning Rate Sensitivity')
            ax3.set_xscale('log')
            ax3.grid(True, alpha=0.3)
        
        # 4. Learning rate warmup
        ax4 = axes[1, 1]
        warmup_epochs = lr_data.get('warmup_epochs', [])
        warmup_lr = lr_data.get('warmup_learning_rates', [])
        if warmup_epochs and warmup_lr:
            ax4.plot(warmup_epochs, warmup_lr, '^-', color=self.colors['warning'], 
                    linewidth=2, markersize=3)
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Learning Rate')
            ax4.set_title('Learning Rate Warmup')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Learning rate analysis saved to {output_path}")
        return output_path


def create_training_analysis_suite(training_data: Dict[str, Any],
                                 output_dir: Union[str, Path] = "training_figures") -> Dict[str, Path]:
    """
    Convenience function to create a complete training analysis suite.
    
    Args:
        training_data: Dictionary with training data
        output_dir: Output directory for figures
        
    Returns:
        Dictionary mapping analysis types to output paths
    """
    analyzer = TrainingAnalyzer(output_dir)
    paths = {}
    
    # Generate training convergence analysis
    if 'training_metrics' in training_data:
        try:
            path = analyzer.create_training_convergence_analysis(training_data['training_metrics'])
            paths['training_convergence'] = path
        except Exception as e:
            logger.error(f"Failed to create training convergence analysis: {e}")
    
    # Generate model architecture diagram
    if 'model_info' in training_data:
        try:
            path = analyzer.create_model_architecture_diagram(training_data['model_info'])
            paths['model_architecture'] = path
        except Exception as e:
            logger.error(f"Failed to create model architecture diagram: {e}")
    
    # Generate parameter distribution analysis
    if 'parameter_data' in training_data:
        try:
            path = analyzer.create_parameter_distribution_analysis(training_data['parameter_data'])
            paths['parameter_distribution'] = path
        except Exception as e:
            logger.error(f"Failed to create parameter distribution analysis: {e}")
    
    # Generate gradient flow analysis
    if 'gradient_data' in training_data:
        try:
            path = analyzer.create_gradient_flow_analysis(training_data['gradient_data'])
            paths['gradient_flow'] = path
        except Exception as e:
            logger.error(f"Failed to create gradient flow analysis: {e}")
    
    # Generate loss landscape visualization
    if 'loss_landscape' in training_data:
        try:
            path = analyzer.create_loss_landscape_visualization(training_data['loss_landscape'])
            paths['loss_landscape'] = path
        except Exception as e:
            logger.error(f"Failed to create loss landscape visualization: {e}")
    
    # Generate learning rate analysis
    if 'learning_rate_data' in training_data:
        try:
            path = analyzer.create_learning_rate_analysis(training_data['learning_rate_data'])
            paths['learning_rate_analysis'] = path
        except Exception as e:
            logger.error(f"Failed to create learning rate analysis: {e}")
    
    logger.info(f"Generated {len(paths)} training analysis visualizations")
    return paths


if __name__ == "__main__":
    # Example usage
    sample_training_data = {
        'training_metrics': {
            'epochs': list(range(1, 101)),
            'train_loss': [1.0 - 0.01*i + 0.001*np.random.randn() for i in range(100)],
            'val_loss': [1.0 - 0.009*i + 0.002*np.random.randn() for i in range(100)],
            'learning_rates': [0.001 * (0.95 ** i) for i in range(100)],
            'train_accuracy': [0.1 + 0.008*i + 0.01*np.random.randn() for i in range(100)],
            'val_accuracy': [0.1 + 0.007*i + 0.015*np.random.randn() for i in range(100)]
        },
        'model_info': {
            'components': [
                {'name': 'Input Layer', 'type': 'input', 'params': 0},
                {'name': 'SE3 Transformer', 'type': 'transformer', 'params': 2048000},
                {'name': 'Graph Convolution', 'type': 'conv', 'params': 1024000},
                {'name': 'Attention Pooling', 'type': 'attention', 'params': 512000},
                {'name': 'Output Heads', 'type': 'output', 'params': 256000},
            ],
            'statistics': {'size_mb': 15.2, 'flops': 2.5e9}
        }
    }
    
    # Create training analysis
    paths = create_training_analysis_suite(sample_training_data)
    print(f"Generated {len(paths)} training analysis visualizations:")
    for analysis_type, path in paths.items():
        print(f"  {analysis_type}: {path}")
