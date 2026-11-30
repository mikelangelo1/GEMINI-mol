"""
Drug Discovery and Multi-Target Analysis Visualizations for GEMINI-Mol

This module provides specialized visualization tools for drug discovery research,
including multi-target analysis, drug-likeness assessment, and ADMET property
visualization at publication quality.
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
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import itertools

logger = logging.getLogger(__name__)

class DrugDiscoveryAnalyzer:
    """
    Specialized drug discovery analysis and visualization toolkit.
    
    This class provides comprehensive drug discovery visualization capabilities:
    - Multi-target inhibitor analysis
    - Drug-likeness assessment plots
    - ADMET property visualization
    - Chemical space analysis
    - Scaffold diversity analysis
    - Pharmacophore visualization
    """
    
    def __init__(self, output_dir: Union[str, Path] = "drug_discovery_figures"):
        """
        Initialize the drug discovery analyzer.
        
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
        
        # Drug-likeness rule colors
        self.rule_colors = {
            'lipinski': '#FF6B6B',      # Red
            'veber': '#4ECDC4',         # Teal
            'qed': '#45B7D1',           # Blue
            'sa_score': '#96CEB4',      # Green
            'lead_like': '#FFEAA7',     # Yellow
            'fragment': '#DDA0DD'       # Plum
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
    
    def create_drug_likeness_assessment(self, drug_likeness_data: Dict[str, Any],
                                      output_name: str = "drug_likeness_assessment",
                                      title: str = "Drug-likeness Assessment") -> Path:
        """
        Create comprehensive drug-likeness assessment plots.
        
        Args:
            drug_likeness_data: Dictionary with drug-likeness metrics
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # 1. Lipinski's Rule of Five compliance
        ax1 = axes[0, 0]
        lipinski_data = drug_likeness_data.get('lipinski', {})
        if lipinski_data:
            rules = ['MW ≤ 500', 'LogP ≤ 5', 'HBD ≤ 5', 'HBA ≤ 10']
            compliance = [
                lipinski_data.get('mw_compliance', 0),
                lipinski_data.get('logp_compliance', 0),
                lipinski_data.get('hbd_compliance', 0),
                lipinski_data.get('hba_compliance', 0)
            ]
            
            bars = ax1.bar(rules, compliance, color=self.rule_colors['lipinski'], 
                          alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, comp in zip(bars, compliance):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{comp:.1%}', ha='center', va='bottom', fontweight='bold')
            
            ax1.set_ylabel('Compliance Rate')
            ax1.set_title("Lipinski's Rule of Five")
            ax1.set_ylim(0, 1.1)
            ax1.grid(True, alpha=0.3)
        
        # 2. Veber's rules compliance
        ax2 = axes[0, 1]
        veber_data = drug_likeness_data.get('veber', {})
        if veber_data:
            rules = ['TPSA ≤ 140', 'RB ≤ 10']
            compliance = [
                veber_data.get('tpsa_compliance', 0),
                veber_data.get('rb_compliance', 0)
            ]
            
            bars = ax2.bar(rules, compliance, color=self.rule_colors['veber'], 
                          alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, comp in zip(bars, compliance):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{comp:.1%}', ha='center', va='bottom', fontweight='bold')
            
            ax2.set_ylabel('Compliance Rate')
            ax2.set_title("Veber's Rules")
            ax2.set_ylim(0, 1.1)
            ax2.grid(True, alpha=0.3)
        
        # 3. QED score distribution
        ax3 = axes[0, 2]
        qed_scores = drug_likeness_data.get('qed_scores', [])
        if qed_scores:
            ax3.hist(qed_scores, bins=20, alpha=0.7, color=self.rule_colors['qed'], 
                    edgecolor='black', linewidth=0.5)
            ax3.axvline(np.mean(qed_scores), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(qed_scores):.3f}')
            ax3.set_xlabel('QED Score')
            ax3.set_ylabel('Frequency')
            ax3.set_title('QED Score Distribution')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # 4. SA Score distribution
        ax4 = axes[1, 0]
        sa_scores = drug_likeness_data.get('sa_scores', [])
        if sa_scores:
            ax4.hist(sa_scores, bins=20, alpha=0.7, color=self.rule_colors['sa_score'], 
                    edgecolor='black', linewidth=0.5)
            ax4.axvline(np.mean(sa_scores), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(sa_scores):.3f}')
            ax4.set_xlabel('SA Score')
            ax4.set_ylabel('Frequency')
            ax4.set_title('Synthetic Accessibility Score')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        # 5. Drug-likeness space (MW vs LogP)
        ax5 = axes[1, 1]
        mw_data = drug_likeness_data.get('molecular_weights', [])
        logp_data = drug_likeness_data.get('logp_values', [])
        if mw_data and logp_data:
            # Color by QED score if available
            qed_scores = drug_likeness_data.get('qed_scores', [])
            if qed_scores and len(qed_scores) == len(mw_data):
                scatter = ax5.scatter(mw_data, logp_data, c=qed_scores, 
                                    cmap='viridis', alpha=0.6, s=50)
                plt.colorbar(scatter, ax=ax5, label='QED Score')
            else:
                ax5.scatter(mw_data, logp_data, alpha=0.6, s=50, 
                           color=self.colors['primary'])
            
            # Add Lipinski boundaries
            ax5.axvline(500, color=self.rule_colors['lipinski'], linestyle='--', 
                       alpha=0.7, label='Lipinski MW')
            ax5.axhline(5, color=self.rule_colors['lipinski'], linestyle='--', 
                       alpha=0.7, label='Lipinski LogP')
            
            ax5.set_xlabel('Molecular Weight (Da)')
            ax5.set_ylabel('LogP')
            ax5.set_title('Drug-likeness Space')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
        
        # 6. Overall drug-likeness summary
        ax6 = axes[1, 2]
        overall_scores = drug_likeness_data.get('overall_scores', {})
        if overall_scores:
            categories = list(overall_scores.keys())
            scores = list(overall_scores.values())
            colors = [self.rule_colors.get(cat.lower().replace(' ', '_'), self.colors['primary']) 
                     for cat in categories]
            
            bars = ax6.bar(categories, scores, color=colors, alpha=0.7, 
                          edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax6.set_ylabel('Score')
            ax6.set_title('Overall Drug-likeness')
            ax6.set_ylim(0, 1.1)
            ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Drug-likeness assessment saved to {output_path}")
        return output_path
    
    def create_multi_target_analysis(self, multi_target_data: Dict[str, Any],
                                   output_name: str = "multi_target_analysis",
                                   title: str = "Multi-Target Inhibitor Analysis") -> Path:
        """
        Create comprehensive multi-target analysis visualizations.
        
        Args:
            multi_target_data: Dictionary with multi-target analysis data
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # 1. Target binding affinity distribution
        ax1 = axes[0, 0]
        binding_scores = multi_target_data.get('binding_scores', [])
        if binding_scores:
            ax1.hist(binding_scores, bins=20, alpha=0.7, color=self.colors['primary'], 
                    edgecolor='black', linewidth=0.5)
            ax1.axvline(np.mean(binding_scores), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(binding_scores):.3f}')
            ax1.set_xlabel('Binding Score')
            ax1.set_ylabel('Frequency')
            ax1.set_title('Target Binding Affinity Distribution')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # 2. Multi-target score distribution
        ax2 = axes[0, 1]
        multi_target_scores = multi_target_data.get('multi_target_scores', [])
        if multi_target_scores:
            ax2.hist(multi_target_scores, bins=20, alpha=0.7, color=self.colors['accent'], 
                    edgecolor='black', linewidth=0.5)
            ax2.axvline(np.mean(multi_target_scores), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {np.mean(multi_target_scores):.3f}')
            ax2.set_xlabel('Multi-Target Score')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Multi-Target Interaction Score')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # 3. Target-specific performance
        ax3 = axes[0, 2]
        target_performance = multi_target_data.get('target_performance', {})
        if target_performance:
            targets = list(target_performance.keys())
            performances = list(target_performance.values())
            colors = [self.colors['primary'], self.colors['secondary'], 
                     self.colors['accent'], self.colors['warning']][:len(targets)]
            
            bars = ax3.bar(targets, performances, color=colors, alpha=0.7, 
                          edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, perf in zip(bars, performances):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{perf:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax3.set_ylabel('Average Binding Score')
            ax3.set_title('Target-Specific Performance')
            ax3.set_ylim(0, 1.1)
            ax3.grid(True, alpha=0.3)
        
        # 4. Multi-target vs single-target comparison
        ax4 = axes[1, 0]
        comparison_data = multi_target_data.get('target_comparison', {})
        if comparison_data:
            categories = list(comparison_data.keys())
            counts = list(comparison_data.values())
            colors = [self.colors['light_gray'], self.colors['accent']]
            
            bars = ax4.bar(categories, counts, color=colors, alpha=0.7, 
                          edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, count in zip(bars, counts):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'{count}', ha='center', va='bottom', fontweight='bold')
            
            ax4.set_ylabel('Number of Molecules')
            ax4.set_title('Single vs Multi-Target Molecules')
            ax4.grid(True, alpha=0.3)
        
        # 5. Binding affinity correlation
        ax5 = axes[1, 1]
        target1_scores = multi_target_data.get('target1_scores', [])
        target2_scores = multi_target_data.get('target2_scores', [])
        if target1_scores and target2_scores:
            ax5.scatter(target1_scores, target2_scores, alpha=0.6, s=50, 
                       color=self.colors['primary'])
            
            # Calculate correlation
            if len(target1_scores) > 1:
                corr, p_val = pearsonr(target1_scores, target2_scores)
                ax5.text(0.05, 0.95, f'r = {corr:.3f}\np = {p_val:.3f}', 
                        transform=ax5.transAxes, bbox=dict(boxstyle="round,pad=0.3", 
                        facecolor='white', alpha=0.8), fontsize=10)
            
            ax5.set_xlabel('Target 1 Binding Score')
            ax5.set_ylabel('Target 2 Binding Score')
            ax5.set_title('Target Binding Correlation')
            ax5.grid(True, alpha=0.3)
        
        # 6. Success rate analysis
        ax6 = axes[1, 2]
        success_metrics = multi_target_data.get('success_metrics', {})
        if success_metrics:
            metrics = list(success_metrics.keys())
            rates = list(success_metrics.values())
            colors = [self.colors['primary'], self.colors['secondary'], 
                     self.colors['accent'], self.colors['warning']][:len(metrics)]
            
            bars = ax6.bar(metrics, rates, color=colors, alpha=0.7, 
                          edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, rate in zip(bars, rates):
                height = bar.get_height()
                ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{rate:.1%}', ha='center', va='bottom', fontweight='bold')
            
            ax6.set_ylabel('Success Rate')
            ax6.set_title('Multi-Target Success Metrics')
            ax6.set_ylim(0, 1.1)
            ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Multi-target analysis saved to {output_path}")
        return output_path
    
    def create_admet_analysis(self, admet_data: Dict[str, Any],
                            output_name: str = "admet_analysis",
                            title: str = "ADMET Property Analysis") -> Path:
        """
        Create ADMET property analysis visualizations.
        
        Args:
            admet_data: Dictionary with ADMET property data
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # ADMET property colors
        admet_colors = {
            'absorption': self.colors['primary'],
            'distribution': self.colors['secondary'],
            'metabolism': self.colors['accent'],
            'excretion': self.colors['warning'],
            'toxicity': self.colors['neutral']
        }
        
        # 1. Absorption properties
        ax1 = axes[0, 0]
        absorption_data = admet_data.get('absorption', {})
        if absorption_data:
            properties = list(absorption_data.keys())
            scores = list(absorption_data.values())
            
            bars = ax1.bar(properties, scores, color=admet_colors['absorption'], 
                          alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax1.set_ylabel('Score')
            ax1.set_title('Absorption Properties')
            ax1.set_ylim(0, 1.1)
            ax1.grid(True, alpha=0.3)
        
        # 2. Distribution properties
        ax2 = axes[0, 1]
        distribution_data = admet_data.get('distribution', {})
        if distribution_data:
            properties = list(distribution_data.keys())
            scores = list(distribution_data.values())
            
            bars = ax2.bar(properties, scores, color=admet_colors['distribution'], 
                          alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax2.set_ylabel('Score')
            ax2.set_title('Distribution Properties')
            ax2.set_ylim(0, 1.1)
            ax2.grid(True, alpha=0.3)
        
        # 3. Metabolism properties
        ax3 = axes[0, 2]
        metabolism_data = admet_data.get('metabolism', {})
        if metabolism_data:
            properties = list(metabolism_data.keys())
            scores = list(metabolism_data.values())
            
            bars = ax3.bar(properties, scores, color=admet_colors['metabolism'], 
                          alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax3.set_ylabel('Score')
            ax3.set_title('Metabolism Properties')
            ax3.set_ylim(0, 1.1)
            ax3.grid(True, alpha=0.3)
        
        # 4. Excretion properties
        ax4 = axes[1, 0]
        excretion_data = admet_data.get('excretion', {})
        if excretion_data:
            properties = list(excretion_data.keys())
            scores = list(excretion_data.values())
            
            bars = ax4.bar(properties, scores, color=admet_colors['excretion'], 
                          alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax4.set_ylabel('Score')
            ax4.set_title('Excretion Properties')
            ax4.set_ylim(0, 1.1)
            ax4.grid(True, alpha=0.3)
        
        # 5. Toxicity properties
        ax5 = axes[1, 1]
        toxicity_data = admet_data.get('toxicity', {})
        if toxicity_data:
            properties = list(toxicity_data.keys())
            scores = list(toxicity_data.values())
            
            bars = ax5.bar(properties, scores, color=admet_colors['toxicity'], 
                          alpha=0.7, edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax5.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax5.set_ylabel('Score')
            ax5.set_title('Toxicity Properties')
            ax5.set_ylim(0, 1.1)
            ax5.grid(True, alpha=0.3)
        
        # 6. Overall ADMET score
        ax6 = axes[1, 2]
        overall_admet = admet_data.get('overall_score', 0)
        admet_categories = ['Absorption', 'Distribution', 'Metabolism', 'Excretion', 'Toxicity']
        category_scores = [
            np.mean(list(absorption_data.values())) if absorption_data else 0,
            np.mean(list(distribution_data.values())) if distribution_data else 0,
            np.mean(list(metabolism_data.values())) if metabolism_data else 0,
            np.mean(list(excretion_data.values())) if excretion_data else 0,
            np.mean(list(toxicity_data.values())) if toxicity_data else 0
        ]
        
        bars = ax6.bar(admet_categories, category_scores, 
                      color=[admet_colors[cat.lower()] for cat in admet_categories], 
                      alpha=0.7, edgecolor='black', linewidth=0.5)
        
        # Add value labels
        for bar, score in zip(bars, category_scores):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax6.set_ylabel('Score')
        ax6.set_title('Overall ADMET Profile')
        ax6.set_ylim(0, 1.1)
        ax6.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"ADMET analysis saved to {output_path}")
        return output_path
    
    def create_chemical_space_analysis(self, chemical_space_data: Dict[str, Any],
                                     output_name: str = "chemical_space_analysis",
                                     title: str = "Chemical Space Analysis") -> Path:
        """
        Create chemical space analysis visualizations.
        
        Args:
            chemical_space_data: Dictionary with chemical space data
            output_name: Output filename (without extension)
            title: Chart title
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # 1. PCA visualization
        ax1 = axes[0, 0]
        pca_data = chemical_space_data.get('pca', {})
        if pca_data:
            pca_coords = pca_data.get('coordinates')

            if pca_coords is None or len(pca_coords) == 0:
                logger.warning("PCA coordinates not provided - showing empty PCA panel")
                ax1.text(0.5, 0.5, 'PCA data not available',
                        ha='center', va='center', transform=ax1.transAxes,
                        fontsize=10, style='italic')
                ax1.set_xlabel('PC1')
                ax1.set_ylabel('PC2')
                ax1.set_title('PCA Chemical Space')
            elif len(pca_coords.shape) == 2:
                labels = pca_data.get('labels', [])
                if len(labels) == len(pca_coords):
                    unique_labels = list(set(labels))
                    colors = [self.colors['primary'], self.colors['secondary'], 
                             self.colors['accent'], self.colors['warning']][:len(unique_labels)]
                    
                    for i, label in enumerate(unique_labels):
                        mask = [l == label for l in labels]
                        ax1.scatter(pca_coords[mask, 0], pca_coords[mask, 1], 
                                  c=colors[i], alpha=0.6, s=50, label=label)
                else:
                    ax1.scatter(pca_coords[:, 0], pca_coords[:, 1], 
                              alpha=0.6, s=50, color=self.colors['primary'])
                
                ax1.set_xlabel(f'PC1 ({pca_data.get("explained_variance_ratio", [0, 0])[0]:.1%})')
                ax1.set_ylabel(f'PC2 ({pca_data.get("explained_variance_ratio", [0, 0])[1]:.1%})')
                ax1.set_title('PCA Chemical Space')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
        
        # 2. t-SNE visualization
        ax2 = axes[0, 1]
        tsne_data = chemical_space_data.get('tsne', {})
        if tsne_data:
            tsne_coords = tsne_data.get('coordinates')

            if tsne_coords is None or len(tsne_coords) == 0:
                logger.warning("t-SNE coordinates not provided - showing empty t-SNE panel")
                ax2.text(0.5, 0.5, 't-SNE data not available',
                        ha='center', va='center', transform=ax2.transAxes,
                        fontsize=10, style='italic')
                ax2.set_xlabel('t-SNE 1')
                ax2.set_ylabel('t-SNE 2')
                ax2.set_title('t-SNE Chemical Space')
            elif len(tsne_coords.shape) == 2:
                labels = tsne_data.get('labels', [])
                if len(labels) == len(tsne_coords):
                    unique_labels = list(set(labels))
                    colors = [self.colors['primary'], self.colors['secondary'], 
                             self.colors['accent'], self.colors['warning']][:len(unique_labels)]
                    
                    for i, label in enumerate(unique_labels):
                        mask = [l == label for l in labels]
                        ax2.scatter(tsne_coords[mask, 0], tsne_coords[mask, 1], 
                                  c=colors[i], alpha=0.6, s=50, label=label)
                else:
                    ax2.scatter(tsne_coords[:, 0], tsne_coords[:, 1], 
                              alpha=0.6, s=50, color=self.colors['primary'])
                
                ax2.set_xlabel('t-SNE 1')
                ax2.set_ylabel('t-SNE 2')
                ax2.set_title('t-SNE Chemical Space')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
        
        # 3. Molecular diversity analysis
        ax3 = axes[1, 0]
        diversity_data = chemical_space_data.get('diversity', {})
        if diversity_data:
            diversity_metrics = list(diversity_data.keys())
            diversity_scores = list(diversity_data.values())
            
            bars = ax3.bar(diversity_metrics, diversity_scores, 
                          color=self.colors['accent'], alpha=0.7, 
                          edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, score in zip(bars, diversity_scores):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax3.set_ylabel('Diversity Score')
            ax3.set_title('Molecular Diversity Metrics')
            ax3.set_ylim(0, 1.1)
            ax3.grid(True, alpha=0.3)
        
        # 4. Scaffold diversity
        ax4 = axes[1, 1]
        scaffold_data = chemical_space_data.get('scaffold_diversity', {})
        if scaffold_data:
            scaffold_types = list(scaffold_data.keys())
            scaffold_counts = list(scaffold_data.values())
            
            bars = ax4.bar(scaffold_types, scaffold_counts, 
                          color=self.colors['neutral'], alpha=0.7, 
                          edgecolor='black', linewidth=0.5)
            
            # Add value labels
            for bar, count in zip(bars, scaffold_counts):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                        f'{count}', ha='center', va='bottom', fontweight='bold')
            
            ax4.set_ylabel('Count')
            ax4.set_title('Scaffold Diversity')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Chemical space analysis saved to {output_path}")
        return output_path


def create_drug_discovery_analysis_suite(drug_discovery_data: Dict[str, Any],
                                       output_dir: Union[str, Path] = "drug_discovery_figures") -> Dict[str, Path]:
    """
    Convenience function to create a complete drug discovery analysis suite.
    
    Args:
        drug_discovery_data: Dictionary with drug discovery data
        output_dir: Output directory for figures
        
    Returns:
        Dictionary mapping analysis types to output paths
    """
    analyzer = DrugDiscoveryAnalyzer(output_dir)
    paths = {}
    
    # Generate drug-likeness assessment
    if 'drug_likeness' in drug_discovery_data:
        try:
            path = analyzer.create_drug_likeness_assessment(drug_discovery_data['drug_likeness'])
            paths['drug_likeness_assessment'] = path
        except Exception as e:
            logger.error(f"Failed to create drug-likeness assessment: {e}")
    
    # Generate multi-target analysis
    if 'multi_target' in drug_discovery_data:
        try:
            path = analyzer.create_multi_target_analysis(drug_discovery_data['multi_target'])
            paths['multi_target_analysis'] = path
        except Exception as e:
            logger.error(f"Failed to create multi-target analysis: {e}")
    
    # Generate ADMET analysis
    if 'admet' in drug_discovery_data:
        try:
            path = analyzer.create_admet_analysis(drug_discovery_data['admet'])
            paths['admet_analysis'] = path
        except Exception as e:
            logger.error(f"Failed to create ADMET analysis: {e}")
    
    # Generate chemical space analysis
    if 'chemical_space' in drug_discovery_data:
        try:
            path = analyzer.create_chemical_space_analysis(drug_discovery_data['chemical_space'])
            paths['chemical_space_analysis'] = path
        except Exception as e:
            logger.error(f"Failed to create chemical space analysis: {e}")
    
    logger.info(f"Generated {len(paths)} drug discovery analysis visualizations")
    return paths


if __name__ == "__main__":
    # Example usage
    sample_drug_discovery_data = {
        'drug_likeness': {
            'lipinski': {'mw_compliance': 0.85, 'logp_compliance': 0.92, 'hbd_compliance': 0.88, 'hba_compliance': 0.90},
            'veber': {'tpsa_compliance': 0.87, 'rb_compliance': 0.89},
            'qed_scores': np.random.beta(8, 2, 1000),
            'sa_scores': np.random.beta(6, 4, 1000),
            'molecular_weights': np.random.normal(400, 100, 1000),
            'logp_values': np.random.normal(2.5, 1.5, 1000),
            'overall_scores': {'Lipinski': 0.89, 'Veber': 0.88, 'QED': 0.82, 'SA': 0.76}
        },
        'multi_target': {
            'binding_scores': np.random.beta(8, 2, 1000),
            'multi_target_scores': np.random.beta(7, 3, 1000),
            'target_performance': {'Target 1': 0.85, 'Target 2': 0.82, 'Target 3': 0.78},
            'target_comparison': {'Single-Target': 650, 'Multi-Target': 350},
            'target1_scores': np.random.beta(8, 2, 1000),
            'target2_scores': np.random.beta(7, 3, 1000),
            'success_metrics': {'High Affinity': 0.75, 'Multi-Target': 0.45, 'Drug-Like': 0.92}
        }
    }
    
    # Create drug discovery analysis
    paths = create_drug_discovery_analysis_suite(sample_drug_discovery_data)
    print(f"Generated {len(paths)} drug discovery analysis visualizations:")
    for analysis_type, path in paths.items():
        print(f"  {analysis_type}: {path}")
