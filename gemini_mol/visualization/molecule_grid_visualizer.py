"""
Molecular Grid Visualization

Extracted from legacy generator.py to provide:
- Grid-based 2D molecular structure visualization
- DiffBP-style comprehensive analysis plots
- Property distribution visualizations
"""

import logging
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path
import time

logger = logging.getLogger(__name__)


class MoleculeGridVisualizer:
    """Visualize molecules in grid layouts with property annotations."""

    def __init__(self, output_dir: str = "outputs/molecule_visualization"):
        """
        Initialize molecule grid visualizer.

        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def visualize_molecule_grid(
        self,
        molecules: List[Dict],
        max_molecules: int = 12,
        title: str = "Generated Molecules from GEMINI-Mol"
    ) -> str:
        """
        Visualize molecules in a grid layout with properties.

        Args:
            molecules: List of molecule dictionaries with 'smiles' and properties
            max_molecules: Maximum number of molecules to display
            title: Overall title for the figure

        Returns:
            Path to saved visualization
        """
        try:
            from rdkit import Chem
            from rdkit.Chem.Draw import rdMolDraw2D
            from PIL import Image
            import io

            n_mols = min(len(molecules), max_molecules)
            cols = min(4, n_mols)
            rows = (n_mols + cols - 1) // cols

            fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
            if n_mols == 1:
                axes = [axes]
            elif rows == 1:
                axes = [axes] if cols == 1 else axes
            else:
                axes = axes.flatten()

            fig.suptitle(title, fontsize=16, fontweight='bold')

            for i, mol_data in enumerate(molecules[:n_mols]):
                ax = axes[i] if i < len(axes) else None
                if ax is None:
                    continue

                smiles = mol_data.get('smiles', 'c1ccccc1')

                try:
                    # Create RDKit molecule
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is None:
                        mol = Chem.MolFromSmiles('c1ccccc1')  # Benzene fallback

                    # Draw molecule
                    drawer = rdMolDraw2D.MolDraw2DCairo(300, 300)
                    drawer.DrawMolecule(mol)
                    drawer.FinishDrawing()

                    # Convert to PIL Image
                    img_data = drawer.GetDrawingText()
                    img = Image.open(io.BytesIO(img_data))

                    # Display image
                    ax.imshow(img)
                    ax.set_title(f"Molecule {i+1}", fontweight='bold')
                    ax.axis('off')

                    # Add properties as text
                    props_text = self._format_molecule_properties(mol_data)
                    ax.text(0.02, 0.98, props_text, transform=ax.transAxes,
                           verticalalignment='top', fontsize=8,
                           bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

                except Exception as e:
                    logger.warning(f"Failed to visualize molecule {i+1}: {e}")
                    ax.text(0.5, 0.5, f"Molecule {i+1}\nSMILES: {smiles}",
                           ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f"Molecule {i+1} (Error)", fontweight='bold')

            # Hide unused subplots
            for i in range(n_mols, len(axes)):
                axes[i].set_visible(False)

            plt.tight_layout()

            # Save plot
            filename = f"molecule_grid_{int(time.time())}.png"
            filepath = self.output_dir / filename
            fig.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close(fig)

            logger.info(f"Molecule grid saved to: {filepath}")
            return str(filepath)

        except ImportError as e:
            logger.error(f"RDKit not available: {e}")
            return None
        except Exception as e:
            logger.error(f"Error creating molecule grid: {e}")
            return None

    def create_diffbp_style_analysis(
        self,
        molecules: List[Dict],
        title: str = "GEMINI-Mol: Comprehensive Molecular Analysis"
    ) -> str:
        """
        Create DiffBP-style comprehensive molecular analysis visualization.

        Args:
            molecules: List of generated molecular dictionaries
            title: Main title for the figure

        Returns:
            Path to saved visualization
        """
        try:
            # Create comprehensive figure
            fig = plt.figure(figsize=(24, 16))
            gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)

            # 1. Molecular structures grid (top row)
            ax1 = fig.add_subplot(gs[0, :])
            self._create_molecular_grid_subplot(ax1, molecules[:12])

            # 2. Property distributions (second row)
            ax2 = fig.add_subplot(gs[1, 0])
            self._plot_molecular_weight_distribution(ax2, molecules)

            ax3 = fig.add_subplot(gs[1, 1])
            self._plot_logp_distribution(ax3, molecules)

            ax4 = fig.add_subplot(gs[1, 2])
            self._plot_qed_distribution(ax4, molecules)

            ax5 = fig.add_subplot(gs[1, 3])
            self._plot_drug_likeness_summary(ax5, molecules)

            # 3. Binding affinity analysis (third row)
            ax6 = fig.add_subplot(gs[2, :2])
            self._plot_binding_affinity_analysis(ax6, molecules)

            ax7 = fig.add_subplot(gs[2, 2:])
            self._plot_property_correlations(ax7, molecules)

            # 4. Comparative analysis (bottom row)
            ax8 = fig.add_subplot(gs[3, :2])
            self._plot_structural_diversity(ax8, molecules)

            ax9 = fig.add_subplot(gs[3, 2:])
            self._plot_performance_metrics(ax9, molecules)

            # Add overall title
            fig.suptitle(title, fontsize=18, fontweight='bold', y=0.98)

            # Save plot
            filename = f"diffbp_analysis_{int(time.time())}.png"
            filepath = self.output_dir / filename
            fig.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
            plt.close(fig)

            logger.info(f"DiffBP-style analysis saved to: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"Error creating DiffBP-style analysis: {e}")
            return None

    def _format_molecule_properties(self, mol_data: Dict) -> str:
        """Format molecular properties as text."""
        props = []
        if 'smiles' in mol_data:
            props.append(f"SMILES: {mol_data['smiles'][:20]}...")
        if 'molecular_weight' in mol_data:
            props.append(f"MW: {mol_data['molecular_weight']:.1f} Da")
        if 'logp' in mol_data:
            props.append(f"LogP: {mol_data['logp']:.2f}")
        if 'qed_score' in mol_data:
            props.append(f"QED: {mol_data['qed_score']:.3f}")
        if 'binding_affinity' in mol_data:
            props.append(f"Binding: {mol_data['binding_affinity']:.1f} kcal/mol")

        return "\n".join(props)

    def _create_molecular_grid_subplot(self, ax, molecules):
        """Create molecular structures grid in a subplot."""
        ax.axis('off')
        ax.set_title('Molecular Structures', fontsize=14, fontweight='bold', pad=20)
        ax.text(0.5, 0.5, f'{len(molecules)} molecules generated',
                ha='center', va='center', transform=ax.transAxes, fontsize=12)

    def _plot_molecular_weight_distribution(self, ax, molecules):
        """Plot molecular weight distribution."""
        mw_values = [m.get('molecular_weight', 0) for m in molecules if m.get('molecular_weight', 0) > 0]

        if mw_values:
            ax.hist(mw_values, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            ax.axvline(x=500, color='red', linestyle='--', alpha=0.7, label='Lipinski Limit')
            ax.set_title('Molecular Weight Distribution', fontweight='bold')
            ax.set_xlabel('Molecular Weight (Da)')
            ax.set_ylabel('Frequency')
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No MW data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Molecular Weight Distribution', fontweight='bold')

    def _plot_logp_distribution(self, ax, molecules):
        """Plot LogP distribution."""
        logp_values = [m.get('logp', 0) for m in molecules if m.get('logp', 0) != 0]

        if logp_values:
            ax.hist(logp_values, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
            ax.axvline(x=5, color='red', linestyle='--', alpha=0.7, label='Lipinski Limit')
            ax.set_title('LogP Distribution', fontweight='bold')
            ax.set_xlabel('LogP')
            ax.set_ylabel('Frequency')
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No LogP data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('LogP Distribution', fontweight='bold')

    def _plot_qed_distribution(self, ax, molecules):
        """Plot QED score distribution."""
        qed_values = [m.get('qed_score', 0) for m in molecules if m.get('qed_score', 0) > 0]

        if qed_values:
            ax.hist(qed_values, bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
            ax.axvline(x=0.5, color='red', linestyle='--', alpha=0.7, label='QED Threshold')
            ax.set_title('QED Score Distribution', fontweight='bold')
            ax.set_xlabel('QED Score')
            ax.set_ylabel('Frequency')
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No QED data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('QED Score Distribution', fontweight='bold')

    def _plot_drug_likeness_summary(self, ax, molecules):
        """Plot drug-likeness summary bar chart."""
        if not molecules:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Drug-Likeness Summary', fontweight='bold')
            return

        # Calculate pass rates
        mw_values = [m.get('molecular_weight', 0) for m in molecules]
        logp_values = [m.get('logp', 0) for m in molecules]
        tpsa_values = [m.get('tpsa', 0) for m in molecules]
        qed_values = [m.get('qed_score', 0) for m in molecules]

        lipinski_pass = sum(1 for mw, logp in zip(mw_values, logp_values) if mw <= 500 and logp <= 5)
        tpsa_pass = sum(1 for tpsa in tpsa_values if tpsa <= 140)
        qed_pass = sum(1 for qed in qed_values if qed >= 0.5)
        total = len(molecules)

        criteria = ['Lipinski', 'TPSA', 'QED']
        pass_rates = [lipinski_pass/total*100, tpsa_pass/total*100, qed_pass/total*100]

        bars = ax.bar(criteria, pass_rates, color=['lightcoral', 'lightgreen', 'lightblue'], alpha=0.8)
        ax.set_title('Drug-Likeness Pass Rate', fontweight='bold')
        ax.set_ylabel('Pass Rate (%)')
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)

        # Add value labels
        for bar, rate in zip(bars, pass_rates):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{rate:.1f}%', ha='center', va='bottom')

    def _plot_binding_affinity_analysis(self, ax, molecules):
        """Plot binding affinity distribution."""
        binding_values = [m.get('binding_affinity', 0) for m in molecules if m.get('binding_affinity', 0) != 0]

        if binding_values:
            ax.hist(binding_values, bins=20, alpha=0.7, color='gold', edgecolor='black')
            ax.set_title('Binding Affinity Distribution', fontweight='bold')
            ax.set_xlabel('Binding Affinity (kcal/mol)')
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'No binding affinity data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Binding Affinity Analysis', fontweight='bold')

    def _plot_property_correlations(self, ax, molecules):
        """Plot MW vs LogP correlation scatter plot."""
        mw_values = [m.get('molecular_weight', 0) for m in molecules if m.get('molecular_weight', 0) > 0]
        logp_values = [m.get('logp', 0) for m in molecules if m.get('logp', 0) != 0]

        if len(mw_values) > 1 and len(logp_values) > 1 and len(mw_values) == len(logp_values):
            ax.scatter(mw_values, logp_values, alpha=0.6, s=50)
            ax.set_title('MW vs LogP Correlation', fontweight='bold')
            ax.set_xlabel('Molecular Weight (Da)')
            ax.set_ylabel('LogP')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'Insufficient data for correlation', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Property Correlations', fontweight='bold')

    def _plot_structural_diversity(self, ax, molecules):
        """Plot structural diversity based on SMILES length."""
        smiles_list = [m.get('smiles', '') for m in molecules if m.get('smiles')]

        if len(smiles_list) > 1:
            lengths = [len(s) for s in smiles_list]
            ax.hist(lengths, bins=15, alpha=0.7, color='purple', edgecolor='black')
            ax.set_title('Structural Diversity (SMILES Length)', fontweight='bold')
            ax.set_xlabel('SMILES Length')
            ax.set_ylabel('Frequency')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', transform=ax.transAxes)
            ax.set_title('Structural Diversity', fontweight='bold')

    def _plot_performance_metrics(self, ax, molecules):
        """Plot performance metrics summary."""
        ax.axis('off')

        if not molecules:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center', transform=ax.transAxes)
            return

        # Calculate summary metrics
        total_mols = len(molecules)
        avg_mw = np.mean([m.get('molecular_weight', 0) for m in molecules])
        avg_logp = np.mean([m.get('logp', 0) for m in molecules])
        avg_qed = np.mean([m.get('qed_score', 0) for m in molecules])

        metrics_text = f"Performance Summary\n\n"
        metrics_text += f"Total Molecules: {total_mols}\n"
        metrics_text += f"Avg Molecular Weight: {avg_mw:.1f} Da\n"
        metrics_text += f"Avg LogP: {avg_logp:.2f}\n"
        metrics_text += f"Avg QED Score: {avg_qed:.3f}\n"

        ax.text(0.1, 0.9, metrics_text, transform=ax.transAxes,
                fontsize=12, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
