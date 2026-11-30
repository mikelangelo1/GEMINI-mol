"""
Molecular structure renderer.

This module provides sophisticated molecular structure visualization capabilities
including 3D rendering, protein-ligand interactions, and publication-quality
molecular graphics suitable for publication.
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import matplotlib.patches as patches
from matplotlib.patches import Circle, FancyBboxPatch
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from pathlib import Path
import warnings

# Molecular structure handling
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Draw, Descriptors, rdMolDescriptors
    from rdkit.Chem.Scaffolds import MurckoScaffold
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D
    HAS_RDKIT = True
except ImportError:
    HAS_RDKIT = False
    warnings.warn("RDKit not available. Molecular structure rendering will be limited.")

logger = logging.getLogger(__name__)

class MolecularRenderer:
    """
    Molecular structure renderer with publication-quality output.
    
    This class provides comprehensive molecular visualization capabilities including:
    - 3D molecular structure rendering
    - Protein-ligand interaction visualization
    - 2D molecular structure diagrams
    - Pharmacophore visualization
    - Binding site analysis
    """
    
    def __init__(self, output_dir: Union[str, Path] = "molecular_figures"):
        """
        Initialize the molecular renderer.
        
        Args:
            output_dir: Directory to save generated figures
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Color schemes for different atom types
        self.atom_colors = {
            'C': '#909090',  # Gray
            'N': '#3050F8',  # Blue
            'O': '#FF0D0D',  # Red
            'S': '#FFFF30',  # Yellow
            'P': '#FF8000',  # Orange
            'F': '#90E050',  # Light green
            'Cl': '#1FF01F', # Green
            'Br': '#A62929', # Dark red
            'I': '#940094',  # Purple
            'H': '#FFFFFF',  # White
            'Li': '#CC80FF', # Light purple
            'Na': '#AB5CF2', # Purple
            'K': '#8F40D4',  # Dark purple
            'Mg': '#8AFF00', # Light green
            'Ca': '#3DFF00', # Green
            'Fe': '#E06633', # Orange
            'Zn': '#7D80B0', # Blue-gray
            'Cu': '#C88033', # Brown
            'Mn': '#9C7AC7', # Purple
            'Co': '#F090A0', # Pink
            'Ni': '#50D050', # Green
            'Pd': '#FFA500', # Orange
            'Pt': '#D0D0E0', # Light gray
            'Au': '#FFD123', # Gold
            'Ag': '#C0C0C0'  # Silver
        }
        
        # Van der Waals radii (in Angstroms)
        self.vdw_radii = {
            'H': 1.20, 'C': 1.70, 'N': 1.55, 'O': 1.52, 'F': 1.47,
            'P': 1.80, 'S': 1.80, 'Cl': 1.75, 'Br': 1.85, 'I': 1.98,
            'Li': 1.82, 'Na': 2.27, 'K': 2.75, 'Mg': 1.73, 'Ca': 2.31,
            'Fe': 2.00, 'Zn': 1.39, 'Cu': 1.40, 'Mn': 1.61, 'Co': 1.50,
            'Ni': 1.63, 'Pd': 1.63, 'Pt': 1.75, 'Au': 1.66, 'Ag': 1.72
        }
        
        # Bond types and colors
        self.bond_colors = {
            1: '#000000',  # Single bond - black
            2: '#000000',  # Double bond - black
            3: '#000000',  # Triple bond - black
            4: '#000000',  # Aromatic bond - black
        }
        
        # Setup matplotlib for molecular rendering
        self._setup_rendering_style()
    
    def _setup_rendering_style(self):
        """Setup matplotlib for molecular rendering."""
        plt.rcParams.update({
            'font.family': 'Arial',
            'font.size': 10,
            'axes.linewidth': 0.5,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.spines.left': False,
            'axes.spines.bottom': False,
            'xtick.major.size': 0,
            'ytick.major.size': 0,
            'xtick.minor.size': 0,
            'ytick.minor.size': 0,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1
        })
    
    def render_3d_molecule(self, coordinates: np.ndarray, 
                          atom_types: List[str],
                          bonds: Optional[List[Tuple[int, int, int]]] = None,
                          title: str = "3D Molecular Structure",
                          output_name: str = "3d_molecule") -> Path:
        """
        Render a 3D molecular structure with high quality.
        
        Args:
            coordinates: Nx3 array of atomic coordinates
            atom_types: List of atom type symbols
            bonds: List of bond tuples (atom1_idx, atom2_idx, bond_type)
            title: Figure title
            output_name: Output filename (without extension)
            
        Returns:
            Path to saved figure
        """
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Extract coordinates
        x, y, z = coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
        
        # Render atoms as spheres
        for i, (xi, yi, zi, atom_type) in enumerate(zip(x, y, z, atom_types)):
            color = self.atom_colors.get(atom_type, '#909090')
            radius = self.vdw_radii.get(atom_type, 1.7) * 0.3  # Scale for visualization
            
            # Create sphere
            u = np.linspace(0, 2 * np.pi, 20)
            v = np.linspace(0, np.pi, 20)
            sphere_x = xi + radius * np.outer(np.cos(u), np.sin(v))
            sphere_y = yi + radius * np.outer(np.sin(u), np.sin(v))
            sphere_z = zi + radius * np.outer(np.ones(np.size(u)), np.cos(v))
            
            ax.plot_surface(sphere_x, sphere_y, sphere_z, 
                           color=color, alpha=0.8, shade=True)
        
        # Render bonds
        if bonds:
            bond_lines = []
            for bond in bonds:
                i, j, bond_type = bond
                if i < len(coordinates) and j < len(coordinates):
                    bond_lines.append([coordinates[i], coordinates[j]])
            
            if bond_lines:
                bond_collection = Line3DCollection(bond_lines, 
                                                 colors=self.bond_colors.get(1, '#000000'),
                                                 linewidths=3, alpha=0.8)
                ax.add_collection3d(bond_collection)
        
        # Set labels and title
        ax.set_xlabel('X (Å)', fontsize=12)
        ax.set_ylabel('Y (Å)', fontsize=12)
        ax.set_zlabel('Z (Å)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Set equal aspect ratio
        max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
        mid_x = (x.max()+x.min()) * 0.5
        mid_y = (y.max()+y.min()) * 0.5
        mid_z = (z.max()+z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Set viewing angle
        ax.view_init(elev=20, azim=45)
        
        # Remove axis ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"3D molecular structure saved to {output_path}")
        return output_path
    
    def render_protein_ligand_complex(self, protein_coords: np.ndarray,
                                    ligand_coords: np.ndarray,
                                    protein_atoms: List[str],
                                    ligand_atoms: List[str],
                                    interactions: Optional[List[Dict[str, Any]]] = None,
                                    title: str = "Protein-Ligand Complex",
                                    output_name: str = "protein_ligand_complex") -> Path:
        """
        Render a protein-ligand complex with interaction visualization.
        
        Args:
            protein_coords: Protein atomic coordinates
            ligand_coords: Ligand atomic coordinates
            protein_atoms: Protein atom types
            ligand_atoms: Ligand atom types
            interactions: List of interaction dictionaries
            title: Figure title
            output_name: Output filename (without extension)
            
        Returns:
            Path to saved figure
        """
        fig = plt.figure(figsize=(16, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        # Render protein (simplified as surface)
        if len(protein_coords) > 0:
            # Create a simplified protein surface representation
            protein_x, protein_y, protein_z = protein_coords[:, 0], protein_coords[:, 1], protein_coords[:, 2]
            ax.scatter(protein_x, protein_y, protein_z, 
                      c='lightblue', s=20, alpha=0.3, label='Protein')
        
        # Render ligand with detailed structure
        if len(ligand_coords) > 0:
            ligand_x, ligand_y, ligand_z = ligand_coords[:, 0], ligand_coords[:, 1], ligand_coords[:, 2]
            
            # Render ligand atoms
            for i, (xi, yi, zi, atom_type) in enumerate(zip(ligand_x, ligand_y, ligand_z, ligand_atoms)):
                color = self.atom_colors.get(atom_type, '#909090')
                radius = self.vdw_radii.get(atom_type, 1.7) * 0.4
                
                # Create sphere for ligand atoms
                u = np.linspace(0, 2 * np.pi, 15)
                v = np.linspace(0, np.pi, 15)
                sphere_x = xi + radius * np.outer(np.cos(u), np.sin(v))
                sphere_y = yi + radius * np.outer(np.sin(u), np.sin(v))
                sphere_z = zi + radius * np.outer(np.ones(np.size(u)), np.cos(v))
                
                ax.plot_surface(sphere_x, sphere_y, sphere_z, 
                               color=color, alpha=0.9, shade=True)
        
        # Render interactions
        if interactions:
            for interaction in interactions:
                interaction_type = interaction.get('type', 'unknown')
                start_coord = interaction.get('start', [0, 0, 0])
                end_coord = interaction.get('end', [0, 0, 0])
                
                # Color code interactions
                if interaction_type == 'hydrogen_bond':
                    color = 'red'
                    linewidth = 3
                elif interaction_type == 'hydrophobic':
                    color = 'yellow'
                    linewidth = 2
                elif interaction_type == 'pi_pi':
                    color = 'green'
                    linewidth = 2
                elif interaction_type == 'salt_bridge':
                    color = 'blue'
                    linewidth = 3
                else:
                    color = 'gray'
                    linewidth = 1
                
                ax.plot([start_coord[0], end_coord[0]], 
                       [start_coord[1], end_coord[1]], 
                       [start_coord[2], end_coord[2]], 
                       color=color, linewidth=linewidth, alpha=0.8)
        
        # Set labels and title
        ax.set_xlabel('X (Å)', fontsize=12)
        ax.set_ylabel('Y (Å)', fontsize=12)
        ax.set_zlabel('Z (Å)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Set equal aspect ratio
        all_coords = np.vstack([protein_coords, ligand_coords]) if len(protein_coords) > 0 and len(ligand_coords) > 0 else (protein_coords if len(protein_coords) > 0 else ligand_coords)
        if len(all_coords) > 0:
            x, y, z = all_coords[:, 0], all_coords[:, 1], all_coords[:, 2]
            max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
            mid_x = (x.max()+x.min()) * 0.5
            mid_y = (y.max()+y.min()) * 0.5
            mid_z = (z.max()+z.min()) * 0.5
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Set viewing angle
        ax.view_init(elev=20, azim=45)
        
        # Remove axis ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        
        # Add legend
        ax.legend()
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Protein-ligand complex saved to {output_path}")
        return output_path
    
    def render_2d_molecule(self, mol_smiles: str,
                          title: str = "2D Molecular Structure",
                          output_name: str = "2d_molecule") -> Optional[Path]:
        """
        Render a 2D molecular structure using RDKit.
        
        Args:
            mol_smiles: SMILES string of the molecule
            title: Figure title
            output_name: Output filename (without extension)
            
        Returns:
            Path to saved figure or None if RDKit not available
        """
        if not HAS_RDKIT:
            logger.warning("RDKit not available. Cannot render 2D molecular structure.")
            return None
        
        try:
            # Create molecule from SMILES
            mol = Chem.MolFromSmiles(mol_smiles)
            if mol is None:
                logger.error(f"Invalid SMILES string: {mol_smiles}")
                return None
            
            # Generate 2D coordinates
            rdDepictor.Compute2DCoords(mol)
            
            # Create drawer
            drawer = rdMolDraw2D.MolDraw2DCairo(400, 400)
            drawer.SetFontSize(12)
            
            # Draw molecule
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()
            
            # Save image
            output_path = self.output_dir / f"{output_name}.png"
            with open(output_path, 'wb') as f:
                f.write(drawer.GetDrawingText())
            
            logger.info(f"2D molecular structure saved to {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Failed to render 2D molecule: {e}")
            return None
    
    def render_pharmacophore(self, pharmacophore_points: List[Dict[str, Any]],
                           title: str = "Pharmacophore Model",
                           output_name: str = "pharmacophore") -> Path:
        """
        Render a pharmacophore model.
        
        Args:
            pharmacophore_points: List of pharmacophore point dictionaries
            title: Figure title
            output_name: Output filename (without extension)
            
        Returns:
            Path to saved figure
        """
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Pharmacophore point colors and shapes
        point_styles = {
            'hydrogen_bond_donor': {'color': 'red', 'marker': 'o', 'size': 100},
            'hydrogen_bond_acceptor': {'color': 'blue', 'marker': 'o', 'size': 100},
            'hydrophobic': {'color': 'yellow', 'marker': 's', 'size': 120},
            'aromatic': {'color': 'green', 'marker': '^', 'size': 100},
            'positive_ionizable': {'color': 'purple', 'marker': '+', 'size': 150},
            'negative_ionizable': {'color': 'orange', 'marker': '-', 'size': 150}
        }
        
        # Render pharmacophore points
        for point in pharmacophore_points:
            point_type = point.get('type', 'unknown')
            coordinates = point.get('coordinates')

            if coordinates is None:
                logger.warning(f"Skipping pharmacophore point '{point_type}' - coordinates not provided")
                continue

            radius = point.get('radius', 1.0)

            style = point_styles.get(point_type, {'color': 'gray', 'marker': 'o', 'size': 100})

            # Render point
            ax.scatter(coordinates[0], coordinates[1], coordinates[2],
                      c=style['color'], marker=style['marker'], s=style['size'],
                      alpha=0.8, edgecolors='black', linewidth=1)

            # Add label
            ax.text(coordinates[0], coordinates[1], coordinates[2] + 0.5,
                   point_type.replace('_', ' ').title(), fontsize=8, ha='center')
        
        # Set labels and title
        ax.set_xlabel('X (Å)', fontsize=12)
        ax.set_ylabel('Y (Å)', fontsize=12)
        ax.set_zlabel('Z (Å)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        # Set equal aspect ratio
        if pharmacophore_points:
            coords = np.array([point.get('coordinates', [0, 0, 0]) for point in pharmacophore_points])
            x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
            max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
            mid_x = (x.max()+x.min()) * 0.5
            mid_y = (y.max()+y.min()) * 0.5
            mid_z = (z.max()+z.min()) * 0.5
            ax.set_xlim(mid_x - max_range, mid_x + max_range)
            ax.set_ylim(mid_y - max_range, mid_y + max_range)
            ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Set viewing angle
        ax.view_init(elev=20, azim=45)
        
        # Remove axis ticks
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Pharmacophore model saved to {output_path}")
        return output_path
    
    def render_binding_site_analysis(self, binding_site_data: Dict[str, Any],
                                   title: str = "Binding Site Analysis",
                                   output_name: str = "binding_site") -> Path:
        """
        Render binding site analysis with pocket visualization.
        
        Args:
            binding_site_data: Dictionary with binding site information
            title: Figure title
            output_name: Output filename (without extension)
            
        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(title, fontsize=16, fontweight='bold')
        
        # 1. Binding site volume
        ax1 = axes[0, 0]
        if 'pocket_volume' in binding_site_data:
            volume = binding_site_data['pocket_volume']
            ax1.bar(['Pocket Volume'], [volume], color='lightblue', alpha=0.7)
            ax1.set_ylabel('Volume (Å³)')
            ax1.set_title('Binding Site Volume')
            ax1.grid(True, alpha=0.3)
        
        # 2. Hydrophobicity distribution
        ax2 = axes[0, 1]
        if 'hydrophobicity' in binding_site_data:
            hydrophobicity = binding_site_data['hydrophobicity']
            ax2.hist(hydrophobicity, bins=20, alpha=0.7, color='green', edgecolor='black')
            ax2.set_xlabel('Hydrophobicity Score')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Hydrophobicity Distribution')
            ax2.grid(True, alpha=0.3)
        
        # 3. Electrostatic potential
        ax3 = axes[1, 0]
        if 'electrostatic_potential' in binding_site_data:
            potential = binding_site_data['electrostatic_potential']
            im = ax3.imshow(potential, cmap='RdBu_r', aspect='auto')
            ax3.set_title('Electrostatic Potential')
            ax3.set_xlabel('X (Å)')
            ax3.set_ylabel('Y (Å)')
            plt.colorbar(im, ax=ax3, label='Potential (kcal/mol)')
        
        # 4. Accessibility analysis
        ax4 = axes[1, 1]
        if 'accessibility' in binding_site_data:
            accessibility = binding_site_data['accessibility']
            ax4.plot(accessibility, 'o-', color='purple', linewidth=2, markersize=4)
            ax4.set_xlabel('Residue Index')
            ax4.set_ylabel('Accessibility Score')
            ax4.set_title('Residue Accessibility')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Binding site analysis saved to {output_path}")
        return output_path
    
    def create_molecular_gallery(self, molecules: List[Dict[str, Any]],
                               output_name: str = "molecular_gallery") -> Path:
        """
        Create a gallery of molecular structures.
        
        Args:
            molecules: List of molecule dictionaries with coordinates and properties
            output_name: Output filename (without extension)
            
        Returns:
            Path to saved figure
        """
        n_molecules = len(molecules)
        cols = min(4, n_molecules)
        rows = (n_molecules + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1 or cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        for i, molecule in enumerate(molecules):
            if i >= len(axes):
                break

            ax = axes[i]

            # Extract molecule data
            coordinates = molecule.get('coordinates')

            if coordinates is None:
                logger.warning(f"Skipping molecule {i+1} - coordinates not provided")
                ax = fig.add_subplot(rows, cols, i+1)
                ax.text(0.5, 0.5, 'Coordinates not available',
                       ha='center', va='center', fontsize=10, style='italic')
                ax.axis('off')
                continue

            atom_types = molecule.get('atom_types', ['C'] * len(coordinates))
            bonds = molecule.get('bonds', [])
            name = molecule.get('name', f'Molecule {i+1}')
            
            # Create 3D plot
            ax = fig.add_subplot(rows, cols, i+1, projection='3d')
            
            # Render atoms
            x, y, z = coordinates[:, 0], coordinates[:, 1], coordinates[:, 2]
            for j, (xi, yi, zi, atom_type) in enumerate(zip(x, y, z, atom_types)):
                color = self.atom_colors.get(atom_type, '#909090')
                ax.scatter(xi, yi, zi, c=color, s=50, alpha=0.8)
            
            # Render bonds
            if bonds:
                for bond in bonds:
                    if len(bond) >= 2:
                        i_atom, j_atom = bond[0], bond[1]
                        if i_atom < len(coordinates) and j_atom < len(coordinates):
                            ax.plot([coordinates[i_atom, 0], coordinates[j_atom, 0]],
                                   [coordinates[i_atom, 1], coordinates[j_atom, 1]],
                                   [coordinates[i_atom, 2], coordinates[j_atom, 2]],
                                   'k-', alpha=0.6, linewidth=1)
            
            ax.set_title(name, fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_zticks([])
            
            # Set equal aspect ratio
            if len(coordinates) > 0:
                max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
                mid_x = (x.max()+x.min()) * 0.5
                mid_y = (y.max()+y.min()) * 0.5
                mid_z = (z.max()+z.min()) * 0.5
                ax.set_xlim(mid_x - max_range, mid_x + max_range)
                ax.set_ylim(mid_y - max_range, mid_y + max_range)
                ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        # Hide unused subplots
        for i in range(n_molecules, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        # Save figure
        output_path = self.output_dir / f"{output_name}.png"
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        fig.savefig(output_path.with_suffix('.pdf'), bbox_inches='tight')
        plt.close()
        
        logger.info(f"Molecular gallery saved to {output_path}")
        return output_path


def create_molecular_visualization_suite(molecular_data: Dict[str, Any],
                                       output_dir: Union[str, Path] = "molecular_figures") -> Dict[str, Path]:
    """
    Convenience function to create a complete molecular visualization suite.
    
    Args:
        molecular_data: Dictionary with molecular data
        output_dir: Output directory for figures
        
    Returns:
        Dictionary mapping visualization types to output paths
    """
    renderer = MolecularRenderer(output_dir)
    paths = {}
    
    # Generate 3D molecular structures
    if 'molecules' in molecular_data:
        molecules = molecular_data['molecules']
        for i, molecule in enumerate(molecules[:5]):  # Limit to 5 molecules
            try:
                path = renderer.render_3d_molecule(
                    molecule.get('coordinates'),
                    molecule.get('atom_types', []),
                    molecule.get('bonds'),
                    f"3D Structure {i+1}",
                    f"3d_molecule_{i+1}"
                )
                paths[f'3d_molecule_{i+1}'] = path
            except Exception as e:
                logger.error(f"Failed to render 3D molecule {i+1}: {e}")
    
    # Generate molecular gallery
    if 'molecules' in molecular_data:
        try:
            path = renderer.create_molecular_gallery(molecular_data['molecules'])
            paths['molecular_gallery'] = path
        except Exception as e:
            logger.error(f"Failed to create molecular gallery: {e}")
    
    # Generate protein-ligand complex
    if 'protein_ligand_complex' in molecular_data:
        complex_data = molecular_data['protein_ligand_complex']
        try:
            path = renderer.render_protein_ligand_complex(
                complex_data.get('protein_coords', np.array([])),
                complex_data.get('ligand_coords', np.array([])),
                complex_data.get('protein_atoms', []),
                complex_data.get('ligand_atoms', []),
                complex_data.get('interactions', [])
            )
            paths['protein_ligand_complex'] = path
        except Exception as e:
            logger.error(f"Failed to render protein-ligand complex: {e}")
    
    # Generate pharmacophore
    if 'pharmacophore' in molecular_data:
        try:
            path = renderer.render_pharmacophore(molecular_data['pharmacophore'])
            paths['pharmacophore'] = path
        except Exception as e:
            logger.error(f"Failed to render pharmacophore: {e}")
    
    # Generate binding site analysis
    if 'binding_site' in molecular_data:
        try:
            path = renderer.render_binding_site_analysis(molecular_data['binding_site'])
            paths['binding_site'] = path
        except Exception as e:
            logger.error(f"Failed to render binding site analysis: {e}")
    
    logger.info(f"Generated {len(paths)} molecular visualizations")
    return paths


if __name__ == "__main__":
    # Example usage
    sample_molecular_data = {
        'molecules': [
            {
                'coordinates': np.random.rand(20, 3) * 10,
                'atom_types': ['C'] * 15 + ['N'] * 3 + ['O'] * 2,
                'bonds': [(i, i+1) for i in range(19)],
                'name': 'Sample Molecule 1'
            },
            {
                'coordinates': np.random.rand(25, 3) * 10,
                'atom_types': ['C'] * 18 + ['N'] * 4 + ['O'] * 3,
                'bonds': [(i, i+1) for i in range(24)],
                'name': 'Sample Molecule 2'
            }
        ],
        'pharmacophore': [
            {'type': 'hydrogen_bond_donor', 'coordinates': [0, 0, 0], 'radius': 1.5},
            {'type': 'hydrogen_bond_acceptor', 'coordinates': [3, 0, 0], 'radius': 1.5},
            {'type': 'hydrophobic', 'coordinates': [1.5, 2, 0], 'radius': 2.0}
        ]
    }
    
    # Create visualizations
    paths = create_molecular_visualization_suite(sample_molecular_data)
    print(f"Generated {len(paths)} molecular visualizations:")
    for viz_type, path in paths.items():
        print(f"  {viz_type}: {path}")
