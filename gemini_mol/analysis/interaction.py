import os
import shutil
import tempfile
import subprocess
import xml.etree.ElementTree as ET
from rdkit import Chem
import logging
from typing import Dict, Optional, Union
from ..utils.rdkit_utils import uff_relax

logger = logging.getLogger(__name__)

class InteractionAnalyzer:
    """
    Analyzes protein-ligand interactions using PLIP.
    """
    
    def __init__(self):
        self.plip_available = shutil.which("plip") is not None
        if not self.plip_available:
            logger.warning("PLIP not found in path. Interaction analysis will be disabled.")

    def _merge_structures(self, protein_pdb: str, ligand_mol: Chem.Mol, output_path: str):
        """Merge protein PDB and ligand Mol into a single PDB complex."""
        protein = Chem.MolFromPDBFile(protein_pdb)
        if protein is None:
            raise ValueError(f"Could not load protein from {protein_pdb}")
            
        # Ensure ligand has 3D coords
        if ligand_mol.GetNumConformers() == 0:
            raise ValueError("Ligand has no 3D conformers")
            
        # Optional: Relax ligand to fix minor clashes before analysis
        ligand_mol = uff_relax(ligand_mol, relax_iter=100, use_gpu=True) or ligand_mol
        
        complex_mol = Chem.CombineMols(protein, ligand_mol)
        Chem.MolToPDBFile(complex_mol, output_path)

    def _parse_plip_xml(self, xml_file: str) -> Dict[str, int]:
        """Parse separate PLIP XML report."""
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
            
            # Find the binding site (usually the first one for single ligand)
            bs = root.find(".//bindingsite")
            if bs is None:
                return {}
                
            interactions = bs.find("interactions")
            if interactions is None:
                return {}
                
            result = {
                'hydrophobic': len(interactions.findall('hydrophobic_interactions/hydrophobic_interaction')),
                'hydrogen_bonds': len(interactions.findall('hydrogen_bonds/hydrogen_bond')),
                'water_bridges': len(interactions.findall('water_bridges/water_bridge')),
                'salt_bridges': len(interactions.findall('salt_bridges/salt_bridge')),
                'pi_stacks': len(interactions.findall('pi_stacks/pi_stack')),
                'pi_cation': len(interactions.findall('pi_cation_interactions/pi_cation_interaction')),
                'halogen_bonds': len(interactions.findall('halogen_bonds/halogen_bond')),
                'metal_complexes': len(interactions.findall('metal_complexes/metal_complex'))
            }
            # Calculate total interactions
            result['total_interactions'] = sum(result.values())
            return result
            
        except Exception as e:
            logger.warning(f"Failed to parse PLIP XML: {e}")
            return {}

    def analyze(self, protein_path: str, ligand_mol: Chem.Mol) -> Dict[str, int]:
        """
        Run PLIP analysis on a protein-ligand pair.
        
        Args:
            protein_path: Path to protein PDB file
            ligand_mol: RDKit molecule with 3D conformer
            
        Returns:
            Dictionary of interaction counts.
        """
        if not self.plip_available:
            return {}
            
        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                # 1. Create merged PDB
                complex_path = os.path.join(tmp_dir, "complex.pdb")
                self._merge_structures(protein_path, ligand_mol, complex_path)
                
                # 2. Run PLIP
                # -f: input file, -x: xml output, -o: output dir, -q: quiet
                cmd = ["plip", "-f", complex_path, "-x", "-o", tmp_dir, "-q"]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                
                # 3. Parse Report
                report_file = os.path.join(tmp_dir, "report.xml")
                if os.path.exists(report_file):
                    return self._parse_plip_xml(report_file)
                else:
                    return {}
                    
            except Exception as e:
                logger.debug(f"Interaction analysis failed: {e}")
                return {}
