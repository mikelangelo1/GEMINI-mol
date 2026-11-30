"""
AutoDockVinaSurrogate surrogate model.
"""

"""
Surrogate Models for Multi-Objective Optimization.

Integrates pre-trained models for differentiable approximation of non-differentiable objectives:
- Chemprop v1.6.1 (D-MPNN): QED and SA score prediction
- ADMET-AI: Comprehensive ADMET property prediction (41 endpoints)
- TankBind: Structure-based binding affinity prediction

Reference:
    GEMINI-Mol: Uncertainty-Guided Multi-Objective Multi-Target Diffusion
    for Structure-Based Drug Design

    Key Citations:
    - Chemprop v1.6.1: Yang et al. (2019), Heid et al. (2024)
    - ADMET-AI: Swanson et al. (2024)
    - TankBind: Lu et al. (2022)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import logging
from pathlib import Path
from gemini_mol.utils.sascorer import compute_sa_score
from openbabel import pybel, openbabel as ob
    
OPENBABEL_AVAILABLE = True

logger = logging.getLogger(__name__)

class AutoDockVinaSurrogate(nn.Module):
    """
    Wrapper for AutoDock Vina molecular docking.

    Use Cases:
    - **Post-hoc validation**: Gold-standard binding affinity for validation
    - **Benchmark comparison**: Compare ML predictions vs physics-based docking

    Note: NOT differentiable - cannot be used for gradient-based guidance.
    Use TankBindSurrogate during generation, then validate with Vina.

    Citation: Trott & Olson (2010), Eberhardt et al. (2021)
    """

    def __init__(
        self,
        receptor_pdbqt_path: Optional[str] = None,
        center: Optional[List[float]] = None,
        box_size: Optional[List[float]] = None,
        exhaustiveness: int = 8
    ):
        """
        Initialize AutoDock Vina surrogate.

        Args:
            receptor_pdbqt_path: Path to prepared receptor (.pdbqt format)
            center: Binding site center [x, y, z]
            box_size: Search box size [size_x, size_y, size_z]
            exhaustiveness: Search exhaustiveness (default 8)
        """
        super().__init__()
        self.receptor_path = receptor_pdbqt_path
        self.center = center
        self.box_size = box_size or [20.0, 20.0, 20.0]  # Default 20Å box
        self.exhaustiveness = exhaustiveness

        try:
            from vina import Vina
            self.vina_available = True
            logger.info("AutoDock Vina loaded successfully")
        except ImportError:
            self.vina_available = False
            logger.warning(
                "AutoDock Vina not installed. Install with: "
                "conda install -c conda-forge vina"
            )

    def dock(
        self,
        ligand_smiles: str,
        return_pose: bool = False
    ) -> Union[float, Tuple[float, str]]:
        """
        Perform molecular docking and return binding affinity.

        Args:
            ligand_smiles: SMILES string of ligand
            return_pose: If True, also return docked pose as PDB string

        Returns:
            Binding affinity in kcal/mol (lower = stronger binding)
            If return_pose=True, returns (affinity, pose_pdbqt_string)

        Raises:
            RuntimeError: If Vina is not available or receptor not configured
        """
        if self.receptor_path is None or self.center is None:
            raise RuntimeError(
                "Receptor and binding site center must be configured. "
                "Set receptor_pdbqt_path and center during initialization."
            )

        from rdkit import Chem
        from rdkit.Chem import AllChem
        from ..utils.docking import LigandPreparer, VinaRunner, VINA_AVAILABLE
        import tempfile
        import os

        if not VINA_AVAILABLE:
            raise RuntimeError(
                "AutoDock Vina not installed. Install with: "
                "conda install -c conda-forge vina"
            )

        # Convert SMILES to 3D structure
        mol = Chem.MolFromSmiles(ligand_smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {ligand_smiles}")

        # Generate 3D coordinates
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.UFFOptimizeMolecule(mol)

        # Prepare ligand using advanced workflow
        with tempfile.TemporaryDirectory() as tmpdir:
            ligand_pdbqt = os.path.join(tmpdir, 'ligand.pdbqt')
            
            try:
                preparer = LigandPreparer(mol)
                preparer.to_pdbqt_file(ligand_pdbqt)
            except RuntimeError:
                # Fallback to basic preparation if meeko unavailable
                logger.warning("Using fallback ligand preparation (meeko unavailable)")
                pdb_path = os.path.join(tmpdir, 'ligand.pdb')
                with open(pdb_path, 'w') as f:
                    f.write(Chem.MolToPDBBlock(mol))
                os.system(f"obabel {pdb_path} -O {ligand_pdbqt} -h > /dev/null 2>&1")

            # Run docking
            runner = VinaRunner(
                ligand_pdbqt=ligand_pdbqt,
                receptor_pdbqt=self.receptor_path,
                center=self.center,
                box_size=self.box_size,
                exhaustiveness=self.exhaustiveness
            )
            
            affinity, pose = runner.dock(mode='dock', n_poses=1)

            if return_pose:
                return affinity, pose
            else:
                return affinity

    def score_batch(
        self,
        smiles_list: List[str]
    ) -> List[float]:
        """
        Score multiple ligands with AutoDock Vina.

        Args:
            smiles_list: List of SMILES strings

        Returns:
            List of binding affinities in kcal/mol

        Note: This runs sequentially and can be slow for large batches.
        """
        affinities = []
        for smiles in smiles_list:
            try:
                affinity = self.dock(smiles)
                affinities.append(affinity)
            except Exception as e:
                logger.warning(f"Docking failed for {smiles}: {e}")
                affinities.append(float('inf'))  # High energy = failed docking

        return affinities

    def forward(self, smiles: Union[str, List[str]]) -> Union[float, List[float]]:
        """Forward pass for compatibility."""
        if isinstance(smiles, str):
            return self.dock(smiles)
        else:
            return self.score_batch(smiles)
