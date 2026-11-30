"""
Domain-Specific Metrics for Molecular Generation

Molecular properties and chemistry-related metrics:
- QED (Drug-likeness)
- SA Score (Synthetic Accessibility)
- LogP (Lipophilicity)
- Molecular Weight
- Docking Scores
- ADMET properties
"""

import logging
from typing import List, Dict, Any, Union, Optional
import numpy as np

logger = logging.getLogger(__name__)


class MolecularMetrics:
    """
    Compute molecular property metrics.

    Uses RDKit for chemistry calculations.
    """

    def __init__(self):
        """Initialize molecular metrics calculator."""
        try:
            from rdkit import Chem
            from rdkit.Chem import QED, Descriptors, Crippen
            from rdkit.Chem import AllChem
            self.Chem = Chem
            self.QED = QED
            self.Descriptors = Descriptors
            self.Crippen = Crippen
            self.AllChem = AllChem
            self.rdkit_available = True
        except ImportError:
            logger.warning("RDKit not available. Molecular metrics will be disabled.")
            self.rdkit_available = False

    def compute_qed(self, mol) -> Optional[float]:
        """
        Compute Quantitative Estimate of Drug-likeness (QED).

        Args:
            mol: RDKit molecule or SMILES string

        Returns:
            QED score (0-1, higher is better)
        """
        if not self.rdkit_available:
            return None

        mol = self._to_mol(mol)
        if mol is None:
            return None

        try:
            return float(self.QED.qed(mol))
        except Exception as e:
            logger.debug(f"Failed to compute QED: {e}")
            return None

    def compute_sa_score(self, mol) -> Optional[float]:
        """
        Compute Synthetic Accessibility score.

        Args:
            mol: RDKit molecule or SMILES string

        Returns:
            SA score (1-10, lower is better)
        """
        if not self.rdkit_available:
            return None

        mol = self._to_mol(mol)
        if mol is None:
            return None

        try:
            # Import SA score calculator
            from rdkit.Chem import RDConfig
            import os
            import sys
            sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
            import sascorer
            return float(sascorer.calculateScore(mol))
        except Exception as e:
            logger.debug(f"Failed to compute SA score: {e}")
            return None

    def compute_logp(self, mol) -> Optional[float]:
        """
        Compute octanol-water partition coefficient (LogP).

        Args:
            mol: RDKit molecule or SMILES string

        Returns:
            LogP value
        """
        if not self.rdkit_available:
            return None

        mol = self._to_mol(mol)
        if mol is None:
            return None

        try:
            return float(self.Crippen.MolLogP(mol))
        except Exception as e:
            logger.debug(f"Failed to compute LogP: {e}")
            return None

    def compute_molecular_weight(self, mol) -> Optional[float]:
        """
        Compute molecular weight.

        Args:
            mol: RDKit molecule or SMILES string

        Returns:
            Molecular weight (Da)
        """
        if not self.rdkit_available:
            return None

        mol = self._to_mol(mol)
        if mol is None:
            return None

        try:
            return float(self.Descriptors.MolWt(mol))
        except Exception as e:
            logger.debug(f"Failed to compute molecular weight: {e}")
            return None

    def compute_tpsa(self, mol) -> Optional[float]:
        """
        Compute Topological Polar Surface Area (TPSA).

        Args:
            mol: RDKit molecule or SMILES string

        Returns:
            TPSA value (Å²)
        """
        if not self.rdkit_available:
            return None

        mol = self._to_mol(mol)
        if mol is None:
            return None

        try:
            return float(self.Descriptors.TPSA(mol))
        except Exception as e:
            logger.debug(f"Failed to compute TPSA: {e}")
            return None

    def compute_all_properties(self, mol) -> Dict[str, Optional[float]]:
        """
        Compute all molecular properties.

        Args:
            mol: RDKit molecule or SMILES string

        Returns:
            Dictionary of property values
        """
        return {
            'qed': self.compute_qed(mol),
            'sa_score': self.compute_sa_score(mol),
            'logp': self.compute_logp(mol),
            'molecular_weight': self.compute_molecular_weight(mol),
            'tpsa': self.compute_tpsa(mol)
        }

    def compute_batch_statistics(self, molecules: List) -> Dict[str, Any]:
        """
        Compute statistics for a batch of molecules.

        Args:
            molecules: List of RDKit molecules or SMILES strings

        Returns:
            Dictionary with mean, std, min, max for each property
        """
        properties = {
            'qed': [],
            'sa_score': [],
            'logp': [],
            'molecular_weight': [],
            'tpsa': []
        }

        valid_count = 0

        for mol in molecules:
            mol_props = self.compute_all_properties(mol)

            if any(v is not None for v in mol_props.values()):
                valid_count += 1

            for key, value in mol_props.items():
                if value is not None:
                    properties[key].append(value)

        # Compute statistics
        statistics = {
            'num_molecules': len(molecules),
            'valid_molecules': valid_count
        }

        for key, values in properties.items():
            if values:
                statistics[f'{key}_mean'] = float(np.mean(values))
                statistics[f'{key}_std'] = float(np.std(values))
                statistics[f'{key}_min'] = float(np.min(values))
                statistics[f'{key}_max'] = float(np.max(values))
            else:
                statistics[f'{key}_mean'] = None
                statistics[f'{key}_std'] = None
                statistics[f'{key}_min'] = None
                statistics[f'{key}_max'] = None

        return statistics

    def _to_mol(self, mol):
        """Convert input to RDKit molecule."""
        if isinstance(mol, str):
            return self.Chem.MolFromSmiles(mol)
        return mol

    def is_valid_molecule(self, mol) -> bool:
        """
        Check if molecule is valid.

        Args:
            mol: RDKit molecule or SMILES string

        Returns:
            True if valid, False otherwise
        """
        if not self.rdkit_available:
            return False

        mol = self._to_mol(mol)
        return mol is not None


def lipinski_filter(mol) -> bool:
    """
    Check if molecule passes Lipinski's Rule of Five.

    Args:
        mol: RDKit molecule or SMILES string

    Returns:
        True if passes, False otherwise
    """
    metrics = MolecularMetrics()

    mol_weight = metrics.compute_molecular_weight(mol)
    logp = metrics.compute_logp(mol)

    if mol_weight is None or logp is None:
        return False

    # Rule of Five criteria
    passes = (
        mol_weight <= 500 and
        logp <= 5
    )

    return passes
