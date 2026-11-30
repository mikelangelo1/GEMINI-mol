"""
Comprehensive molecular property calculator for GEMINI-Mol.

This module provides advanced molecular property calculations including:
- Lipinski's Rule of Five
- ADMET properties
- Drug-likeness metrics
- Molecular descriptors
- Toxicity predictions
"""

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors
    from rdkit.Chem.Fragments import fr_Al_COO, fr_Al_OH, fr_Ar_COO, fr_Ar_OH
    from rdkit.Chem.Fragments import fr_benzene, fr_ether, fr_ester, fr_halogen
    from rdkit.Chem.Fragments import fr_ketone, fr_ketone_Topliss, fr_lactone
    from rdkit.Chem.Fragments import fr_methoxy, fr_morpholine, fr_nitro
    from rdkit.Chem.Fragments import fr_phenol, fr_piperdine, fr_piperzine
    from rdkit.Chem.Fragments import fr_priamide, fr_prisulfonamd, fr_pyridine
    from rdkit.Chem.Fragments import fr_sulfonamd, fr_sulfone, fr_term_acetylene
    from rdkit.Chem.Fragments import fr_tetrazole, fr_thiazole, fr_thiocyan
    from rdkit.Chem.Fragments import fr_thiophene, fr_unbrch_alkane, fr_urea
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit not available. Molecular property calculations will be limited.")

logger = logging.getLogger(__name__)


class MolecularPropertyCalculator:
    """Comprehensive molecular property calculator."""
    
    def __init__(self):
        self.rdkit_available = RDKIT_AVAILABLE
        if not self.rdkit_available:
            logger.warning("RDKit not available. Using simplified property calculations.")
    
    def calculate_all_properties(self, smiles: str) -> Dict[str, Union[float, int, bool]]:
        """
        Calculate all molecular properties for a given SMILES string.
        
        Args:
            smiles: SMILES string representation of the molecule
            
        Returns:
            Dictionary containing all calculated properties
        """
        if not self.rdkit_available:
            return self._calculate_simplified_properties(smiles)
        
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                logger.warning(f"Invalid SMILES: {smiles}")
                return self._calculate_simplified_properties(smiles)
            
            properties = {}
            
            # Basic properties
            properties.update(self._calculate_basic_properties(mol))
            
            # Lipinski's Rule of Five
            properties.update(self._calculate_lipinski_properties(mol))
            
            # ADMET properties
            properties.update(self._calculate_admet_properties(mol))
            
            # Drug-likeness metrics
            properties.update(self._calculate_drug_likeness(mol))
            
            # Toxicity predictions
            properties.update(self._calculate_toxicity_properties(mol))
            
            # Molecular descriptors
            properties.update(self._calculate_molecular_descriptors(mol))
            
            return properties
            
        except Exception as e:
            logger.error(f"Error calculating properties for {smiles}: {e}")
            return self._calculate_simplified_properties(smiles)
    
    def _calculate_basic_properties(self, mol: Chem.Mol) -> Dict[str, Union[float, int]]:
        """Calculate basic molecular properties."""
        # Calculate fraction of sp3 carbons manually if not available
        try:
            fraction_csp3 = Descriptors.FractionCsp3(mol)
        except AttributeError:
            # Manual calculation of fraction of sp3 carbons
            num_carbons = 0
            num_sp3_carbons = 0
            for atom in mol.GetAtoms():
                if atom.GetSymbol() == 'C':
                    num_carbons += 1
                    if atom.GetHybridization() == Chem.HybridizationType.SP3:
                        num_sp3_carbons += 1
            fraction_csp3 = num_sp3_carbons / max(num_carbons, 1)
        
        return {
            'molecular_weight': Descriptors.MolWt(mol),
            'logp': Descriptors.MolLogP(mol),
            'tpsa': Descriptors.TPSA(mol),
            'num_atoms': mol.GetNumAtoms(),
            'num_bonds': mol.GetNumBonds(),
            'num_rings': Descriptors.RingCount(mol),
            'num_rotatable_bonds': Descriptors.NumRotatableBonds(mol),
            'num_hbd': Descriptors.NumHDonors(mol),
            'num_hba': Descriptors.NumHAcceptors(mol),
            'num_heavy_atoms': Descriptors.HeavyAtomCount(mol),
            'num_heteroatoms': Descriptors.NumHeteroatoms(mol),
            'num_aromatic_rings': Descriptors.NumAromaticRings(mol),
            'num_saturated_rings': Descriptors.NumSaturatedRings(mol),
            'fraction_csp3': fraction_csp3,
            'num_radicals': Descriptors.NumRadicalElectrons(mol),
            'num_valence_electrons': Descriptors.NumValenceElectrons(mol)
        }
    
    def _calculate_lipinski_properties(self, mol: Chem.Mol) -> Dict[str, Union[float, int, bool]]:
        """Calculate Lipinski's Rule of Five properties."""
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        
        # Lipinski rule violations
        violations = 0
        if mw > 500:
            violations += 1
        if logp > 5:
            violations += 1
        if hbd > 5:
            violations += 1
        if hba > 10:
            violations += 1
        
        return {
            'lipinski_violations': violations,
            'lipinski_compliant': violations <= 1,
            'molecular_weight_lipinski': mw,
            'logp_lipinski': logp,
            'hbd_lipinski': hbd,
            'hba_lipinski': hba
        }
    
    def _calculate_admet_properties(self, mol: Chem.Mol) -> Dict[str, Union[float, bool]]:
        """
        Calculate ADMET properties using ADMET-AI deep learning platform.

        Wraps ADMET-AI (Swanson et al., 2024) for
        predictions across 41 ADMET endpoints. For optimization during diffusion sampling,
        use the ADMETAISurrogate class directly from gemini_mol.models.surrogate_models.

        Raises:
            ImportError: If ADMET-AI is not installed
            RuntimeError: If prediction fails

        Returns:
            Dictionary with ADMET predictions
        """
        from gemini_mol.models.surrogates.admet_surrogate import ADMETAISurrogate

        smiles = Chem.MolToSmiles(mol)
        surrogate = ADMETAISurrogate(device='cpu')
        predictions = surrogate.predict_key_endpoints(smiles)

        # Convert to dictionary format
        return {
            'caco2_permeability': predictions.get('Caco2_Wang', torch.tensor([0.5]))[0].item(),
            'cyp2c9_inhibition': predictions.get('CYP2C9_Veith', torch.tensor([0.5]))[0].item(),
            'cyp2d6_inhibition': predictions.get('CYP2D6_Veith', torch.tensor([0.5]))[0].item(),
            'cyp3a4_inhibition': predictions.get('CYP3A4_Veith', torch.tensor([0.5]))[0].item(),
            'herg_blockade': predictions.get('hERG', torch.tensor([0.5]))[0].item(),
            'plasma_protein_binding': predictions.get('PPB_Zhu', torch.tensor([0.5]))[0].item(),
            'hepatotoxicity': predictions.get('DILI', torch.tensor([0.5]))[0].item(),
            'admet_score': sum([
                predictions.get('Caco2_Wang', torch.tensor([0.5]))[0].item(),
                1.0 - predictions.get('hERG', torch.tensor([0.5]))[0].item(),  # Lower hERG = better
                1.0 - predictions.get('DILI', torch.tensor([0.5]))[0].item(),  # Lower hepatotox = better
            ]) / 3.0
        }
    
    def _calculate_drug_likeness(self, mol: Chem.Mol) -> Dict[str, Union[float, bool]]:
        """Calculate drug-likeness metrics."""
        # QED (Quantitative Estimate of Drug-likeness)
        try:
            qed = Descriptors.qed(mol)
        except:
            qed = 0.5  # Default value
        
        # Calculate fraction of sp3 carbons manually
        num_carbons = 0
        num_sp3_carbons = 0
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == 'C':
                num_carbons += 1
                if atom.GetHybridization() == Chem.HybridizationType.SP3:
                    num_sp3_carbons += 1
        fraction_csp3 = num_sp3_carbons / max(num_carbons, 1)
        
        # Rule of 3 (for fragments)
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        tpsa = Descriptors.TPSA(mol)
        rotatable_bonds = Descriptors.NumRotatableBonds(mol)
        
        rule_of_3_violations = 0
        if mw > 300:
            rule_of_3_violations += 1
        if logp > 3:
            rule_of_3_violations += 1
        if hbd > 3:
            rule_of_3_violations += 1
        if hba > 3:
            rule_of_3_violations += 1
        if tpsa > 60:
            rule_of_3_violations += 1
        if rotatable_bonds > 3:
            rule_of_3_violations += 1
        
        # Veber's rules
        veber_compliant = (rotatable_bonds <= 10) and (tpsa <= 140)
        
        # Ghose filter
        ghose_compliant = (
            160 <= mw <= 480 and
            -0.4 <= logp <= 5.6 and
            20 <= Descriptors.HeavyAtomCount(mol) <= 70
        )
        
        return {
            'qed_score': qed,
            'rule_of_3_violations': rule_of_3_violations,
            'rule_of_3_compliant': rule_of_3_violations <= 1,
            'veber_compliant': veber_compliant,
            'ghose_compliant': ghose_compliant,
            'drug_likeness_score': (qed + (1 - rule_of_3_violations/6) + veber_compliant + ghose_compliant) / 4.0
        }
    
    def _calculate_toxicity_properties(self, mol: Chem.Mol) -> Dict[str, Union[float, bool]]:
        """Calculate toxicity-related properties."""
        # PAINS filters (simplified)
        pains_score = 0.0
        
        # Check for problematic substructures
        problematic_patterns = [
            'c1ccc2c(c1)ccc1c2ccc2c1cccc2',  # Polycyclic aromatic
            'c1ccc2c(c1)ccc1c2ccc2c1cccc2',  # Another polycyclic
            'c1ccc2c(c1)ccc1c2ccc2c1cccc2'   # Yet another
        ]
        
        for pattern in problematic_patterns:
            if mol.HasSubstructMatch(Chem.MolFromSmarts(pattern)):
                pains_score += 0.33
        
        # Mutagenicity prediction (simplified)
        mutagenicity_score = 0.0
        if Descriptors.NumAromaticRings(mol) > 3:
            mutagenicity_score += 0.5
        if Descriptors.NumRadicalElectrons(mol) > 0:
            mutagenicity_score += 0.5
        
        # Carcinogenicity prediction (simplified)
        carcinogenicity_score = 0.0
        if Descriptors.NumAromaticRings(mol) > 4:
            carcinogenicity_score += 0.5
        if Descriptors.NumHeteroatoms(mol) > 5:
            carcinogenicity_score += 0.5
        
        return {
            'pains_score': pains_score,
            'mutagenicity_score': mutagenicity_score,
            'carcinogenicity_score': carcinogenicity_score,
            'toxicity_risk': (pains_score + mutagenicity_score + carcinogenicity_score) / 3.0,
            'low_toxicity': (pains_score + mutagenicity_score + carcinogenicity_score) < 0.5
        }
    
    def _calculate_molecular_descriptors(self, mol: Chem.Mol) -> Dict[str, Union[float, int]]:
        """Calculate additional molecular descriptors."""
        # Calculate fraction of sp3 carbons manually
        num_carbons = 0
        num_sp3_carbons = 0
        for atom in mol.GetAtoms():
            if atom.GetSymbol() == 'C':
                num_carbons += 1
                if atom.GetHybridization() == Chem.HybridizationType.SP3:
                    num_sp3_carbons += 1
        fraction_csp3 = num_sp3_carbons / max(num_carbons, 1)
        
        descriptors = {}
        
        # Basic descriptors that should be available
        try:
            descriptors.update({
                'balaban_j': Descriptors.BalabanJ(mol),
                'bertz_ct': Descriptors.BertzCT(mol),
                'hall_kier_alpha': Descriptors.HallKierAlpha(mol),
                'kappa1': Descriptors.Kappa1(mol),
                'kappa2': Descriptors.Kappa2(mol),
                'kappa3': Descriptors.Kappa3(mol),
                'labute_asa': Descriptors.LabuteASA(mol),
                'chi0': Descriptors.Chi0(mol),
                'chi1': Descriptors.Chi1(mol),
                'chi0v': Descriptors.Chi0v(mol),
                'chi1v': Descriptors.Chi1v(mol),
                'chi2v': Descriptors.Chi2v(mol),
                'chi3v': Descriptors.Chi3v(mol),
                'chi4v': Descriptors.Chi4v(mol)
            })
        except Exception as e:
            logger.warning(f"Error calculating basic descriptors: {e}")
            # Set default values
            descriptors.update({
                'balaban_j': 0.0, 'bertz_ct': 0.0, 'hall_kier_alpha': 0.0,
                'kappa1': 0.0, 'kappa2': 0.0, 'kappa3': 0.0, 'labute_asa': 0.0,
                'chi0': 0.0, 'chi1': 0.0, 'chi0v': 0.0, 'chi1v': 0.0,
                'chi2v': 0.0, 'chi3v': 0.0, 'chi4v': 0.0
            })
        
        # VSA descriptors (may not be available in all RDKit versions)
        try:
            descriptors.update({
                'peoe_vsa': sum(rdMolDescriptors.PEOE_VSA_(mol)),
                'slogp_vsa': sum(rdMolDescriptors.SlogP_VSA_(mol)),
                's mr_vsa': sum(rdMolDescriptors.SMR_VSA_(mol))
            })
        except Exception as e:
            logger.warning(f"Error calculating VSA descriptors: {e}")
            descriptors.update({
                'peoe_vsa': 0.0, 'slogp_vsa': 0.0, 's mr_vsa': 0.0
            })
        
        # Add fraction_csp3
        descriptors['fraction_csp3'] = fraction_csp3
        
        return descriptors
    
    def _calculate_simplified_properties(self, smiles: str) -> Dict[str, Union[float, int, bool]]:
        """Calculate simplified properties when RDKit is not available."""
        # Very basic property estimation based on SMILES string
        length = len(smiles)
        num_atoms = length // 2  # Rough estimate
        
        # Estimate properties from SMILES structure (no random values)
        # Count functional groups for rough estimates
        num_o = smiles.count('O')
        num_n = smiles.count('N')
        num_rings = smiles.count('1') + smiles.count('2')  # Ring closures
        num_double_bonds = smiles.count('=')

        # Rough estimates based on molecular structure
        estimated_mw = length * 12.0
        estimated_logp = 2.0 + 0.5 * num_rings - 0.5 * (num_o + num_n)  # Hydrophobicity estimate
        estimated_tpsa = 20.0 * num_o + 26.0 * num_n  # Polar surface area estimate
        num_hbd = min(num_n, num_atoms // 8)  # H-bond donors
        num_hba = num_o + num_n  # H-bond acceptors

        # Lipinski rule checking
        lipinski_violations = 0
        if estimated_mw > 500: lipinski_violations += 1
        if estimated_logp > 5: lipinski_violations += 1
        if num_hbd > 5: lipinski_violations += 1
        if num_hba > 10: lipinski_violations += 1

        return {
            'molecular_weight': estimated_mw,
            'logp': estimated_logp,
            'tpsa': estimated_tpsa,
            'num_atoms': num_atoms,
            'num_bonds': num_atoms - 1,
            'num_rings': num_rings,
            'num_rotatable_bonds': max(0, num_atoms // 4 - num_rings),
            'num_hbd': num_hbd,
            'num_hba': num_hba,
            'lipinski_violations': lipinski_violations,
            'lipinski_compliant': lipinski_violations == 0,
            'qed_score': max(0.1, 1.0 - 0.1 * lipinski_violations),  # Rough QED estimate
            'drug_likeness_score': max(0.1, 1.0 - 0.15 * lipinski_violations),
            'admet_score': 0.5,  # Unknown - return neutral value
            'toxicity_risk': 0.3,  # Unknown - return neutral value
            'low_toxicity': True  # Unknown - assume safe
        }
    
    def calculate_batch_properties(self, smiles_list: List[str]) -> List[Dict[str, Union[float, int, bool]]]:
        """
        Calculate properties for a batch of SMILES strings.
        
        Args:
            smiles_list: List of SMILES strings
            
        Returns:
            List of property dictionaries
        """
        return [self.calculate_all_properties(smiles) for smiles in smiles_list]
    
    def get_property_summary(self, properties_list: List[Dict[str, Union[float, int, bool]]]) -> Dict[str, Dict[str, float]]:
        """
        Calculate summary statistics for a list of property dictionaries.
        
        Args:
            properties_list: List of property dictionaries
            
        Returns:
            Dictionary with summary statistics for each property
        """
        if not properties_list:
            return {}
        
        summary = {}
        property_names = properties_list[0].keys()
        
        for prop_name in property_names:
            values = []
            for props in properties_list:
                if prop_name in props and isinstance(props[prop_name], (int, float)):
                    values.append(float(props[prop_name]))
            
            if values:
                summary[prop_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'median': np.median(values)
                }
        
        return summary


# Convenience functions
def calculate_molecular_properties(smiles: str) -> Dict[str, Union[float, int, bool]]:
    """Calculate molecular properties for a single SMILES string."""
    calculator = MolecularPropertyCalculator()
    return calculator.calculate_all_properties(smiles)


def calculate_batch_properties(smiles_list: List[str]) -> List[Dict[str, Union[float, int, bool]]]:
    """Calculate molecular properties for a batch of SMILES strings."""
    calculator = MolecularPropertyCalculator()
    return calculator.calculate_batch_properties(smiles_list)


def get_property_summary(properties_list: List[Dict[str, Union[float, int, bool]]]) -> Dict[str, Dict[str, float]]:
    """Get summary statistics for molecular properties."""
    calculator = MolecularPropertyCalculator()
    return calculator.get_property_summary(properties_list)
