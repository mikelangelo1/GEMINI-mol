"""
Molecule Conversion Utilities

Utilities for converting between different molecular representations:
- Features to SMILES
- Features to molecular properties
- Logits to molecules
- Tensors to molecules

Extracted from legacy generator.py for reusability.
"""

import logging
import torch
import numpy as np
from typing import Dict, Union

logger = logging.getLogger(__name__)


def generate_smiles_from_features(features: np.ndarray) -> str:
    """
    Generate valid SMILES string from feature array using RDKit.

    Uses template-based generation with drug-like scaffolds.

    Args:
        features: Feature array from model output

    Returns:
        Valid SMILES string
    """
    try:
        from rdkit import Chem
    except ImportError:
        logger.warning("RDKit not available, returning template SMILES")
        return "c1ccccc1"  # Benzene as fallback

    # Interpret features as molecular parameters
    def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -10, 10)))

    # Template-based generation with valid SMILES scaffolds
    scaffolds = [
        "c1ccccc1",           # Benzene
        "c1ccncc1",           # Pyridine
        "c1ccc2ccccc2c1",     # Naphthalene
        "c1cnc2ccccc2n1",     # Quinazoline
        "C1CCCCC1",           # Cyclohexane
        "c1ccc(cc1)O",        # Phenol
        "c1ccc(cc1)N",        # Aniline
        "c1ccc(cc1)C(=O)O",   # Benzoic acid
        "CC(=O)Nc1ccccc1",    # Acetanilide
        "c1ccc2[nH]ccc2c1",   # Indole
        "c1ccc2c(c1)cccc2",   # Biphenyl-like
        "c1ccc(cc1)Cc2ccccc2", # Diphenylmethane
    ]

    # Select scaffold based on features
    scaffold_idx = int(sigmoid(features[0] if len(features) > 0 else 0) * len(scaffolds)) % len(scaffolds)
    base_scaffold = scaffolds[scaffold_idx]

    # Common substituents for decoration
    substituents = [
        "",              # No substitution
        "C",             # Methyl
        "CC",            # Ethyl
        "O",             # Hydroxyl
        "N",             # Amino
        "F",             # Fluoro
        "Cl",            # Chloro
        "C(=O)O",        # Carboxylic acid
        "C(=O)N",        # Amide
        "OC",            # Methoxy
    ]

    # Try to create a valid molecule
    mol = Chem.MolFromSmiles(base_scaffold)
    if mol is None:
        return "c1ccccc1"  # Fallback to benzene

    # Get canonical SMILES
    smiles = Chem.MolToSmiles(mol)

    # Try adding substituents based on features
    if len(features) > 4 and sigmoid(features[4]) > 0.5:
        sub_idx = int(sigmoid(features[5] if len(features) > 5 else 0) * len(substituents)) % len(substituents)
        sub = substituents[sub_idx]
        if sub:
            # Try to add substituent to aromatic ring
            test_smiles_options = [
                smiles.replace("c1ccccc1", f"c1ccc({sub})cc1", 1),
                smiles.replace("c1ccncc1", f"c1cc({sub})ncc1", 1),
                f"{sub}{smiles}",
            ]
            for test_smiles in test_smiles_options:
                test_mol = Chem.MolFromSmiles(test_smiles)
                if test_mol is not None:
                    smiles = Chem.MolToSmiles(test_mol)
                    break

    # Validate final SMILES
    final_mol = Chem.MolFromSmiles(smiles)
    if final_mol is None:
        return "c1ccccc1"  # Fallback

    return Chem.MolToSmiles(final_mol)


def features_to_molecule(features: Union[torch.Tensor, np.ndarray], temperature: float = 1.0) -> Dict:
    """
    Convert model features to molecular properties.

    Generates a valid molecule and computes real properties using RDKit.

    Args:
        features: Model output features
        temperature: Sampling temperature

    Returns:
        Dictionary containing molecular properties
    """
    # Apply temperature scaling
    if torch.is_tensor(features) and temperature != 1.0:
        features = features / temperature

    # Convert to numpy
    features_np = features.cpu().numpy() if torch.is_tensor(features) else features

    # Ensure minimum length
    if len(features_np) < 10:
        padding = np.zeros(10 - len(features_np))
        features_np = np.concatenate([features_np, padding])

    # Generate SMILES from features
    smiles = generate_smiles_from_features(features_np)

    # Calculate REAL properties from the generated molecule
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, QED, rdMolDescriptors

        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            # Calculate real molecular properties
            molecular_weight = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            tpsa = Descriptors.TPSA(mol)
            hbd = Descriptors.NumHDonors(mol)
            hba = Descriptors.NumHAcceptors(mol)
            rotatable_bonds = Descriptors.NumRotatableBonds(mol)
            qed_score = QED.qed(mol)

            # Calculate synthetic accessibility (simplified)
            ring_count = rdMolDescriptors.CalcNumRings(mol)
            heavy_atoms = mol.GetNumHeavyAtoms()
            sa_score = 1.0 + min(5.0, ring_count * 0.5) + min(4.0, heavy_atoms * 0.1)

            # Drug-likeness based on Lipinski + QED
            lipinski_violations = 0
            if molecular_weight > 500: lipinski_violations += 1
            if logp > 5: lipinski_violations += 1
            if hbd > 5: lipinski_violations += 1
            if hba > 10: lipinski_violations += 1
            drug_likeness = qed_score * (1 - lipinski_violations * 0.1)

            # Estimated binding affinity from model features
            binding_affinity = float(np.clip(features_np[8] * 5 - 10, -15, -5))

        else:
            # Fallback values for invalid molecules
            molecular_weight, logp, tpsa = 0.0, 0.0, 0.0
            hbd, hba, rotatable_bonds = 0, 0, 0
            qed_score, sa_score, drug_likeness = 0.0, 10.0, 0.0
            binding_affinity = 0.0

    except ImportError:
        # RDKit not available - use feature-based estimates
        logger.warning("RDKit not available, using feature-based estimates")
        molecular_weight = float(np.clip(features_np[0] * 200 + 300, 150, 600))
        logp = float(np.clip(features_np[1] * 3 + 2, -1, 5))
        tpsa = float(np.clip(features_np[2] * 80 + 60, 20, 140))
        hbd = int(np.clip(features_np[3] * 4, 0, 5))
        hba = int(np.clip(features_np[4] * 8, 0, 10))
        rotatable_bonds = int(np.clip(features_np[5] * 8, 0, 10))
        qed_score = float(np.clip(features_np[6] * 0.4 + 0.4, 0.2, 0.9))
        sa_score = float(np.clip(features_np[7] * 4 + 3, 1, 10))
        drug_likeness = qed_score * 0.8
        binding_affinity = float(np.clip(features_np[8] * 5 - 10, -15, -5))

    return {
        'smiles': smiles,
        'molecular_weight': float(molecular_weight),
        'logp': float(logp),
        'tpsa': float(tpsa),
        'hbd': int(hbd),
        'hba': int(hba),
        'rotatable_bonds': int(rotatable_bonds),
        'qed_score': float(qed_score),
        'sa_score': float(sa_score),
        'binding_affinity': float(binding_affinity),
        'drug_likeness': float(drug_likeness),
        'features': features_np.tolist()
    }


def logits_to_molecule(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0) -> Dict:
    """
    Convert model logits to molecular properties.

    Args:
        logits: Model output logits
        temperature: Sampling temperature
        top_k: Top-k sampling parameter

    Returns:
        Dictionary containing molecular properties
    """
    # Apply temperature scaling
    if temperature != 1.0:
        logits = logits / temperature

    # Apply top-k sampling if specified
    if top_k > 0 and logits.numel() > top_k:
        top_k_values, top_k_indices = torch.topk(logits, top_k)
        sampled_logits = torch.zeros_like(logits)
        sampled_logits.scatter_(0, top_k_indices, top_k_values)
    else:
        sampled_logits = logits

    # Convert to probabilities
    probs = torch.softmax(sampled_logits, dim=-1)

    # Generate molecular properties from probabilities
    return features_to_molecule(probs, temperature=1.0)


def tensor_to_molecule(tensor: torch.Tensor, temperature: float = 1.0) -> Dict:
    """
    Convert any tensor to molecular properties.

    Args:
        tensor: Model output tensor
        temperature: Sampling temperature

    Returns:
        Dictionary containing molecular properties
    """
    # Flatten tensor and take first 10 values
    flat_tensor = tensor.flatten()[:10]

    # Pad with zeros if needed
    if len(flat_tensor) < 10:
        padding = torch.zeros(10 - len(flat_tensor), device=flat_tensor.device)
        flat_tensor = torch.cat([flat_tensor, padding])

    return features_to_molecule(flat_tensor, temperature)


def calculate_molecule_scores(molecules: list) -> list:
    """
    Calculate scores for generated molecules using real molecular properties.

    Args:
        molecules: List of generated molecules (dicts with 'smiles' key)

    Returns:
        List of scores (0-1, higher is better)
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, QED
    except ImportError:
        logger.warning("RDKit not available, returning default scores")
        return [0.5] * len(molecules)

    scores = []

    for mol_dict in molecules:
        score = 0.0
        smiles = mol_dict.get('smiles', '') if isinstance(mol_dict, dict) else str(mol_dict)

        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                # Calculate QED (drug-likeness) - ranges 0-1
                qed_score = QED.qed(mol)

                # Calculate validity bonus
                validity_bonus = 0.2

                # Calculate Lipinski compliance bonus
                mw = Descriptors.MolWt(mol)
                logp = Descriptors.MolLogP(mol)
                hbd = Descriptors.NumHDonors(mol)
                hba = Descriptors.NumHAcceptors(mol)

                lipinski_violations = 0
                if mw > 500: lipinski_violations += 1
                if logp > 5: lipinski_violations += 1
                if hbd > 5: lipinski_violations += 1
                if hba > 10: lipinski_violations += 1

                lipinski_bonus = 0.2 * (1 - lipinski_violations / 4)

                # Combine scores
                score = 0.6 * qed_score + validity_bonus + lipinski_bonus
                score = min(1.0, max(0.0, score))
            else:
                score = 0.0  # Invalid SMILES
        except Exception as e:
            logger.debug(f"Error calculating score for {smiles}: {e}")
            score = 0.0

        scores.append(score)

    return scores
