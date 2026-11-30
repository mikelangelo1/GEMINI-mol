import argparse
from easydict import EasyDict

Config = EasyDict
import torch
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, QED
from rdkit.Chem.Scaffolds import MurckoScaffold
from typing import List, Dict, Tuple
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score, average_precision_score
import Bio.PDB
import subprocess
from multiprocessing import Pool
import matplotlib.pyplot as plt
import seaborn as sns

class ModelEvaluator:
    """Comprehensive evaluation of molecule generation model."""
    def __init__(self, config: Dict):
        self.config = config
        self.metrics = {}
        
    def evaluate(self, 
                generated_mols: List[Chem.Mol],
                target_mols: List[Chem.Mol],
                protein_pockets: List[str],
                binding_scores: List[float] = None) -> Dict:
        """Runs comprehensive evaluation."""
        
        # Chemical validity and properties
        self.metrics['validity'] = self.assess_validity(generated_mols)
        self.metrics['properties'] = self.evaluate_properties(generated_mols)
        
        # Structural metrics
        self.metrics['novelty'] = self.assess_novelty(generated_mols, target_mols)
        self.metrics['diversity'] = self.assess_diversity(generated_mols)
        self.metrics['scaffold_diversity'] = self.assess_scaffold_diversity(generated_mols)
        
        # 3D structure quality
        self.metrics['geometry'] = self.evaluate_geometry(generated_mols)
        
        # Target-specific metrics
        if binding_scores:
            self.metrics['binding'] = self.evaluate_binding(
                generated_mols, 
                protein_pockets,
                binding_scores
            )
            
        # Drug-likeness and ADMET
        self.metrics['drug_likeness'] = self.evaluate_drug_likeness(generated_mols)
        self.metrics['admet'] = self.evaluate_admet(generated_mols)
        
        return self.metrics

    def assess_validity(self, mols: List[Chem.Mol]) -> Dict:
        """Assesses chemical validity of generated molecules."""
        valid_mols = [mol for mol in mols if mol is not None]
        
        metrics = {
            'valid_ratio': len(valid_mols) / len(mols),
            'ring_ratio': sum(1 for mol in valid_mols if mol.GetRingInfo().NumRings() > 0) / len(valid_mols),
            'stable_ratio': sum(1 for mol in valid_mols if Chem.SanitizeMol(mol, catchErrors=True) == 0) / len(valid_mols)
        }
        
        return metrics

    def evaluate_properties(self, mols: List[Chem.Mol]) -> Dict:
        """Evaluates basic molecular properties."""
        properties = {
            'mw': [Descriptors.ExactMolWt(mol) for mol in mols],
            'logp': [Descriptors.MolLogP(mol) for mol in mols],
            'hbd': [Descriptors.NumHDonors(mol) for mol in mols],
            'hba': [Descriptors.NumHAcceptors(mol) for mol in mols],
            'tpsa': [Descriptors.TPSA(mol) for mol in mols],
            'rotatable_bonds': [Descriptors.NumRotatableBonds(mol) for mol in mols]
        }
        
        return {k: {'mean': np.mean(v), 'std': np.std(v)} for k, v in properties.items()}

    def assess_novelty(self, 
                      generated_mols: List[Chem.Mol],
                      target_mols: List[Chem.Mol]) -> float:
        """Assesses novelty compared to training set."""
        gen_fps = [AllChem.GetMorganFingerprintAsBitVect(mol, 2) for mol in generated_mols]
        target_fps = [AllChem.GetMorganFingerprintAsBitVect(mol, 2) for mol in target_mols]
        
        # Calculate Tanimoto similarities
        similarities = []
        for gen_fp in gen_fps:
            sims = DataStructs.BulkTanimotoSimilarity(gen_fp, target_fps)
            similarities.append(max(sims))
            
        return 1 - np.mean(similarities)

    def assess_diversity(self, mols: List[Chem.Mol]) -> float:
        """Assesses diversity of generated molecules."""
        fps = [AllChem.GetMorganFingerprintAsBitVect(mol, 2) for mol in mols]
        similarities = []
        
        for i in range(len(fps)):
            for j in range(i + 1, len(fps)):
                sim = DataStructs.TanimotoSimilarity(fps[i], fps[j])
                similarities.append(sim)
                
        return 1 - np.mean(similarities)

    def assess_scaffold_diversity(self, mols: List[Chem.Mol]) -> float:
        """Assesses scaffold diversity."""
        scaffolds = [MurckoScaffold.GetScaffoldForMol(mol) for mol in mols]
        unique_scaffolds = len(set(Chem.MolToSmiles(scaffold) for scaffold in scaffolds))
        return unique_scaffolds / len(mols)

    def evaluate_geometry(self, mols: List[Chem.Mol]) -> Dict:
        """Evaluates 3D geometry quality."""
        metrics = {
            'bond_lengths': [],
            'bond_angles': [],
            'torsions': []
        }
        
        for mol in mols:
            # Analyze bond lengths
            for bond in mol.GetBonds():
                pos1 = mol.GetConformer().GetAtomPosition(bond.GetBeginAtomIdx())
                pos2 = mol.GetConformer().GetAtomPosition(bond.GetEndAtomIdx())
                length = np.sqrt(sum((p1 - p2) ** 2 for p1, p2 in zip(pos1, pos2)))
                metrics['bond_lengths'].append(length)
            
            # Analyze bond angles
            for atom in mol.GetAtoms():
                if atom.GetDegree() > 1:
                    neighbors = atom.GetNeighbors()
                    for i in range(len(neighbors)):
                        for j in range(i + 1, len(neighbors)):
                            angle = Chem.rdMolTransforms.GetAngleDeg(
                                mol.GetConformer(),
                                neighbors[i].GetIdx(),
                                atom.GetIdx(),
                                neighbors[j].GetIdx()
                            )
                            metrics['bond_angles'].append(angle)
        
        return {k: {'mean': np.mean(v), 'std': np.std(v)} for k, v in metrics.items()}

    def evaluate_binding(self,
                        mols: List[Chem.Mol],
                        protein_pockets: List[str],
                        binding_scores: List[float]) -> Dict:
        """Evaluates protein-ligand binding quality."""
        metrics = {}
        
        # Convert binding scores to numpy array
        scores = np.array(binding_scores)
        
        # Calculate success rate (percentage of good binders)
        threshold = self.config.get('binding_threshold', -7.0)  # kcal/mol
        success_rate = np.mean(scores < threshold)
        metrics['success_rate'] = success_rate
        
        # Calculate distribution statistics
        metrics['score_stats'] = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'min': np.min(scores),
            'max': np.max(scores)
        }
        
        # Analyze pocket complementarity
        if hasattr(self, '_analyze_pocket_complementarity'):
            complementarity = self._analyze_pocket_complementarity(mols, protein_pockets)
            metrics['pocket_complementarity'] = complementarity
            
        return metrics

    def evaluate_drug_likeness(self, mols: List[Chem.Mol]) -> Dict:
        """Evaluates drug-likeness of molecules."""
        metrics = {
            'qed': [QED.default(mol) for mol in mols],
            'lipinski': [self._check_lipinski(mol) for mol in mols],
            'veber': [self._check_veber(mol) for mol in mols],
            'sa_score': [self._calculate_sa_score(mol) for mol in mols]
        }
        
        return {k: {'mean': np.mean(v), 'std': np.std(v)} for k, v in metrics.items()}

    def evaluate_admet(self, mols: List[Chem.Mol]) -> Dict:
        """Evaluates ADMET properties."""
        # Setup parallel processing
        with Pool(processes=self.config.get('n_jobs', 4)) as pool:
            predictions = pool.map(self._predict_admet, mols)
            
        metrics = {
            'absorption': [p['absorption'] for p in predictions],
            'distribution': [p['distribution'] for p in predictions],
            'metabolism': [p['metabolism'] for p in predictions],
            'excretion': [p['excretion'] for p in predictions],
            'toxicity': [p['toxicity'] for p in predictions]
        }
        
        return {k: {'mean': np.mean(v), 'std': np.std(v)} for k, v in metrics.items()}

    def plot_results(self, output_dir: str):
        """Creates visualization of evaluation results."""
        # Setup plotting
        plt.style.use('seaborn')
        fig = plt.figure(figsize=(20, 15))
        
        # Plot property distributions
        self._plot_property_distributions(fig.add_subplot(331))
        
        # Plot binding score distribution
        if 'binding' in self.metrics:
            self._plot_binding_scores(fig.add_subplot(332))
        
        # Plot drug-likeness metrics
        self._plot_drug_likeness(fig.add_subplot(333))
        
        # Plot ADMET predictions
        self._plot_admet_predictions(fig.add_subplot(334))
        
        # Plot novelty and diversity
        self._plot_diversity_metrics(fig.add_subplot(335))
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/evaluation_results.png", dpi=300, bbox_inches='tight')
        plt.close()

    def generate_report(self, output_dir: str):
        """Generates comprehensive evaluation report."""
        report = []
        
        # Add header
        report.append("# Model Evaluation Report\n")
        
        # Add validity metrics
        report.append("## Chemical Validity\n")
        for k, v in self.metrics['validity'].items():
            report.append(f"- {k}: {v:.3f}\n")
        
        # Add property analysis
        report.append("\n## Molecular Properties\n")
        for prop, stats in self.metrics['properties'].items():
            report.append(f"- {prop}:\n")
            report.append(f"  - Mean: {stats['mean']:.3f}\n")
            report.append(f"  - Std: {stats['std']:.3f}\n")
        
        # Add structural metrics
        report.append("\n## Structural Analysis\n")
        report.append(f"- Novelty: {self.metrics['novelty']:.3f}\n")
        report.append(f"- Diversity: {self.metrics['diversity']:.3f}\n")
        report.append(f"- Scaffold Diversity: {self.metrics['scaffold_diversity']:.3f}\n")
        
        # Add drug-likeness and ADMET
        report.append("\n## Drug-likeness and ADMET\n")
        for k, v in self.metrics['drug_likeness'].items():
            report.append(f"- {k}:\n")
            report.append(f"  - Mean: {v['mean']:.3f}\n")
            report.append(f"  - Std: {v['std']:.3f}\n")
        
        # Write report
        with open(f"{output_dir}/evaluation_report.md", 'w') as f:
            f.write('\n'.join(report))

def main():
    """Main entry point for evaluation."""
    parser = argparse.ArgumentParser(description='Evaluate generated molecules')
    parser.add_argument('--config', type=str, required=True, 
                       help='Path to config file')
    parser.add_argument('--generated_dir', type=str, required=True,
                       help='Directory containing generated molecules')
    parser.add_argument('--target_dir', type=str, required=True,
                       help='Directory containing target molecules')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Output directory for evaluation results')
    args = parser.parse_args()
    
    # Load config
    config = Config(args.config)
    
    # Setup evaluator
    evaluator = ModelEvaluator(config)
    
    # TODO: Needs to fix the entire evaluation pipeline
    # Load molecules
    # generated_mols = load_molecules(args.generated_dir)
    # target_mols = load_molecules(args.target_dir)
    
    # Run evaluation
    # metrics = evaluator.evaluate(generated_mols, target_mols)
    
    # Generate visualizations and report
    evaluator.plot_results(args.output_dir)
    evaluator.generate_report(args.output_dir)

if __name__ == '__main__':
    main()