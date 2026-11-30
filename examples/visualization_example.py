#!/usr/bin/env python3
"""
Example script demonstrating the comprehensive visualization suite for GEMINI-Mol.

This script shows how to use the Nature journal standard visualization tools
to create publication-ready figures for molecular generation research.
"""

import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any

# Import GEMINI-Mol visualization components
from gemini_mol.visualization import (
    MasterVisualizer,
    create_comprehensive_visualization_suite,
    create_publication_ready_suite
)
from gemini_mol.evaluators.evaluate import GEMINIMolEvaluator
from gemini_mol.integration import integrate_visualizations_with_evaluation

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_data() -> Dict[str, Any]:
    """Create sample data for demonstration purposes."""
    logger.info("Creating sample data for visualization demonstration")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Sample evaluation data
    evaluation_data = {
        'nature_data': {
            'performance_comparison': {
                'GEMINI-Mol': [0.95, 0.94, 0.89, 0.82],
                'GraphVAE': [0.87, 0.91, 0.84, 0.76],
                'JT-VAE': [0.92, 0.88, 0.86, 0.79],
                'MolGAN': [0.78, 0.85, 0.82, 0.71],
                'REINVENT': [0.89, 0.92, 0.87, 0.81]
            },
            'molecular_properties': {
                'molecular_weight': np.random.normal(400, 100, 1000),
                'logp': np.random.normal(2.5, 1.5, 1000),
                'tpsa': np.random.normal(80, 30, 1000),
                'hbd': np.random.poisson(3, 1000),
                'hba': np.random.poisson(6, 1000),
                'rotatable_bonds': np.random.poisson(5, 1000)
            },
            'training_curves': {
                'epochs': list(range(1, 101)),
                'train_loss': [1.0 - 0.01*i + 0.001*np.random.randn() for i in range(100)],
                'val_loss': [1.0 - 0.009*i + 0.002*np.random.randn() for i in range(100)],
                'learning_rates': [0.001 * (0.95 ** i) for i in range(100)]
            },
            'statistical_summary': {
                'validity': {'mean': 0.95, 'std': 0.02, 'ci_95': [0.91, 0.99]},
                'uniqueness': {'mean': 0.94, 'std': 0.03, 'ci_95': [0.88, 1.00]},
                'novelty': {'mean': 0.89, 'std': 0.04, 'ci_95': [0.81, 0.97]},
                'drug_likeness': {'mean': 0.82, 'std': 0.05, 'ci_95': [0.72, 0.92]}
            }
        },
        'molecular_data': {
            'molecules': [
                {
                    'coordinates': np.random.rand(20, 3) * 10,
                    'atom_types': ['C'] * 15 + ['N'] * 3 + ['O'] * 2,
                    'bonds': [(i, i+1) for i in range(19)],
                    'name': f'Sample Molecule {i+1}'
                }
                for i in range(5)
            ]
        },
        'performance_data': {
            'model_metrics': {
                'GEMINI-Mol': {'validity': 0.95, 'uniqueness': 0.94, 'novelty': 0.89, 'drug_likeness': 0.82},
                'GraphVAE': {'validity': 0.87, 'uniqueness': 0.91, 'novelty': 0.84, 'drug_likeness': 0.76},
                'JT-VAE': {'validity': 0.92, 'uniqueness': 0.88, 'novelty': 0.86, 'drug_likeness': 0.79},
                'MolGAN': {'validity': 0.78, 'uniqueness': 0.85, 'novelty': 0.82, 'drug_likeness': 0.71}
            },
            'model_results': {
                'GEMINI-Mol': np.random.beta(95, 5, 100),
                'GraphVAE': np.random.beta(87, 13, 100),
                'JT-VAE': np.random.beta(92, 8, 100),
                'MolGAN': np.random.beta(78, 22, 100)
            }
        },
        'drug_discovery_data': {
            'drug_likeness': {
                'lipinski': {'mw_compliance': 0.85, 'logp_compliance': 0.92, 'hbd_compliance': 0.88, 'hba_compliance': 0.90},
                'veber': {'tpsa_compliance': 0.87, 'rb_compliance': 0.89},
                'overall_scores': {'Lipinski': 0.89, 'Veber': 0.88, 'QED': 0.82, 'SA': 0.76}
            },
            'multi_target': {
                'binding_scores': np.random.beta(8, 2, 1000),
                'multi_target_scores': np.random.beta(7, 3, 1000),
                'target_performance': {'Target 1': 0.85, 'Target 2': 0.82, 'Target 3': 0.78},
                'success_metrics': {'High Affinity': 0.75, 'Multi-Target': 0.45, 'Drug-Like': 0.92}
            },
            'admet': {
                'absorption': {'Caco2': 0.85, 'HIA': 0.82},
                'distribution': {'VD': 0.78, 'PPB': 0.80},
                'metabolism': {'CYP2D6': 0.75, 'CYP3A4': 0.82},
                'excretion': {'CL': 0.70, 'T1/2': 0.85},
                'toxicity': {'hERG': 0.88, 'Ames': 0.92}
            }
        },
        'training_data': {
            'training_metrics': {
                'epochs': list(range(1, 101)),
                'train_loss': [1.0 - 0.01*i + 0.001*np.random.randn() for i in range(100)],
                'val_loss': [1.0 - 0.009*i + 0.002*np.random.randn() for i in range(100)],
                'learning_rates': [0.001 * (0.95 ** i) for i in range(100)]
            },
            'model_info': {
                'components': [
                    {'name': 'Input Layer', 'type': 'input', 'params': 0},
                    {'name': 'SE3 Transformer', 'type': 'transformer', 'params': 2048000},
                    {'name': 'Graph Convolution', 'type': 'conv', 'params': 1024000},
                    {'name': 'Attention Pooling', 'type': 'attention', 'params': 512000},
                    {'name': 'Output Heads', 'type': 'output', 'params': 256000}
                ],
                'statistics': {'size_mb': 15.2, 'flops': 2.5e9}
            }
        },
        'publication_data': {
            'main_figure': {
                'architecture': {
                    'components': [
                        {'name': 'Input', 'params': 0, 'color': '#E8E8E8'},
                        {'name': 'SE3 Trans', 'params': 2048, 'color': '#1f77b4'},
                        {'name': 'Graph Conv', 'params': 1024, 'color': '#ff7f0e'},
                        {'name': 'Attention', 'params': 512, 'color': '#2ca02c'},
                        {'name': 'Output', 'params': 256, 'color': '#d62728'}
                    ]
                },
                'training': {
                    'epochs': list(range(1, 101)),
                    'train_loss': [1.0 - 0.01*i + 0.001*np.random.randn() for i in range(100)],
                    'val_loss': [1.0 - 0.009*i + 0.002*np.random.randn() for i in range(100)]
                },
                'performance': {
                    'models': ['GEMINI-Mol', 'GraphVAE', 'JT-VAE', 'MolGAN'],
                    'metrics': ['Validity', 'Uniqueness', 'Novelty', 'Drug-likeness'],
                    'performance_matrix': np.array([
                        [0.95, 0.94, 0.89, 0.82],
                        [0.87, 0.91, 0.84, 0.76],
                        [0.92, 0.88, 0.86, 0.79],
                        [0.78, 0.85, 0.82, 0.71]
                    ])
                }
            },
            'supplementary': {
                'admet_analysis': {'scores': [0.85, 0.82, 0.78, 0.80, 0.75]},
                'scaffold_diversity': {'counts': [45, 32, 28, 20, 15, 10]},
                'parameter_analysis': {'magnitudes': np.random.lognormal(0, 1, 1000)}
            },
            'legend': {
                'elements': [
                    {'label': 'GEMINI-Mol', 'color': '#1f77b4', 'marker': 'o'},
                    {'label': 'GraphVAE', 'color': '#ff7f0e', 'marker': 's'},
                    {'label': 'JT-VAE', 'color': '#2ca02c', 'marker': '^'},
                    {'label': 'MolGAN', 'color': '#d62728', 'marker': 'd'}
                ]
            }
        }
    }
    
    return evaluation_data

def demonstrate_comprehensive_visualization():
    """Demonstrate the comprehensive visualization suite."""
    logger.info("Demonstrating comprehensive visualization suite")
    
    # Create sample data
    evaluation_data = create_sample_data()
    
    # Generate comprehensive visualizations
    logger.info("Generating comprehensive visualization suite...")
    paths = create_comprehensive_visualization_suite(
        evaluation_data, 
        "examples/visualization_demo/comprehensive"
    )
    
    logger.info(f"Generated {len(paths)} comprehensive visualizations:")
    for viz_type, path in paths.items():
        logger.info(f"  {viz_type}: {path}")
    
    return paths

def demonstrate_publication_ready_figures():
    """Demonstrate publication-ready figure generation."""
    logger.info("Demonstrating publication-ready figure generation")
    
    # Create sample data
    evaluation_data = create_sample_data()
    
    # Generate publication-ready figures
    logger.info("Generating publication-ready figures...")
    paths = create_publication_ready_suite(
        evaluation_data,
        "examples/visualization_demo/publication"
    )
    
    logger.info(f"Generated {len(paths)} publication figures:")
    for fig_type, path in paths.items():
        logger.info(f"  {fig_type}: {path}")
    
    return paths

def demonstrate_enhanced_evaluator():
    """Demonstrate the enhanced evaluator with visualizations."""
    logger.info("Demonstrating enhanced evaluator with visualizations")
    
    # Create a dummy model path (in real usage, this would be an actual model)
    dummy_model_path = "examples/dummy_model.pth"
    
    # Create enhanced evaluator
    evaluator = GEMINIMolEvaluator(
        model_path=dummy_model_path,
        output_dir="examples/visualization_demo/enhanced_evaluation",
        enable_visualizations=True
    )
    
    # Note: In a real scenario, you would call evaluator.run()
    # For this demo, we'll just show the structure
    logger.info("Enhanced evaluator created with visualization capabilities")
    logger.info("In real usage, call evaluator.run() to generate comprehensive results")
    
    return evaluator

def demonstrate_integration():
    """Demonstrate visualization integration with existing results."""
    logger.info("Demonstrating visualization integration")
    
    # Create sample evaluation results
    evaluation_results = {
        'model_info': {
            'model_path': 'dummy_model.pth',
            'total_parameters': 3840000,
            'device': 'cuda'
        },
        'training_metrics': {
            'final_loss': 0.892,
            'epoch': 100,
            'best_val_loss': 0.889
        },
        'performance_data': {
            'validity': 0.95,
            'uniqueness': 0.94,
            'novelty': 0.89,
            'drug_likeness': 0.82
        }
    }
    
    # Integrate visualizations
    logger.info("Integrating visualizations with evaluation results...")
    paths = integrate_visualizations_with_evaluation(
        evaluation_results,
        "examples/visualization_demo/integration",
        "demo_evaluation"
    )
    
    logger.info(f"Integrated {len(paths)} visualizations:")
    for viz_type, path in paths.items():
        logger.info(f"  {viz_type}: {path}")
    
    return paths

def main():
    """Main demonstration function."""
    logger.info("Starting GEMINI-Mol Visualization Suite Demonstration")
    logger.info("=" * 60)
    
    # Create output directory
    output_dir = Path("examples/visualization_demo")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Demonstrate comprehensive visualization
        comprehensive_paths = demonstrate_comprehensive_visualization()
        
        # Demonstrate publication-ready figures
        publication_paths = demonstrate_publication_ready_figures()
        
        # Demonstrate enhanced evaluator
        enhanced_evaluator = demonstrate_enhanced_evaluator()
        
        # Demonstrate integration
        integration_paths = demonstrate_integration()
        
        # Summary
        logger.info("=" * 60)
        logger.info("VISUALIZATION DEMONSTRATION COMPLETED")
        logger.info("=" * 60)
        logger.info(f"Comprehensive visualizations: {len(comprehensive_paths)}")
        logger.info(f"Publication figures: {len(publication_paths)}")
        logger.info(f"Integration visualizations: {len(integration_paths)}")
        logger.info("=" * 60)
        logger.info("All results saved to: examples/visualization_demo/")
        logger.info("All figures are Nature journal standard quality!")
        logger.info("Ready for publication submission!")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Demonstration failed: {e}")
        raise

if __name__ == "__main__":
    main()
