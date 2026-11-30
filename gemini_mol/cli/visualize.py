#!/usr/bin/env python3
"""
CLI for generating comprehensive visualizations for GEMINI-Mol.

This CLI provides easy access to the complete visualization suite,
allowing users to generate journal-ready figures for their research.
"""

import argparse
import yaml
from pathlib import Path
from easydict import EasyDict
import logging

from ..evaluators.evaluate import GEMINIMolEvaluator
from ..visualization import (
    MasterVisualizer, create_comprehensive_visualization_suite,
    create_publication_ready_suite
)
from ..utils.common_utils import ValidationUtils, FileUtils
from ..utils.data_collector import DataCollector

def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def main():
    """Main visualization CLI function."""
    parser = argparse.ArgumentParser(
        description="Generate comprehensive visualizations for GEMINI-Mol",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate complete visualization suite
  python -m gemini_mol.cli.visualize --model-path model.pth --output-dir results

  # Generate only publication-ready figures
  python -m gemini_mol.cli.visualize --model-path model.pth --publication-only

  # Generate custom visualizations
  python -m gemini_mol.cli.visualize --model-path model.pth --config viz_config.yaml

  # Generate visualizations from existing results
  python -m gemini_mol.cli.visualize --results-dir existing_results --output-dir new_viz
        """
    )
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--model-path", type=str, help="Path to trained model checkpoint")
    input_group.add_argument("--results-dir", type=str, help="Path to existing evaluation results")
    
    # Output options
    parser.add_argument("--output-dir", type=str, default="visualization_results", 
                       help="Output directory for visualizations")
    parser.add_argument("--config", type=str, help="Path to visualization configuration file")
    
    # Visualization options
    parser.add_argument("--publication-only", action="store_true", 
                       help="Generate only publication-ready figures")
    parser.add_argument("--no-molecular", action="store_true", 
                       help="Skip molecular structure visualizations")
    parser.add_argument("--no-performance", action="store_true", 
                       help="Skip performance analysis visualizations")
    parser.add_argument("--no-training", action="store_true", 
                       help="Skip training analysis visualizations")
    
    # Quality options
    parser.add_argument("--dpi", type=int, default=300, 
                       help="Figure DPI (default: 300)")
    parser.add_argument("--format", choices=['png', 'pdf', 'both'], default='both',
                       help="Output format (default: both)")
    
    # Data source options
    parser.add_argument("--training-dir", type=str, default=None,
                       help="Path to training output directory (default: inferred from model-path parent)")
    parser.add_argument("--generation-results", type=str, default=None,
                       help="Path to generation_results.json")

    # Publication figure options
    parser.add_argument("--publication", action="store_true",
                       help="Generate publication-quality analytical figures (Scalia/PMDM style)")
    parser.add_argument("--reference-smiles", type=str, default=None,
                       help="Path to reference SMILES file (one per line) for distribution comparison")
    parser.add_argument("--multi-results", nargs="+", default=None,
                       help="Label:path pairs for multi-condition comparison, "
                            "e.g. Single-3TOP:results/single-3TOP Dual:results/dual-3TOP-1HNY")

    # Utility options
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Enable verbose logging")
    parser.add_argument("--dry-run", action="store_true",
                       help="Show what would be generated without creating files")
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    
    # Validate inputs
    if args.model_path and not ValidationUtils.validate_file_exists(args.model_path, "model checkpoint"):
        return 1
    
    if args.results_dir and not Path(args.results_dir).exists():
        logger.error(f"Results directory not found: {args.results_dir}")
        return 1
    
    if args.config and not ValidationUtils.validate_file_exists(args.config, "config file"):
        return 1
    
    # Create output directory
    output_dir = FileUtils.create_output_directories(args.output_dir)
    logger.info(f"Output directory: {output_dir}")
    
    try:
        if args.model_path:
            # Generate visualizations from model
            return generate_from_model(args, output_dir, logger)
        else:
            # Generate visualizations from existing results
            return generate_from_results(args, output_dir, logger)
            
    except Exception as e:
        logger.error(f"Visualization generation failed: {e}")
        return 1

def generate_from_model(args, output_dir: Path, logger):
    """Generate visualizations from a trained model."""
    # Route to publication pipeline if requested
    if args.publication:
        return generate_publication_figures(args, output_dir, logger)

    logger.info("Generating visualizations from trained model")

    # Load configuration if provided
    viz_config = {}
    if args.config:
        with open(args.config, 'r') as f:
            viz_config = yaml.safe_load(f)

    # Create enhanced evaluator
    evaluator = GEMINIMolEvaluator(
        model_path=args.model_path,
        output_dir=str(output_dir),
        enable_visualizations=True,
        visualization_config=viz_config
    )

    # Collect and feed real data into the evaluator
    collector = DataCollector(
        training_dir=args.training_dir,
        generation_results_path=args.generation_results,
        model_path=args.model_path,
    )
    data = collector.collect()
    collector.feed(evaluator, data)

    if args.dry_run:
        logger.info("DRY RUN: Would generate comprehensive visualizations")
        logger.info(f"DRY RUN: Output directory: {output_dir}")
        return 0

    # Run evaluation with visualizations
    success = evaluator.run()

    if success:
        logger.info("Visualization generation completed successfully!")
        logger.info(f"Results saved to: {output_dir}")

        # Print summary
        print_visualization_summary(output_dir, logger)
        return 0
    else:
        logger.error("Visualization generation failed!")
        return 1


def generate_publication_figures(args, output_dir: Path, logger):
    """Generate publication-quality analytical figures (Scalia/PMDM style)."""
    from ..utils.publication_data_collector import PublicationDataCollector
    from ..visualization.publication_figures import PublicationFigureGenerator

    logger.info("Generating publication-quality figures")

    # Parse --multi-results label:path pairs
    results_dirs = None
    if getattr(args, 'multi_results', None):
        results_dirs = {}
        for spec in args.multi_results:
            if ':' in spec:
                label, path = spec.split(':', 1)
                results_dirs[label] = path
            else:
                results_dirs[Path(spec).name] = spec

    collector = PublicationDataCollector(
        training_dir=args.training_dir,
        generation_results_path=args.generation_results,
        reference_smiles_path=getattr(args, 'reference_smiles', None),
        model_path=args.model_path,
        results_dirs=results_dirs,
    )
    data = collector.collect()

    if args.dry_run:
        logger.info("DRY RUN: Would generate publication figures")
        logger.info(f"  Training data: {'yes' if data.has_training_data() else 'no'}")
        logger.info(f"  Generation data: {'yes' if data.has_generation_data() else 'no'}")
        logger.info(f"  Uncertainty data: {'yes' if data.has_uncertainty_data() else 'no'}")
        logger.info(f"  Surrogate data: {'yes' if data.has_surrogate_data() else 'no'}")
        logger.info(f"  Reference data: {'yes' if data.has_reference_data() else 'no'}")
        return 0

    fmt = getattr(args, 'format', 'both')
    generator = PublicationFigureGenerator(output_dir, fmt=fmt)
    paths = generator.generate_all(data)

    logger.info(f"Generated {len(paths)} publication figure files in {output_dir}")
    print_visualization_summary(output_dir, logger)
    return 0

def generate_from_results(args, output_dir: Path, logger):
    """Generate visualizations from existing evaluation results."""
    logger.info("Generating visualizations from existing results")
    
    # Load existing results
    results_path = Path(args.results_dir)
    results_file = results_path / "evaluation_results.json"
    
    if not results_file.exists():
        logger.error(f"Results file not found: {results_file}")
        return 1
    
    try:
        results_data = FileUtils.load_json_data(results_file)
        if not results_data:
            logger.error("Failed to load results data")
            return 1
    except Exception as e:
        logger.error(f"Error loading results: {e}")
        return 1
    
    if args.dry_run:
        logger.info("DRY RUN: Would generate visualizations from existing results")
        logger.info(f"DRY RUN: Output directory: {output_dir}")
        return 0
    
    # Create master visualizer
    master_visualizer = MasterVisualizer(output_dir)
    
    # Prepare visualization data from results
    visualization_data = prepare_data_from_results(results_data)
    
    # Generate visualizations based on options
    if args.publication_only:
        paths = master_visualizer.generate_publication_ready_figures(
            visualization_data, "publication_figures"
        )
    else:
        paths = master_visualizer.generate_complete_analysis(
            visualization_data, "complete_analysis"
        )
    
    logger.info(f"Generated {len(paths)} visualization files")
    logger.info(f"Results saved to: {output_dir}")
    
    # Print summary
    print_visualization_summary(output_dir, logger)
    return 0

def prepare_data_from_results(results_data: dict) -> dict:
    """Prepare visualization data from existing results."""
    # This function would extract and format the results data
    # for use with the visualization suite
    # For now, return a basic structure
    return {
        'nature_data': results_data.get('nature_data', {}),
        'molecular_data': results_data.get('molecular_data', {}),
        'performance_data': results_data.get('performance_data', {}),
        'drug_discovery_data': results_data.get('drug_discovery_data', {}),
        'training_data': results_data.get('training_data', {}),
        'publication_data': results_data.get('publication_data', {})
    }

def print_visualization_summary(output_dir: Path, logger):
    """Print a summary of generated visualizations."""
    logger.info("=" * 60)
    logger.info("VISUALIZATION SUMMARY")
    logger.info("=" * 60)
    
    # Count generated files
    png_files = list(output_dir.rglob("*.png"))
    pdf_files = list(output_dir.rglob("*.pdf"))
    md_files = list(output_dir.rglob("*.md"))
    
    logger.info(f"Generated {len(png_files)} PNG figures")
    logger.info(f"Generated {len(pdf_files)} PDF figures")
    logger.info(f"Generated {len(md_files)} documentation files")
    
    # List main directories
    subdirs = [d for d in output_dir.iterdir() if d.is_dir()]
    if subdirs:
        logger.info("Generated directories:")
        for subdir in subdirs:
            file_count = len(list(subdir.rglob("*")))
            logger.info(f"   - {subdir.name}: {file_count} files")
    
    logger.info("=" * 60)
    logger.info("All visualizations are publication-ready!")
    logger.info("Use the generated figures for journal submissions")
    logger.info("=" * 60)

def create_visualization_config_template(output_path: str):
    """Create a template visualization configuration file."""
    template = {
        'visualization': {
            'nature_visualizations': {
                'enabled': True,
                'dpi': 300,
                'format': ['png', 'pdf']
            },
            'molecular_visualizations': {
                'enabled': True,
                'render_3d': True,
                'render_2d': True,
                'render_pharmacophores': True
            },
            'performance_analysis': {
                'enabled': True,
                'include_statistical_tests': True,
                'include_confidence_intervals': True
            },
            'drug_discovery_analysis': {
                'enabled': True,
                'include_admet': True,
                'include_multi_target': True
            },
            'training_analysis': {
                'enabled': True,
                'include_architecture': True,
                'include_gradient_flow': True
            }
        },
        'publication': {
            'main_figure': {
                'enabled': True,
                'panels': ['architecture', 'training', 'performance', 'properties', 
                          'multitarget', 'druglikeness', 'chemicalspace', 'statistics']
            },
            'supplementary_figure': {
                'enabled': True,
                'panels': ['admet', 'scaffold', 'parameter', 'gradient', 'lr', 
                          'landscape', 'efficiency', 'ablation', 'error']
            }
        },
        'output': {
            'dpi': 300,
            'formats': ['png', 'pdf'],
            'color_scheme': 'nature',
            'font_family': 'Arial'
        }
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(template, f, default_flow_style=False, indent=2)
    
    print(f"Visualization config template created: {output_path}")

if __name__ == "__main__":
    exit(main())
