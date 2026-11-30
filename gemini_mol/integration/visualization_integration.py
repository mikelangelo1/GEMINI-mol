"""
Visualization Integration for GEMINI-Mol

This module provides integration utilities to seamlessly incorporate the
comprehensive visualization suite into existing GEMINI-Mol workflows.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
from datetime import datetime

from ..visualization import (
    MasterVisualizer, create_comprehensive_visualization_suite,
    create_publication_ready_suite
)
from ..utils.common_utils import FileUtils, DataUtils

logger = logging.getLogger(__name__)

class VisualizationIntegration:
    """
    Integration utilities for incorporating visualizations into GEMINI-Mol workflows.
    
    This class provides methods to seamlessly integrate the comprehensive
    visualization suite with existing evaluation and training pipelines.
    """
    
    def __init__(self, base_output_dir: Union[str, Path] = "integrated_results"):
        """
        Initialize the visualization integration.
        
        Args:
            base_output_dir: Base directory for integrated results
        """
        self.base_output_dir = Path(base_output_dir)
        self.base_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize master visualizer
        self.master_visualizer = MasterVisualizer(self.base_output_dir / "visualizations")
        
        logger.info(f"Visualization integration initialized: {self.base_output_dir}")
    
    def integrate_with_evaluation(self, evaluation_results: Dict[str, Any], 
                                evaluation_name: str = "evaluation") -> Dict[str, Path]:
        """
        Integrate visualizations with existing evaluation results.
        
        Args:
            evaluation_results: Results from an evaluation run
            evaluation_name: Name for this evaluation
            
        Returns:
            Dictionary mapping visualization types to output paths
        """
        logger.info(f"Integrating visualizations with evaluation: {evaluation_name}")
        
        try:
            # Convert evaluation results to visualization format
            visualization_data = self._convert_evaluation_to_visualization_data(evaluation_results)
            
            # Generate comprehensive visualizations
            visualization_paths = self.master_visualizer.generate_complete_analysis(
                visualization_data, f"{evaluation_name}_integrated"
            )
            
            # Save integration metadata
            integration_metadata = {
                'evaluation_name': evaluation_name,
                'integration_timestamp': datetime.now().isoformat(),
                'visualization_paths': {k: str(v) for k, v in visualization_paths.items()},
                'source_evaluation': evaluation_results.get('model_info', {})
            }
            
            metadata_path = self.base_output_dir / f"{evaluation_name}_integration_metadata.json"
            FileUtils.save_json_data(integration_metadata, metadata_path)
            
            logger.info(f"Integrated {len(visualization_paths)} visualizations with evaluation")
            return visualization_paths
            
        except Exception as e:
            logger.error(f"Failed to integrate visualizations with evaluation: {e}")
            return {}
    
    def integrate_with_training(self, training_logs: Dict[str, Any], 
                              model_info: Dict[str, Any],
                              training_name: str = "training") -> Dict[str, Path]:
        """
        Integrate visualizations with training results.
        
        Args:
            training_logs: Training logs and metrics
            model_info: Model architecture and configuration information
            training_name: Name for this training run
            
        Returns:
            Dictionary mapping visualization types to output paths
        """
        logger.info(f"Integrating visualizations with training: {training_name}")
        
        try:
            # Convert training data to visualization format
            visualization_data = self._convert_training_to_visualization_data(training_logs, model_info)
            
            # Generate training-focused visualizations
            visualization_paths = self.master_visualizer.generate_custom_analysis({
                'training_analysis': {'enabled': True, 'data': visualization_data['training_data']},
                'nature_visualizations': {'enabled': True, 'data': visualization_data['nature_data']}
            })
            
            # Save integration metadata
            integration_metadata = {
                'training_name': training_name,
                'integration_timestamp': datetime.now().isoformat(),
                'visualization_paths': {k: str(v) for k, v in visualization_paths.items()},
                'model_info': model_info
            }
            
            metadata_path = self.base_output_dir / f"{training_name}_integration_metadata.json"
            FileUtils.save_json_data(integration_metadata, metadata_path)
            
            logger.info(f"Integrated {len(visualization_paths)} visualizations with training")
            return visualization_paths
            
        except Exception as e:
            logger.error(f"Failed to integrate visualizations with training: {e}")
            return {}
    
    def create_publication_package(self, all_results: Dict[str, Any], 
                                 package_name: str = "publication_package") -> Dict[str, Path]:
        """
        Create a complete publication package from all available results.
        
        Args:
            all_results: Combined results from multiple evaluations/training runs
            package_name: Name for the publication package
            
        Returns:
            Dictionary mapping figure types to output paths
        """
        logger.info(f"Creating publication package: {package_name}")
        
        try:
            # Prepare comprehensive publication data
            publication_data = self._prepare_publication_data(all_results)
            
            # Generate publication-ready figures
            publication_paths = self.master_visualizer.generate_publication_ready_figures(
                publication_data, package_name
            )
            
            # Create package summary
            package_summary = self._create_package_summary(publication_paths, all_results)
            
            summary_path = self.base_output_dir / f"{package_name}_summary.md"
            with open(summary_path, 'w') as f:
                f.write(package_summary)
            
            logger.info(f"Created publication package with {len(publication_paths)} figures")
            return publication_paths
            
        except Exception as e:
            logger.error(f"Failed to create publication package: {e}")
            return {}
    
    def batch_integrate_results(self, results_directory: Union[str, Path]) -> Dict[str, Dict[str, Path]]:
        """
        Batch integrate visualizations for multiple result directories.
        
        Args:
            results_directory: Directory containing multiple result subdirectories
            
        Returns:
            Dictionary mapping result names to visualization paths
        """
        results_dir = Path(results_directory)
        if not results_dir.exists():
            logger.error(f"Results directory not found: {results_dir}")
            return {}
        
        logger.info(f"Batch integrating visualizations for results in: {results_dir}")
        
        all_integrations = {}
        
        # Find all result subdirectories
        result_dirs = [d for d in results_dir.iterdir() if d.is_dir()]
        
        for result_dir in result_dirs:
            try:
                # Look for evaluation results
                results_file = result_dir / "_results.json"
                if results_file.exists():
                    results_data = FileUtils.load_json_data(results_file)
                    if results_data:
                        visualization_paths = self.integrate_with_evaluation(
                            results_data, result_dir.name
                        )
                        all_integrations[result_dir.name] = visualization_paths
                
                # Look for training results
                training_file = result_dir / "training_results.json"
                if training_file.exists():
                    training_data = FileUtils.load_json_data(training_file)
                    if training_data:
                        model_info = training_data.get('model_info', {})
                        training_logs = training_data.get('training_logs', {})
                        visualization_paths = self.integrate_with_training(
                            training_logs, model_info, result_dir.name
                        )
                        if result_dir.name in all_integrations:
                            all_integrations[result_dir.name].update(visualization_paths)
                        else:
                            all_integrations[result_dir.name] = visualization_paths
                
            except Exception as e:
                logger.warning(f"Failed to integrate results for {result_dir.name}: {e}")
                continue
        
        logger.info(f"Batch integrated {len(all_integrations)} result sets")
        return all_integrations
    
    def _convert_evaluation_to_visualization_data(self, evaluation_results: Dict[str, Any]) -> Dict[str, Any]:
        """Convert evaluation results to visualization data format."""
        # This method would convert the specific format of evaluation results
        # to the format expected by the visualization suite
        # For now, return a basic structure
        
        return {
            'nature_data': evaluation_results.get('nature_data', {}),
            'molecular_data': evaluation_results.get('molecular_data', {}),
            'performance_data': evaluation_results.get('performance_data', {}),
            'drug_discovery_data': evaluation_results.get('drug_discovery_data', {}),
            'training_data': evaluation_results.get('training_data', {}),
            'publication_data': evaluation_results.get('publication_data', {})
        }
    
    def _convert_training_to_visualization_data(self, training_logs: Dict[str, Any], 
                                              model_info: Dict[str, Any]) -> Dict[str, Any]:
        """Convert training logs to visualization data format."""
        return {
            'training_data': {
                'training_metrics': training_logs,
                'model_info': model_info
            },
            'nature_data': {
                'training_curves': training_logs
            }
        }
    
    def _prepare_publication_data(self, all_results: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare comprehensive publication data from all results."""
        # Combine and organize all results for publication
        return {
            'main_figure': {
                'architecture': all_results.get('model_architecture', {}),
                'training': all_results.get('training_metrics', {}),
                'performance': all_results.get('performance_data', {}),
                'properties': all_results.get('molecular_data', {}),
                'multitarget': all_results.get('multi_target_data', {}),
                'druglikeness': all_results.get('drug_likeness_data', {}),
                'chemicalspace': all_results.get('chemical_space_data', {}),
                'statistics': all_results.get('statistical_summary', {})
            },
            'supplementary': all_results.get('supplementary_data', {}),
            'legend': all_results.get('legend_data', {})
        }
    
    def _create_package_summary(self, publication_paths: Dict[str, Path], 
                              all_results: Dict[str, Any]) -> str:
        """Create a summary of the publication package."""
        summary = f"""# GEMINI-Mol Publication Package Summary

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Package Contents

### Main Figures
"""
        
        for fig_type, path in publication_paths.items():
            if 'main' in fig_type.lower():
                summary += f"- **{fig_type}**: `{path}`\n"
        
        summary += "\n### Supplementary Figures\n"
        for fig_type, path in publication_paths.items():
            if 'supplementary' in fig_type.lower():
                summary += f"- **{fig_type}**: `{path}`\n"
        
        summary += "\n### Additional Files\n"
        for fig_type, path in publication_paths.items():
            if 'main' not in fig_type.lower() and 'supplementary' not in fig_type.lower():
                summary += f"- **{fig_type}**: `{path}`\n"
        
        summary += f"""
## Results Summary

Total figures generated: {len(publication_paths)}

## Usage Instructions

1. Use main figures for primary results presentation
2. Use supplementary figures for detailed analysis
3. All figures are publication-ready at 300 DPI
4. Colors use a colourblind-safe palette

## Quality Assurance

- All figures render at 300 DPI
- Consistent styling and formatting
- High-resolution output suitable for print
- Comprehensive legends and annotations
"""
        
        return summary


def integrate_visualizations_with_evaluation(evaluation_results: Dict[str, Any], 
                                           output_dir: Union[str, Path] = "integrated_results",
                                           evaluation_name: str = "evaluation") -> Dict[str, Path]:
    """
    Convenience function to integrate visualizations with evaluation results.
    
    Args:
        evaluation_results: Results from an evaluation run
        output_dir: Output directory for integrated results
        evaluation_name: Name for this evaluation
        
    Returns:
        Dictionary mapping visualization types to output paths
    """
    integration = VisualizationIntegration(output_dir)
    return integration.integrate_with_evaluation(evaluation_results, evaluation_name)


def create_publication_package_from_results(all_results: Dict[str, Any], 
                                          output_dir: Union[str, Path] = "publication_package",
                                          package_name: str = "gemini_mol_publication") -> Dict[str, Path]:
    """
    Convenience function to create a publication package from results.
    
    Args:
        all_results: Combined results from multiple evaluations/training runs
        output_dir: Output directory for publication package
        package_name: Name for the publication package
        
    Returns:
        Dictionary mapping figure types to output paths
    """
    integration = VisualizationIntegration(output_dir)
    return integration.create_publication_package(all_results, package_name)


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser(description="Visualization Integration")
    parser.add_argument("--results-dir", type=str, required=True, help="Results directory")
    parser.add_argument("--output-dir", type=str, default="integrated_results", help="Output directory")
    parser.add_argument("--batch", action="store_true", help="Batch process all results")
    parser.add_argument("--publication", action="store_true", help="Create publication package")
    
    args = parser.parse_args()
    
    integration = VisualizationIntegration(args.output_dir)
    
    if args.batch:
        # Batch integrate all results
        all_integrations = integration.batch_integrate_results(args.results_dir)
        print(f"Batch integrated {len(all_integrations)} result sets")
        
        if args.publication:
            # Create publication package from all results
            # This would require combining all results first
            print("Publication package creation would require combining all results")
    
    else:
        # Single result integration
        print("Single result integration not implemented in this example")
