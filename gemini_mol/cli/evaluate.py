#!/usr/bin/env python3
"""
CLI for evaluating GEMINI-Mol models.
"""

import argparse
import yaml
from pathlib import Path
from easydict import EasyDict

from ..evaluators.evaluate import GEMINIMolEvaluator
from ..utils.common_utils import ValidationUtils, FileUtils
from ..utils.data_collector import DataCollector

def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate GEMINI-Mol model")
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory")
    parser.add_argument("--output-dir", type=str, default="evaluation_results", help="Output directory")
    parser.add_argument("--device", type=str, default=None, help="Device to evaluate on")
    parser.add_argument("--training-dir", type=str, default=None,
                       help="Path to training output directory (default: inferred from model-path parent)")
    parser.add_argument("--generation-results", type=str, default=None,
                       help="Path to generation_results.json")

    args = parser.parse_args()

    if not ValidationUtils.validate_file_exists(args.model_path, "model checkpoint"):
        return

    output_dir = FileUtils.create_output_directories(args.output_dir)

    # Create enhanced evaluator (auto-infers model config from checkpoint)
    evaluator = GEMINIMolEvaluator(
        model_path=args.model_path,
        output_dir=str(output_dir),
        enable_visualizations=True,
    )

    # Collect and feed real data into the evaluator
    collector = DataCollector(
        training_dir=args.training_dir,
        generation_results_path=args.generation_results,
        model_path=args.model_path,
    )
    data = collector.collect()
    collector.feed(evaluator, data)

    # Run evaluation
    success = evaluator.run()

    if success:
        print(f"Evaluation completed")
        print(f"Results saved to: {output_dir}")
    else:
        print("Evaluation failed!")

if __name__ == "__main__":
    main()
