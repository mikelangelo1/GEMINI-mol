#!/usr/bin/env python3
"""
Production Pipeline Orchestrator for GEMINI-Mol.

This is a convenience wrapper that orchestrates the full pipeline:
train → evaluate → generate → visualize

NOTE: This is NOT the main training method! For direct training, use:
    python -m gemini_mol.cli.train --config configs/train-config.yaml

This script simply calls the official CLI commands in sequence for convenience.

"""

import subprocess
import sys
import os
import time
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_command(cmd, description):
    """Run a command and log the result."""
    logger.info(f"{description}")
    logger.info(f"Command: {' '.join(cmd)}")
    
    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    end_time = time.time()
    
    if result.returncode == 0:
        logger.info(f"{description} completed successfully in {end_time - start_time:.1f}s")
        if result.stdout:
            logger.info(f"Output: {result.stdout}")
    else:
        logger.error(f"{description} failed with return code {result.returncode}")
        if result.stderr:
            logger.error(f"Error: {result.stderr}")
        return False
    
    return True

def main():
    """Run the complete production training pipeline."""
    logger.info("Starting GEMINI-Mol Production Training Pipeline")
    logger.info("=" * 60)
    
    # Configuration
    config_file = "configs/train-production-scale.yaml"
    output_dir = "outputs/production_training"
    num_molecules = 50  # Generate 50 molecules for evaluation
    
    # Check if config exists
    if not Path(config_file).exists():
        logger.error(f"Configuration file not found: {config_file}")
        logger.info("Please create the production configuration first.")
        return
    
    # Step 1: Training with visualization and generation
    logger.info("Step 1: Training with real-time visualization")
    train_cmd = [
        sys.executable, "-m", "gemini_mol.cli.train",
        "--config", config_file,
        "--output-dir", output_dir,
        "--generate-molecules",
        "--num-molecules", str(num_molecules),
        "--visualize"
    ]
    
    if not run_command(train_cmd, "Training with visualization and molecule generation"):
        logger.error("Training failed. Stopping pipeline.")
        return
    
    # Step 2: Comprehensive evaluation
    logger.info("Step 2: Comprehensive evaluation")
    model_path = Path(output_dir) / "best_model.pt"
    
    if not model_path.exists():
        logger.warning("Best model not found, using latest checkpoint")
        # Find the latest checkpoint
        checkpoint_dir = Path(output_dir)
        checkpoints = list(checkpoint_dir.glob("checkpoint_epoch_*.pt"))
        if checkpoints:
            model_path = max(checkpoints, key=lambda x: x.stat().st_mtime)
        else:
            logger.error("No model checkpoints found")
            return
    
    eval_cmd = [
        sys.executable, "-m", "gemini_mol.cli.evaluate_comprehensive",
        "--model", str(model_path),
        "--config", config_file,
        "--output-dir", f"{output_dir}/evaluation",
        "--num-molecules", str(num_molecules)
    ]
    
    if not run_command(eval_cmd, "Comprehensive evaluation"):
        logger.warning("Evaluation failed, but continuing...")
    
    # Step 3: Generate additional molecules for analysis
    logger.info("Step 3: Generate additional molecules for analysis")
    generate_cmd = [
        sys.executable, "-m", "gemini_mol.cli.generate",
        "--model", str(model_path),
        "--config", config_file,
        "--output-dir", f"{output_dir}/generated_molecules",
        "--num-molecules", "100",
        "--temperature", "0.8",
        "--top-k", "50"
    ]
    
    if not run_command(generate_cmd, "Additional molecule generation"):
        logger.warning("Additional generation failed, but continuing...")
    
    # Step 4: Create final visualizations
    logger.info("Step 4: Create final visualizations")
    visualize_cmd = [
        sys.executable, "-m", "gemini_mol.cli.visualize",
        "--results-dir", f"{output_dir}/generated_molecules",
        "--output-dir", f"{output_dir}/final_visualizations"
    ]
    
    if not run_command(visualize_cmd, "Final visualizations"):
        logger.warning("Final visualization failed, but continuing...")
    
    # Summary
    logger.info("Production Training Pipeline Completed!")
    logger.info("=" * 60)
    logger.info(f"Results saved to: {output_dir}")
    logger.info(f"Training visualizations: {output_dir}/visualizations/")
    logger.info(f"Generated molecules: {output_dir}/generated_molecules/")
    logger.info(f"Evaluation results: {output_dir}/evaluation/")
    logger.info(f"Final visualizations: {output_dir}/final_visualizations/")
    
    # Check for key files
    key_files = [
        f"{output_dir}/best_model.pt",
        f"{output_dir}/visualizations/training_data.json",
        f"{output_dir}/evaluation/evaluation_report.txt"
    ]
    
    logger.info("\nKey Output Files:")
    for file_path in key_files:
        if Path(file_path).exists():
            logger.info(f"{file_path}")
        else:
            logger.warning(f"{file_path} (not found)")
    
    logger.info("\nNext Steps:")
    logger.info("1. Review training visualizations in the visualizations/ directory")
    logger.info("2. Check evaluation results in the evaluation/ directory")
    logger.info("3. Analyze generated molecules in the generated_molecules/ directory")
    logger.info("4. Compare results with DiffBP paper benchmarks")

if __name__ == "__main__":
    main()
