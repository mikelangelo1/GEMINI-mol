"""
Complete Visualization Workflow Example

Demonstrates all 3 tiers of visualization in GEMINI-Mol:
1. Training-time monitoring (TrainingMonitor via callbacks)
2. Evaluation visualizations (GEMINIMolEvaluator with MasterVisualizer)
3. Publication-ready figures (Nature journal standards)
"""

import torch
from pathlib import Path
from easydict import EasyDict

# ============================================================================
# TIER 1: Training with Real-Time Visualizations
# ============================================================================

def example_training_with_visualizations():
    """
    Example: Train model with comprehensive monitoring and visualization.

    Outputs:
        - outputs/plots/training_epoch_N.png (every 10 epochs)
        - outputs/logs/training_metrics.json
        - outputs/tensorboard/ (if enabled)
        - W&B dashboard (if enabled)
    """
    from gemini_mol.api.training_pipeline import TrainingPipeline
    from gemini_mol.models.se3_gnn_model import GeminiMol, ModelConfig
    from gemini_mol.core.diffusion import DiffusionScheduler, DiffusionDenoiser

    print("="*80)
    print("TIER 1: Training with Real-Time Visualizations")
    print("="*80)

    # Mock training data (replace with actual DataLoader)
    train_loader = None  # Your DataLoader here
    val_loader = None    # Your DataLoader here

    # Initialize model
    model = GeminiMol(ModelConfig())
    diffusion_scheduler = DiffusionScheduler(num_timesteps=1000, device='cpu')
    diffusion_denoiser = DiffusionDenoiser(hidden_size=256, num_timesteps=1000)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Create training pipeline with AUTOMATIC visualizations
    pipeline = TrainingPipeline(
        model=model,
        diffusion_denoiser=diffusion_denoiser,
        diffusion_scheduler=diffusion_scheduler,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        output_dir="outputs/training",

        # VISUALIZATION CONFIGURATION
        create_plots=True,              # Enables TrainingMonitor
        plot_every_n_epochs=10,         # Plot frequency
        use_wandb=False,                # Set True for W&B dashboard
        wandb_project="gemini-mol",
        use_tensorboard=True,           # TensorBoard logging

        # Training options
        early_stopping_patience=20
    )

    # Train (visualizations created automatically)
    results = pipeline.train(num_epochs=100)

    print("\nTraining complete with visualizations at:")
    print(f"  - Training plots: outputs/training/plots/")
    print(f"  - Metrics: outputs/training/logs/training_metrics.json")
    print(f"  - TensorBoard: outputs/training/logs/tensorboard/")

    return results


# ============================================================================
# TIER 2: Evaluation with Comprehensive Analysis
# ============================================================================

def example_evaluation_with_visualizations():
    """
    Example: Evaluate model with comprehensive visualizations.

    Outputs:
        - evaluation_results/visualizations/nature_figures/
        - evaluation_results/visualizations/molecular_structures/
        - evaluation_results/visualizations/performance/
        - evaluation_results/visualizations/drug_discovery/
        - evaluation_results/visualizations/training/
        - evaluation_results/visualizations/pareto/
        - evaluation_results/visualizations/selectivity/
        - evaluation_results/visualizations/uncertainty/
    """
    from gemini_mol.evaluators.evaluate import GEMINIMolEvaluator

    print("\n" + "="*80)
    print("TIER 2: Evaluation with Comprehensive Visualizations")
    print("="*80)

    # Initialize evaluator with visualizations ENABLED
    evaluator = GEMINIMolEvaluator(
        model_path="outputs/training/best_model.pth",
        output_dir="evaluation_results",
        enable_visualizations=True,  # KEY: Enables MasterVisualizer
        visualization_config={
            'nature_standards': True,
            'dpi': 300,
            'format': 'pdf'
        }
    )

    # ========================================================================
    # Step 1: Set Generated SMILES (automatically computes molecular properties)
    # ========================================================================
    generated_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # Ibuprofen
        # ... add your generated SMILES
    ]

    evaluator.set_generated_smiles(generated_smiles)
    print(f"\nSet {len(generated_smiles)} generated SMILES")
    print("  (Automatically computed molecular properties)")

    # ========================================================================
    # Step 2: Set Performance Benchmark Data
    # ========================================================================
    performance_data = {
        'validity': 0.95,
        'uniqueness': 0.87,
        'novelty': 0.65,
        'diversity': 0.72,
        'avg_qed': 0.58,
        'avg_sa': 3.2,
        'drug_likeness_rate': 0.68
    }

    evaluator.set_performance_data(performance_data)
    print("\nSet performance benchmark data")

    # ========================================================================
    # Step 3: Set Multi-Target Data (if applicable)
    # ========================================================================
    multi_target_data = {
        'targets': ['ABL1', 'SRC'],
        'binding_scores': {
            'ABL1': [-8.2, -7.5, -9.1],  # Binding affinities for molecules
            'SRC': [-6.1, -5.8, -6.5]
        },
        'selectivity_ratios': [2.1, 1.7, 2.6]  # ABL1/SRC selectivity
    }

    evaluator.set_multi_target_data(multi_target_data)
    print("Set multi-target selectivity data")

    # ========================================================================
    # Step 4: Load Training History
    # ========================================================================
    evaluator.load_training_history("outputs/training/logs/training_metrics.json")
    print("Loaded training history")

    # ========================================================================
    # Step 5: Generate ALL Visualizations
    # ========================================================================
    print("\n" + "-"*80)
    print("Generating comprehensive visualizations...")
    print("-"*80)

    visualization_paths = evaluator.generate_visualizations()

    print(f"\nGenerated {len(visualization_paths)} visualizations:")
    for viz_type, path in visualization_paths.items():
        print(f"  - {viz_type}: {path}")

    # ========================================================================
    # Step 6: Generate Publication-Ready Figures ONLY
    # ========================================================================
    print("\n" + "-"*80)
    print("Generating publication-ready figures...")
    print("-"*80)

    publication_paths = evaluator.generate_publication_figures()

    print(f"\nGenerated {len(publication_paths)} publication figures:")
    for fig_name, path in publication_paths.items():
        print(f"  - {fig_name}: {path}")

    return visualization_paths, publication_paths


# ============================================================================
# TIER 3: Direct MasterVisualizer Usage (Advanced)
# ============================================================================

def example_direct_master_visualizer():
    """
    Example: Use MasterVisualizer directly for custom visualizations.

    This is the most flexible approach for creating specific figures.
    """
    from gemini_mol.visualization import MasterVisualizer

    print("\n" + "="*80)
    print("TIER 3: Direct MasterVisualizer Usage (Advanced)")
    print("="*80)

    # Initialize
    master = MasterVisualizer(output_dir="custom_figures/")

    # Prepare evaluation data
    evaluation_data = {
        'molecular_data': {
            'smiles': ["CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"],
            'molecular_weights': [180.16, 194.19],
            'logp_values': [1.19, -0.07],
            'qed_scores': [0.58, 0.45],
            'sa_scores': [1.06, 2.52]
        },
        'training_metrics': {
            'epochs': list(range(1, 101)),
            'train_loss': [5.2 - i*0.05 for i in range(100)],
            'val_loss': [5.5 - i*0.04 for i in range(100)],
            'learning_rates': [1e-4 * (0.95 ** (i//10)) for i in range(100)]
        },
        'performance_data': {
            'method_names': ['GEMINI-Mol', 'DiffSBDD', 'Pocket2Mol', 'TargetDiff'],
            'validity': [0.95, 0.89, 0.92, 0.88],
            'uniqueness': [0.87, 0.82, 0.85, 0.80],
            'novelty': [0.65, 0.58, 0.62, 0.55]
        },
        'multi_target_data': {
            'targets': ['ABL1', 'SRC'],
            'selectivity_matrix': [[1.0, 2.1], [0.48, 1.0]],
            'binding_scores': [[-8.2, -6.1], [-7.5, -5.8]]
        }
    }

    # ========================================================================
    # Method 1: Generate Complete Analysis
    # ========================================================================
    print("\nMethod 1: Generate complete analysis (all figures)")
    all_paths = master.generate_complete_analysis(
        evaluation_data=evaluation_data,
        analysis_name="custom_analysis"
    )
    print(f"Generated {len(all_paths)} figures")

    # ========================================================================
    # Method 2: Generate Publication Figures Only
    # ========================================================================
    print("\nMethod 2: Generate publication figures only")
    pub_paths = master.generate_publication_figures(
        evaluation_data=evaluation_data,
        figure_name="manuscript_v1"
    )
    print(f"Generated {len(pub_paths)} publication figures")

    # ========================================================================
    # Method 3: Generate Specific Visualizations
    # ========================================================================
    print("\nMethod 3: Generate specific visualizations")

    # Nature journal Figure 1 (architecture)
    fig1_path = master.nature_visualizer.create_figure_1(evaluation_data)
    print(f"Nature Figure 1: {fig1_path}")

    # Pareto front (multi-objective)
    if hasattr(master, 'pareto_visualizer'):
        pareto_path = master.pareto_visualizer.visualize_pareto_evolution(
            evaluation_data.get('pareto_data', {})
        )
        print(f"Pareto front: {pareto_path}")

    # Selectivity heatmap (multi-target)
    if hasattr(master, 'selectivity_visualizer'):
        heatmap_path = master.selectivity_visualizer.create_selectivity_heatmap(
            evaluation_data['multi_target_data']
        )
        print(f"Selectivity heatmap: {heatmap_path}")

    # Training convergence
    training_path = master.training_analyzer.create_comprehensive_training_analysis(
        evaluation_data['training_metrics']
    )
    print(f"Training analysis: {training_path}")

    return all_paths


# ============================================================================
# INTEGRATION EXAMPLE: Complete Workflow
# ============================================================================

def example_complete_workflow():
    """
    Complete workflow from training to publication-ready figures.
    """
    from gemini_mol.integration import VisualizationIntegration

    print("\n" + "="*80)
    print("COMPLETE WORKFLOW: Training → Evaluation → Publication")
    print("="*80)

    # ========================================================================
    # Step 1: Train with monitoring
    # ========================================================================
    print("\n[Step 1/3] Training with visualizations...")
    # training_results = example_training_with_visualizations()
    # (Skipped for example)

    # ========================================================================
    # Step 2: Evaluate with comprehensive analysis
    # ========================================================================
    print("\n[Step 2/3] Evaluation with comprehensive visualizations...")
    # viz_paths, pub_paths = example_evaluation_with_visualizations()
    # (Skipped for example)

    # ========================================================================
    # Step 3: Integration for publication
    # ========================================================================
    print("\n[Step 3/3] Integration for publication...")

    integration = VisualizationIntegration(base_output_dir="publication_package/")

    # Integrate evaluation results
    evaluation_results = {
        'model_info': {'name': 'GEMINI-Mol', 'version': '2.0'},
        'performance': {'validity': 0.95, 'uniqueness': 0.87},
        'molecular_data': {'smiles': ["CC(=O)Oc1ccccc1C(=O)O"]}
    }

    final_paths = integration.integrate_with_evaluation(
        evaluation_results=evaluation_results,
        evaluation_name="iclr_2025_submission"
    )

    print(f"Created publication package with {len(final_paths)} figures")
    print("Package location: publication_package/")

    return final_paths


# ============================================================================
# CALLBACK-BASED VISUALIZATION (Engine Integration)
# ============================================================================

def example_callback_based_visualization():
    """
    Example: Using callbacks for automatic visualization during training.

    This is what happens internally when using TrainingPipeline.
    """
    from gemini_mol.engine import (
        Trainer,
        CombinedMonitoringCallback,
        CheckpointCallback,
        EarlyStoppingCallback
    )
    from gemini_mol.models.se3_gnn_model import GeminiMol, ModelConfig
    from gemini_mol.core.diffusion import DiffusionScheduler, DiffusionDenoiser

    print("\n" + "="*80)
    print("ENGINE: Callback-Based Visualization")
    print("="*80)

    # Initialize components
    model = GeminiMol(ModelConfig())
    diffusion_scheduler = DiffusionScheduler(num_timesteps=1000, device='cpu')
    diffusion_denoiser = DiffusionDenoiser(hidden_size=256, num_timesteps=1000)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Create callbacks with comprehensive monitoring
    callbacks = [
        # CombinedMonitoringCallback integrates ALL 7 monitoring callbacks:
        # 1. ProgressCallback
        # 2. MetricsCallback
        # 3. PerformanceCallback
        # 4. FileLoggingCallback
        # 5. WandBModelWatchCallback (if use_wandb=True)
        # 6. TrainingMonitorCallback (wraps TrainingMonitor)
        # 7. MetricsTrackerCallback (wraps MetricsTracker)
        CombinedMonitoringCallback(
            output_dir="outputs/engine_training",
            visualize=True,              # Creates training plots
            use_wandb=False,
            use_tensorboard=True,
            plot_every_n_epochs=10,
            track_resources=True,        # GPU/memory monitoring
            log_to_file=True,            # training.log
            log_interval=10
        ),

        # Checkpointing
        CheckpointCallback(
            output_dir="outputs/engine_training",
            save_best_only=True,
            monitor='val_loss'
        ),

        # Early stopping
        EarlyStoppingCallback(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True
        )
    ]

    # Create trainer
    trainer = Trainer(
        model=model,
        diffusion_denoiser=diffusion_denoiser,
        diffusion_scheduler=diffusion_scheduler,
        train_loader=None,  # Your DataLoader
        val_loader=None,    # Your DataLoader
        optimizer=optimizer,
        device='cpu',
        callbacks=callbacks  # Automatic visualization via callbacks
    )

    print("Trainer configured with comprehensive monitoring")
    print("  - 7 monitoring callbacks integrated")
    print("  - Automatic visualization every 10 epochs")
    print("  - TensorBoard logging enabled")
    print("  - Resource tracking enabled")

    # Training would automatically create:
    # - outputs/engine_training/plots/training_epoch_N.png
    # - outputs/engine_training/logs/training_metrics.json
    # - outputs/engine_training/logs/tensorboard/
    # - outputs/engine_training/training.log
    # - outputs/engine_training/performance_stats.json

    return trainer


# ============================================================================
# MAIN: Run Examples
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("GEMINI-Mol Complete Visualization Workflow Examples")
    print("="*80)

    # Choose which examples to run:

    # Example 1: Training with visualizations
    # example_training_with_visualizations()

    # Example 2: Evaluation with comprehensive visualizations
    # example_evaluation_with_visualizations()

    # Example 3: Direct MasterVisualizer usage
    example_direct_master_visualizer()

    # Example 4: Complete workflow
    # example_complete_workflow()

    # Example 5: Callback-based (engine integration)
    example_callback_based_visualization()

    print("\n" + "="*80)
    print("Examples completed!")
    print("="*80)
    print("\nVisualization outputs:")
    print("  Training:    outputs/training/plots/")
    print("  Evaluation:  evaluation_results/visualizations/")
    print("  Custom:      custom_figures/")
    print("  Publication: publication_package/")
    print("="*80)
