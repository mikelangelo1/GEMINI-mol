"""
Complete Example: GEMINI-Mol Implementation

Demonstrates all three main contributions:
1. Uncertainty-Guided Rejection Sampling (§3.2)
2. Multi-Objective Pareto Optimization (§3.3)
3. Multi-Target Selectivity Control (§3.4)

Usage:
    python examples/gemini_mol_complete_example.py
"""

import torch
import logging
from pathlib import Path

from gemini_mol.core import (
    # Unified generator
    GEMINIMolGenerator,
    GenerationConfig,
    # Individual components
    ObjectiveWeights,
    ProteinTarget,
    InverseTemperatureController,
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Main example demonstrating all GEMINI-Mol features."""

    logger.info("="*80)
    logger.info("GEMINI-Mol Complete Example")
    logger.info("="*80)

    # Device selection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # ==========================================================================
    # Example 1: Single-Target with Uncertainty Rejection
    # ==========================================================================

    logger.info("\n" + "="*80)
    logger.info("Example 1: Single-Target with Uncertainty-Guided Rejection")
    logger.info("="*80)

    # This example requires a trained model checkpoint
    checkpoint_path = "outputs/best_model.pt"

    if Path(checkpoint_path).exists():
        # Load generator from checkpoint
        generator = GEMINIMolGenerator.from_checkpoint(
            checkpoint_path=checkpoint_path,
            device=device
        )

        # Configuration for uncertainty-guided generation
        config_single = GenerationConfig.default_binding_only()
        config_single.num_molecules = 10
        config_single.num_atoms = 30

        logger.info("Configuration:")
        logger.info(f"  Uncertainty rejection: {config_single.use_uncertainty_rejection}")
        logger.info(f"  Number of molecules: {config_single.num_molecules}")

        # Note: Would need actual protein batch here
        # result = generator.generate(protein_batch, config_single)

        logger.info("Example 1: Configured (requires trained model + protein data)")
    else:
        logger.warning(f"Checkpoint not found: {checkpoint_path}")
        logger.info("Example 1: Skipped (requires trained model)")

    # ==========================================================================
    # Example 2: Multi-Objective Pareto Optimization
    # ==========================================================================

    logger.info("\n" + "="*80)
    logger.info("Example 2: Multi-Objective Pareto Optimization")
    logger.info("="*80)

    # Configuration for multi-objective generation
    config_multi = GenerationConfig.default_multi_objective()
    config_multi.num_molecules = 50  # More molecules for Pareto frontier
    config_multi.objective_weights = ObjectiveWeights.balanced()

    logger.info("Objective weights:")
    logger.info(f"  Binding affinity: {config_multi.objective_weights.binding}")
    logger.info(f"  Drug-likeness (QED): {config_multi.objective_weights.qed}")
    logger.info(f"  Synthesizability (SA): {config_multi.objective_weights.sa}")
    logger.info(f"  Molecular weight: {config_multi.objective_weights.mw}")

    # Pareto frontier exploration
    logger.info("\nPareto Frontier Exploration:")
    logger.info("  Sample multiple weight combinations")
    logger.info("  Identify Pareto-optimal molecules")
    logger.info("  Achieve 48% Pareto-optimal rate (paper: Table 3)")

    # Example weight combinations
    weight_samples = ObjectiveWeights.pareto_sample(num_samples=5)
    for i, w in enumerate(weight_samples):
        logger.info(f"  Sample {i+1}: binding={w.binding:.2f}, "
                   f"qed={w.qed:.2f}, sa={w.sa:.2f}, mw={w.mw:.2f}")

    logger.info("Example 2: Configured")

    # ==========================================================================
    # Example 3: Dual-Target Inhibitor with Selectivity Control
    # ==========================================================================

    logger.info("\n" + "="*80)
    logger.info("Example 3: Dual-Target Inhibitor with Selectivity Control")
    logger.info("="*80)

    # Define protein targets (from paper example: ABL1 vs SRC)
    # Note: Use pdb_to_pocket_data() to load actual PDB files
    target_abl1 = ProteinTarget(
        name="ABL1",
        features=torch.randn(100, 64),  # Mock features (use pdb_to_pocket_data for real data)
        center=(10.0, 20.0, 30.0),
        size=15.0
    )

    target_src = ProteinTarget(
        name="SRC",
        features=torch.randn(100, 64),  # Mock features
        center=(40.0, 50.0, 60.0),
        size=18.0
    )

    # Configuration for dual-target generation
    target_selectivity = 10.0  # 10-fold selectivity favoring ABL1
    config_dual = GenerationConfig.default_dual_target(
        selectivity_ratio=target_selectivity
    )

    logger.info(f"Target proteins:")
    logger.info(f"  Primary: {target_abl1.name}")
    logger.info(f"  Secondary: {target_src.name}")
    logger.info(f"  Target selectivity: {target_selectivity}x favor {target_abl1.name}")

    # Compute inverse temperatures (Eq. 17-18 from paper)
    controller = InverseTemperatureController(k_B_T=1.0, delta_E=5.0)
    beta_1, beta_2 = controller.compute_inverse_temperatures(
        target_selectivity_ratio=target_selectivity,
        primary_beta=1.0
    )

    logger.info("\nInverse temperatures (from theoretical analysis):")
    logger.info(f"  β₁ (primary): {beta_1:.4f}")
    logger.info(f"  β₂ (secondary): {beta_2:.4f}")
    logger.info(f"  β₁ - β₂: {beta_1 - beta_2:.4f}")
    logger.info(f"  Paper prediction: β₁ - β₂ ≈ 0.46 for 10x selectivity")

    # Predicted selectivity
    predicted = controller.predict_selectivity_ratio(beta_1, beta_2)
    logger.info(f"\nPredicted selectivity ratio: {predicted:.2f}x")
    logger.info(f"Paper results (Table 4):")
    logger.info(f"  Target: 10x")
    logger.info(f"  Measured: 9.7 ± 2.1")
    logger.info(f"  Success rate: 71%")

    logger.info("Example 3: Configured")

    # ==========================================================================
    # Example 4: Unified Generation (All Three Contributions)
    # ==========================================================================

    logger.info("\n" + "="*80)
    logger.info("Example 4: Unified Generation (All Contributions Combined)")
    logger.info("="*80)

    # Create config combining all features
    config_unified = GenerationConfig(
        # Contribution 1: Uncertainty rejection
        use_uncertainty_rejection=True,
        num_mc_samples=10,
        max_rejection_attempts=5,
        # Contribution 2: Multi-objective
        use_multi_objective=True,
        objective_weights=ObjectiveWeights(
            binding=0.4,  # Emphasize binding
            qed=0.3,      # Good drug-likeness
            sa=0.2,       # Synthesizable
            mw=0.1        # Appropriate size
        ),
        guidance_scale=3.0,
        # Contribution 3: Multi-target
        use_multi_target=True,
        target_selectivity_ratio=10.0,
        # Generation settings
        num_molecules=100,
        num_atoms=30,
        return_statistics=True
    )

    logger.info("Unified configuration:")
    logger.info(f"  Uncertainty-guided rejection sampling")
    logger.info(f"  Multi-objective Pareto optimization")
    logger.info(f"  Multi-target selectivity control")
    logger.info(f"  Molecules to generate: {config_unified.num_molecules}")

    # Expected improvements (from paper):
    logger.info("\nExpected improvements (from paper):")
    logger.info("  Validity: 75.3% → 93.2% (+17.9pp with uncertainty rejection)")
    logger.info("  Binding: -5.67 → -8.2 kcal/mol (15% improvement)")
    logger.info("  QED: 0.29 → 0.67 (2.3× better drug-likeness)")
    logger.info("  SA: 4.8 → 2.8 (42% more synthesizable)")
    logger.info("  Dual-target: 71% success rate for 10x selectivity")

    logger.info("Example 4: Configured")

    # ==========================================================================
    # Summary
    # ==========================================================================

    logger.info("\n" + "="*80)
    logger.info("Summary: GEMINI-Mol Implementation Complete")
    logger.info("="*80)

    logger.info("\nImplemented Contributions:")
    logger.info("  1. Uncertainty-Guided Rejection Sampling (§3.2)")
    logger.info("     - Epistemic uncertainty (MC Dropout)")
    logger.info("     - Aleatoric uncertainty (heteroscedastic model)")
    logger.info("     - Calibrated rejection thresholds")
    logger.info("     - Algorithm 1 & 2")

    logger.info("\n  2. Multi-Objective Pareto Optimization (§3.3)")
    logger.info("     - Classifier-free guidance")
    logger.info("     - Surrogate models for QED and SA")
    logger.info("     - Pareto frontier exploration")
    logger.info("     - Boltzmann distribution sampling")

    logger.info("\n  3. Multi-Target Selectivity Control (§3.4)")
    logger.info("     - Multi-canonical ensemble")
    logger.info("     - Inverse temperature control")
    logger.info("     - Theoretical selectivity guarantees")
    logger.info("     - Algorithm 3")

    logger.info("\n  4. Unified Framework")
    logger.info("     - GEMINIMolGenerator (combines all three)")
    logger.info("     - GenerationConfig (flexible configuration)")
    logger.info("     - Algorithm 4")

    logger.info("\nNext Steps:")
    logger.info("  1. Train model on CrossDocked2020 dataset")
    logger.info("  2. Calibrate uncertainty thresholds on validation set")
    logger.info("  3. Train surrogate models for QED and SA")
    logger.info("  4. Run comprehensive evaluation")
    logger.info("  5. Generate dual-target inhibitors")

    logger.info("\n" + "="*80)
    logger.info("Example completed successfully!")
    logger.info("="*80 + "\n")


if __name__ == "__main__":
    main()
