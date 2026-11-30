#!/usr/bin/env python3
"""
Example: Generate molecules with multi-objective optimization using surrogate models.

This script demonstrates how to use GEMINI-Mol with:
- Multi-objective optimization (§3.3)
- Surrogate models for property prediction:
  - Chemprop v2 for QED/SA prediction
  - TankBind for binding affinity prediction
  - ADMET-AI for ADMET properties
"""

import torch
from pathlib import Path

from gemini_mol.models.se3_gnn_model import GeminiMol, ModelConfig
from gemini_mol.models.surrogates import SurrogateModelEnsemble
from gemini_mol.core.generation import GEMINIMolGenerator, GenerationConfig
from gemini_mol.core.diffusion import DiffusionScheduler, DiffusionDenoiser


def main():
    # 1. Load your trained GEMINI-Mol model
    model_path = "outputs/best_model.pth"
    checkpoint = torch.load(model_path, map_location='cpu')

    # Create model config (NEW SOTA system)
    model_config = ModelConfig(
        hidden_size=256,
        num_layers=6,
        use_checkpointing=False,
        embedding_dim=128,
        use_protein_sidechain=False,
        use_protein_torsion=False,
        use_ligand_fg=False,
        use_ligand_fg_frames=False,
        use_ligand_scaffolds=False,
        # Edge configuration
        num_r_gaussian=20,
        edge_cutoff=10.0
    )

    model = GeminiMol(**model_config.__dict__)
    model.load_state_dict(checkpoint['model_state_dict'])

    # 2. Initialize surrogate models for multi-objective optimization
    print("Initializing surrogate models...")

    surrogate_ensemble = SurrogateModelEnsemble(
        chemprop_qed_path='models/chemprop_surrogates/qed/fold_0/model_0/model.pt',
        chemprop_sa_path='models/chemprop_surrogates/sa/fold_0/model_0/model.pt',
        tankbind_path='models/TankBind/saved_models/re_dock.pt',
        device='cuda' if torch.cuda.is_available() else 'cpu',
        enable_gradients=True  # Enable for classifier-free guidance
    )

    # 3. Initialize diffusion components
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    diffusion_scheduler = DiffusionScheduler(num_timesteps=1000, device=device)
    diffusion_denoiser = DiffusionDenoiser(hidden_size=256, num_timesteps=1000)

    # 4. Create generator with multi-objective configuration
    generator = GEMINIMolGenerator(
        model=model,
        diffusion_scheduler=diffusion_scheduler,
        diffusion_denoiser=diffusion_denoiser,
        device=device,
        surrogate_ensemble=surrogate_ensemble  # Optional: for guidance
    )

    # 5. Configure multi-objective generation (§3.3)
    objective_weights = {
        'binding': 0.4,   # TankBind
        'qed': 0.3,       # Chemprop QED
        'sa': 0.2,        # Chemprop SA
        'admet': 0.1      # ADMET-AI
    }

    gen_config = GenerationConfig.default_multi_objective()
    gen_config.objective_weights = objective_weights
    gen_config.num_samples = 100
    gen_config.temperature = 1.0
    gen_config.guidance_scale = 3.0  # Classifier-free guidance

    # 6. Load protein target data
    # Note: Replace with your actual protein loading logic
    print("\nLoading protein target...")
    # protein_batch = load_protein_from_pdb("path/to/target.pdb")
    # For this example, we'll skip actual generation
    print("This example requires actual protein data")
    print("   See examples/complete_visualization_workflow.py for full workflow")

    # 7. Generate molecules with multi-objective optimization
    print(f"\nConfiguration for generation:")
    print(f"  Mode: {gen_config.generation_mode}")
    print(f"  Objectives: {objective_weights}")
    print(f"  Samples: {gen_config.num_samples}")
    print(f"  Temperature: {gen_config.temperature}")

    # Uncomment when you have protein data:
    # results = generator.generate(
    #     protein_batch=protein_batch,
    #     gen_config=gen_config
    # )
    #
    # # 8. Display results
    # print(f"\nGenerated {len(results['molecules'])} molecules")
    #
    # for i, mol in enumerate(results['molecules'][:5]):
    #     print(f"\nMolecule {i+1}:")
    #     print(f"  SMILES: {mol.get('smiles', 'N/A')}")
    #     print(f"  QED: {mol.get('qed_score', 0):.3f}")
    #     print(f"  SA: {mol.get('sa_score', 0):.2f}")
    #     print(f"  Binding: {mol.get('binding_affinity', 0):.2f} kcal/mol")
    #     print(f"  Composite Score: {mol.get('composite_score', 0):.3f}")

    # 9. Optional: Validate top molecules with AutoDock Vina
    # Uncomment when you have generated molecules:
    # if surrogate_ensemble.use_vina_validation:
    #     print("\nValidating top 10 molecules with AutoDock Vina...")
    #
    #     top_smiles = [mol['smiles'] for mol in results['molecules'][:10]]
    #     validation = surrogate_ensemble.validate_with_vina(top_smiles)
    #
    #     print(f"Validated {validation['num_validated']} molecules")
    #     print(f"Best by Vina: {validation['best_molecule']}")

    print("\nExample configuration complete!")
    print("   Update this script with your protein data to run full generation.")


if __name__ == '__main__':
    main()
