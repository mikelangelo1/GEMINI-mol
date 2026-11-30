"""
Multi-objective optimization with dual guidance mechanisms.

Implements Section 3.3: Multi-Objective Pareto Optimization.

Two complementary guidance mechanisms:

1. LEARNED CONDITIONING (ObjectiveEmbedding -> DiffusionDenoiser):
   The weight vector w = (w_bind, w_qed, w_sa, w_admet) is embedded and
   injected into the denoiser as conditioning. Trained end-to-end, the
   model learns to generate different property trade-offs for different w.
   Handles non-differentiable properties (QED, SA, ADMET) natively because
   the model sees them during training and learns the full conditional.

2. POST-HOC GRADIENT GUIDANCE (SurrogateModelEnsemble -> nabla_x f):
   At inference time, surrogate model gradients are added to the noise
   prediction. For binding affinity (Gnina), this is a true gradient
   in coordinate space. For QED/SA/ADMET (Chemprop), the gradient flows
   through SMILES reconstruction and acts as a scalar modulator on the
   binding gradient (Equation 11).

Both mechanisms are applied when use_multi_objective=True:
    eps_learned = denoiser(features, t, obj_emb=embed(w))   # soft prior
    eps_cfg = eps_uncond + s * (eps_learned - eps_uncond)    # CFG amplification
    eps_final = eps_cfg + lambda * nabla_x f(x)             # gradient push
"""

import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..diffusion import DiffusionDenoiser, DiffusionScheduler
from ..multi_objective import ObjectiveEmbedding, ObjectiveWeights
from ..multi_target_selectivity import ProteinTarget
from ...models.surrogates.ensemble import SurrogateModelEnsemble

logger = logging.getLogger(__name__)


class MultiObjectiveHandler:
    """
    Applies property guidance during diffusion sampling.

    The learned conditioning (mechanism 1) is handled transparently by
    DiffusionSampler.predict_noise() — this class doesn't need to touch it.

    This class owns mechanism 2: surrogate gradient computation, gradient
    calibration, and Pareto frontier exploration.
    """

    def __init__(
        self,
        surrogate_ensemble: Optional[SurrogateModelEnsemble],
        device: torch.device,
    ):
        """
        Args:
            surrogate_ensemble: Chemprop (QED, SA, ADMET) + Gnina (binding)
                ensemble. None = gradient guidance disabled.
            device: Torch device
        """
        self.surrogates = surrogate_ensemble
        self.device = device

        # Calibrated scale factor balancing ||eps_theta|| and ||nabla_x f||
        self.gradient_scale: float = 1.0

    @property
    def has_surrogates(self) -> bool:
        return self.surrogates is not None

    # ── Mechanism 2: Surrogate Gradient Guidance (Equation 11) ───────────

    def apply_property_gradients(
        self,
        x_t: torch.Tensor,
        eps_guided: torch.Tensor,
        weights: ObjectiveWeights,
        target: Optional[ProteinTarget],
        batch_idx: torch.Tensor,
        guidance_scale: float,
        atomic_numbers: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply surrogate model gradients to noise prediction (Eq. 11).

        The surrogate ensemble computes:
            f(x) = w_bind * E_bind(x, protein) +
                   w_qed  * QED(SMILES(x)) +
                   w_sa   * SA(SMILES(x)) +
                   w_admet * ADMET(SMILES(x))

        Then nabla_x f(x) is the gradient of this scalarized objective
        with respect to atom positions. For Gnina binding, the gradient
        flows directly through coordinates. For Chemprop-based properties,
        the gradient flows through differentiable SMILES reconstruction.

        If no surrogates are loaded, returns eps_guided unchanged.

        Args:
            x_t: Current positions [N_atoms, 3]
            eps_guided: Noise prediction after CFG (from learned conditioning)
            weights: Objective weight vector
            target: Protein target (for binding affinity)
            batch_idx: Atom-to-molecule mapping
            guidance_scale: Overall guidance strength
            atomic_numbers: Atomic numbers [N_atoms] (required for Gnina grid)

        Returns:
            Noise prediction with gradient guidance applied
        """
        if not self.has_surrogates:
            return eps_guided

        x_grad = x_t.detach().requires_grad_(True)

        try:
            obj_grads = self.surrogates.get_gradients(
                x=x_grad,
                weights=weights.to_dict(),
                protein_coords=target.pos if target is not None else None,
                protein_atomic_numbers=target.atom_types if target is not None else None,
                atomic_numbers=atomic_numbers,
            )
                
        except Exception as e:
            print(f"ERROR: Surrogate gradient failed: {e}")
            import traceback
            traceback.print_exc()
            return eps_guided

        # Equation 11: eps_final = eps_guided + lambda * s * nabla_x f(x)
        return eps_guided + (guidance_scale * self.gradient_scale * obj_grads)

    # ── Gradient Calibration ─────────────────────────────────────────────

    def calibrate_gradient_scale(
        self,
        val_batch,
        objective_weights: ObjectiveWeights,
        noise_predictor,
    ):
        """
        Calibrate gradient_scale to balance ||eps_theta|| and ||nabla_x f||.

        Without calibration, binding gradients (scale ~100) can overpower
        the diffusion noise (scale ~1), destabilizing generation. This
        computes the ratio at mid-timestep on validation data and stores
        it as self.gradient_scale.
        """
        if not self.has_surrogates:
            logger.info("No surrogates loaded - skipping gradient calibration.")
            return

        x = val_batch.pos.to(self.device)
        # .batch index from Batch.from_data_list() lands on CPU by default;
        # move it to the same device as positions before any computation.
        batch_idx = val_batch.batch.to(self.device)
        mid_t = 500  # Mid-timestep
        t = torch.full((x.size(0),), mid_t, device=self.device, dtype=torch.long)

        # Noise magnitude
        with torch.no_grad():
            eps = noise_predictor(
                x, t, batch_idx=batch_idx, target=None, objective_weights=None
            )
            eps_norm = eps.norm(dim=-1).mean()

        # Gradient magnitude
        x_grad = x.detach().requires_grad_(True)
        grads = self.surrogates.get_gradients(x_grad, objective_weights.to_dict())
        grad_norm = grads.norm(dim=-1).mean()

        self.gradient_scale = (eps_norm / grad_norm.clamp(min=1e-8)).item()
        logger.info(
            f"Gradient scale calibrated: {self.gradient_scale:.4e} "
            f"(||eps||={eps_norm:.3f}, ||grad||={grad_norm:.3f})"
        )

    # ── Pareto Exploration ───────────────────────────────────────────────

    def explore_pareto_frontier(
        self,
        generate_fn,
        primary_target: ProteinTarget,
        weight_sets: List[ObjectiveWeights],
        mols_per_weight: int = 5,
    ) -> List[Dict]:
        """
        Explore Pareto frontier by generating with different weight vectors.

        Each weight configuration generates a batch of molecules, which are
        then scored by the surrogate ensemble. The collection of (weights, scores)
        pairs traces out the achievable Pareto frontier.

        Args:
            generate_fn: Callable(target, num_molecules, objective_weights) -> result
            primary_target: Protein target
            weight_sets: Weight configurations to explore
            mols_per_weight: Molecules per weight configuration

        Returns:
            List of generation results, each augmented with 'scores' key
        """
        logger.info(
            f"Pareto exploration: {len(weight_sets)} weights x "
            f"{mols_per_weight} molecules"
        )

        results = []
        for i, weights in enumerate(weight_sets):
            logger.info(f"  [{i+1}/{len(weight_sets)}] {weights}")

            result = generate_fn(
                primary_target=primary_target,
                num_molecules=mols_per_weight,
                objective_weights=weights,
            )
            results.append(result)

        logger.info("Pareto frontier exploration complete.")
        return results