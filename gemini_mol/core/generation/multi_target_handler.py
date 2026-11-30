"""
Multi-target selectivity control and dual-target sampling.

Implements Section 3.4: Multi-Target Selectivity Control.

Uses multi-canonical ensemble formulation (Eq. 12) to generate molecules
with controllable selectivity ratio R = K_d(target2) / K_d(target1).

The inverse temperatures beta_1, beta_2 weight the noise predictions from
each target. Higher beta_1/beta_2 ratio produces molecules that bind more
tightly to target 1 than target 2.
"""

import logging
from typing import Dict

import torch
import torch.nn as nn

from ..diffusion import DiffusionDenoiser, DiffusionScheduler
from ..multi_target_selectivity import (
    DualTargetSampler,
    InverseTemperatureController,
    MultiCanonicalEnsemble,
    ProteinTarget,
    SelectivityAnalyzer,
)

logger = logging.getLogger(__name__)


class MultiTargetHandler:
    """
    Handles multi-target selectivity control (Algorithm 3, Theorem 3).

    Usage in the generation pipeline:
        1. prepare_ensemble(R) -> MultiCanonicalEnsemble with beta_1, beta_2
        2. At each timestep, predict eps_1 (target 1) and eps_2 (target 2)
        3. mix_scores(eps_uncond, eps_1, eps_2, ensemble, s) -> eps_guided
    """

    def __init__(
        self,
        model: nn.Module,
        denoiser: DiffusionDenoiser,
        scheduler: DiffusionScheduler,
        device: torch.device,
    ):
        self.model = model
        self.denoiser = denoiser
        self.scheduler = scheduler
        self.device = device

        self.temp_controller = InverseTemperatureController()
        self.selectivity_analyzer = SelectivityAnalyzer()

    def prepare_ensemble(
        self, selectivity_ratio: float
    ) -> MultiCanonicalEnsemble:
        """
        Compute beta_1, beta_2 for desired selectivity ratio R (Eq. 17).

        Args:
            selectivity_ratio: Desired K_d2/K_d1 ratio (e.g. 10.0 = 10x selective)

        Returns:
            MultiCanonicalEnsemble with computed inverse temperatures
        """
        beta_1, beta_2 = self.temp_controller.compute_inverse_temperatures(
            target_selectivity_ratio=selectivity_ratio
        )
        logger.info(
            f"Selectivity ensemble: R={selectivity_ratio:.1f}x, "
            f"beta_1={beta_1:.3f}, beta_2={beta_2:.3f}"
        )
        return MultiCanonicalEnsemble(beta_1=beta_1, beta_2=beta_2)

    def mix_scores(
        self,
        eps_uncond: torch.Tensor,
        eps_primary: torch.Tensor,
        eps_secondary: torch.Tensor,
        ensemble: MultiCanonicalEnsemble,
        guidance_scale: float,
    ) -> torch.Tensor:
        """
        Algorithm 3: Mix dual-target noise predictions.

        eps_dual = eps_uncond + w * [beta_1*(eps_1 - eps_uncond) + beta_2*(eps_2 - eps_uncond)]

        The beta weights control how much each target influences generation.
        Higher beta_1 relative to beta_2 produces molecules that bind target 1
        more tightly.
        """
        return ensemble.get_combined_score(
            eps_uncond, eps_primary, eps_secondary, guidance_scale
        )

    def validate_selectivity(
        self,
        positions: torch.Tensor,
        batch_idx: torch.Tensor,
        primary_target: ProteinTarget,
        secondary_target: ProteinTarget,
        desired_ratio: float,
    ) -> Dict[str, float]:
        """
        Post-generation selectivity validation (Theorem 3).

        Analyzes binding energy differences between the two targets
        and checks whether the achieved selectivity meets the desired ratio.
        """
        stats = self.selectivity_analyzer.analyze(
            positions=positions,
            batch_idx=batch_idx,
            target_a=primary_target,
            target_b=secondary_target,
        )

        achieved = stats["ratio"]
        success = achieved >= desired_ratio

        logger.info(
            f"Selectivity check: desired={desired_ratio:.1f}x, "
            f"achieved={achieved:.1f}x, pass={success}"
        )

        return {
            "achieved_ratio": achieved,
            "desired_ratio": desired_ratio,
            "success": success,
            "delta_delta_g": stats.get("delta_delta_g", 0.0),
        }