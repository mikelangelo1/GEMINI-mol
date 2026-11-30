"""
Multi-Target Selectivity Control for GEMINI-Mol.

Implements multi-target inhibitor generation with controllable selectivity (Section 3.4):
- Multi-canonical ensemble formulation (Eq. 12)
- Inverse temperature control for selectivity ratios (Eq. 16-18)
- Dual-target inhibitor generation (Algorithm 3)
- Theoretical selectivity guarantees (Theorem 3)

Reference:
    GEMINI-Mol: Uncertainty-Guided Multi-Objective Multi-Target Diffusion
    for Structure-Based Drug Design (ICLR 2025)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
import logging
from dataclasses import dataclass
import math
from torch_geometric.data import Data, Batch

logger = logging.getLogger(__name__)


@dataclass
class ProteinTarget:
    """
    Protein target specification.

    Note: To load protein data from PDB files, use:
        from gemini_mol.utils.data_utils import pdb_to_pocket_data
        protein_data = pdb_to_pocket_data("path/to/protein.pdb")
    Then extract features from the loaded data.
    """
    name: str
    features: torch.Tensor  ## Pre-computed GNN features for the pocket
    center: torch.Tensor  # [3] coordinates of the pocket center
    size: float = 15.0  # Binding pocket size in Angstroms
    pos: Optional[torch.Tensor] = None  # [N, 3] protein atom coordinates (needed for TankBind)
    atom_types: Optional[torch.Tensor] = None  # [N] protein atomic numbers
    atoms: Optional[Any] = None  # PyG Data object for graph inclusion during generation


class InverseTemperatureController:
    """
    Controller for inverse temperatures in multi-canonical ensemble.

    Implements the relationship between inverse temperatures (β) and
    binding affinity selectivity ratios (K_d ratios) as derived in
    Equations (16-18) of the paper.
    """

    def __init__(self, k_B_T: float = 1.0, delta_E: float = 5.0):
        """
        Initialize inverse temperature controller.

        Args:
            k_B_T: Boltzmann constant × temperature (default 1.0 in energy units)
            delta_E: Empirical binding energy difference (default 5.0 kcal/mol)
        """
        self.k_B_T = k_B_T
        self.delta_E = delta_E

    def compute_inverse_temperatures(
        self, 
        target_selectivity_ratio: float, 
        primary_beta: float = 1.0
    ) -> Tuple[float, float]:
        """Calculates β values required to hit the target ratio R."""
        # Log-ratio of affinities
        log_r = math.log(target_selectivity_ratio)
        beta_diff = (self.k_B_T * log_r) / self.delta_E
        
        beta_1 = primary_beta
        beta_2 = primary_beta - beta_diff
        
        logger.info(f"Calculated weights for {target_selectivity_ratio}x selectivity: β₁={beta_1:.3f}, β₂={beta_2:.3f}")
        return beta_1, beta_2

    def predict_selectivity_ratio(
        self,
        beta_1: float,
        beta_2: float
    ) -> float:
        """
        Predict expected selectivity ratio from inverse temperatures.

        Implements Equation (16):
        E[K_d2/K_d1] ≈ exp((β₁ - β₂) × ΔE / k_B T)

        Args:
            beta_1: Inverse temperature for target 1
            beta_2: Inverse temperature for target 2

        Returns:
            Expected selectivity ratio
        """
        # Equation (16)
        ratio = math.exp(((beta_1 - beta_2) * self.delta_E) / self.k_B_T)

        logger.info(f"Predicted selectivity ratio: {ratio:.2f}x")

        return ratio


class MultiCanonicalEnsemble:
    """
    Implements Equation (12) and provides guidance logic for Algorithm 3.
    """
    def __init__(self, beta_1: float, beta_2: float, k_B_T: float = 1.0):
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.k_B_T = k_B_T

    def compute_energy(self, e1: torch.Tensor, e2: torch.Tensor) -> torch.Tensor:
        # Theoretical E_total for analysis
        return self.beta_1 * e1 + self.beta_2 * e2

    def get_combined_score(self, eps_uncond, eps_1, eps_2, w_cfg):
        """
        Translates Eq. (12) into generative guidance for Diffusion.
        This is the score-function equivalent of the probability equation.
        """
        # Guidance for Target 1: (eps_1 - eps_uncond)
        # Guidance for Target 2: (eps_2 - eps_uncond)
        
        guidance = self.beta_1 * (eps_1 - eps_uncond) + \
                   self.beta_2 * (eps_2 - eps_uncond)
        
        return eps_uncond + w_cfg * guidance
    
class DualTargetSampler:
    """
    Generate dual-target inhibitors with controllable selectivity.

    Implements Algorithm 3 from the paper: Dual-Target Inhibitor Generation.
    """

    def __init__(
        self,
        model: nn.Module,
        diffusion_denoiser: nn.Module,
        diffusion_scheduler,
        inverse_temp_controller: InverseTemperatureController
    ):
        """
        Initialize dual-target sampler.

        Args:
            model: Base model
            diffusion_denoiser: Diffusion denoising module
            diffusion_scheduler: Diffusion scheduler
            inverse_temp_controller: Controller for inverse temperatures
        """
        self.model = model
        self.diffusion_denoiser = diffusion_denoiser
        self.diffusion_scheduler = diffusion_scheduler
        self.inverse_temp_controller = inverse_temp_controller

    @torch.no_grad()
    def sample(
        self,
        target_1: ProteinTarget,
        target_2: ProteinTarget,
        num_atoms: int,
        device: torch.device,
        target_selectivity_ratio: float = 10.0,
        guidance_scale: float = 3.0
    ) -> Dict[str, torch.Tensor]:
        """
        Generate dual-target inhibitor with specified selectivity.

        Implements Algorithm 3: Dual-Target Inhibitor Generation.

        Args:
            target_1: Primary protein target
            target_2: Secondary protein target
            num_atoms: Number of atoms to generate
            device: Device
            target_selectivity_ratio: Desired K_d2/K_d1 ratio
            primary_beta: Base inverse temperature

        Returns:
            Dictionary with generated molecule and selectivity info
        """
        logger.info(f"Generating dual-target inhibitor:")
        logger.info(f"  Primary target: {target_1.name}")
        logger.info(f"  Secondary target: {target_2.name}")
        logger.info(f"  Target selectivity: {target_selectivity_ratio}x favor {target_1.name}")

        # Step 1: Get the β weights from the controller
        beta_1, beta_2 = self.inverse_temp_controller.compute_inverse_temperatures(
            target_selectivity_ratio,
        )
        # Step 2: Initialize molecule as pure noise
        x_t = torch.randn(num_atoms, 3, device=device)

        # Step 3: Reverse Diffusion
        for t in reversed(range(self.diffusion_scheduler.num_timesteps)):
            t_batch = torch.full((num_atoms,), t, device=device, dtype=torch.long)

            # Algorithm 3, Step 6-8: Multi-pass noise prediction
            eps_uncond = self._get_conditioned_noise(x_t, t_batch, None, device)
            eps_1 = self._get_conditioned_noise(x_t, t_batch, target_1, device)
            eps_2 = self._get_conditioned_noise(x_t, t_batch, target_2, device)

            # Algorithm 3, Step 10: Unified guidance combining both targets
            # ε_dual = ε_uncond + w * [β₁(ε₁ - ε_uncond) + β₂(ε₂ - ε_uncond)]
            eps_combined = eps_uncond + guidance_scale * (
                beta_1 * (eps_1 - eps_uncond) + 
                beta_2 * (eps_2 - eps_uncond)
            )

            # Step 11-13: Update coordinates
            x_t = self._denoise_step(x_t, eps_combined, t)

        result = {
            'positions': x_t,
            'beta_1': beta_1,
            'beta_2': beta_2,
            'predicted_ratio': target_selectivity_ratio
        }

        # Predict actual selectivity ratio
        predicted_ratio = self.inverse_temp_controller.predict_selectivity_ratio(
            beta_1, beta_2
        )
        result['predicted_selectivity_ratio'] = predicted_ratio

        logger.info(f"Dual-target inhibitor generated successfully")
        logger.info(f"  β₁={beta_1:.4f}, β₂={beta_2:.4f}")
        logger.info(f"  Predicted selectivity: {predicted_ratio:.2f}x")

        return result
    
    def _denoise_step(self, x: torch.Tensor, eps: torch.Tensor, t: int) -> torch.Tensor:
        """Standard DDPM coordinate update."""
        a_t = self.diffusion_scheduler.alphas[t]
        a_bar_t = self.diffusion_scheduler.alpha_bars[t]
        b_t = self.diffusion_scheduler.betas[t]
        
        # Mean of p(x_{t-1} | x_t)
        mu = (1.0 / math.sqrt(a_t)) * (x - (b_t / math.sqrt(1.0 - a_bar_t)) * eps)
        
        if t > 0:
            return mu + torch.sqrt(b_t) * torch.randn_like(x)
        return mu

    def _get_conditioned_noise(
        self, 
        x_t: torch.Tensor, 
        t: torch.Tensor, 
        target: Optional[ProteinTarget],
        device: torch.device
    ) -> torch.Tensor:
        """
        Runs the GNN to get noise ε conditioned on a specific protein pocket.
        """
        # 1. Prepare PyG Data object
        num_atoms = x_t.size(0)
        data = Data(
            pos=x_t,
            ligand_pos=x_t,
            x=torch.zeros(num_atoms, 1, device=device) # Neutral atom features
        )

        if target is not None:
            # Inject the specific pocket features for this target
            data.protein_atom_feature = target.features.to(device)
            data.protein_pos = target.center.to(device).unsqueeze(0).expand(target.features.size(0), 3)

        # 2. Extract GNN node features
        out = self.model(data.to(device))
        node_feats = out.get('fused_features') or out.get('node_features')

        # 3. Predict noise using the diffusion head
        return self.diffusion_denoiser(node_feats, t, x_t)

class SelectivityAnalyzer:
    """
    Analyze selectivity of generated molecules.

    Provides tools for computing binding affinities, selectivity ratios,
    and validating theoretical predictions.
    """

    def __init__(self):
        """Initialize selectivity analyzer."""
        pass

    def compute_selectivity_ratio(
        self,
        binding_energy_1: float,
        binding_energy_2: float,
        k_B_T: float = 1.0
    ) -> float:
        """
        Compute selectivity ratio from binding energies.

        Implements Equation (14-15) from the paper:
        K_d = exp(ΔG_bind / k_B T)
        K_d2/K_d1 = exp((E₂ - E₁) / k_B T)

        Args:
            binding_energy_1: Binding energy to target 1 (kcal/mol)
            binding_energy_2: Binding energy to target 2 (kcal/mol)
            k_B_T: Boltzmann constant × temperature

        Returns:
            Selectivity ratio K_d2/K_d1
        """
        # Equation (15)
        ratio = math.exp((binding_energy_2 - binding_energy_1) / k_B_T)

        return ratio

    def validate_theoretical_prediction(
        self,
        measured_selectivity: float,
        predicted_selectivity: float,
        tolerance: float = 0.5
    ) -> bool:
        """
        Validate that measured selectivity matches theoretical prediction.

        Args:
            measured_selectivity: Measured K_d ratio
            predicted_selectivity: Predicted K_d ratio from theory
            tolerance: Tolerance factor (log scale)

        Returns:
            True if within tolerance
        """
        # Compare on log scale
        log_measured = math.log(measured_selectivity)
        log_predicted = math.log(predicted_selectivity)

        error = abs(log_measured - log_predicted)

        is_valid = error <= tolerance

        logger.info(f"Selectivity validation:")
        logger.info(f"  Measured: {measured_selectivity:.2f}x")
        logger.info(f"  Predicted: {predicted_selectivity:.2f}x")
        logger.info(f"  Log error: {error:.4f}")
        logger.info(f"  Valid: {is_valid}")

        return is_valid

    def compute_success_rate(
        self,
        measured_selectivities: List[float],
        target_selectivity: float,
        tolerance: float = 0.5
    ) -> float:
        """
        Compute success rate for achieving target selectivity.

        Args:
            measured_selectivities: List of measured selectivity ratios
            target_selectivity: Target selectivity ratio
            tolerance: Tolerance factor (log scale)

        Returns:
            Success rate (fraction in [0, 1])
        """
        num_successful = 0

        for measured in measured_selectivities:
            log_error = abs(math.log(measured) - math.log(target_selectivity))
            if log_error <= tolerance:
                num_successful += 1

        success_rate = num_successful / len(measured_selectivities)

        logger.info(f"Success rate: {success_rate*100:.1f}% "
                   f"({num_successful}/{len(measured_selectivities)})")

        return success_rate
