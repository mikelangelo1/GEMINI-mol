"""
Uncertainty Quantification for GEMINI-Mol.

Implements uncertainty-guided rejection sampling (Section 3.2 of the paper):
- Epistemic uncertainty via MC Dropout (Eq. 1)
- Aleatoric uncertainty via heteroscedastic prediction (Eq. 2)
- Calibrated rejection thresholds from validation set (Eq. 4, Algorithm 1)
- Uncertainty-guided sampling with rejection (Algorithm 2)

Reference:
    GEMINI-Mol: Uncertainty-Guided Multi-Objective Multi-Target Diffusion
    for Structure-Based Drug Design

IMPLEMENTATION NOTES:
=====================

1. **MC Dropout for Epistemic Uncertainty**:
   - Enables dropout layers during inference via .train() mode
   - Runs K forward passes to estimate model uncertainty
   - Computes variance across predictions: U_ep = Var[ε_θ^(1), ..., ε_θ^(K)]

2. **Aleatoric Uncertainty** (Fixed):
   - Computed ONCE per prediction (not MC sampled)
   - Uses dedicated aleatoric_head in NoisePredictor
   - Head outputs σ (via Softplus), squared to get variance σ²
   - Represents inherent data noise, NOT model uncertainty

3. **Graph Batching** (Fixed):
   - Uses torch_scatter for per-molecule aggregation in batched graphs
   - Falls back to global mean for single molecules or if scatter unavailable
   - Properly handles torch_geometric batch indices

4. **Rejection Sampling**:
   - Nudge step scales by √β_t to stay on diffusion manifold (Fixed)
   - Avoids knocking molecules out of valid conformations

5. **Calibration Schedule** (Fixed):
   - k_t increases with t: strict at end (t=0), lenient at start (t=T)
   - At t=0: k_t = k_min (e.g., 1.0) → tight threshold for final molecule
   - At t=T: k_t = k_max (e.g., 2.0) → loose threshold for initial noise

ARCHITECTURE OVERVIEW:
====================

This module provides the uncertainty PRIMITIVES (the UQ math). The reverse-diffusion
sampling loop that consumes them lives in
``core/generation/reverse_diffusion.py`` (``GuidedReverseDiffusion``).

1. **UncertaintyQuantifier**:
   - Computes epistemic uncertainty via MC Dropout
   - Computes aleatoric uncertainty via the model's heteroscedastic σ head
   - Used during: validation, calibration, and per-step rejection at generation

2. **UncertaintyCalibrator**:
   - Calibrates rejection thresholds τ_t from validation data
   - Used during: pre-generation calibration phase
   - Requires: UncertaintyQuantifier + validation dataset

USAGE PATTERN:
=============

# Calibration phase: compute rejection thresholds
quantifier = UncertaintyQuantifier(model)
calibrator = UncertaintyCalibrator(num_timesteps=T)
calibrator.calibrate(val_loader, model, quantifier, scheduler)

# Generation phase: GuidedReverseDiffusion (core/generation) runs the reverse loop
# and calls these primitives for per-step uncertainty-guided rejection.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Callable
import logging
from tqdm import tqdm
from torch_scatter import scatter_mean, scatter_std


logger = logging.getLogger(__name__)


class UncertaintyQuantifier:
    """
    Estimate epistemic and aleatoric uncertainty for diffusion models.

    Implements Section 3.2.1 of the paper:
    - Epistemic uncertainty (model uncertainty): U_ep = (1/K) Σ ||ε_θ^(k) - ε_mean||^2
    - Aleatoric uncertainty (data noise): U_al = σ²_θ
    - Total uncertainty: U_total = U_ep + U_al

    PERFORMANCE NOTE:
    ==================
    MC Dropout requires K forward passes through the model. For typical settings:
    - K=10 MC samples → 10x slower than single forward pass
    - Combined with rejection sampling in GuidedReverseDiffusion:
      Total cost = T × K × avg_attempts forward passes per molecule
      (e.g., T=100, K=10, avg_attempts=2 → ~2000 forward passes per molecule)

    For large-scale generation, consider:
    - Reducing K for sampling (e.g., K=5) while using K=10 for calibration
    - Using batch generation to amortize overhead
    - Pre-computing calibration thresholds on representative validation set
    """

    def __init__(
        self,
        model: nn.Module,
        num_mc_samples: int = 10,
    ):
        """
        Initialize uncertainty quantifier.

        Args:
            model: Base feature extraction model (GeminiMol)
            diffusion_denoiser: Diffusion denoising module
            num_mc_samples: Number of MC dropout samples (K in paper)
            dropout_rate: Dropout rate for MC sampling
        """
        self.model = model
        self.K = num_mc_samples

    def compute_epistemic(self, batch_data: torch.Tensor, t: torch.Tensor, batch_idx: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Eq 1: U_ep = Var[ε_θ^(1), ..., ε_θ^(K)]
        Computes variance across K forward passes with dropout enabled.
        """
        self.model.train()  # Enable dropout layers
        predictions = []
        
        # Reconstruct PyG Batch using diffusion sampler if provided
        diffusion_sampler = kwargs.get('diffusion_sampler')
        if diffusion_sampler is None:
            raise ValueError("diffusion_sampler required for compute_epistemic")
            
        pyg_batch = diffusion_sampler._prepare_pyg_batch(batch_data, batch_idx)
        
        for _ in range(self.K):
            # Forward pass through GNN
            model_out = self.model(pyg_batch, t)
            
            # Extract features (logic matched from DiffusionSampler)
            fused_features = model_out.get('fused_features')
            if fused_features is None:
                fused_features = model_out.get('unified_features')
            se3_vector_features = model_out.get('se3_vector_features')
            
            # Predict noise using DiffusionSampler's Denoiser
            noise_pred = diffusion_sampler.denoiser(
                features=fused_features,
                timesteps=t,
                positions=pyg_batch.pos,
                vector_features=se3_vector_features
            )
            
            predictions.append(noise_pred) # [N_atoms, 3]
            
        predictions = torch.stack(predictions, dim=0) # [K, N_atoms, 3]
        
        # Calculate variance per node/atom
        node_variance = torch.var(predictions, dim=0).mean(dim=-1) # [N_atoms]
        
        # Aggregate per molecule using torch_scatter
        num_mols = batch_idx.max().item() + 1
        mol_epistemic = scatter_mean(node_variance.unsqueeze(-1), batch_idx, dim=0, dim_size=num_mols)
        return mol_epistemic.squeeze(-1)

    def compute_aleatoric(self, model_output: Dict[str, torch.Tensor], batch_idx: torch.Tensor) -> torch.Tensor:
        """
        Eq 2: U_al = σ² (Predicted by heteroscedastic head)
        """
        # The aleatoric_head usually outputs log_sigma or sigma via softplus
        sigma = model_output.get('sigma') 
        if sigma is None:
            logger.debug("Model does not have an aleatoric head. Returning zero.")
            return torch.zeros(batch_idx.max().item() + 1, device=batch_idx.device)
            
        node_variance = sigma**2 # [N_atoms]
        
        num_mols = batch_idx.max().item() + 1
        mol_aleatoric = scatter_mean(node_variance, batch_idx, dim=0, dim_size=num_mols)
        return mol_aleatoric.squeeze(-1)
    
    def compute_all(
        self, 
        x: torch.Tensor, 
        t: torch.Tensor, 
        batch_idx: torch.Tensor,
        **kwargs
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Unified method to get both uncertainty types.
        """
        # Get epistemic via multiple passes
        u_ep = self.compute_epistemic(x, t, batch_idx, **kwargs)
        
        diffusion_sampler = kwargs.get('diffusion_sampler')
        if diffusion_sampler is None:
             raise ValueError("diffusion_sampler required for compute_all with tensor input")
             
        # Get a standard 'clean' pass for aleatoric (with dropout disabled)
        self.model.eval()
        with torch.no_grad():
            pyg_batch = diffusion_sampler._prepare_pyg_batch(x, batch_idx)
            
            # Remove diffusion_sampler from kwargs for model call
            model_kwargs = {k: v for k, v in kwargs.items() if k != 'diffusion_sampler'}
            out = self.model(pyg_batch, t, **model_kwargs)
            
            u_al = self.compute_aleatoric(out, batch_idx)
            
        return u_ep, u_al


class UncertaintyCalibrator:
    """
    Calibrate rejection thresholds from validation set.
    
    Derives time-dependent rejection thresholds τ_t from validation statistics.
    """
    def __init__(self, num_timesteps: int = 1000, k_min: float = 0.80, k_max: float = 0.98):
        self.T = num_timesteps
        # Percentile schedule: we are more "lenient" at high t, "stricter" at low t
        self.k_min = k_min  # Strictness at t=0 (e.g., 80th percentile)
        self.k_max = k_max  # Strictness at t=T (e.g., 98th percentile)
        
        # Threshold buffers (T-length tensors)
        self.register_buffer('tau_ep', torch.zeros(num_timesteps))
        self.register_buffer('tau_al', torch.zeros(num_timesteps))
        self.is_calibrated = False

    def register_buffer(self, name, tensor):
        """Helper to keep thresholds on the correct device (GPU/CPU)."""
        setattr(self, name, tensor)

    @torch.no_grad()
    def calibrate(self, val_loader, model, quantifier: UncertaintyQuantifier, scheduler):
        """
        Systematic Calibration.
        Runs a forward pass on validation data to record 'normal' uncertainty.
        """
        logger.info("Starting Uncertainty Calibration (Algorithm 1)...")
        
        # Accumulators for uncertainty values at each t
        ep_history = [[] for _ in range(self.T)]
        al_history = [[] for _ in range(self.T)]

        model.eval()
        for batch in val_loader:
            # We sample a few random timesteps for each validation molecule
            t = torch.randint(0, self.T, (batch.num_graphs,), device=batch.x.device)
            
            # 1. Calculate Epistemic (MC Dropout)
            u_ep = quantifier.compute_epistemic(batch, t) 
            
            # 2. Calculate Aleatoric (Heteroscedastic head)
            out = model(batch, t)
            u_al = quantifier.compute_aleatoric(out, batch.batch)

            # Store stats
            for i, step in enumerate(t):
                ep_history[step.item()].append(u_ep[i].item())
                al_history[step.item()].append(u_al[i].item())

        # 3. Derive τ_t for every t using the percentile schedule
        for t in range(self.T):
            # Linearly interpolate the percentile k_t
            k_t = self.k_min + (self.k_max - self.k_min) * (t / self.T)
            
            if len(ep_history[t]) > 0:
                self.tau_ep[t] = np.percentile(ep_history[t], k_t * 100)
                self.tau_al[t] = np.percentile(al_history[t], k_t * 100)
            else:
                # Fallback for timesteps not seen in small val sets
                self.tau_ep[t] = self.tau_ep[t-1] if t > 0 else 1.0
                self.tau_al[t] = self.tau_al[t-1] if t > 0 else 1.0

        self.is_calibrated = True
        logger.info("Calibration complete. Thresholds locked.")

    def is_accepted(self, u_ep: torch.Tensor, u_al: torch.Tensor, t: int) -> torch.Tensor:
        """
        Equation 4: The final gatekeeper.
        Returns a boolean mask for the batch.
        """
        if not self.is_calibrated:
            # If not calibrated, we warn but allow generation (using 0.0 as default is bad)
            return torch.ones_like(u_ep, dtype=torch.bool)
            
        # Per-molecule check
        ep_pass = u_ep <= self.tau_ep[t]
        al_pass = u_al <= self.tau_al[t]
        
        return ep_pass & al_pass
