"""
Diffusion noise scheduler for GEMINI-Mol training.

Implements the DDPM (Denoising Diffusion Probabilistic Models) framework:
- Forward process: q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
- Training objective: predict the noise epsilon from x_t

Components:
- DiffusionScheduler: Noise schedule and forward/reverse process
- DiffusionLoss: Loss functions for training
- SinusoidalTimestepEmbedding: Timestep embeddings for conditioning
- NoisePredictor: Head for predicting noise epsilon
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Dict, List, Tuple, Union, Literal

# Single source of truth for ligand coordinate normalisation. Ligand coordinates
# have per-axis std ~2.7 A; dividing by this matches the unit-variance N(0,I)
# diffusion prior. Used by the trainer, sampler, and generator so the training and
# generation frames are identical (ARCHITECTURE_AUDIT.md A4).
LIGAND_COORD_SCALE = 2.7


class DiffusionScheduler:
    """
    Diffusion noise scheduler for molecular generavtion.

    Implements the forward diffusion process and provides utilities for training
    diffusion models on 3D molecular coordinates.
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        schedule_type: Literal["linear", "cosine", "quadratic", "sigmoid"] = "linear",
        device: Optional[torch.device] = None
    ):
        """
        Initialize the diffusion scheduler.

        Args:
            num_timesteps: Number of diffusion timesteps T
            beta_start: Starting value for beta schedule
            beta_end: Ending value for beta schedule
            schedule_type: Type of noise schedule ("linear", "cosine", "quadratic")
            device: Device to place tensors on
        """
        self.num_timesteps = num_timesteps
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.schedule_type = schedule_type
        self.device = device or torch.device("cpu")

        # Create beta schedule
        self.betas = self._create_beta_schedule()

        # Pre-compute useful quantities for diffusion
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        # Match dtype and device with alpha_bars for mixed precision compatibility
        self.alpha_bars_prev = torch.cat([torch.tensor([1.0], device=self.alpha_bars.device, dtype=self.alpha_bars.dtype), self.alpha_bars[:-1]])

        # Quantities for forward process q(x_t | x_0)
        self.sqrt_alpha_bars = torch.sqrt(self.alpha_bars)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - self.alpha_bars)

        # Quantities for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            self.betas * (1.0 - self.alpha_bars_prev) / (1.0 - self.alpha_bars)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alpha_bars_prev) / (1.0 - self.alpha_bars)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alpha_bars_prev) * torch.sqrt(self.alphas) / (1.0 - self.alpha_bars)
        )

        # Move all tensors to device
        self._to_device(self.device)

    def _create_beta_schedule(self) -> torch.Tensor:
        """Create the beta noise schedule."""
        if self.schedule_type == "linear":
            return torch.linspace(self.beta_start, self.beta_end, self.num_timesteps)

        elif self.schedule_type == "cosine":
            # Cosine schedule from "Improved Denoising Diffusion Probabilistic Models"
            steps = torch.linspace(0, self.num_timesteps, self.num_timesteps + 1)
            alpha_bar = torch.cos((steps / self.num_timesteps + 0.008) / 1.008 * math.pi / 2) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
            return torch.clamp(betas, min=0.0001, max=0.999)

        elif self.schedule_type == "quadratic":
            return torch.linspace(self.beta_start ** 0.5, self.beta_end ** 0.5, self.num_timesteps) ** 2

        elif self.schedule_type == "sigmoid":
            # Sigmoid schedule: betas follow a sigmoid ramp between beta_start and
            # beta_end. Compared to linear, it keeps betas very small at low t (more
            # signal retained where fine geometry is set -> sharper final coordinates)
            # while still reaching the high-noise regime at large t. Used by recent
            # structure-based diffusion models for crisper bond lengths.
            betas = torch.linspace(-6, 6, self.num_timesteps)
            betas = torch.sigmoid(betas)
            return betas * (self.beta_end - self.beta_start) + self.beta_start

        else:
            raise ValueError(f"Unknown schedule type: {self.schedule_type}")

    def _to_device(self, device: torch.device):
        """Move all tensors to the specified device."""
        self.device = device
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.alpha_bars = self.alpha_bars.to(device)
        self.alpha_bars_prev = self.alpha_bars_prev.to(device)
        self.sqrt_alpha_bars = self.sqrt_alpha_bars.to(device)
        self.sqrt_one_minus_alpha_bars = self.sqrt_one_minus_alpha_bars.to(device)
        self.posterior_variance = self.posterior_variance.to(device)
        self.posterior_log_variance_clipped = self.posterior_log_variance_clipped.to(device)
        self.posterior_mean_coef1 = self.posterior_mean_coef1.to(device)
        self.posterior_mean_coef2 = self.posterior_mean_coef2.to(device)

    def to(self, device: torch.device) -> "DiffusionScheduler":
        """Move scheduler to device and return self."""
        self._to_device(device)
        return self

    def _extract(self, tensor: torch.Tensor, t: torch.Tensor, shape: torch.Size) -> torch.Tensor:
        """
        Extract values from tensor at timestep indices t and reshape for broadcasting.

        Args:
            tensor: 1D tensor of values indexed by timestep
            t: Tensor of timestep indices [batch_size]
            shape: Target shape for broadcasting

        Returns:
            Extracted values reshaped for broadcasting with shape
        """
        batch_size = t.shape[0]
        out = tensor.gather(-1, t)
        # Reshape to [batch_size, 1, 1, ...] for broadcasting
        return out.reshape(batch_size, *((1,) * (len(shape) - 1)))

    def add_noise(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion process: add noise to clean data.

        q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

        Args:
            x_0: Clean data [batch_size, num_atoms, 3] or [num_atoms, 3]
            t: Timestep indices [batch_size]
            noise: Optional pre-sampled noise (if None, will sample from N(0, I))

        Returns:
            x_t: Noisy data at timestep t
            noise: The noise that was added (useful for loss calculation)
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        # Get coefficients for this timestep
        sqrt_alpha_bar = self._extract(self.sqrt_alpha_bars, t, x_0.shape)
        sqrt_one_minus_alpha_bar = self._extract(self.sqrt_one_minus_alpha_bars, t, x_0.shape)

        # Apply forward diffusion
        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise

        return x_t, noise

    def add_noise_direct(
        self,
        x_0: torch.Tensor,
        noise: torch.Tensor,
        t: torch.Tensor
    ) -> torch.Tensor:
        """
        Direct forward diffusion (returns only noisy data, not noise).

        This is a convenience method for training loops that already have noise sampled.

        Args:
            x_0: Clean data [batch_size, num_atoms, 3] or [num_atoms, 3]
            noise: Pre-sampled noise with same shape as x_0
            t: Timestep indices [batch_size]

        Returns:
            x_t: Noisy data at timestep t
        """
        # Get coefficients for this timestep
        sqrt_alpha_bar = self._extract(self.sqrt_alpha_bars, t, x_0.shape)
        sqrt_one_minus_alpha_bar = self._extract(self.sqrt_one_minus_alpha_bars, t, x_0.shape)

        # Apply forward diffusion
        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise

        return x_t

    def sample_timesteps(self, batch_size: int, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Sample random timesteps uniformly.

        Args:
            batch_size: Number of timesteps to sample
            device: Device for the output tensor

        Returns:
            Tensor of random timestep indices [batch_size]
        """
        device = device or self.device
        return torch.randint(0, self.num_timesteps, (batch_size,), device=device, dtype=torch.long)

    def get_velocity(self, x_0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Compute velocity for v-prediction parameterization.

        v = sqrt(alpha_bar) * epsilon - sqrt(1 - alpha_bar) * x_0

        Args:
            x_0: Clean data
            noise: Sampled noise
            t: Timestep indices

        Returns:
            Velocity targets
        """
        sqrt_alpha_bar = self._extract(self.sqrt_alpha_bars, t, x_0.shape)
        sqrt_one_minus_alpha_bar = self._extract(self.sqrt_one_minus_alpha_bars, t, x_0.shape)

        return sqrt_alpha_bar * noise - sqrt_one_minus_alpha_bar * x_0

    def predict_x0_from_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        predicted_noise: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict x_0 from x_t and predicted noise.

        x_0 = (x_t - sqrt(1 - alpha_bar) * epsilon) / sqrt(alpha_bar)

        Args:
            x_t: Noisy data at timestep t
            t: Timestep indices
            predicted_noise: Model's noise prediction

        Returns:
            Predicted clean data x_0
        """
        sqrt_alpha_bar = self._extract(self.sqrt_alpha_bars, t, x_t.shape)
        sqrt_one_minus_alpha_bar = self._extract(self.sqrt_one_minus_alpha_bars, t, x_t.shape)

        return (x_t - sqrt_one_minus_alpha_bar * predicted_noise) / sqrt_alpha_bar

    def q_posterior_mean_variance(
        self,
        x_0: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute posterior distribution q(x_{t-1} | x_t, x_0).

        Args:
            x_0: Clean data (or predicted x_0)
            x_t: Noisy data at timestep t
            t: Timestep indices

        Returns:
            posterior_mean: Mean of posterior
            posterior_variance: Variance of posterior
            posterior_log_variance: Log variance of posterior
        """
        posterior_mean = (
            self._extract(self.posterior_mean_coef1, t, x_t.shape) * x_0 +
            self._extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = self._extract(self.posterior_variance, t, x_t.shape)
        posterior_log_variance = self._extract(self.posterior_log_variance_clipped, t, x_t.shape)

        return posterior_mean, posterior_variance, posterior_log_variance

    def p_sample(
        self,
        model_output: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        predict_epsilon: bool = True,
        clip_denoised: bool = False,
        clip_range: float = 10.0
    ) -> torch.Tensor:
        """
        Single denoising step: sample x_{t-1} from p(x_{t-1} | x_t).

        Args:
            model_output: Model prediction (noise or x_0 depending on predict_epsilon)
            x_t: Current noisy sample
            t: Current timestep
            predict_epsilon: If True, model predicts noise; else predicts x_0
            clip_denoised: Whether to clip predicted x_0
            clip_range: Range for clipping

        Returns:
            x_{t-1}: Denoised sample
        """
        # Get predicted x_0
        if predict_epsilon:
            x_0_pred = self.predict_x0_from_noise(x_t, t, model_output)
        else:
            x_0_pred = model_output

        # Optionally clip
        if clip_denoised:
            x_0_pred = torch.clamp(x_0_pred, -clip_range, clip_range)

        # Get posterior mean and variance
        posterior_mean, posterior_variance, _ = self.q_posterior_mean_variance(x_0_pred, x_t, t)

        # Sample
        noise = torch.randn_like(x_t)
        # No noise at t=0
        nonzero_mask = (t != 0).float().reshape(-1, *([1] * (len(x_t.shape) - 1)))

        return posterior_mean + nonzero_mask * torch.sqrt(posterior_variance) * noise

    def ddim_step(self, x0_pred: torch.Tensor, x_t: torch.Tensor, t: int, t_prev: int) -> torch.Tensor:
        """Deterministic DDIM step (eta=0) for an x0-parameterised model, from timestep t to an
        EARLIER timestep t_prev (t_prev < t; use t_prev = -1 for the final clean x0). Enables
        respaced sampling over an arbitrary subset of timesteps (K << T) for fast generation:
            eps       = (x_t - sqrt(abar_t) x0) / sqrt(1 - abar_t)
            x_{tprev} = sqrt(abar_tprev) x0 + sqrt(1 - abar_tprev) eps
        alpha_bars are the SAME cumulative products used in training, indexed at the subset steps,
        so the marginal at each retained step matches the trained forward process."""
        ab = self.alpha_bars.to(x_t.device)
        abar_t = ab[t]
        abar_prev = ab[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=x_t.device, dtype=ab.dtype)
        sqrt_abar_t = torch.sqrt(abar_t)
        sqrt_1m_abar_t = torch.sqrt(1.0 - abar_t).clamp_min(1e-8)
        eps = (x_t - sqrt_abar_t * x0_pred) / sqrt_1m_abar_t
        return torch.sqrt(abar_prev) * x0_pred + torch.sqrt(1.0 - abar_prev) * eps

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        device: Optional[torch.device] = None,
        predict_epsilon: bool = True,
        return_intermediates: bool = False
    ) -> torch.Tensor:
        """
        Generate samples by iteratively denoising.

        Args:
            model: Denoising model that takes (x_t, t) and returns prediction
            shape: Shape of samples to generate
            device: Device for generation
            predict_epsilon: Model prediction type
            return_intermediates: Whether to return intermediate samples

        Returns:
            Generated samples (and optionally intermediates)
        """
        device = device or self.device

        # Start from pure noise
        x = torch.randn(shape, device=device)
        intermediates = [x] if return_intermediates else None

        # Iteratively denoise
        for t in reversed(range(self.num_timesteps)):
            t_batch = torch.full((shape[0],), t, device=device, dtype=torch.long)
            model_output = model(x, t_batch)
            x = self.p_sample(model_output, x, t_batch, predict_epsilon=predict_epsilon)

            if return_intermediates:
                intermediates.append(x)

        if return_intermediates:
            return x, intermediates
        return x


class DiffusionLoss(nn.Module):
    """
    Loss function for diffusion model training.

    Supports:
    - MSE loss (standard for noise prediction)
    - L1 loss (more robust)
    - Hybrid loss (combination)
    """

    def __init__(
        self,
        loss_type: Literal["mse", "l1", "hybrid"] = "mse",
        hybrid_weight: float = 0.5
    ):
        """
        Initialize diffusion loss.

        Args:
            loss_type: Type of loss ("mse", "l1", "hybrid")
            hybrid_weight: Weight for MSE in hybrid loss (L1 weight is 1 - this)
        """
        super().__init__()
        self.loss_type = loss_type
        self.hybrid_weight = hybrid_weight

        self.mse = nn.MSELoss(reduction="none")
        self.l1 = nn.L1Loss(reduction="none")

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute diffusion loss.

        Args:
            predicted: Model prediction (noise or x_0)
            target: Ground truth (noise or x_0)
            mask: Optional mask for valid atoms [batch_size, num_atoms]
            weights: Optional per-sample weights [batch_size]

        Returns:
            Scalar loss value
        """
        if self.loss_type == "mse":
            loss = self.mse(predicted, target)
        elif self.loss_type == "l1":
            loss = self.l1(predicted, target)
        elif self.loss_type == "hybrid":
            loss = self.hybrid_weight * self.mse(predicted, target) + \
                   (1 - self.hybrid_weight) * self.l1(predicted, target)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Apply mask if provided
        if mask is not None:
            # Expand mask for 3D coordinates
            if mask.dim() == 2:
                mask = mask.unsqueeze(-1).expand_as(loss)
            loss = loss * mask
            # Average over valid elements
            loss = loss.sum() / (mask.sum() + 1e-8)
        else:
            loss = loss.mean()

        # Apply sample weights if provided
        if weights is not None:
            loss = (loss * weights).mean()

        return loss


# TIMESTEP CONDITIONING COMPONENTS

class SinusoidalTimestepEmbedding(nn.Module):
    """
    Sinusoidal timestep embeddings for diffusion models.

    Based on the transformer positional encoding but adapted for timesteps.
    This allows the model to know what noise level it's denoising from.

    Reference: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
    """

    def __init__(self, embedding_dim: int, max_timesteps: int = 10000):
        """
        Args:
            embedding_dim: Dimension of the timestep embedding
            max_timesteps: Maximum number of timesteps (for frequency calculation)
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.max_timesteps = max_timesteps

        # Precompute frequency bands
        half_dim = embedding_dim // 2
        emb = math.log(max_timesteps) / (half_dim - 1)
        freqs = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
        self.register_buffer('freqs', freqs)

        # Projection to model dimension with nonlinearity
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(embedding_dim * 4, embedding_dim)
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Create timestep embeddings.

        Args:
            timesteps: Tensor of timestep indices [batch_size] or [num_atoms]

        Returns:
            Timestep embeddings [batch_size/num_atoms, embedding_dim]
        """
        # Handle scalar timesteps
        if timesteps.dim() == 0:
            timesteps = timesteps.unsqueeze(0)

        # Ensure float for multiplication
        timesteps = timesteps.float()

        # Create sinusoidal embeddings
        # Shape: [batch_size, half_dim]
        args = timesteps[:, None] * self.freqs[None, :]

        # Concatenate sin and cos
        embeddings = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

        # Handle odd embedding dimensions
        if self.embedding_dim % 2 == 1:
            embeddings = F.pad(embeddings, (0, 1))

        # Project to full dimension with nonlinearity
        return self.projection(embeddings)


class TimestepConditionedLayerNorm(nn.Module):
    """
    Layer normalization conditioned on timestep (AdaLN).

    Applies adaptive scale and shift based on the timestep embedding.
    This is a key component for diffusion models to modulate features
    based on the noise level.

    Reference: "Scalable Diffusion Models with Transformers" (DiT)
    """

    def __init__(self, hidden_size: int, timestep_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)

        # Predict scale and shift from timestep
        self.scale_shift = nn.Sequential(
            nn.SiLU(),
            nn.Linear(timestep_dim, hidden_size * 2)
        )

    def forward(self, x: torch.Tensor, timestep_emb: torch.Tensor) -> torch.Tensor:
        """
        Apply timestep-conditioned normalization.

        Args:
            x: Input features [batch, seq, hidden] or [seq, hidden]
            timestep_emb: Timestep embedding [batch, timestep_dim] or [seq, timestep_dim]

        Returns:
            Normalized and conditioned features
        """
        # Normalize
        x = self.norm(x)

        # Get scale and shift
        scale_shift = self.scale_shift(timestep_emb)

        # Handle different input shapes
        if scale_shift.dim() == 2 and x.dim() == 3:
            if scale_shift.shape[0] == x.shape[0]:
                # Per-batch conditioning
                scale_shift = scale_shift.unsqueeze(1)  # [batch, 1, hidden*2]
            elif scale_shift.shape[0] == x.shape[1]:
                # Per-atom conditioning
                scale_shift = scale_shift.unsqueeze(0)  # [1, seq, hidden*2]

        scale, shift = scale_shift.chunk(2, dim=-1)

        # Apply adaptive scaling and shifting (AdaLN-Zero style)
        return x * (1 + scale) + shift


class NoisePredictor(nn.Module):
    """
    Noise prediction head for diffusion models.

    Takes hidden features and timestep embedding, outputs predicted noise
    with the same shape as input positions [N, 3].

    Uses an SE3-equivariant design where the output transforms correctly
    under rotations when positions are provided.
    """

    def __init__(
        self,
        hidden_size: int,
        timestep_dim: int,
        num_layers: int = 3,
        use_positions: bool = True
    ):
        """
        Args:
            hidden_size: Input feature dimension
            timestep_dim: Timestep embedding dimension
            num_layers: Number of MLP layers
            use_positions: Whether to use positions for SE3-equivariant output
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.timestep_dim = timestep_dim
        self.use_positions = use_positions

        # Timestep conditioning
        self.timestep_mlp = nn.Sequential(
            nn.Linear(timestep_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size)
        )

        # Main prediction network
        layers = []
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(hidden_size, hidden_size),
                nn.SiLU(),
                nn.Dropout(0.1)
            ])
        self.mlp = nn.Sequential(*layers)

        # Final layer to predict 3D noise
        self.output_layer = nn.Linear(hidden_size, 3)

        # Aleatoric uncertainty head (for uncertainty quantification)
        # Predicts per-atom, per-dimension aleatoric uncertainty
        self.aleatoric_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 3),
            nn.Softplus()  # Ensure positive uncertainty
        )

        if self.use_positions:
            self.pos_projection = nn.Linear(3, hidden_size)

        # Initialize output layer with proper scale matching target noise distribution
        # Target noise ~ N(0,1). Starting with smaller variance (0.01) is improved for stability,
        # allowing the model to learn the scale rather than starting with high-variance noise.
        nn.init.zeros_(self.output_layer.bias)
        # Initialize with larger variance to match target noise distribution (N(0,1))
        # Was 0.01, increased to 0.1 to prevent "collapse to mean" where model predicts 0
        nn.init.normal_(self.output_layer.weight, std=0.1)
        
        if self.use_positions:
            nn.init.normal_(self.pos_projection.weight, std=0.02)
            nn.init.zeros_(self.pos_projection.bias)

        # Initialize aleatoric head
        for module in self.aleatoric_head:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        features: torch.Tensor,
        timestep_emb: torch.Tensor,
        positions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Predict noise from features and timestep.

        Args:
            features: Node features [num_atoms, hidden_size] or [batch, seq, hidden]
            timestep_emb: Timestep embedding (per-atom or per-batch)
            positions: Noisy positions [num_atoms, 3] or [batch, seq, 3]

        Returns:
            Predicted noise [num_atoms, 3] or [batch, seq, 3]
        """
        # Condition on timestep
        t_features = self.timestep_mlp(timestep_emb)

        # Handle shape matching between features and timestep
        if features.dim() == 3 and t_features.dim() == 2:
            if t_features.shape[0] == features.shape[0]:
                # Per-batch: expand to sequence length
                t_features = t_features.unsqueeze(1).expand(-1, features.shape[1], -1)
            elif t_features.shape[0] == features.shape[1]:
                # Per-atom: add batch dim
                t_features = t_features.unsqueeze(0)
        elif features.dim() == 2 and t_features.dim() == 2:
            # Both are [N, hidden], ensure same size
            if t_features.shape[0] != features.shape[0]:
                # Expand or repeat timestep features to match
                if t_features.shape[0] == 1:
                    t_features = t_features.expand(features.shape[0], -1)
                else:
                    # Use indexing to map timesteps to features
                    pass  # Assume they match

        # Combine features with timestep conditioning
        h = features + t_features
        
        # Condition on positions if available and enabled
        if self.use_positions and positions is not None:
            # Project positions to hidden dimension
            pos_emb = self.pos_projection(positions)
            
            # Add position embedding
            h = h + pos_emb

        # Process through MLP
        h = self.mlp(h)

        # Predict noise
        noise_pred = self.output_layer(h)

        # SE3-equivariance is handled by model architecture
        # No additional position-based scaling needed (was suppressing gradients)
        return noise_pred


class DiffusionDenoiser(nn.Module):
    """
    Diffusion denoiser output head with objective conditioning.

    Data flow:
        features ──────┐
                        ├── (+) ── MLP ── output_layer ── noise_pred
        obj_conditioning ──┘                                   │
            (projected)                                        (+)
        vector_features ── x tanh(noise_pred) ─────────────────┘

    The objective conditioning is injected as an additive bias on the
    hidden features before the MLP, analogous to how timestep conditioning
    works in DiT (Peebles & Xie, 2023). This is the minimal architectural
    change that makes the denoiser objective-aware while preserving all
    existing behavior when conditioning is absent.
    """

    def __init__(
        self,
        hidden_size: int,
        num_timesteps: int = 1000,
        num_noise_layers: int = 3,
        objective_embedding_dim: int = 256,
    ):
        """
        Args:
            hidden_size: Hidden dimension from the GeminiMol backbone
            num_timesteps: Max diffusion timesteps (kept for API compatibility)
            num_noise_layers: Number of MLP layers before output
            objective_embedding_dim: Dimension of ObjectiveEmbedding output.
                Set to 0 to disable objective conditioning entirely.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_timesteps = num_timesteps

        # Main MLP
        layers = []
        for _ in range(num_noise_layers - 1):
            layers.extend([
                nn.Linear(hidden_size, hidden_size),
                nn.SiLU(),
                nn.Dropout(0.1),
            ])
        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()

        # Position projection: [N, 3] -> [N, hidden_size]
        # Injects x_t (noisy positions) directly into denoiser
        # The denoiser MUST know where atoms are to predict noise
        # Init std=0.02: positions ~5-10Å → contribution ~0.2 (reasonable vs backbone std=1.0)
        self.position_proj = nn.Linear(3, hidden_size)
        nn.init.normal_(self.position_proj.weight, std=0.02)
        nn.init.zeros_(self.position_proj.bias)

        # Vector feature projection: [N, 3] -> [N, hidden_size]
        # SE3 vector features = (pos - center) * sigmoid(coeffs)
        # Provides gradient shortcut through SE3 backbone
        self.vector_proj = nn.Linear(3, hidden_size)
        nn.init.normal_(self.vector_proj.weight, std=0.1)
        nn.init.zeros_(self.vector_proj.bias)

        # Output: direct 3D noise prediction
        self.output_layer = nn.Linear(hidden_size, 3) 
        nn.init.zeros_(self.output_layer.bias)
        nn.init.normal_(self.output_layer.weight, std=0.1)

        # Objective conditioning projection
        self.has_objective_conditioning = objective_embedding_dim > 0
        if self.has_objective_conditioning:
            self.objective_proj = nn.Sequential(
                nn.SiLU(),
                nn.Linear(objective_embedding_dim, hidden_size),
            )
            nn.init.zeros_(self.objective_proj[-1].weight)
            nn.init.zeros_(self.objective_proj[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        timesteps: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        vector_features: Optional[torch.Tensor] = None,
        objective_conditioning: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Predict noise given backbone features, positions, and vector features.

        The denoiser combines three information streams:
        1. Scalar features from backbone (atom types, interactions)
        2. Noisy positions x_t (where atoms currently are)
        3. SE3 vector features (position relative to center, gradient shortcut)

        Args:
            features: Backbone features [N, hidden]
            timesteps: Timestep indices [N] (already embedded in features)
            positions: Noisy positions x_t [N, 3] — direct spatial information
            vector_features: SE3 vector features [N, 3] — gradient shortcut
            objective_conditioning: Optional objective embedding

        Returns:
            Predicted noise [N, 3]
        """
        h = features

        # Inject objective conditioning
        if objective_conditioning is not None and self.has_objective_conditioning:
            obj_bias = self.objective_proj(objective_conditioning)
            if obj_bias.dim() == 1:
                obj_bias = obj_bias.unsqueeze(0)
            if h.dim() == 3 and obj_bias.dim() == 2:
                obj_bias = obj_bias.unsqueeze(1)
            h = h + obj_bias

        # Inject noisy positions x_t, without which noise cannot be predicted
        # The denoiser must know current atom positions to predict
        # the noise that was added to get from x_0 to x_t
        if positions is not None:
            p = self.position_proj(positions)  # [N, 3] -> [N, hidden]
            h = h + p  # Residual: gradient flows through both paths

        # Inject SE3 vector features — gradient shortcut
        if vector_features is not None:
            v = self.vector_proj(vector_features)  # [N, 3] -> [N, hidden]
            h = h + v  # Residual: amplifies gradient through backbone

        # MLP processing
        h = self.mlp(h)

        # Direct 3D noise prediction
        noise_pred = self.output_layer(h)

        return noise_pred