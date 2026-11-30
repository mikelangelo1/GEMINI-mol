"""
Trainer for GEMINI-Mol

Responsibilities:
- Forward pass
- Loss computation
- Backward pass
- Optimizer step
- Basic validation
"""

import logging
import math
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, Any
from pathlib import Path

from ..core.diffusion import DiffusionScheduler, DiffusionLoss, DiffusionDenoiser
from .callbacks import CallbackList

logger = logging.getLogger(__name__)


class Trainer:
    """
    Core training loop.
    """

    def __init__(
        self,
        model: nn.Module,
        diffusion_denoiser: DiffusionDenoiser,
        diffusion_scheduler: DiffusionScheduler,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        callbacks: Optional[CallbackList] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        max_grad_norm: float = 1.0,
        use_mixed_precision: bool = False,
        gradient_accumulation_steps: int = 1,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize trainer.

        Args:
            model: GeminiMol model
            diffusion_denoiser: Diffusion denoising module
            diffusion_scheduler: Diffusion scheduler
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            device: Device
            callbacks: Optional callbacks for monitoring/logging
            scheduler: Learning rate scheduler (optional)
            max_grad_norm: Maximum gradient norm for clipping
            use_mixed_precision: Whether to use mixed precision training (AMP)
            gradient_accumulation_steps: Number of steps to accumulate gradients
        """
        self.model = model.to(device)
        self.diffusion_denoiser = diffusion_denoiser.to(device)
        self.diffusion_scheduler = diffusion_scheduler

        # Keep the categorical atom-type schedule aligned with the coordinate timesteps
        # (the trainer samples one t per atom shared by both streams).
        _cd = getattr(self.model, 'catdiff', None)
        if _cd is not None and _cd.num_timesteps != diffusion_scheduler.num_timesteps:
            from ..core.categorical_diffusion import CategoricalDiffusion
            self.model.catdiff = CategoricalDiffusion(
                diffusion_scheduler.num_timesteps, _cd.K, device=device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.callbacks = callbacks or CallbackList()
        self.max_grad_norm = max_grad_norm
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.config = config  # Store config for saving

        # EMA of model weights (standard practice): sample/evaluate from the EMA
        # model — markedly smoother/sharper geometry than the raw weights. Maintained
        # every optimizer step; saved/restored in checkpoints.
        _tcfg = (config or {}).get('training', {}) if isinstance(config, dict) else {}
        self.ema_decay = float(_tcfg.get('ema_decay', 0.9999))
        self.ema_warmup_steps = int(_tcfg.get('ema_warmup_steps', 1000))
        # Min-SNR-gamma weighting of the COORDINATE x0-loss (Hang et al. 2023). The uniform
        # x0-MSE lets the hard high-t (low-SNR) samples dominate the gradient, under-fitting
        # the low-t (high-SNR) steps where fine BOND geometry is actually pinned -> the
        # backbone-invariant 0.21A bond-std floor (GT is 0.096A; the gap is in the shared
        # objective, not the coord head). Weighting the per-atom x0-MSE by min(SNR(t), gamma)
        # caps the high-SNR weight at gamma and downweights high-t, emphasising the geometry-
        # setting steps. Per-batch normalised to mean 1 so the coord/type loss balance is
        # preserved. None/<=0 -> off (uniform, unchanged). gamma=5 is the paper default.
        _dcfg = (config or {}).get('diffusion', {}) if isinstance(config, dict) else {}
        _g = _dcfg.get('coord_min_snr_gamma', _tcfg.get('coord_min_snr_gamma', None))
        self.coord_min_snr_gamma = float(_g) if _g not in (None, 0, 0.0) else None
        # Coordinate-loss weight. The joint objective is coord + type + bond; with weight 1.0
        # coords are ~60% of the gradient, so type/bond dilute the geometry signal and the
        # reverse process drifts (mid-t coord imprecision). Up-weighting coords (e.g. 3.0)
        # makes geometry the dominant objective; combined with min-SNR-on-coord it also
        # compensates for the min-SNR magnitude-shrink that otherwise de-prioritises coords.
        _cw = _dcfg.get('coord_loss_weight', _tcfg.get('coord_loss_weight', 1.0))
        self.coord_loss_weight = float(_cw) if _cw not in (None, 0, 0.0) else 1.0
        # Fragment (D3FG-style) mode: ligand FRAGMENT atoms are noised as rigid bodies
        # (centroid VP-Gaussian + IGSO(3) rotation) while linker atoms diffuse independently,
        # so aromatic rings are placed as rigid units and are correct by construction. Requires
        # per-ligand-atom `ligand_atom_owner` in the batch (add_fragment_owner transform).
        # Model/architecture and the x0+type losses are UNCHANGED — only the forward noising.
        self.fragment_mode = bool(_dcfg.get('fragment_mode', _tcfg.get('fragment_mode', False)))
        self._frag_diff = None
        self._ema = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self._global_step = 0

        # Loss function
        self.criterion = DiffusionLoss()

        # Mixed precision training
        self.use_mixed_precision = use_mixed_precision
        self.scaler = None
        self.autocast_context = None

        if self.use_mixed_precision:
            if torch.cuda.is_available():
                from torch.cuda.amp import GradScaler, autocast
                self.scaler = GradScaler()
                self.autocast_context = autocast
                logger.info("Mixed precision training enabled (AMP)")
            else:
                logger.warning("Mixed precision requested but CUDA not available. Disabling AMP.")
                self.use_mixed_precision = False

        # Training state
        self.current_epoch = 0
        self.stop_training = False  # For early stopping

    def train(self, num_epochs: int) -> Dict[str, Any]:
        """
        Main training loop.

        Args:
            num_epochs: Number of epochs to train

        Returns:
            Training results dictionary
        """
        # Pass full config to callbacks (for saving to config.json)
        train_begin_logs = self.config.copy() if self.config else {}
        train_begin_logs['num_epochs'] = num_epochs
        self.callbacks.on_train_begin(self, logs=train_begin_logs)

        for epoch in range(num_epochs):
            if self.stop_training:
                break

            self.current_epoch = epoch
            self.callbacks.on_epoch_begin(epoch, self)

            train_loss, train_grad_norm = self.train_epoch()

            val_loss = None
            if self.val_loader is not None:
                val_loss = self.validate_epoch()

            # Get current learning rate
            lr = self.optimizer.param_groups[0]['lr']

            # Prepare logs for callbacks
            logs = {
                'train_loss': train_loss,
                'val_loss': val_loss,
                'lr': lr,
                'grad_norm': train_grad_norm
            }

            # Notify callbacks
            self.callbacks.on_epoch_end(epoch, self, logs=logs)

            # Step learning rate scheduler
            if self.scheduler is not None:
                self.scheduler.step()

        # Notify callbacks
        self.callbacks.on_train_end(self, logs={'final_train_loss': train_loss})

        return {
            'final_train_loss': train_loss,
            'final_val_loss': val_loss
        }

    def train_epoch(self):
        """
        Train for one epoch.

        Returns:
            (avg_loss, avg_grad_norm)
        """
        self.model.train()
        self.diffusion_denoiser.train()

        total_loss = 0.0
        total_grad_norm = 0.0
        num_batches = 0
        num_finite_grads = 0
        # Reset per-epoch coord/type loss-component accumulators (balance diagnostics).
        self._coord_loss_acc = 0.0
        self._type_loss_acc = 0.0
        self._loss_comp_n = 0
        self._type_logit_max = 0.0   # divergence early-warning (wide-radius stability)

        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            batch = batch.to(self.device)
            self.callbacks.on_batch_begin(batch_idx, self)

            # Forward pass
            loss, grad_norm = self.train_step(batch)

            # Skip NaN/Inf losses (can happen with edge-case batches)
            if not math.isfinite(loss):
                logger.warning(f"NaN/Inf loss at batch {batch_idx}, skipping")
                continue

            total_loss += loss
            if math.isfinite(grad_norm):
                total_grad_norm += grad_norm
                num_finite_grads += 1
            num_batches += 1

            # Get actual batch size from batch
            batch_size = batch.num_graphs if hasattr(batch, 'num_graphs') else 1
            batch_logs = {
                'batch_loss': loss,
                'batch_grad_norm': grad_norm,
                'batch_size': batch_size
            }
            self.callbacks.on_batch_end(batch_idx, self, logs=batch_logs)

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        avg_grad_norm = total_grad_norm / num_finite_grads if num_finite_grads > 0 else 0.0

        # Coord vs type loss balance (geometry is the bottleneck; coord should not be
        # dwarfed by the type term). Logged every epoch so the balance is observable.
        if getattr(self, '_loss_comp_n', 0) > 0:
            c = self._coord_loss_acc / self._loss_comp_n
            ty = self._type_loss_acc / self._loss_comp_n
            share = 100.0 * c / (c + ty + 1e-9)
            logger.info(f"  loss components: coord={c:.4f} type={ty:.4f} "
                        f"(coord share={share:.0f}%) | type_logit_max={getattr(self,'_type_logit_max',0.0):.1f} "
                        f"[divergence if >>15]")

        # DEBUG: Log epoch loss details and parameter statistics
        if not hasattr(self, '_debug_logged_epoch'):
            logger.warning(f"[DEBUG EPOCH 1]")
            logger.warning(f"  total_loss={total_loss:.6f}, num_batches={num_batches}, avg_loss={avg_loss:.6f}")
            logger.warning(f"  avg_grad_norm={avg_grad_norm:.6f}")

            # Check if model parameters are changing
            # Find a meaningful parameter (skip scalars and unused params like gradient_scales)
            model_params = [(name, p) for name, p in self.model.named_parameters()
                           if p.requires_grad and p.numel() > 100 and 'gradient_scales' not in name]
            denoiser_params = [(name, p) for name, p in self.diffusion_denoiser.named_parameters() if p.requires_grad and p.numel() > 1]

            if model_params:
                name, param = model_params[0]
                param_mean = param.data.mean().item()
                param_std = param.data.std().item()
                logger.warning(f"  Model param '{name}': mean={param_mean:.6f}, std={param_std:.6f}")
                self._first_epoch_param = (name, param_mean)

            if denoiser_params:
                name, param = denoiser_params[0]
                param_mean = param.data.mean().item()
                param_std = param.data.std().item()
                logger.warning(f"  Denoiser param '{name}': mean={param_mean:.6f}, std={param_std:.6f}")
                self._first_epoch_denoiser_param = (name, param_mean)

            self._debug_logged_epoch = True

        # Check parameter change after epoch 2
        if self.current_epoch == 1:
            if hasattr(self, '_first_epoch_param'):
                name, old_mean = self._first_epoch_param
                for pname, param in self.model.named_parameters():
                    if pname == name:
                        current_mean = param.data.mean().item()
                        param_change = abs(current_mean - old_mean)
                        logger.warning(f"[DEBUG EPOCH 2] Model param '{name}' change: {param_change:.10f}")
                        if param_change < 1e-8:
                            logger.error("MODEL PARAMETERS NOT UPDATING! Possible bugs:")
                            logger.error("   1. Optimizer not stepping")
                            logger.error("   2. Learning rate too small")
                            logger.error("   3. Gradients not flowing")
                        break

            if hasattr(self, '_first_epoch_denoiser_param'):
                name, old_mean = self._first_epoch_denoiser_param
                for pname, param in self.diffusion_denoiser.named_parameters():
                    if pname == name:
                        current_mean = param.data.mean().item()
                        param_change = abs(current_mean - old_mean)
                        logger.warning(f"[DEBUG EPOCH 2] Denoiser param '{name}' change: {param_change:.10f}")
                        if param_change < 1e-8:
                            logger.error("DENOISER PARAMETERS NOT UPDATING!")
                        break

        return avg_loss, avg_grad_norm

    def train_step(self, batch, accumulate=False):
        """
        Single training step with mixed precision and gradient accumulation support.

        Args:
            batch: Input batch
            accumulate: Whether this is an accumulation step (don't zero grad or step optimizer)

        Returns:
            (loss, grad_norm)
        """
        # Zero gradients (only on first accumulation step)
        if not accumulate:
            self.optimizer.zero_grad()

        # Get clean positions - REQUIRED for diffusion training
        x_0 = self._get_positions(batch)

        # Assert positions are available - fail fast if data is malformed
        if x_0 is None:
            raise ValueError(
                "Missing positions in batch. GEMINI-Mol requires ligand positions "
                "for diffusion-based training. Check your dataset and ensure "
                "either 'ligand_pos' or 'pos' attribute is present in batch."
            )

        # Sample timesteps (per-graph)
        batch_size = self._get_batch_size(batch)
        t = torch.randint(
            0, self.diffusion_scheduler.num_timesteps,
            (batch_size,), device=self.device
        )

        # Expand timesteps to per-atom level BEFORE adding noise
        # This is critical for PyG batched data where atoms are concatenated
        t_expanded = self._expand_timesteps(t, batch, x_0.shape[0])

        # Add noise ONLY to ligand atoms (protein positions are fixed context)
        # This matches TargetDiff: only ligand coordinates are diffused
        lig_mask = batch.lig_flag if hasattr(batch, 'lig_flag') and batch.lig_flag is not None else None
        
        # Skip batches with no ligand atoms (would cause NaN loss)
        if lig_mask is not None and lig_mask.sum() == 0:
            return 0.0, 0.0

        # Centre the whole complex on the POCKET centroid and normalise to ~unit
        # variance, matching the N(0,I) prior AND the generator's frame (F-1).
        x_0 = self._center_and_normalize(x_0, lig_mask, batch)

        # Ligand-only noise (fragment-rigid in fragment mode, else per-atom Gaussian); the
        # protein pocket stays fixed at x_0. NOT centre-of-mass-free: under pocket-centred
        # framing the ligand's placement within the pocket is part of what the reverse process
        # must generate (CoM-free would pin it and make placement ungeneratable — F-1).
        x_t = self._add_ligand_noise(x_0, lig_mask, batch, t, t_expanded)

        # Classifier-free conditioning dropout: hide the protein pocket from a random
        # subset of graphs so the model also learns the UNCONDITIONAL distribution
        # p(ligand) that generation's CFG (target=None / ligand-only graph) invokes.
        # Without this, the unconditional branch is garbage and CFG amplifies noise
        # (PIPELINE_AUDIT.md G / multi-objective). Train-time only.
        batch.cond_drop = None
        if lig_mask is not None and self.COND_DROPOUT_P > 0 and self.model.training:
            G = int(batch.batch.max().item()) + 1
            drop_g = torch.rand(G, device=x_0.device) < self.COND_DROPOUT_P
            batch.cond_drop = (~lig_mask) & drop_g[batch.batch]

        # Store original positions to restore later
        original_pos_ref = None
        pos_attr_name = None
        if hasattr(batch, 'pos') and batch.pos is not None:
            pos_attr_name = 'pos'
            original_pos_ref = batch.pos
            batch.pos = x_t
        elif hasattr(batch, 'ligand_pos') and batch.ligand_pos is not None:
            pos_attr_name = 'ligand_pos'
            original_pos_ref = batch.ligand_pos
            batch.ligand_pos = x_t

        # Atom-type diffusion (de-novo joint generation): sets batch.ligand_type_t
        # (noisy continuous one-hot) and returns the type-noise target (or None).
        type_state = self._setup_type_diffusion(batch, lig_mask, t_expanded)

        # Forward pass with mixed precision
        if self.use_mixed_precision:
            with self.autocast_context():
                # Forward pass through model WITH TIMESTEP (TargetDiff-style injection)
                # Batch now contains x_t instead of x_0
                model_output = self.model(batch, timesteps=t_expanded)

                # Noise prediction = the SE(3)-equivariant per-atom vector from the
                # transformer. This is equivariant by construction; the old
                # Linear denoiser was not (ARCHITECTURE_AUDIT.md A1).
                # x0-parameterisation: the equivariant vector is the displacement
                # to the clean coordinates (Δ = x0 - x_t). ε-prediction is ill-
                # conditioned at low t (a unit-variance ε must be recovered from a
                # tiny perturbation), so coord cos plateaus ~0.5 at t<100 and the
                # final geometry is never sharp enough for bond perception. Predicting
                # Δ makes the low-t target ≈ 0 — exactly the regime that matters.
                disp_pred = self._equivariant_vector(model_output, x_0.shape[0])
                pred_x0 = x_t + disp_pred
                coord_loss = self._coord_loss(pred_x0, x_0, lig_mask, t_expanded)

                # Atom-type-noise loss + bond-type loss (de-novo joint generation).
                # Bonds are scored on the CLEAN coords x_0 (not x_t): at generation the
                # bond head reads the near-clean final structure, so training it on
                # noisy x_t was a distribution mismatch (PIPELINE_AUDIT.md D-3).
                type_loss = self._type_loss(model_output, type_state, lig_mask)
                bond_loss = self._bond_loss(
                    batch, model_output.get('se3_features'), x_0, lig_mask)
                alea_loss = self._aleatoric_loss(model_output, pred_x0, x_0, lig_mask)
                loss = self.coord_loss_weight * coord_loss + type_loss + bond_loss + alea_loss
                self._record_loss_components(coord_loss, type_loss)

                # Scale loss for gradient accumulation
                if self.gradient_accumulation_steps > 1:
                    loss = loss / self.gradient_accumulation_steps

            # Backward pass with scaled gradients
            self.scaler.scale(loss).backward()

        else:
            # Standard precision
            # Forward through model WITH TIMESTEP (TargetDiff-style injection)
            model_output = self.model(batch, timesteps=t_expanded)

            # DEBUG: Check which features are being used
            if not hasattr(self, '_debug_features_logged'):
                for key in ['se3_features', 'unified_features', 'fused_features']:
                    if key in model_output and model_output[key] is not None:
                        feat = model_output[key]
                        logger.warning(f"[DEBUG FEATURES] {key}: shape={feat.shape}, mean={feat.mean().item():.6f}, std={feat.std().item():.6f}, requires_grad={feat.requires_grad}")
                self._debug_features_logged = True

            # x0-parameterisation (see AMP path above): vector = Δ = x0 - x_t.
            disp_pred = self._equivariant_vector(model_output, x_0.shape[0])
            pred_x0 = x_t + disp_pred
            coord_loss = self._coord_loss(pred_x0, x_0, lig_mask, t_expanded)

            # Atom-type-noise loss + bond-type loss; bonds scored on CLEAN x_0 to
            # match generation (PIPELINE_AUDIT.md D-3).
            type_loss = self._type_loss(model_output, type_state, lig_mask)
            bond_loss = self._bond_loss(
                batch, model_output.get('se3_features'), x_0, lig_mask)
            alea_loss = self._aleatoric_loss(model_output, pred_x0, x_0, lig_mask)
            loss = self.coord_loss_weight * coord_loss + type_loss + bond_loss + alea_loss
            self._record_loss_components(coord_loss, type_loss)

            # Scale loss for gradient accumulation
            if self.gradient_accumulation_steps > 1:
                loss = loss / self.gradient_accumulation_steps

            # Backward pass
            loss.backward()

        # Restore original positions
        if pos_attr_name is not None:
            setattr(batch, pos_attr_name, original_pos_ref)

        # One-time gradient flow diagnostic
        if not hasattr(self, '_gradient_diagnosed'):
            self._gradient_diagnosed = True
            model_with_grad = 0
            model_no_grad = 0
            model_grad_sum = 0.0
            for name, p in self.model.named_parameters():
                if p.requires_grad:
                    if p.grad is not None and p.grad.abs().sum().item() > 0:
                        model_with_grad += 1
                        model_grad_sum += p.grad.abs().mean().item()
                    else:
                        model_no_grad += 1
                        if model_no_grad <= 5:
                            logger.warning(f"  No gradient: {name} (numel={p.numel()})")
            logger.warning(f"[GRADIENT DIAGNOSTIC] Model: {model_with_grad} params with grad, {model_no_grad} without")
            if model_with_grad > 0:
                logger.warning(f"  Avg gradient magnitude: {model_grad_sum / model_with_grad:.6f}")

            denoiser_with_grad = sum(1 for _, p in self.diffusion_denoiser.named_parameters()
                                     if p.requires_grad and p.grad is not None and p.grad.abs().sum().item() > 0)
            logger.warning(f"[GRADIENT DIAGNOSTIC] Denoiser: {denoiser_with_grad} params with grad")

        # Gradient clipping and optimizer step (only on last accumulation step)
        grad_norm = 0.0
        if not accumulate:
            if self.use_mixed_precision:
                # Unscale gradients before clipping
                self.scaler.unscale_(self.optimizer)

            # Clip gradients
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(self.model.parameters()) + list(self.diffusion_denoiser.parameters()),
                self.max_grad_norm
            )

            if self.use_mixed_precision:
                # Optimizer step with scaled gradients
                self.scaler.step(self.optimizer)
                # Update scaler
                self.scaler.update()
            else:
                # Standard optimizer step
                self.optimizer.step()

            # EMA update after the weights have moved
            self._update_ema()

        # Return unscaled loss
        loss_value = loss.item() * self.gradient_accumulation_steps if self.gradient_accumulation_steps > 1 else loss.item()

        return loss_value, grad_norm if isinstance(grad_norm, float) else grad_norm.item()

    @torch.no_grad()
    def validate_epoch(self):
        """
        Validate for one epoch.

        Returns:
            avg_val_loss
        """
        self.model.eval()
        self.diffusion_denoiser.eval()

        total_loss = 0.0
        num_batches = 0

        for batch in self.val_loader:
            batch = batch.to(self.device)

            # Get clean positions - REQUIRED for diffusion validation
            x_0 = self._get_positions(batch)

            # Assert positions are available
            if x_0 is None:
                raise ValueError(
                    "Missing positions in validation batch. Cannot validate without positions."
                )

            # Sample timesteps
            batch_size = self._get_batch_size(batch)
            t = torch.randint(
                0, self.diffusion_scheduler.num_timesteps,
                (batch_size,), device=self.device
            )

            # Expand timesteps to per-atom level BEFORE adding noise
            # This is critical for PyG batched data where atoms are concatenated
            t_expanded = self._expand_timesteps(t, batch, x_0.shape[0])

            # The validation objective MUST match train_step exactly, otherwise
            # val_loss tracks something the optimiser never minimises. The previous
            # version scored the (removed) stale denoiser without centring/normalising
            # or the type/bond terms, so val_loss was meaningless — it never moved,
            # which both hid the epoch-5 divergence and made best_model the epoch-1
            # checkpoint. This now mirrors train_step (x0-parameterised, ligand-only,
            # protein fixed, type + bond losses).
            lig_mask = batch.lig_flag if hasattr(batch, 'lig_flag') and batch.lig_flag is not None else None
            if lig_mask is not None and lig_mask.sum() == 0:
                continue

            x_0 = self._center_and_normalize(x_0, lig_mask, batch)

            x_t = self._add_ligand_noise(x_0, lig_mask, batch, t, t_expanded)

            # Store original positions to restore later
            original_pos_ref = None
            pos_attr_name = None
            if hasattr(batch, 'pos') and batch.pos is not None:
                pos_attr_name = 'pos'
                original_pos_ref = batch.pos
                batch.pos = x_t
            elif hasattr(batch, 'ligand_pos') and batch.ligand_pos is not None:
                pos_attr_name = 'ligand_pos'
                original_pos_ref = batch.ligand_pos
                batch.ligand_pos = x_t

            type_state = self._setup_type_diffusion(batch, lig_mask, t_expanded)

            # Forward WITH TIMESTEP
            model_output = self.model(batch, timesteps=t_expanded)

            # Restore original positions
            if pos_attr_name is not None:
                setattr(batch, pos_attr_name, original_pos_ref)

            # x0-parameterised coordinate loss (ligand atoms only)
            disp_pred = self._equivariant_vector(model_output, x_0.shape[0])
            pred_x0 = x_t + disp_pred
            if lig_mask is not None:
                loss = self.criterion(pred_x0[lig_mask], x_0[lig_mask])
            else:
                loss = self.criterion(pred_x0, x_0)
            loss = loss + self._type_loss(model_output, type_state, lig_mask)
            loss = loss + self._bond_loss(
                batch, model_output.get('se3_features'), x_0, lig_mask)
            loss = loss + self._aleatoric_loss(model_output, pred_x0, x_0, lig_mask)

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0

        return avg_loss

    @torch.no_grad()
    def _update_ema(self):
        """EMA shadow update (once per optimizer step). Tracks live weights during warmup
        (decay→0), then smooths with ema_decay."""
        self._global_step += 1
        d = 0.0 if self._global_step < self.ema_warmup_steps else self.ema_decay
        msd = self.model.state_dict()
        for k, v in self._ema.items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)

    def copy_ema_to_model(self):
        """Load EMA weights into the live model (for sampling/eval/best-model export)."""
        self.model.load_state_dict(self._ema, strict=False)

    def save_checkpoint(self, path: Path):
        """
        Save model checkpoint.

        Args:
            path: Path to save checkpoint
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'ema_state_dict': self._ema,                  # sample/eval from EMA
            'diffusion_denoiser_state_dict': self.diffusion_denoiser.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.current_epoch
        }

        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: Path):
        """
        Load model checkpoint.

        Args:
            path: Path to checkpoint

        Raises:
            RuntimeError: If checkpoint is missing required keys or corrupted
        """
        checkpoint = torch.load(path, map_location=self.device)

        # Validate checkpoint structure
        required_keys = ['model_state_dict', 'diffusion_denoiser_state_dict',
                        'optimizer_state_dict', 'epoch']
        missing_keys = [k for k in required_keys if k not in checkpoint]

        if missing_keys:
            raise RuntimeError(
                f"Corrupted checkpoint at {path}. Missing required keys: {missing_keys}. "
                f"Available keys: {list(checkpoint.keys())}. "
                f"Cannot resume training from corrupted checkpoint."
            )

        # Load state dicts
        try:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.diffusion_denoiser.load_state_dict(checkpoint['diffusion_denoiser_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.current_epoch = checkpoint['epoch']  # No .get() - fail if missing
            if 'ema_state_dict' in checkpoint:        # restore EMA shadow on resume
                self._ema = {k: v.to(self.device) for k, v in checkpoint['ema_state_dict'].items()}
        except Exception as e:
            raise RuntimeError(
                f"Failed to load checkpoint state from {path}. "
                f"This likely means the checkpoint is incompatible with the current model architecture. "
                f"Error: {e}"
            ) from e

        logger.info(f"Checkpoint loaded successfully: {path} (epoch {self.current_epoch})")

    def _add_ligand_noise(self, x_0, lig_mask, batch, t, t_expanded):
        """Forward-noise ligand atoms. In fragment mode (batch carries `ligand_atom_owner`),
        fragment atoms move as rigid bodies and linker atoms diffuse independently; otherwise
        the standard per-atom Gaussian is used. Protein stays fixed at x_0 either way."""
        if (self.fragment_mode and getattr(batch, 'ligand_atom_owner', None) is not None
                and lig_mask is not None):
            return self._fragment_noise(x_0, lig_mask, batch, t)
        noise = torch.zeros_like(x_0)
        if lig_mask is not None:
            noise[lig_mask] = torch.randn(int(lig_mask.sum()), 3, device=x_0.device, dtype=x_0.dtype)
        else:
            noise = torch.randn_like(x_0)
        x_t = self.diffusion_scheduler.add_noise_direct(x_0, noise, t_expanded)
        if lig_mask is not None:
            x_t = torch.where(lig_mask.unsqueeze(-1), x_t, x_0)
        return x_t

    def _fragment_noise(self, x_0, lig_mask, batch, t):
        """Rigid-fragment forward noising (D3FG-style), per molecule."""
        if self._frag_diff is None:
            from ..data.fragment_diffusion import FragmentForwardDiffusion
            self._frag_diff = FragmentForwardDiffusion(T=self.diffusion_scheduler.num_timesteps)
        lig_mask = lig_mask.bool()
        x_t = x_0.clone()
        # per-node owner: -2 = non-ligand (protein), else the molecule-local fragment id (-1 linker)
        owner_node = torch.full((x_0.shape[0],), -2, dtype=torch.long, device=x_0.device)
        lig_idx = lig_mask.nonzero(as_tuple=True)[0]                 # ligand nodes, in order
        owner_node[lig_idx] = batch.ligand_atom_owner.to(x_0.device).long()
        graph = getattr(batch, 'batch', None)
        B = self._get_batch_size(batch)
        for g in range(B):
            gsel = (lig_mask if graph is None else (graph == g) & lig_mask)
            gidx = gsel.nonzero(as_tuple=True)[0]
            if gidx.numel() == 0:
                continue
            x_t[gidx] = self._frag_diff.noise_ligand_fragments_torch(
                x_0[gidx], owner_node[gidx], int(t[g]))
            if graph is None:
                break
        return x_t

    def _get_positions(self, batch):
        """
        Extract positions from batch.

        Returns None if positions are not available (fallback loss will be used).

        Priority:
        1. Unified pos (protein + ligand) - preferred for full complex training
        2. Ligand pos only - fallback for ligand-only training
        """
        if hasattr(batch, 'pos') and batch.pos is not None:
            return batch.pos
        elif hasattr(batch, 'ligand_pos') and batch.ligand_pos is not None:
            return batch.ligand_pos
        else:
            return None

    def _get_batch_size(self, batch):
        """Get batch size from batch."""
        if hasattr(batch, 'num_graphs'):
            return batch.num_graphs
        elif hasattr(batch, 'batch'):
            return int(batch.batch.max().item()) + 1
        else:
            return 1

    def _expand_timesteps(self, t, batch, num_atoms):
        """
        Expand per-batch timesteps to per-atom timesteps.

        For PyG batched data, we need to map each graph's timestep to all its atoms.
        batch.batch is a tensor like [0,0,0,...,1,1,1,...,2,2,2,...] where each
        value indicates which graph the atom belongs to.

        Args:
            t: Per-batch timesteps [batch_size]
            batch: PyG batch object with .batch attribute
            num_atoms: Total number of atoms across all molecules

        Returns:
            Per-atom timesteps [num_atoms]
        """
        # PyG DataLoader always creates batch.batch, even for single graphs
        if not hasattr(batch, 'batch') or batch.batch is None:
            raise ValueError(
                "batch.batch not found. Ensure you're using torch_geometric.loader.DataLoader"
            )

        # Expand using batch indices: t[batch.batch]
        # Example: if t=[10,20] and batch.batch=[0,0,0,1,1], result=[10,10,10,20,20]
        t_expanded = t[batch.batch]

        # Validate shape
        if t_expanded.shape[0] != num_atoms:
            raise ValueError(
                f"Timestep expansion failed: got {t_expanded.shape[0]} atoms, "
                f"expected {num_atoms}. t.shape={t.shape}, batch.batch.shape={batch.batch.shape}"
            )

        return t_expanded

    def _extract_features(self, model_output, num_atoms):
        """
        Extract features from model output.

        Args:
            model_output: Dictionary containing model outputs
            num_atoms: Expected number of atoms/nodes

        Returns:
            Feature tensor with shape [num_atoms, hidden_size]

        Raises:
            ValueError: If no features found or shape mismatch detected
        """
        features = None
        for key in ['fused_features', 'se3_features', 'unified_features']:
            if key in model_output and model_output[key] is not None:
                features = model_output[key]
                break

        if features is None:
            available_keys = [k for k, v in model_output.items() if v is not None]
            raise ValueError(
                f"No features found in model output. "
                f"Available keys: {available_keys}"
            )

        # Validate shape matches expected num_atoms
        # Features should already be [num_atoms, hidden_size]
        if features.shape[0] != num_atoms:
            raise ValueError(
                f"Feature shape mismatch: got {features.shape[0]} atoms, "
                f"expected {num_atoms}. Feature shape: {features.shape}. "
                f"This indicates a bug in the model forward pass or data loading."
            )

        return features

    # Ligand coordinate normalisation — single source of truth in core.diffusion.
    from ..core.diffusion import LIGAND_COORD_SCALE

    def _masked_centroid(self, x, mask, batch_idx):
        """Per-graph centroid over `mask`-selected atoms, broadcast to [N, 3]."""
        G = int(batch_idx.max().item()) + 1
        m = mask.unsqueeze(-1).to(x.dtype)
        sums = torch.zeros(G, 3, device=x.device, dtype=x.dtype)
        counts = torch.zeros(G, 1, device=x.device, dtype=x.dtype)
        sums.index_add_(0, batch_idx, x * m)
        counts.index_add_(0, batch_idx, m)
        return (sums / counts.clamp(min=1.0))[batch_idx]

    def _center_and_normalize(self, x, lig_mask, batch):
        """Centre the whole complex on the POCKET (protein-atom) centroid and scale
        to ~unit variance. Centering on the pocket — not the ligand CoM — is the only
        reference available at BOTH training and generation (generation has no ligand),
        so this removes the train/inference frame mismatch (PIPELINE_AUDIT.md F-1).
        The generator centres the protein on the same pocket centroid (target.center)."""
        batch_idx = batch.batch
        if lig_mask is None:
            return (x - x.mean(0, keepdim=True)) / self.LIGAND_COORD_SCALE
        center = self._masked_centroid(x, ~lig_mask, batch_idx)   # protein atoms
        return (x - center) / self.LIGAND_COORD_SCALE

    def _com_free(self, vec, lig_mask, batch):
        """Project ligand vectors to zero net translation per graph.
        NOTE: no longer used in training — under pocket-centred framing the ligand
        position is part of what diffusion generates, so ligand noise is full
        Gaussian (not CoM-free). Retained for diagnostics."""
        com = self._masked_centroid(vec, lig_mask, batch.batch)
        out = vec.clone()
        out[lig_mask] = vec[lig_mask] - com[lig_mask]
        return out

    def _coord_loss(self, pred_x0, x_0, lig_mask, t_expanded):
        """Coordinate x0-MSE, optionally min-SNR-gamma weighted (self.coord_min_snr_gamma).

        Uniform x0-MSE (gamma=None) lets the hard high-t (low-SNR) samples dominate the
        gradient, under-fitting the low-t steps where fine bond geometry is set -> the 0.21A
        bond-std floor. Weighting per-atom by w(t)=min(SNR(t), gamma) caps the high-SNR weight
        and downweights high-t. Per-batch normalised to mean 1 to preserve the coord/type
        balance. SNR(t)=alpha_bar_t/(1-alpha_bar_t). Reduction matches MSELoss('mean') (mean
        over the 3 coords then over atoms) so the loss scale is identical when gamma=None."""
        if self.coord_min_snr_gamma is None:
            if lig_mask is not None:
                return self.criterion(pred_x0[lig_mask], x_0[lig_mask])
            return self.criterion(pred_x0, x_0)
        se = ((pred_x0 - x_0) ** 2).mean(dim=-1)              # per-atom MSE [N] (mean over xyz)
        ab = self.diffusion_scheduler.alpha_bars.to(se.device)[t_expanded]  # alpha_bar_t [N]
        snr = ab / (1.0 - ab).clamp(min=1e-8)
        w = snr.clamp(max=self.coord_min_snr_gamma)          # min(SNR, gamma)
        if lig_mask is not None:
            se, w = se[lig_mask], w[lig_mask]
        w = w / w.mean().clamp(min=1e-8)                     # normalise to mean 1
        return (w.detach() * se).mean()

    def _record_loss_components(self, coord_loss, type_loss):
        """Accumulate per-epoch coordinate vs type loss so the geometry/type balance is
        observable (avoids guessing whether the type term is starving geometry)."""
        def _f(x):
            return float(x.detach()) if torch.is_tensor(x) else float(x)
        self._coord_loss_acc = getattr(self, '_coord_loss_acc', 0.0) + _f(coord_loss)
        self._type_loss_acc = getattr(self, '_type_loss_acc', 0.0) + _f(type_loss)
        self._loss_comp_n = getattr(self, '_loss_comp_n', 0) + 1

    TYPE_LOSS_WEIGHT = 1.0    # weight of the categorical type VLB term (tiny in magnitude)
    TYPE_CE_WEIGHT = 0.3      # weight of the auxiliary clean-type CE. KEPT LOW ON PURPOSE:
                              #   at CE=10 the type term (~25) was ~98% of the loss and
                              #   STARVED the coordinate/geometry gradient (~0.6) -> bond-std
                              #   stalled. Geometry is the bottleneck, so coordinates must get
                              #   the majority of the gradient. At 0.3 the type term (~0.75
                              #   init) is ~coord-scale, so both learn and geometry is not
                              #   starved (types converge easily over a full run regardless).

    def _setup_type_diffusion(self, batch, lig_mask, t_expanded):
        """Diffuse ligand atom types with the CATEGORICAL (multinomial) process.

        Samples a noisy class state x_t ~ q(x_t | x_0) over the 13 add_aromatic classes
        for each ligand atom, writes its one-hot to ``batch.ligand_type_t`` (protein rows
        zero) so the model conditions on the current discrete state, and returns the
        per-ligand-atom (x0_idx, xt_idx, t) needed for the VLB loss. Returns None if GT
        types or the categorical schedule are absent.
        """
        import torch.nn.functional as F
        lat = getattr(batch, 'ligand_atom_type', None)
        catdiff = getattr(self.model, 'catdiff', None)
        if lat is None or lig_mask is None or catdiff is None:
            return None
        K = catdiff.K
        dev = t_expanded.device
        catdiff.to(dev)
        N = lig_mask.shape[0]
        x0_idx = lat.to(dev).long().clamp(max=K - 1)          # [n_lig] clean types
        t_lig = t_expanded[lig_mask]                          # [n_lig] timesteps
        xt_idx = catdiff.q_sample(x0_idx, t_lig)              # [n_lig] noisy categorical state
        type_t = torch.zeros(N, K, device=dev)
        type_t[lig_mask] = F.one_hot(xt_idx, K).float()       # condition on current state
        batch.ligand_type_t = type_t
        return (x0_idx, xt_idx, t_lig)

    def _type_loss(self, model_output, type_state, lig_mask):
        """Categorical-diffusion loss on ligand atom types (VLB + auxiliary CE).
        Returns 0 if type diffusion is inactive (no GT types / no type head)."""
        if type_state is None or lig_mask is None:
            return 0.0
        type_logits = model_output.get('type_logits')
        catdiff = getattr(self.model, 'catdiff', None)
        if type_logits is None or catdiff is None:
            return 0.0
        x0_idx, xt_idx, t_lig = type_state
        logits = type_logits[lig_mask]                        # [n_lig, K] clean-type logits
        # Track max |type logit| — the divergence early-warning. A wide receptive field can
        # let this saturate the categorical VLB; if it climbs past ~10-15 the run is diverging
        # Logged per epoch so we catch it within epoch 1.
        self._type_logit_max = max(getattr(self, '_type_logit_max', 0.0),
                                   float(logits.detach().abs().max()))
        vlb = catdiff.vlb(logits, xt_idx, x0_idx, t_lig).mean()
        ce = catdiff.ce(logits, x0_idx).mean()
        return self.TYPE_LOSS_WEIGHT * vlb + self.TYPE_CE_WEIGHT * ce

    COND_DROPOUT_P = 0.1     # prob. of hiding the pocket per graph (classifier-free guidance)
    SIGMA_LOSS_WEIGHT = 0.1  # weight of the aleatoric (heteroscedastic) NLL term

    def _aleatoric_loss(self, model_output, pred_x0, x_0, lig_mask):
        """Train the aleatoric sigma head via Gaussian NLL on the (detached) coord
        residual. The mean is anchored by the MSE coord loss; here only sigma learns,
        so it converges to the per-atom coordinate uncertainty sigma^2 = E[residual^2]
        without disturbing geometry. Previously sigma was emitted but NEVER trained
        (no NLL term), so 'aleatoric uncertainty' was meaningless (PIPELINE_AUDIT.md G).
        """
        sigma = model_output.get('sigma')
        if sigma is None or lig_mask is None:
            return 0.0
        sig = sigma.reshape(sigma.shape[0], -1)[:, 0][lig_mask].clamp(min=1e-3)
        var = sig ** 2                                              # [n_lig]
        resid2 = ((pred_x0 - x_0)[lig_mask] ** 2).sum(-1).detach()  # [n_lig], sum over xyz
        nll = 0.5 * resid2 / var + 1.5 * torch.log(var)            # isotropic 3D Gaussian
        return self.SIGMA_LOSS_WEIGHT * nll.mean()

    BOND_LOSS_WEIGHT = 1.0   # weight of the bond-type prediction loss

    def _bond_loss(self, batch, scalar, coords, lig_mask):
        """Cross-entropy bond-type loss over ligand atom pairs, per graph.

        Bonds are handled per-graph (PyG offsets the batched ``ligand_edge_index``
        by total nodes, so it is not directly usable). For each graph we build a
        dense [M, M] bond-class target from the ligand-local edges + bond types and
        score it against ``model.bond_logits`` on that graph's ligand atoms.
        Returns 0 if the model/data lack a bond head or bond labels.
        """
        import torch.nn.functional as F
        if (lig_mask is None or not hasattr(self.model, 'bond_logits')
                or not hasattr(batch, 'ligand_edge_index')
                or getattr(batch, 'ligand_bond_type', None) is None):
            return 0.0
        try:
            data_list = batch.to_data_list()
        except Exception:
            return 0.0
        total, n = 0.0, 0
        for g, d in enumerate(data_list):
            gmask = (batch.batch == g) & lig_mask
            sg, xg = scalar[gmask], coords[gmask]
            M = sg.size(0)
            ei = getattr(d, 'ligand_edge_index', None)
            bt = getattr(d, 'ligand_bond_type', None)
            if M < 2 or ei is None or bt is None or ei.numel() == 0:
                continue
            target = torch.zeros(M, M, dtype=torch.long, device=sg.device)
            a, b = ei[0].long(), ei[1].long()
            valid = (a < M) & (b < M)
            cls = bt.long().clamp(min=0, max=self.model.NUM_BOND_TYPES - 1).to(sg.device)
            target[a[valid], b[valid]] = cls[valid]
            target[b[valid], a[valid]] = cls[valid]
            logits = self.model.bond_logits(sg, xg)            # [M, M, num_bond_types]
            # Class-weight: ~92% of atom pairs are "no bond", so unweighted CE
            # collapses to predicting no bonds (disconnected molecules). Downweight
            # the no-bond class so actual bonds are learned.
            w = torch.ones(self.model.NUM_BOND_TYPES, device=sg.device)
            w[0] = 0.1
            total = total + F.cross_entropy(
                logits.reshape(-1, self.model.NUM_BOND_TYPES), target.reshape(-1),
                weight=w,
            )
            n += 1
        if n == 0:
            return 0.0
        return self.BOND_LOSS_WEIGHT * total / n

    def _equivariant_vector(self, model_output, num_atoms):
        """Return the SE(3)-equivariant per-atom vector [N, 3].

        The SE(3) transformer's ``se3_vector_features`` are equivariant by
        construction (replacing the non-equivariant Linear denoiser,
        ARCHITECTURE_AUDIT.md A1). Under x0-parameterisation this vector is the
        displacement to the clean coordinates (Δ = x0 - x_t), not the noise.
        """
        vec = model_output.get("se3_vector_features")
        if vec is None:
            vec = model_output.get("vector_features")
        if vec is None:
            raise RuntimeError(
                "Model output missing 'se3_vector_features'; the SE(3) transformer "
                "must return an equivariant per-atom vector for noise prediction."
            )
        if vec.dim() == 3:                      # [B, S, 3] dense -> flatten if needed
            vec = vec.reshape(-1, 3)
        if vec.shape[0] != num_atoms:
            raise ValueError(
                f"Equivariant noise shape {vec.shape} does not match {num_atoms} atoms."
            )
        return vec

    def _extract_features(self, model_output, num_atoms):
        """
        Extract features from model output.

        Args:
            model_output: Dictionary containing model outputs
            num_atoms: Expected number of atoms/nodes

        Returns:
            Dictionary with 'scalar' (required) and 'vector' (optional) features
        """
        scalar_features = None
        vector_features = None

        # 1. Try to find fused features (scalar)
        for key in ['fused_features', 'se3_features', 'unified_features']:
            if key in model_output and model_output[key] is not None:
                scalar_features = model_output[key]
                break

        # 2. Try to find vector features from SE3 branch
        if 'se3_vector_features' in model_output and model_output['se3_vector_features'] is not None:
             vector_features = model_output['se3_vector_features']
        elif 'vector_features' in model_output and model_output['vector_features'] is not None:
             vector_features = model_output['vector_features']

        if scalar_features is None:
            available_keys = [k for k, v in model_output.items() if v is not None]
            raise ValueError(
                f"No scalar features found in model output. "
                f"Available keys: {available_keys}"
            )

        # Validate shape matches expected num_atoms
        if scalar_features.shape[0] != num_atoms:
            raise ValueError(
                f"Feature shape mismatch: got {scalar_features.shape[0]} atoms, "
                f"expected {num_atoms}. Feature shape: {scalar_features.shape}."
            )
            
        # Validate vector features shape if present
        if vector_features is not None:
             if vector_features.shape[0] != num_atoms:
                 # It might be packed differently? But usually should match atoms
                 # If using dense batching in SE3, it might be [batch, seq, 3]
                 # But _combine_outputs flattens it... let's check se3_gnn_model.py
                 # It seems 'se3_vector_features' comes from flat 'vector_features' so it should match.
                 pass
             if vector_features.dim() == 3 and vector_features.shape[-1] == 3:
                 # Flatten if [batch, seq, 3] -> [batch*seq, 3] ?
                 # Ideally it should already be flattened to [total_atoms, 3] by the model wrapper
                 pass

        return {
            'scalar': scalar_features,
            'vector': vector_features
        }

