"""
Uncertainty quantification and rejection sampling.

Implements:
    Algorithm 1 — Systematic Uncertainty Calibration (Section 3.2)
    Algorithm 2 — Uncertainty-Guided Rejection Sampling (Section 3.2)

This module owns the reverse diffusion loop (x_T -> x_0). The loop is
implemented here rather than delegated to an opaque external class so
that the entire generation pipeline is auditable end-to-end.

At each timestep:
    1. Predict noise via noise_fn (includes CFG + multi-obj + selectivity)
    2. Check epistemic uncertainty; reject/resample if above threshold tau_ep[t]
    3. Apply DiffusionScheduler.p_sample() to get x_{t-1}

Data recording:
    During generation, uncertainty values are recorded for publication figures:
    - Aleatoric (sigma) at every timestep (zero overhead, already computed)
    - Epistemic (MC dropout) at ~20 sampled timesteps
    - Per-molecule final values at t=0
    Access via handler.generation_data after generation completes.
"""

import logging
from collections import defaultdict
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ...modules.uncertainty import UncertaintyCalibrator, UncertaintyQuantifier
from ..diffusion import DiffusionScheduler

logger = logging.getLogger(__name__)


class GuidedReverseDiffusion:
    """
    The DDPM reverse-diffusion sampling loop with uncertainty-guided rejection.

    This is the single place where "uncertainty-guided reverse diffusion" lives.
    It drives the reverse process (coordinate x0-stream + atom-type stream) and,
    at each step, uses the uncertainty primitives in ``modules/uncertainty``
    (UncertaintyQuantifier / UncertaintyCalibrator) for per-step rejection.

    Manages the reverse diffusion loop with per-step uncertainty checking.

    The uncertainty quantifier uses MC dropout to estimate epistemic
    uncertainty u_ep (model ignorance) and the heteroscedastic head
    provides aleatoric uncertainty u_al (data noise). Both are compared
    against per-timestep thresholds calibrated on validation data.

    After generation, ``self.generation_data`` contains all recorded
    uncertainty values for publication-quality figures.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        calibrator: UncertaintyCalibrator,
        num_mc_samples: int = 10,
        max_rejection_attempts: int = 5,
    ):
        """
        Args:
            model: Base model (for MC dropout epistemic estimation)
            calibrator: Pre-calibrated threshold container (tau_ep, tau_al)
            num_mc_samples: MC dropout forward passes for epistemic uncertainty
            max_rejection_attempts: Max resample attempts per timestep
        """
        self.model = model
        self.calibrator = calibrator
        self.max_attempts = max_rejection_attempts

        self.quantifier = UncertaintyQuantifier(
            model=model,
            num_mc_samples=num_mc_samples,
        )

        # Publication data recorded during generation
        self._reset_generation_data()

    def _reset_generation_data(self):
        """Reset the per-generation uncertainty recording."""
        self.generation_data = {
            # Per-molecule final uncertainties (populated at t=0)
            'epistemic': [],        # [n_mols] floats
            'aleatoric': [],        # [n_mols] floats
            'total': [],            # [n_mols] floats
            'accepted': [],         # [n_mols] bools (True = accepted by rejection)

            # Per-timestep evolution (for Fig 2D)
            'evolution_data': {
                'timesteps': [],    # sorted descending (T-1 -> 0)
                'epistemic_mean': [],
                'aleatoric_mean': [],
                'total_mean': [],
            },

            # Rejection statistics
            'rejection_stats': {
                'total_samples': 0,
                'rejected_samples': 0,
                'rejection_rate': 0.0,
                'timestep_rejections': {},
            },

            # For rejection effectiveness (Fig 4C) — filled by register_properties()
            'effectiveness_data': None,
        }

    @property
    def has_generation_data(self) -> bool:
        """Whether any uncertainty data was recorded."""
        return len(self.generation_data.get('epistemic', [])) > 0

    def register_molecule_properties(self, properties_list: List[Dict[str, float]]):
        """
        Register molecular properties after reconstruction for effectiveness analysis.

        Computes retrospective rejection effectiveness: at each rejection percentile,
        what would the mean QED/SA be if we rejected the most uncertain molecules?

        Args:
            properties_list: One dict per molecule, e.g. [{'qed': 0.7, 'sa': 2.5}, ...]
        """
        if not self.generation_data['total']:
            logger.warning("register_molecule_properties: no uncertainty data to pair with")
            return

        total_unc = np.array(self.generation_data['total'])
        n = min(len(total_unc), len(properties_list))
        if n == 0:
            return

        # Build effectiveness curves for available properties
        effectiveness = {}
        percentiles = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]

        for prop_name in ['qed', 'sa', 'binding_affinity']:
            vals = []
            for p in properties_list[:n]:
                vals.append(p.get(prop_name, np.nan))
            vals = np.array(vals)

            valid = ~np.isnan(vals)
            if valid.sum() < 2:
                continue

            maximize = prop_name != 'sa'
            baseline = float(np.nanmean(vals))

            rates = []
            improvements = []
            means = []
            for pct in percentiles:
                if pct == 0:
                    accepted = vals[valid]
                else:
                    threshold = np.percentile(total_unc[valid], 100 - pct)
                    mask = valid & (total_unc[:n] <= threshold)
                    accepted = vals[mask]

                if len(accepted) == 0:
                    means.append(baseline)
                    improvements.append(0.0)
                else:
                    m = float(np.mean(accepted))
                    means.append(m)
                    if baseline != 0:
                        if maximize:
                            improvements.append((m - baseline) / abs(baseline) * 100)
                        else:
                            improvements.append((baseline - m) / abs(baseline) * 100)
                    else:
                        improvements.append(0.0)
                rates.append(pct)

            effectiveness[prop_name] = {
                'rejection_rates': rates,
                'improvements': improvements,
                'optimized_means': means,
                'baseline_mean': baseline,
                'n_samples': int(valid.sum()),
                'property_name': prop_name,
            }

        # Store the best one (QED preferred) as the primary effectiveness data
        if 'qed' in effectiveness:
            self.generation_data['effectiveness_data'] = effectiveness['qed']
        elif effectiveness:
            self.generation_data['effectiveness_data'] = list(effectiveness.values())[0]

    # ── Algorithm 1: Calibration ─────────────────────────────────────────

    def calibrate(self, val_loader: DataLoader, scheduler: DiffusionScheduler):
        """
        Algorithm 1: Calibrate rejection thresholds on validation data.

        After calibration, calibrator.tau_ep[t] and tau_al[t] hold the
        per-timestep rejection thresholds (95th percentile of validation
        uncertainty distribution).
        """
        logger.info("Starting uncertainty calibration on validation set...")
        self.model.eval()

        self.calibrator.calibrate(
            val_loader=val_loader,
            model=self.model,
            quantifier=self.quantifier,
            scheduler=scheduler,
        )

        tau_ep_max = self.calibrator.tau_ep.max().item()
        tau_al_max = self.calibrator.tau_al.max().item()
        logger.info(
            f"Calibration complete: max tau_ep={tau_ep_max:.4f}, "
            f"max tau_al={tau_al_max:.4f}"
        )

    # ── Algorithm 2: Reverse Diffusion with Rejection ────────────────────

    @torch.no_grad()
    def run_reverse_diffusion(
        self,
        noise_fn: Callable,
        x_init: torch.Tensor,
        scheduler: DiffusionScheduler,
        batch_idx: torch.Tensor,
        use_rejection: bool = True,
        clip_denoised: bool = False,  # Disabled: coordinates are in PDB absolute space, not origin-centered
        clip_range: float = 15.0,
        **kwargs
    ) -> Dict:
        """
        Full DDPM reverse process: x_T -> x_{T-1} -> ... -> x_0.

        At each timestep:
            1. noise_fn(x_t, t_tensor) -> Dict['noise_pred', 'sigma']
            2. Optional rejection sampling on epistemic uncertainty
            3. scheduler.p_sample(noise_pred, x_t, t) -> x_{t-1}

        Records uncertainty data for publication figures in self.generation_data:
            - Aleatoric (sigma) at every timestep (zero overhead)
            - Epistemic (MC dropout) at ~20 sampled timesteps
            - Per-molecule final values at t=0

        Args:
            noise_fn: Unified noise function from the orchestrator.
                Signature: (x: Tensor, t: Tensor) -> Dict['noise_pred', 'sigma']
            x_init: Initial noisy positions [N_atoms, 3] (x_T)
            scheduler: DiffusionScheduler with p_sample() method
            batch_idx: Atom-to-molecule mapping [N_atoms]
            use_rejection: Enable uncertainty-guided rejection sampling
            clip_denoised: Clip predicted x_0 during reverse steps
            clip_range: Clipping range in Angstroms (15 A reasonable for drugs)

        Returns:
            Dict with 'positions' (final x_0) and 'stats' (diagnostics)
        """
        self._reset_generation_data()
        x_t = x_init.clone()
        T = scheduler.num_timesteps
        num_mols = batch_idx.max().item() + 1

        # Joint atom-TYPE diffusion stream (de-novo generation). If the sampler/model
        # expose an atom-type space, diffuse types alongside coordinates: the current
        # type state is fed to the model each step (via the sampler) and denoised once
        # per step with the SAME guidance the coordinate stream uses.
        ds = kwargs.get('diffusion_sampler')
        _model = getattr(ds, 'model', None) if ds is not None else None
        type_K = getattr(_model, 'NUM_ATOM_TYPES', None) if _model is not None else None
        catdiff = getattr(_model, 'catdiff', None) if _model is not None else None
        # Categorical atom-type stream: track the discrete class index per ligand atom,
        # initialised uniformly (the t=T prior of multinomial diffusion). Each step the
        # model emits clean-type logits and we sample x_{t-1} from the categorical posterior.
        type_idx = None
        if ds is not None and type_K and catdiff is not None:
            import torch.nn.functional as _F
            catdiff.to(x_init.device)
            type_idx = torch.randint(0, type_K, (x_init.size(0),), device=x_init.device)
            ds.ligand_type_t = _F.one_hot(type_idx, type_K).float()

        # Diagnostics
        total_rejections = 0
        total_nudges = 0

        # Determine which timesteps to compute MC dropout epistemic (~20 samples)
        epistemic_sample_interval = max(1, T // 20)

        # Respaced (DDIM) sampling: SAMPLING_STEPS=K (K<T) samples over an evenly-spaced subset of
        # the T trained timesteps via deterministic DDIM steps — ~T/K faster with quality retained
        # for x0-parameterised models. Unset / >=T falls back to the full DDPM ancestral loop.
        import os as _os
        _ss = int(_os.environ.get("SAMPLING_STEPS", 0) or 0)
        if 0 < _ss < T:
            _seq = sorted(set(torch.linspace(T - 1, 0, _ss).round().long().tolist()), reverse=True)
            use_ddim = True
        else:
            _seq = list(range(T - 1, -1, -1))
            use_ddim = False
        _tprev = _seq[1:] + [-1]  # next (earlier) retained step per entry; -1 => final clean x0

        for _i, step in enumerate(tqdm(_seq, desc="Sampling", leave=False)):
            t_tensor = torch.full(
                (x_t.size(0),), step, device=x_t.device, dtype=torch.long
            )

            # Feed the current atom-type state (one-hot of the discrete class) to the model
            if type_idx is not None:
                import torch.nn.functional as _F
                ds.ligand_type_t = _F.one_hot(type_idx, type_K).float()

            # 1. Predict noise (includes all guidance: CFG + multi-obj + selectivity)
            noise_out = noise_fn(x_t, t_tensor)
            noise_pred = noise_out["noise_pred"]

            # Advance the categorical atom-type stream: sample x_{t-1} from the multinomial
            # posterior given the model's clean-type logits and the current class state.
            type_logits = noise_out.get("type_logits")
            if type_idx is not None and type_logits is not None:
                type_idx = catdiff.p_sample(type_logits, type_idx, t_tensor)

            # ── Record aleatoric from sigma (zero overhead) ──
            sigma = noise_out.get("sigma")
            al_mean = 0.0
            if sigma is not None:
                try:
                    from torch_scatter import scatter_mean as _scatter_mean
                    sigma_flat = sigma.view(-1)
                    if sigma_flat.numel() > 0:
                        mol_sigma = _scatter_mean(sigma_flat, batch_idx, dim=0,
                                                   dim_size=num_mols)
                        al_mean = float(mol_sigma.mean().item())
                except Exception:
                    al_mean = float(sigma.mean().item()) if sigma.numel() > 0 else 0.0

            # ── Record epistemic at sampled timesteps ──
            ep_mean = 0.0
            if step % epistemic_sample_interval == 0 or step == 0:
                try:
                    u_ep = self._epistemic_uncertainty(x_t, t_tensor, batch_idx, **kwargs)
                    self.model.eval()  # Reset after MC dropout
                    ep_mean = float(u_ep.mean().item())
                except Exception:
                    pass  # Don't crash generation for tracking

            # Store evolution point
            evo = self.generation_data['evolution_data']
            evo['timesteps'].append(step)
            evo['aleatoric_mean'].append(al_mean)
            evo['epistemic_mean'].append(ep_mean)
            evo['total_mean'].append(ep_mean + al_mean)

            # 2. Rejection sampling
            if use_rejection and self._is_calibrated():
                noise_pred, rej, nudge = self._rejection_step(
                    noise_fn, x_t, t_tensor, noise_pred, batch_idx, step, **kwargs
                )
                total_rejections += rej
                total_nudges += nudge
                if rej > 0:
                    rs = self.generation_data['rejection_stats']
                    rs['rejected_samples'] += rej
                    rs['timestep_rejections'][step] = rej

            # 3. Reverse step: x_{t-1} ~ p(x_{t-1} | x_t). The coordinate stream is
            # x0-parameterised, so noise_pred is the predicted clean position x0 and
            # we use predict_epsilon=False (the model computes pred_x0 = x_t + Δ).
            if use_ddim:
                if clip_denoised:
                    noise_pred = torch.clamp(noise_pred, -clip_range, clip_range)
                x_t = scheduler.ddim_step(noise_pred, x_t, step, _tprev[_i])
            else:
                x_t = scheduler.p_sample(
                    model_output=noise_pred,
                    x_t=x_t,
                    t=t_tensor,
                    predict_epsilon=False,
                    clip_denoised=clip_denoised,
                    clip_range=clip_range,
                )

            # Fragment mode (D3FG): re-impose rigid fragment geometry each step by projecting
            # every fragment's atoms onto its canonical template (Kabsch). Aromatic rings thus
            # remain EXACT rigid bodies throughout — correct by construction. No-op otherwise.
            _fp = kwargs.get('fragment_project')
            if _fp is not None:
                x_t = _fp(x_t)

            # Periodic logging
            if step % max(T // 10, 1) == 0 or step == 0:
                x_norm = x_t.norm(dim=-1).mean().item()
                logger.debug(
                    f"  t={step:4d}/{T} | ||x||={x_norm:.2f} | "
                    f"rejections={total_rejections}"
                )

        # Capture the CLEAN ligand scalar features from the final (t=0) reverse step NOW,
        # before the epistemic MC-dropout passes below overwrite ds.last_scalar with a
        # dropout-perturbed, potentially misaligned version. The bond head reads these.
        clean_scalar = getattr(ds, 'last_scalar', None) if ds is not None else None

        # ── Record per-molecule final uncertainty at t=0 ──
        try:
            t_zero = torch.zeros(x_t.size(0), device=x_t.device, dtype=torch.long)
            u_ep_final = self._epistemic_uncertainty(x_t, t_zero, batch_idx, **kwargs)
            self.model.eval()

            for i in range(num_mols):
                ep_val = float(u_ep_final[i].item()) if i < len(u_ep_final) else 0.0
                # Use last aleatoric from sigma as per-molecule aleatoric
                al_val = al_mean  # Mean aleatoric from final step
                self.generation_data['epistemic'].append(ep_val)
                self.generation_data['aleatoric'].append(al_val)
                self.generation_data['total'].append(ep_val + al_val)
                self.generation_data['accepted'].append(True)

            logger.info(
                f"Recorded uncertainty for {num_mols} molecules: "
                f"mean_ep={np.mean(self.generation_data['epistemic']):.4f}, "
                f"mean_al={np.mean(self.generation_data['aleatoric']):.4f}"
            )
        except Exception as e:
            logger.warning(f"Could not compute final per-molecule uncertainty: {e}")
            # Fill with zeros so downstream code still works
            for _ in range(num_mols):
                self.generation_data['epistemic'].append(0.0)
                self.generation_data['aleatoric'].append(0.0)
                self.generation_data['total'].append(0.0)
                self.generation_data['accepted'].append(True)

        # Update rejection stats
        rs = self.generation_data['rejection_stats']
        rs['total_samples'] = T * num_mols
        rs['rejection_rate'] = (
            rs['rejected_samples'] / max(1, rs['total_samples'])
        ) * 100.0

        type_final = None
        if type_idx is not None:
            import torch.nn.functional as _F
            type_final = _F.one_hot(type_idx, type_K).float()   # one-hot; argmax recovers class
        return {
            "positions": x_t,
            "ligand_type_t": type_final,   # final atom-type state (None if not joint generation)
            "ligand_scalar": clean_scalar,  # clean t=0 ligand features for the bond head

            "stats": {
                "rejections": total_rejections,
                "nudges": total_nudges,
                "timesteps": T,
            },
        }

    def _rejection_step(
        self,
        noise_fn: Callable,
        x_t: torch.Tensor,
        t_tensor: torch.Tensor,
        noise_pred: torch.Tensor,
        batch_idx: torch.Tensor,
        timestep: int,
        **kwargs
    ) -> tuple:
        """
        Single-step rejection sampling (Algorithm 2, inner loop).

        If epistemic uncertainty exceeds tau_ep[t], perturb x_t slightly
        and re-predict noise. After max_attempts, accept with a nudge warning.
        """
        rejections = 0
        nudges = 0

        u_ep = self._epistemic_uncertainty(x_t, t_tensor, batch_idx, **kwargs)
        threshold = self.calibrator.tau_ep[timestep]

        for _ in range(self.max_attempts):
            if u_ep.mean().item() <= threshold:
                break  # Accepted

            rejections += 1
            x_perturbed = x_t + 0.01 * torch.randn_like(x_t)
            noise_out = noise_fn(x_perturbed, t_tensor)
            noise_pred = noise_out["noise_pred"]
            u_ep = self._epistemic_uncertainty(x_perturbed, t_tensor, batch_idx, **kwargs)
        else:
            nudges += 1
            logger.debug(
                f"Step {timestep}: accepted after {self.max_attempts} attempts "
                f"(u_ep={u_ep.mean().item():.4f} > tau={threshold:.4f})"
            )

        return noise_pred, rejections, nudges

    def _epistemic_uncertainty(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        batch_idx: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """Per-molecule epistemic uncertainty via MC dropout."""
        u_ep, _ = self.quantifier.compute_all(x, t, batch_idx, **kwargs)
        return u_ep

    def _is_calibrated(self) -> bool:
        """Check if calibrator has valid thresholds."""
        return (
            hasattr(self.calibrator, "tau_ep")
            and self.calibrator.tau_ep is not None
        )

    def get_validity_rate(
        self,
        positions: torch.Tensor,
        batch_idx: torch.Tensor,
    ) -> float:
        """Fraction of molecules meeting uncertainty threshold at t=0."""
        if not self._is_calibrated():
            return 1.0

        t_zero = torch.zeros(positions.size(0), device=positions.device, dtype=torch.long)
        u_ep = self._epistemic_uncertainty(positions, t_zero, batch_idx)
        return (u_ep <= self.calibrator.tau_ep[0]).float().mean().item()