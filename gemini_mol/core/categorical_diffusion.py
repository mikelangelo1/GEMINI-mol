
"""Multinomial (categorical) diffusion for discrete atom types.

Own implementation of the multinomial-diffusion forward / posterior / variational
objective of Hoogeboom et al. 2021 ("Argmax Flows and Multinomial Diffusion"), the
discrete counterpart of Gaussian DDPM. Used to diffuse ligand atom types (element +
aromaticity, the 13 ``add_aromatic`` classes) jointly with coordinates.

Motivation: the prior scheme added *Gaussian* noise to a continuous one-hot and
regressed it with MSE. A Gaussian process cannot commit to discrete classes, so the
type stream collapsed to the majority class (plain carbon) and never produced aromatic
atoms — generated molecules were carbon chains with no rings. A proper categorical
process keeps the state on the simplex of K classes and lets the model emit a clean-type
posterior, which is what is needed to recover aromatic ring atoms.

Math (everything in log space for numerical stability):
    forward     q(x_t | x_0)        = Cat(x_t; abar_t * x_0 + (1 - abar_t) / K)
    one step    q(x_t | x_{t-1})     = Cat(x_t; a_t  * x_{t-1} + (1 - a_t) / K)
    posterior   q(x_{t-1} | x_t, x_0) propto q(x_{t-1}|x_0) * q(x_t|x_{t-1})   (closed form)
The model predicts log p(x_0 | x_t); the loss is the per-atom VLB
    L_t = KL( q(x_{t-1}|x_t,x_0) || p_theta(x_{t-1}|x_t) )   for t > 0
    L_0 = -log p_theta(x_0 | x_1)                            (decoder NLL)
with the type betas on their own cosine schedule (independent of the coordinate
schedule), following the separate-modality design used by categorical-type SBDD models.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _log_add_exp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m = torch.maximum(a, b)
    return m + torch.log(torch.exp(a - m) + torch.exp(b - m))


def index_to_log_onehot(x_idx: torch.Tensor, K: int) -> torch.Tensor:
    """Class indices [N] -> log one-hot [N, K] (with a floor for log(0))."""
    onehot = F.one_hot(x_idx.long(), K).to(torch.float32)
    return torch.log(onehot.clamp(min=1e-30))


class CategoricalDiffusion:
    """Multinomial diffusion process over ``num_classes`` discrete atom types.

    Schedule tensors are 1-D, indexed by timestep t in [0, T). t=0 is the least-noised
    transition (abar ~ 1) and t=T-1 the most noised (abar -> 0, i.e. ~uniform).
    """

    def __init__(self, num_timesteps: int, num_classes: int, s: float = 0.008,
                 device: torch.device | None = None):
        self.num_timesteps = num_timesteps
        self.K = num_classes
        self.device = device or torch.device("cpu")

        # Cosine alpha-bar schedule (Nichol & Dhariwal), then per-step alphas.
        steps = torch.linspace(0, num_timesteps, num_timesteps + 1)
        abar = torch.cos((steps / num_timesteps + s) / (1 + s) * math.pi / 2) ** 2
        abar = abar / abar[0].clone()
        betas = (1.0 - abar[1:] / abar[:-1]).clamp(1e-5, 0.999)
        alphas = 1.0 - betas

        log_alpha = torch.log(alphas)
        log_cumprod_alpha = torch.cumsum(log_alpha, dim=0)            # log(abar_t)

        self.log_alpha = log_alpha
        self.log_1_min_alpha = self._log_1_min(log_alpha)
        self.log_cumprod_alpha = log_cumprod_alpha
        self.log_1_min_cumprod_alpha = self._log_1_min(log_cumprod_alpha)
        self._move(self.device)

    @staticmethod
    def _log_1_min(log_a: torch.Tensor) -> torch.Tensor:
        # log(1 - a) given log(a), stable for a in (0, 1).
        return torch.log((1.0 - log_a.exp()).clamp(min=1e-30))

    def _move(self, device):
        self.device = device
        for name in ("log_alpha", "log_1_min_alpha",
                     "log_cumprod_alpha", "log_1_min_cumprod_alpha"):
            setattr(self, name, getattr(self, name).to(device))
        return self

    def to(self, device):
        return self._move(device)

    @staticmethod
    def _extract(vec: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return vec.gather(0, t).unsqueeze(-1)                          # [N, 1]

    # ── forward / posterior (log space) ──────────────────────────────────────
    def q_pred(self, log_x0: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """log q(x_t | x_0)  =  log[ abar_t * x_0 + (1 - abar_t)/K ]."""
        log_abar = self._extract(self.log_cumprod_alpha, t)
        log_1m_abar = self._extract(self.log_1_min_cumprod_alpha, t)
        return _log_add_exp(log_x0 + log_abar,
                            log_1m_abar - math.log(self.K))

    def q_pred_one_step(self, log_xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """log[ a_t * x_t + (1 - a_t)/K ]  (single-step transition factor)."""
        log_a = self._extract(self.log_alpha, t)
        log_1m_a = self._extract(self.log_1_min_alpha, t)
        return _log_add_exp(log_xt + log_a,
                            log_1m_a - math.log(self.K))

    def q_posterior(self, log_x0: torch.Tensor, log_xt: torch.Tensor,
                    t: torch.Tensor) -> torch.Tensor:
        """log q(x_{t-1} | x_t, x_0), normalised over classes. At t=0 returns log_x0."""
        t_prev = (t - 1).clamp(min=0)
        unnorm = self.q_pred(log_x0, t_prev) + self.q_pred_one_step(log_xt, t)
        log_post = unnorm - torch.logsumexp(unnorm, dim=-1, keepdim=True)
        is_zero = (t == 0).unsqueeze(-1)
        return torch.where(is_zero, log_x0, log_post)

    # ── sampling helpers ─────────────────────────────────────────────────────
    @staticmethod
    def _gumbel_argmax(log_prob: torch.Tensor) -> torch.Tensor:
        u = torch.rand_like(log_prob).clamp(min=1e-30)
        gumbel = -torch.log(-torch.log(u))
        return (log_prob + gumbel).argmax(dim=-1)

    def q_sample(self, x0_idx: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Sample x_t ~ q(x_t | x_0) given clean class indices [N] -> [N]."""
        log_q = self.q_pred(index_to_log_onehot(x0_idx, self.K), t)
        return self._gumbel_argmax(log_q)

    def p_sample(self, pred_x0_logits: torch.Tensor, xt_idx: torch.Tensor,
                 t: torch.Tensor) -> torch.Tensor:
        """One reverse step: x_{t-1} given model x_0 logits and current x_t indices.

        Samples from the categorical posterior for t>0; takes argmax of the predicted
        clean distribution at t=0.
        """
        log_xt = index_to_log_onehot(xt_idx, self.K)
        log_pred_x0 = F.log_softmax(pred_x0_logits, dim=-1)
        log_post = self.q_posterior(log_pred_x0, log_xt, t)
        sampled = self._gumbel_argmax(log_post)
        final = log_pred_x0.argmax(dim=-1)
        return torch.where(t == 0, final, sampled)

    # ── training loss ────────────────────────────────────────────────────────
    def vlb(self, pred_x0_logits: torch.Tensor, xt_idx: torch.Tensor,
            x0_idx: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Per-atom variational bound term [N]: KL(q || p) for t>0, decoder NLL at t=0."""
        log_x0 = index_to_log_onehot(x0_idx, self.K)
        log_xt = index_to_log_onehot(xt_idx, self.K)
        log_pred_x0 = F.log_softmax(pred_x0_logits, dim=-1)

        log_true = self.q_posterior(log_x0, log_xt, t)
        log_model = self.q_posterior(log_pred_x0, log_xt, t)
        kl = (log_true.exp() * (log_true - log_model)).sum(dim=-1)     # [N]
        decoder_nll = -(log_x0.exp() * log_pred_x0).sum(dim=-1)        # [N]
        return torch.where(t == 0, decoder_nll, kl)

    @staticmethod
    def ce(pred_x0_logits: torch.Tensor, x0_idx: torch.Tensor) -> torch.Tensor:
        """Auxiliary cross-entropy on the clean-type prediction [N] (all t)."""
        return F.cross_entropy(pred_x0_logits, x0_idx.long(), reduction="none")
