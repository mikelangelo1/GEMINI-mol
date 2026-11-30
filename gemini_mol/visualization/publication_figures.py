"""
Publication-quality figure generator for GEMINI-Mol.

Produces 6 analytical figures targeting Nature / Science / JCIM aesthetics.

Design principles:
    ● Large, legible typography (11–14 pt labels, 10 pt ticks)
    ● Clean 2-spine axes with outward ticks — zero chart-junk
    ● Carefully curated 4-colour palette with semantic consistency
    ● Confidence bands, KDE fills, and subtle grid for data clarity
    ● 300 DPI PNG + vectorised PDF dual export
    ● Graceful degradation: missing data → styled placeholder, never crash

Reference aesthetics:
    - Scalia et al. (2020) JCIM — confidence curves, calibration plots
    - Peng et al. (2024) Nat. Comms (PMDM) — 3D molecule generation
    - Hoogeboom et al. (2022) ICML (EDM) — diffusion model figures

Usage:
    from gemini_mol.utils.publication_data_collector import PublicationDataCollector
    from gemini_mol.visualization.publication_figures import PublicationFigureGenerator

    data = PublicationDataCollector(...).collect()
    figs = PublicationFigureGenerator(output_dir).generate_all(data)
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import FancyBboxPatch
import numpy as np

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Custom colormaps
# ═══════════════════════════════════════════════════════════════════════════

_PARETO_CMAP = LinearSegmentedColormap.from_list(
    'pareto_gemini', ['#4361EE', '#7209B7', '#F72585'], N=256
)

_VIRIDIS_SOFT = LinearSegmentedColormap.from_list(
    'viridis_soft', ['#440154', '#31688E', '#35B779', '#FDE725'], N=256
)


class PublicationFigureGenerator:
    """Publication-quality figure generator for GEMINI-Mol.

    Generates 6 multi-panel figures with consistent high-impact journal aesthetics.
    Every figure method checks for data availability per-panel and
    renders a styled placeholder when data is missing.
    """

    # ══════════════════════════════════════════════════════════════════════
    # Nature / Science rcParams — LARGE, LEGIBLE typography
    # ══════════════════════════════════════════════════════════════════════

    NATURE_STYLE = {
        # ── Typography ──────────────────────────────────────────────────
        'font.family':          'sans-serif',
        'font.sans-serif':      ['Helvetica Neue', 'Helvetica', 'Arial',
                                 'DejaVu Sans', 'Liberation Sans', 'sans-serif'],
        'font.size':            11,
        'axes.labelsize':       13,
        'axes.titlesize':       14,
        'axes.titleweight':     'bold',
        'axes.titlepad':        10,
        'xtick.labelsize':      11,
        'ytick.labelsize':      11,
        'legend.fontsize':      10,
        'legend.title_fontsize': 11,

        # ── Legend ──────────────────────────────────────────────────────
        'legend.frameon':       True,
        'legend.fancybox':      True,
        'legend.framealpha':    0.92,
        'legend.edgecolor':     '#D0D0D0',
        'legend.borderpad':     0.5,
        'legend.handlelength':  1.8,
        'legend.handletextpad': 0.6,
        'legend.columnspacing': 1.0,

        # ── Resolution ─────────────────────────────────────────────────
        'figure.dpi':           600,
        'savefig.dpi':          600,

        # ── Axes / Spines ──────────────────────────────────────────────
        'axes.linewidth':       1.2,
        'axes.spines.top':      False,
        'axes.spines.right':    False,
        'axes.edgecolor':       '#333333',
        'axes.labelcolor':      '#222222',
        'axes.labelpad':        8,

        # ── Ticks ──────────────────────────────────────────────────────
        'xtick.major.width':    1.0,
        'ytick.major.width':    1.0,
        'xtick.minor.width':    0.6,
        'ytick.minor.width':    0.6,
        'xtick.major.size':     5.0,
        'ytick.major.size':     5.0,
        'xtick.minor.size':     3.0,
        'ytick.minor.size':     3.0,
        'xtick.direction':      'out',
        'ytick.direction':      'out',
        'xtick.major.pad':      5,
        'ytick.major.pad':      5,
        'xtick.color':          '#333333',
        'ytick.color':          '#333333',

        # ── Lines / Markers ────────────────────────────────────────────
        'lines.linewidth':      2.0,
        'lines.markersize':     6,
        'patch.linewidth':      1.0,

        # ── Grid ───────────────────────────────────────────────────────
        'axes.grid':            True,
        'grid.alpha':           0.50,
        'grid.linewidth':       1.0,
        'grid.color':           '#888888',
        'grid.linestyle':       '-',

        # ── Background ─────────────────────────────────────────────────
        'figure.facecolor':     'white',
        'axes.facecolor':       'white',

        # ── Rendering ─────────────────────────────────────────────────
        'text.antialiased':     True,
        'pdf.fonttype':         42,
        'ps.fonttype':          42,
        'mathtext.fontset':     'dejavusans',
    }

    # ══════════════════════════════════════════════════════════════════════
    # Colour Palette — Semantically Coherent, High-Contrast
    #
    #   Semantic mappings:
    #   Blue  = Epistemic / Primary
    #   Orange = Aleatoric / Secondary
    #   Green = Total / Combined
    #   Black-dashed = Oracle / Reference
    # ══════════════════════════════════════════════════════════════════════

    PAL = {
        # ── Core data colours (high contrast, CVD-friendly) ────────────
        'blue':         '#2166AC',   # Steel blue
        'orange':       '#E66101',   # Burnt orange
        'green':        '#1B7837',   # Forest green
        'red':          '#D6604D',   # Muted red
        'purple':       '#7B3294',   # Deep purple
        'teal':         '#018571',   # Dark teal
        'gold':         '#DFC27D',   # Warm gold
        'slate':        '#636363',   # Neutral grey

        # ── Semantic mapping ───────────────────────────────────────────
        'train':        '#2166AC',
        'val':          '#D6604D',
        'generated':    '#2166AC',
        'reference':    '#969696',
        'epistemic':    '#2166AC',
        'aleatoric':    '#E66101',
        'total_unc':    '#1B7837',
        'oracle':       '#222222',
        'pareto':       '#018571',
        'dominated':    '#D9D9D9',
        'lr':           '#7B3294',
        'grad':         '#E66101',
        'qed':          '#2166AC',
        'sa':           '#D6604D',
        'binding':      '#018571',

        # ── Fill colours (15–25% opacity of parent) ────────────────────
        'train_fill':   '#D1E5F0',
        'val_fill':     '#FDDBC7',
        'gen_fill':     '#D1E5F0',
        'ref_fill':     '#F0F0F0',
        'ep_fill':      '#D1E5F0',
        'al_fill':      '#FEE0B6',
        'tot_fill':     '#D9F0D3',

        # ── UI elements ────────────────────────────────────────────────
        'text':         '#222222',
        'subtext':      '#666666',
        'border':       '#D0D0D0',
        'grid':         '#F5F5F5',
        'bg_subtle':    '#FAFAFA',
        'white':        '#FFFFFF',
    }

    def __init__(self, output_dir: Path, fmt: str = 'both'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.fmt = fmt

    # ══════════════════════════════════════════════════════════════════════
    # Public API
    # ══════════════════════════════════════════════════════════════════════

    def generate_all(self, data) -> List[Path]:
        """Generate all applicable publication figures."""
        paths: List[Path] = []
        with plt.rc_context(self.NATURE_STYLE):
            for gen_fn in [
                self.fig1_training_convergence,
                self.fig2_uncertainty_calibration,
                self.fig3_generation_quality,
                self.fig4_multiobjective,
                self.fig5_drug_likeness,
                self.fig6_multitarget,
                self.fig7_geometry,
                self.fig8_similarity_metrics,
            ]:
                try:
                    result = gen_fn(data)
                    if result:
                        paths.extend(result if isinstance(result, list) else [result])
                except Exception as e:
                    logger.error(f"{gen_fn.__name__} failed: {e}", exc_info=True)
        logger.info(f"Generated {len(paths)} publication figure files")
        return paths

    # ══════════════════════════════════════════════════════════════════════
    # Figure 1 — Training Convergence & Diagnostics  (2×2)
    # ══════════════════════════════════════════════════════════════════════

    def fig1_training_convergence(self, data) -> Optional[List[Path]]:
        if not data.has_training_data():
            logger.warning("Fig 1: No training data — skipping")
            return None

        m = data.training_metrics
        epochs      = np.array(m.get('epochs', []))
        train_loss  = np.array(m.get('train_loss', []))
        val_loss    = np.array(m.get('val_loss', []))
        lr          = np.array(m.get('learning_rates', []))
        grad_norms  = np.array(m.get('gradient_norms', []))
        epoch_times = np.array(m.get('epoch_times', []))

        fig, axes = self._make_figure(2, 2, figsize=(11, 8.5))

        # ── A  Loss curves ─────────────────────────────────────────────
        ax = axes[0, 0]
        self._label(ax, 'A')
        if len(train_loss) > 0:
            e = epochs[:len(train_loss)]
            ax.semilogy(e, train_loss, color=self.PAL['train'], lw=2.2,
                        label='Train', zorder=3)
        if len(val_loss) > 0:
            e = epochs[:len(val_loss)]
            ax.semilogy(e, val_loss, color=self.PAL['val'], lw=2.2,
                        label='Validation', zorder=3)
            best = int(np.argmin(val_loss))
            ax.axvline(epochs[best], color=self.PAL['border'], ls='--',
                       lw=1.0, zorder=1, alpha=0.7)
            ax.plot(epochs[best], val_loss[best], 'o', color=self.PAL['val'],
                    markersize=9, markeredgecolor='white', markeredgewidth=1.5,
                    zorder=5)
            self._stat_box(ax, f'Best = {val_loss[best]:.4f}\nEpoch {epochs[best]}',
                           loc='upper right')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (log scale)')
        ax.legend(loc='upper right', framealpha=0.9)
        self._style_ax(ax)

        # ── B  Learning-rate schedule ──────────────────────────────────
        ax = axes[0, 1]
        self._label(ax, 'B')
        if len(lr) > 0 and np.any(lr > 0):
            e = epochs[:len(lr)]
            ax.plot(e, lr, color=self.PAL['lr'], lw=2.2, zorder=3)
            ax.fill_between(e, 0, lr, alpha=0.10, color=self.PAL['lr'])
            peak = int(np.argmax(lr))
            if 0 < peak < len(lr) - 1:
                ax.axvline(epochs[peak], color=self.PAL['border'], ls='--',
                           lw=1.0, alpha=0.6)
                ax.annotate('warmup', xy=(epochs[peak], lr[peak]),
                            xytext=(epochs[peak] + 2, lr[peak] * 0.88),
                            fontsize=10, color=self.PAL['subtext'],
                            arrowprops=dict(arrowstyle='->', color=self.PAL['subtext'],
                                            lw=0.8))
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Learning Rate')
            ax.ticklabel_format(axis='y', style='scientific', scilimits=(-3, -3))
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'Learning rate\nnot recorded')

        # ── C  Gradient norms ──────────────────────────────────────────
        ax = axes[1, 0]
        self._label(ax, 'C')
        if len(grad_norms) > 0 and np.any(grad_norms > 0):
            e = epochs[:len(grad_norms)]
            # Plot raw with low opacity + EMA smoothed
            ax.plot(e, grad_norms, color=self.PAL['grad'], lw=1.0,
                    alpha=0.35, zorder=2)
            if len(grad_norms) > 3:
                smooth = self._ema(grad_norms, alpha=0.92)
                ax.plot(e, smooth, color=self.PAL['grad'], lw=2.2,
                        zorder=3, label='EMA smoothed')
            max_gn = float(m.get('max_grad_norm', 0))
            if max_gn > 0:
                ax.axhline(max_gn, color=self.PAL['red'], ls='--', lw=1.2,
                           label=f'Clip = {max_gn}', zorder=4)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Gradient Norm')
            ax.legend(loc='upper right', framealpha=0.9)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'Gradient norms\nnot recorded')

        # ── D  Throughput & timing ─────────────────────────────────────
        ax = axes[1, 1]
        self._label(ax, 'D')
        times = epoch_times if len(epoch_times) > 0 else None
        perf_times = None
        throughputs = None

        if data.performance_logs:
            perf_times = np.array([
                p.get('epoch_time_sec', p.get('epoch_time', 0))
                for p in data.performance_logs
            ])
            throughputs = np.array([
                p.get('throughput_samples_per_sec', p.get('throughput', 0))
                for p in data.performance_logs
            ])

        show_times = times if (times is not None and np.any(times > 0)) else None
        if show_times is None and perf_times is not None and np.any(perf_times > 0):
            show_times = perf_times

        if show_times is not None:
            e = np.arange(1, len(show_times) + 1)
            ax.fill_between(e, 0, show_times, alpha=0.10, color=self.PAL['train'])
            ax.plot(e, show_times, color=self.PAL['train'], lw=2.2, zorder=3)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Time (s)', color=self.PAL['train'])
            ax.tick_params(axis='y', colors=self.PAL['train'])

            if throughputs is not None and np.any(throughputs > 0):
                ax2 = ax.twinx()
                ax2.plot(np.arange(1, len(throughputs) + 1), throughputs,
                         color=self.PAL['teal'], lw=2.2, ls='--', zorder=3)
                ax2.set_ylabel('Samples / s', color=self.PAL['teal'])
                ax2.tick_params(axis='y', colors=self.PAL['teal'])
                ax2.spines['right'].set_visible(True)
                ax2.spines['right'].set_linewidth(1.2)
                ax2.spines['right'].set_color(self.PAL['teal'])
                ax2.spines['top'].set_visible(False)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'Timing data\nnot recorded')

        return self._finalize(fig, 'fig1_training_convergence')

    # ══════════════════════════════════════════════════════════════════════
    # Figure 2 — Uncertainty Calibration  (2×2)  
    # ══════════════════════════════════════════════════════════════════════

    def fig2_uncertainty_calibration(self, data) -> Optional[List[Path]]:
        if not data.has_generation_data():
            logger.warning("Fig 2: No generation data — skipping")
            return None

        fig, axes = self._make_figure(2, 2, figsize=(11, 8.5))

        has_unc  = data.has_uncertainty_data()
        has_surr = data.has_surrogate_data()
        has_gt   = data.ground_truth_properties is not None

        can_calibrate = has_surr and has_gt and has_unc
        errors = valid = None
        if can_calibrate:
            errors = np.abs(
                data.surrogate_predictions['qed_predicted']
                - data.ground_truth_properties['qed']
            )
            valid = ~(np.isnan(errors) | np.isnan(
                data.surrogate_predictions['qed_predicted']))
            if valid.sum() < 3:
                can_calibrate = False

        # ── A  Confidence curve (Scalia-style) ─────────────────────────
        ax = axes[0, 0]
        self._label(ax, 'A')
        if can_calibrate:
            unc = data.uncertainty_data
            n = min(len(errors), len(unc.get('total', [])))
            if n >= 3:
                e = errors[:n][valid[:n]]
                curves = [
                    (unc.get('epistemic', unc['total'])[:n][valid[:n]],
                     'Epistemic', self.PAL['epistemic'], 2.2),
                    (unc.get('aleatoric', unc['total'])[:n][valid[:n]],
                     'Aleatoric', self.PAL['aleatoric'], 2.2),
                    (unc['total'][:n][valid[:n]],
                     'Total', self.PAL['total_unc'], 2.2),
                ]
                for u, lbl, col, lw in curves:
                    pcts, maes, auco = self._compute_confidence_curve(u, e)
                    ax.plot(pcts, maes, color=col, lw=lw,
                            label=f'{lbl}', zorder=3)

                # Oracle (dashed black)
                pcts_o, maes_o, _ = self._compute_confidence_curve(e, e)
                ax.plot(pcts_o, maes_o, color=self.PAL['oracle'], ls='--',
                        lw=1.5, label='Best (oracle)', zorder=2)

                ax.set_xlabel('Percentile')
                ax.set_ylabel('MAE')
                ax.legend(loc='upper left', fontsize=10, framealpha=0.95)
                self._style_ax(ax)
            else:
                self._empty_panel(ax, 'Insufficient data\nfor confidence curve')
        else:
            self._empty_panel(ax, 'Requires uncertainty +\nsurrogate predictions')

        # ── B  Calibration plot ────────────────────────────────────────
        ax = axes[0, 1]
        self._label(ax, 'B')
        if can_calibrate:
            unc = data.uncertainty_data
            n = min(len(errors), len(unc.get('total', [])))
            if n >= 3:
                e = errors[:n][valid[:n]]
                u_t = unc['total'][:n][valid[:n]]
                rhos, covs, ece = self._compute_calibration(u_t, e)

                # Tolerance band ±10%
                ax.fill_between([0, 1], [-0.1, 0.9], [0.1, 1.1],
                                color=self.PAL['grid'], alpha=0.4, lw=0,
                                label='±10% band')
                # Perfect diagonal
                ax.plot([0, 1], [0, 1], color=self.PAL['oracle'], ls='--',
                        lw=1.5, zorder=2)
                # Model curve
                ax.plot(rhos, covs, color=self.PAL['total_unc'], lw=2.5,
                        marker='o', markersize=6, markeredgecolor='white',
                        markeredgewidth=1.0, zorder=4)
                self._stat_box(ax, f'ECE = {ece:.3f}', loc='lower right')
                ax.set_xlabel(r'Expected confidence $\rho$')
                ax.set_ylabel('Empirical coverage')
                ax.set_xlim(-0.02, 1.02)
                ax.set_ylim(-0.02, 1.02)
                ax.set_aspect('equal')
                self._style_ax(ax)
            else:
                self._empty_panel(ax, 'Insufficient data\nfor calibration')
        else:
            self._empty_panel(ax, 'Requires uncertainty +\nsurrogate predictions')

        # ── C  Error-based calibration (ENCE) ──────────────────────────
        ax = axes[1, 0]
        self._label(ax, 'C')
        if can_calibrate:
            unc = data.uncertainty_data
            n = min(len(errors), len(unc.get('total', [])))
            if n >= 5:
                e = errors[:n][valid[:n]]
                u_t = unc['total'][:n][valid[:n]]
                sv, rm, ence = self._compute_error_calibration(u_t, e)

                lim = max(sv.max(), rm.max()) * 1.18 + 1e-6
                ax.plot([0, lim], [0, lim], color=self.PAL['oracle'], ls='--',
                        lw=1.5, zorder=2)
                ax.scatter(sv, rm, s=80, color=self.PAL['total_unc'],
                           edgecolors='white', linewidths=1.0, zorder=4)
                order = np.argsort(sv)
                ax.plot(sv[order], rm[order], color=self.PAL['total_unc'],
                        alpha=0.4, lw=1.2, zorder=3)
                self._stat_box(ax, f'ENCE = {ence:.3f}', loc='upper left')
                ax.set_xlabel(r'Predicted $\sqrt{\mathrm{E}[\sigma^2]}$')
                ax.set_ylabel('Observed RMSE')
                ax.set_xlim(0, lim)
                ax.set_ylim(0, lim)
                ax.set_aspect('equal')
                self._style_ax(ax)
            else:
                self._empty_panel(ax, 'Insufficient data\nfor ENCE analysis')
        else:
            self._empty_panel(ax, 'Requires uncertainty +\nsurrogate predictions')

        # ── D  Uncertainty evolution / KDE ─────────────────────────────
        ax = axes[1, 1]
        self._label(ax, 'D')
        if has_unc and data.uncertainty_data.get('evolution_data') is not None:
            evo = data.uncertainty_data['evolution_data']
            ts = np.array(evo.get('timesteps', []))

            if len(ts) > 0:
                has_decomposed = ('epistemic_mean' in evo
                                  and len(evo['epistemic_mean']) > 0)
                if has_decomposed:
                    ep  = np.array(evo['epistemic_mean'])
                    al  = np.array(evo['aleatoric_mean'])
                    tot = np.array(evo.get('total_mean', ep + al))

                    ax.fill_between(ts, 0, al, alpha=0.15,
                                    color=self.PAL['aleatoric'], lw=0)
                    ax.fill_between(ts, al, tot, alpha=0.15,
                                    color=self.PAL['epistemic'], lw=0)
                    ax.plot(ts, al, color=self.PAL['aleatoric'], lw=2.2,
                            label='Aleatoric')
                    ax.plot(ts, ep, color=self.PAL['epistemic'], lw=2.2,
                            label='Epistemic')
                    ax.plot(ts, tot, color=self.PAL['total_unc'], lw=2.5,
                            label='Total')
                else:
                    vals = np.array(evo.get('values', []))
                    if vals.size > 0:
                        means = (np.nanmean(vals, axis=0) if vals.ndim == 2
                                 else vals)
                        ax.fill_between(ts, 0, means, alpha=0.12,
                                        color=self.PAL['total_unc'], lw=0)
                        ax.plot(ts, means, color=self.PAL['total_unc'],
                                lw=2.5, label='Total')

                ax.set_xlabel(r'Diffusion timestep $t$  (T $\rightarrow$ 0)')
                ax.set_ylabel('Mean uncertainty')
                ax.legend(loc='upper left', fontsize=10, framealpha=0.95)
                if len(ts) > 1:
                    ax.invert_xaxis()
                self._style_ax(ax)
            else:
                self._empty_panel(ax, 'No evolution data\nrecorded')
        elif has_unc:
            unc = data.uncertainty_data
            ax_drawn = False
            for key, lbl, col, fc in [
                ('epistemic', 'Epistemic', self.PAL['epistemic'],
                 self.PAL['ep_fill']),
                ('aleatoric', 'Aleatoric', self.PAL['aleatoric'],
                 self.PAL['al_fill']),
                ('total', 'Total', self.PAL['total_unc'],
                 self.PAL['tot_fill']),
            ]:
                vals = np.array(unc.get(key, []))
                vals = vals[~np.isnan(vals)]
                if len(vals) > 1:
                    self._kde_fill(ax, vals, color=col, fill_color=fc,
                                   label=lbl, lw=2.0)
                    ax_drawn = True
            if ax_drawn:
                ax.set_xlabel('Uncertainty')
                ax.set_ylabel('Density')
                ax.legend(fontsize=10, framealpha=0.95)
                self._style_ax(ax)
            else:
                self._empty_panel(ax, 'No uncertainty data')
        else:
            self._empty_panel(ax, 'No uncertainty data\nrecorded')

        return self._finalize(fig, 'fig2_uncertainty_calibration')

    # ══════════════════════════════════════════════════════════════════════
    # Figure 3 — Generation Quality  (2×2)
    # ══════════════════════════════════════════════════════════════════════

    def fig3_generation_quality(self, data) -> Optional[List[Path]]:
        if not data.has_generation_data():
            logger.warning("Fig 3: No generation data — skipping")
            return None

        fig = plt.figure(figsize=(11, 9))
        gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.35,
                               left=0.09, right=0.96, top=0.94, bottom=0.08)

        props = data.molecular_properties
        ref_props = None
        if data.has_reference_data():
            ref_props = self._compute_ref_properties(data.reference_smiles)

        # ── A  Property distributions (2×2 inset) ─────────────────────
        gs_inner = gridspec.GridSpecFromSubplotSpec(
            2, 2, subplot_spec=gs[0, 0], hspace=0.60, wspace=0.55)

        if props:
            for idx, (key, label, unit) in enumerate([
                ('mw', 'MW', 'Da'), ('logp', 'LogP', ''),
                ('qed', 'QED', ''), ('tpsa', 'TPSA', r'Å²'),
            ]):
                ax_in = fig.add_subplot(gs_inner[idx // 2, idx % 2])
                if idx == 0:
                    self._label(ax_in, 'A')

                vals = np.array(props.get(key, []), dtype=float)
                vals = vals[~np.isnan(vals)]

                if len(vals) > 1:
                    self._kde_fill(ax_in, vals,
                                   color=self.PAL['generated'],
                                   fill_color=self.PAL['gen_fill'],
                                   label='Generated', lw=1.8, alpha_fill=0.30)
                    ax_in.axvline(np.mean(vals), color=self.PAL['generated'],
                                  ls='--', lw=1.0, alpha=0.5)

                    if ref_props and key in ref_props:
                        rv = np.array(ref_props[key], dtype=float)
                        rv = rv[~np.isnan(rv)]
                        if len(rv) > 1:
                            self._kde_fill(ax_in, rv,
                                           color=self.PAL['reference'],
                                           fill_color=self.PAL['ref_fill'],
                                           label='Reference', lw=1.5,
                                           alpha_fill=0.18)
                            try:
                                from scipy.stats import ks_2samp
                                _, pval = ks_2samp(vals, rv)
                                self._stat_box(ax_in, f'KS p={pval:.2e}',
                                               loc='upper right', fontsize=8)
                            except ImportError:
                                pass

                xl = f'{label} ({unit})' if unit else label
                ax_in.set_xlabel(xl, fontsize=9)
                ax_in.set_ylabel('Density', fontsize=9)
                ax_in.tick_params(labelsize=8)
                self._style_ax(ax_in, grid=False)
        else:
            ax_placeholder = fig.add_subplot(gs[0, 0])
            self._label(ax_placeholder, 'A')
            self._empty_panel(ax_placeholder, 'No molecular\nproperties computed')

        # ── B  Ring-size distribution ──────────────────────────────────
        ax = fig.add_subplot(gs[0, 1])
        self._label(ax, 'B')
        if props and props.get('ring_sizes'):
            gen_dist = self._compute_ring_distribution_from_sizes(
                props['ring_sizes'])
            sizes = sorted(gen_dist.keys()) or list(range(3, 10))
            gen_v = np.array([gen_dist.get(s, 0) for s in sizes])
            x = np.arange(len(sizes))
            width = 0.35

            ax.bar(x - width / 2 * (1 if ref_props else 0), gen_v, width,
                   color=self.PAL['generated'], edgecolor='white',
                   linewidth=0.8, label='Generated', zorder=3)

            if ref_props and ref_props.get('ring_sizes'):
                ref_dist = self._compute_ring_distribution_from_sizes(
                    ref_props['ring_sizes'])
                ref_v = np.array([ref_dist.get(s, 0) for s in sizes])
                ax.bar(x + width / 2, ref_v, width,
                       color=self.PAL['reference'], edgecolor='white',
                       linewidth=0.8, label='Reference', zorder=3)
                kl = self._kl_divergence(gen_v, ref_v)
                self._stat_box(ax, f'$D_{{KL}}$ = {kl:.3f}',
                               loc='upper right')

            ax.set_xticks(x)
            ax.set_xticklabels(sizes)
            ax.set_xlabel('Ring size')
            ax.set_ylabel('Proportion')
            ax.legend(fontsize=10, framealpha=0.95)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No ring size data')

        # ── C  Chemical space (PCA for small N, t-SNE for large) ────────
        ax = fig.add_subplot(gs[1, 0])
        self._label(ax, 'C')
        if data.generated_mols and len(data.generated_mols) >= 3:
            try:
                gen_fps = self._compute_fingerprints(data.generated_mols)
                ref_fps = None
                if data.has_reference_data():
                    from rdkit import Chem
                    rm = [Chem.MolFromSmiles(s) for s in data.reference_smiles]
                    rm = [m for m in rm if m is not None]
                    if len(rm) >= 3:
                        ref_fps = self._compute_fingerprints(rm)

                if gen_fps is not None:
                    all_fps = gen_fps
                    n_gen = len(gen_fps)
                    if ref_fps is not None:
                        all_fps = np.vstack([gen_fps, ref_fps])

                    n_tot = len(all_fps)

                    # Use PCA for small samples, t-SNE for larger
                    if n_tot < 30:
                        from sklearn.decomposition import PCA
                        coords = PCA(n_components=2,
                                     random_state=42).fit_transform(all_fps)
                        method = 'PCA'
                    else:
                        from sklearn.manifold import TSNE
                        perp = min(30, max(2, n_tot // 4))
                        perp = min(perp, n_tot - 1)
                        coords = TSNE(n_components=2, perplexity=perp,
                                      random_state=42,
                                      n_iter=1000).fit_transform(all_fps)
                        method = 't-SNE'

                    if ref_fps is not None:
                        ax.scatter(coords[n_gen:, 0], coords[n_gen:, 1],
                                   c=self.PAL['reference'], s=12, alpha=0.25,
                                   edgecolors='none', label='Reference',
                                   rasterized=True)
                    ax.scatter(coords[:n_gen, 0], coords[:n_gen, 1],
                               c=self.PAL['generated'], s=35, alpha=0.75,
                               edgecolors='white', linewidths=0.5,
                               label='Generated', zorder=3)

                    ax.set_xlabel(f'{method} 1')
                    ax.set_ylabel(f'{method} 2')
                    ax.legend(fontsize=10, loc='best', markerscale=1.5,
                              framealpha=0.95)
                    ax.set_xticklabels([])
                    ax.set_yticklabels([])
                    self._style_ax(ax, grid=False)
                else:
                    self._empty_panel(ax, 'Fingerprint\ncomputation failed')
            except ImportError as e:
                self._empty_panel(ax, f'Missing dep:\n{str(e)[:35]}')
        else:
            n = len(data.generated_mols) if data.generated_mols else 0
            self._empty_panel(ax, f'Need ≥3 molecules\nfor embedding (have {n})')

        # ── D  Scaffold diversity ──────────────────────────────────────
        ax = fig.add_subplot(gs[1, 1])
        self._label(ax, 'D')
        if data.generated_mols:
            sc = self._compute_scaffold_counts(data.generated_mols)
            if sc:
                top = sorted(sc.items(), key=lambda x: x[1],
                             reverse=True)[:10]
                labels = [s[:16] + '…' if len(s) > 16 else s for s, _ in top]
                counts = [c for _, c in top]
                y = np.arange(len(labels))

                max_c = max(counts) if counts else 1
                colors = [self._blend(self.PAL['gen_fill'],
                                      self.PAL['generated'], c / max_c)
                          for c in counts]
                ax.barh(y, counts, color=colors, edgecolor='white',
                        linewidth=0.8, height=0.72, zorder=3)
                ax.set_yticks(y)
                ax.set_yticklabels(labels, fontsize=8, fontfamily='monospace')
                ax.set_xlabel('Count')
                ax.invert_yaxis()

                n_u = len(sc)
                n_t = sum(sc.values())
                div = n_u / max(n_t, 1)
                self._stat_box(ax,
                               f'{n_u} scaffolds / {n_t} mols\n'
                               f'Diversity = {div:.2f}',
                               loc='lower right')
                self._style_ax(ax)
            else:
                self._empty_panel(ax, 'No scaffolds found')
        else:
            self._empty_panel(ax, 'No molecules generated')

        return self._finalize_fig(fig, 'fig3_generation_quality')

    # ══════════════════════════════════════════════════════════════════════
    # Figure 4 — Multi-Objective Optimisation  (2×2)
    # ══════════════════════════════════════════════════════════════════════

    def fig4_multiobjective(self, data) -> Optional[List[Path]]:
        if not data.has_generation_data():
            logger.warning("Fig 4: No generation data — skipping")
            return None

        fig, axes = self._make_figure(2, 2, figsize=(11, 8.5))

        props = data.molecular_properties
        has_gt = data.ground_truth_properties is not None
        has_scores = (data.per_molecule_scores is not None
                      and len(data.per_molecule_scores) > 0)

        # ── A  Pareto front ────────────────────────────────────────────
        ax = axes[0, 0]
        self._label(ax, 'A')
        if has_gt:
            qed_raw = data.ground_truth_properties.get('qed')
            sa_raw = data.ground_truth_properties.get('sa')
            if (qed_raw is not None and sa_raw is not None
                    and len(qed_raw) >= 2):
                ok = ~(np.isnan(qed_raw) | np.isnan(sa_raw))
                qv, sv = qed_raw[ok], sa_raw[ok]
                if len(qv) >= 2:
                    pareto = self._compute_pareto_front(qv, sv)

                    ax.scatter(qv[~pareto], sv[~pareto],
                               c=self.PAL['dominated'], s=18, alpha=0.35,
                               edgecolors='none', rasterized=True)
                    ax.scatter(qv[pareto], sv[pareto],
                               c=self.PAL['pareto'], s=65, edgecolors='white',
                               linewidths=1.0, zorder=4)

                    if np.any(pareto):
                        pq, ps = qv[pareto], sv[pareto]
                        order = np.argsort(pq)
                        ax.plot(pq[order], ps[order], color=self.PAL['pareto'],
                                lw=2.5, zorder=5, label='Pareto front')
                        ax.fill_between(pq[order], ps[order],
                                        ps.max() * 1.05,
                                        alpha=0.06, color=self.PAL['pareto'])
                        self._stat_box(
                            ax,
                            f'{pareto.sum()} Pareto-optimal\n/ {len(qv)} total',
                            loc='upper right')

                    ax.set_xlabel('QED  →  higher is better')
                    ax.set_ylabel('SA Score  →  lower is better')
                    ax.legend(fontsize=10, loc='lower left', framealpha=0.95)
                    self._style_ax(ax)
                else:
                    self._empty_panel(ax, 'Insufficient molecules\n'
                                          'for Pareto analysis')
            else:
                self._empty_panel(ax, 'Missing QED / SA data')
        else:
            self._empty_panel(ax, 'No molecular properties\navailable')

        # ── B  Objective distributions (violin + box + strip) ──────────
        ax = axes[0, 1]
        self._label(ax, 'B')
        if has_gt:
            qed_raw = data.ground_truth_properties['qed']
            sa_raw  = data.ground_truth_properties['sa']

            violin_data, vlabels, colors, fill_colors = [], [], [], []
            for vals, lbl, col, fc in [
                (qed_raw, 'QED', self.PAL['qed'], self.PAL['ep_fill']),
                (sa_raw, 'SA (inv)', self.PAL['sa'], self.PAL['al_fill']),
            ]:
                v = vals[~np.isnan(vals)]
                if lbl == 'SA (inv)':
                    v = 10.0 - v
                if len(v) > 0:
                    violin_data.append(v)
                    vlabels.append(lbl)
                    colors.append(col)
                    fill_colors.append(fc)

            if len(violin_data) >= 1:
                parts = ax.violinplot(violin_data, showmedians=False,
                                      showextrema=False)
                for i, pc in enumerate(parts['bodies']):
                    pc.set_facecolor(fill_colors[i])
                    pc.set_edgecolor(colors[i])
                    pc.set_linewidth(1.2)
                    pc.set_alpha(0.55)

                bp = ax.boxplot(
                    violin_data,
                    positions=range(1, len(violin_data) + 1),
                    widths=0.14, patch_artist=True,
                    showfliers=False, zorder=3)
                for i, (box, med) in enumerate(
                        zip(bp['boxes'], bp['medians'])):
                    box.set_facecolor(colors[i])
                    box.set_edgecolor('white')
                    box.set_linewidth(0.8)
                    box.set_alpha(0.9)
                    med.set_color('white')
                    med.set_linewidth(1.5)
                for w in bp['whiskers'] + bp['caps']:
                    w.set_color(self.PAL['subtext'])
                    w.set_linewidth(0.7)

                for i, vd in enumerate(violin_data):
                    jitter = np.random.default_rng(42).normal(0, 0.04,
                                                               len(vd))
                    ax.scatter(np.full_like(vd, i + 1) + jitter, vd,
                               s=6, alpha=0.25, color=colors[i],
                               edgecolors='none', zorder=2, rasterized=True)

                ax.set_xticks(range(1, len(vlabels) + 1))
                ax.set_xticklabels(vlabels)
                ax.set_ylabel('Score')
                self._style_ax(ax)
            else:
                self._empty_panel(ax, 'No property data\nfor distributions')
        else:
            self._empty_panel(ax, 'No molecular properties')

        # ── C  Rejection effectiveness ─────────────────────────────────
        ax = axes[1, 0]
        self._label(ax, 'C')
        if data.rejection_effectiveness is not None:
            eff = data.rejection_effectiveness
            rates = np.array(eff.get('rejection_rates', []))
            improvements = np.array(eff.get('improvements', []))
            if len(rates) > 0 and len(improvements) > 0:
                pos = improvements.copy()
                pos[pos < 0] = 0
                ax.fill_between(rates, 0, pos, alpha=0.12,
                                color=self.PAL['qed'], lw=0)
                ax.plot(rates, improvements, color=self.PAL['qed'], lw=2.2,
                        marker='o', markersize=6, markeredgecolor='white',
                        markeredgewidth=1.0, zorder=4)
                ax.axhline(0, color=self.PAL['border'], ls='-', lw=0.8)

                prop_name = eff.get('property_name', 'QED')
                ax.set_xlabel('Rejection rate (%)')
                ax.set_ylabel(f'Improvement in {prop_name} (%)')
                if 'n_samples' in eff:
                    self._stat_box(ax, f'n = {eff["n_samples"]}',
                                   loc='upper left')
                self._style_ax(ax)
            else:
                self._empty_panel(ax, 'No rejection data')
        else:
            self._empty_panel(ax, 'Requires uncertainty-guided\ngeneration')

        # ── D  ADMET radar ─────────────────────────────────────────────
        ax = axes[1, 1]
        self._label(ax, 'D')
        if has_scores and data.per_molecule_scores.get('admet'):
            admet = data.per_molecule_scores['admet']
            safety = ['herg', 'ames', 'hia_hou', 'bbb_martins',
                       'bioavailability_ma', 'dili']
            avail = [ep for ep in safety if ep in admet]
            if not avail:
                avail = list(admet.keys())[:6]

            if len(avail) >= 3:
                self._draw_radar(ax, admet, avail, data)
            else:
                self._empty_panel(ax, 'Insufficient ADMET\nendpoints')
        else:
            self._empty_panel(ax, 'Requires surrogate\nADMET predictions')

        return self._finalize(fig, 'fig4_multiobjective')

    # ══════════════════════════════════════════════════════════════════════
    # Figure 5 — Drug-Likeness & Lead Assessment  (2×3)
    # ══════════════════════════════════════════════════════════════════════

    def fig5_drug_likeness(self, data) -> Optional[List[Path]]:
        if not data.has_generation_data():
            logger.warning("Fig 5: No generation data — skipping")
            return None

        fig, axes = self._make_figure(2, 3, figsize=(16, 10))

        props = data.molecular_properties
        mols  = data.generated_mols
        smiles = data.generated_smiles

        # ── A  Lipinski compliance ─────────────────────────────────────
        ax = axes[0, 0]
        self._label(ax, 'A')
        if props:
            self._draw_lipinski(ax, props)
        else:
            self._empty_panel(ax, 'No property data')

        # ── B  Property correlation heatmap ────────────────────────────
        ax = axes[0, 1]
        self._label(ax, 'B')
        if props:
            self._draw_correlation_heatmap(ax, props)
        else:
            self._empty_panel(ax, 'No property data')

        # ── C  NPR shape plot ──────────────────────────────────────────
        ax = axes[0, 2]
        self._label(ax, 'C')
        if mols:
            self._draw_npr_plot(ax, mols, data)
        else:
            self._empty_panel(ax, 'No molecules\nfor 3D analysis')

        # ── D  QED vs SA scatter ───────────────────────────────────────
        ax = axes[1, 0]
        self._label(ax, 'D')
        if props and 'qed' in props and len(props['qed']) > 0:
            qed_v = np.array(props['qed'], dtype=float)
            mw_v  = np.array(props.get('mw', [0] * len(qed_v)), dtype=float)
            sa_v  = None
            if data.ground_truth_properties is not None:
                sa_v = data.ground_truth_properties.get('sa')

            ok = ~np.isnan(qed_v)
            if sa_v is not None:
                ok &= ~np.isnan(sa_v)

            if sa_v is not None and ok.sum() >= 2:
                sc = ax.scatter(qed_v[ok], sa_v[ok], c=mw_v[ok],
                                cmap='viridis', s=30, alpha=0.7,
                                edgecolors='white', linewidths=0.4, zorder=3)
                cb = plt.colorbar(sc, ax=ax, shrink=0.78, pad=0.02,
                                  aspect=25)
                cb.set_label('MW (Da)', fontsize=10)
                cb.outline.set_linewidth(0.6)
                cb.ax.tick_params(labelsize=9, width=0.6)
            elif ok.sum() >= 1:
                ax.scatter(qed_v[ok], np.zeros(ok.sum()),
                           c=self.PAL['generated'], s=25, alpha=0.6)

            ax.set_xlabel('QED')
            ax.set_ylabel('SA Score')
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No QED / SA data')

        # ── E  Diversity metrics ───────────────────────────────────────
        ax = axes[1, 1]
        self._label(ax, 'E')
        if smiles:
            self._draw_diversity_metrics(ax, smiles, mols)
        else:
            self._empty_panel(ax, 'No SMILES for\ndiversity analysis')

        # ── F  empty / placeholder ─────────────────────────────────────
        ax = axes[1, 2]
        ax.axis('off')

        return self._finalize(fig, 'fig5_drug_likeness')

    # ══════════════════════════════════════════════════════════════════════
    # Figure 6 — Multi-Target Selectivity  (2×2)
    # ══════════════════════════════════════════════════════════════════════

    def fig6_multitarget(self, data) -> Optional[List[Path]]:
        if not data.has_multitarget_data():
            logger.info("Fig 6: No multi-target data — skipping")
            return None

        sel = data.selectivity_data

        # New format: cross-docking data with conditions
        conditions = sel.get('conditions', {})
        target_names = sel.get('target_names', ['Target 1', 'Target 2'])
        t1, t2 = target_names[0], target_names[1]

        if conditions:
            return self._fig6_cross_docking(sel, conditions, t1, t2)

        # Legacy format (single-condition selectivity_data)
        return self._fig6_legacy(data, sel)

    def _fig6_cross_docking(self, sel, conditions, t1, t2) -> List[Path]:
        """Multi-target figure from cross-docking data with multiple conditions."""
        fig, axes = self._make_figure(2, 2, figsize=(11, 8.5))

        cond_colors = {
            list(conditions.keys())[0]: self.PAL['blue'],
            list(conditions.keys())[1]: self.PAL['orange'] if len(conditions) > 1 else self.PAL['blue'],
        }
        if len(conditions) > 2:
            cond_colors[list(conditions.keys())[2]] = self.PAL['green']

        # ── A  Vina scatter: Target 1 vs Target 2 (colored by condition) ─
        ax = axes[0, 0]
        self._label(ax, 'A')
        has_data = False
        for i, (label, cond) in enumerate(conditions.items()):
            v1 = np.array(cond.get('vina_t1', []), dtype=float)
            v2 = np.array(cond.get('vina_t2', []), dtype=float)
            if len(v1) > 0 and len(v2) > 0:
                n = min(len(v1), len(v2))
                color = list(cond_colors.values())[i] if i < len(cond_colors) else self.PAL['slate']
                ax.scatter(v1[:n], v2[:n], c=color, s=35,
                           alpha=0.7, edgecolors='white', linewidths=0.5,
                           label=label, zorder=3)
                has_data = True

        if has_data:
            all_v = []
            for cond in conditions.values():
                all_v.extend(cond.get('vina_t1', []))
                all_v.extend(cond.get('vina_t2', []))
            if all_v:
                mn, mx = min(all_v), max(all_v)
                pad = 0.5
                ax.plot([mn - pad, mx + pad], [mn - pad, mx + pad],
                        color=self.PAL['oracle'], ls='--', lw=1.2, alpha=0.6)
            ax.set_xlabel(f'Vina {t1} (kcal/mol)')
            ax.set_ylabel(f'Vina {t2} (kcal/mol)')
            ax.legend(fontsize=9, framealpha=0.9)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No Vina cross-docking data')

        # ── B  ΔΔG distribution per condition ────────────────────────────
        ax = axes[0, 1]
        self._label(ax, 'B')
        has_ddg = False
        for i, (label, cond) in enumerate(conditions.items()):
            ddg = np.array(cond.get('ddg_values', []), dtype=float)
            if len(ddg) > 1:
                color = list(cond_colors.values())[i] if i < len(cond_colors) else self.PAL['slate']
                self._kde_fill(ax, ddg, color=color,
                               fill_color=color, label=label,
                               lw=2.0, alpha_fill=0.15)
                has_ddg = True
        if has_ddg:
            ax.axvline(0, color=self.PAL['subtext'], ls=':', lw=1.0)
            ax.set_xlabel(f'$\\Delta\\Delta G$ ({t1} $-$ {t2}) (kcal/mol)')
            ax.set_ylabel('Density')
            ax.legend(fontsize=9, framealpha=0.9)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No ΔΔG data')

        # ── C  Selectivity ratio histogram ───────────────────────────────
        ax = axes[1, 0]
        self._label(ax, 'C')
        has_ratios = False
        for i, (label, cond) in enumerate(conditions.items()):
            ratios = np.array(cond.get('selectivity_ratios', []), dtype=float)
            if len(ratios) > 1:
                color = list(cond_colors.values())[i] if i < len(cond_colors) else self.PAL['slate']
                self._kde_fill(ax, ratios, color=color,
                               fill_color=color, label=label,
                               lw=2.0, alpha_fill=0.15)
                has_ratios = True
        if has_ratios:
            ax.axvline(1.0, color=self.PAL['red'], ls='--', lw=1.5,
                       label='Equal selectivity')
            ax.set_xlabel(f'Selectivity ratio (Vina$_{{{t1}}}$ / Vina$_{{{t2}}}$)')
            ax.set_ylabel('Density')
            ax.legend(fontsize=9, framealpha=0.9)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No selectivity data')

        # ── D  Dual-binding hit rate comparison ──────────────────────────
        ax = axes[1, 1]
        self._label(ax, 'D')
        labels_list = []
        hit_rates = []
        mean_vina = []
        thresholds = [-6.0, -7.0, -8.0]

        for label, cond in conditions.items():
            v1 = np.array(cond.get('vina_t1', []), dtype=float)
            v2 = np.array(cond.get('vina_t2', []), dtype=float)
            n = min(len(v1), len(v2))
            if n > 0:
                v1, v2 = v1[:n], v2[:n]
                labels_list.append(label)
                rates = []
                for thresh in thresholds:
                    dual_hits = np.sum((v1 < thresh) & (v2 < thresh))
                    rates.append(dual_hits / n * 100)
                hit_rates.append(rates)
                mean_vina.append((np.mean(v1), np.mean(v2)))

        if labels_list:
            x = np.arange(len(thresholds))
            width = 0.8 / len(labels_list)
            colors_list = [self.PAL['blue'], self.PAL['orange'], self.PAL['green']]
            for i, (lbl, rates) in enumerate(zip(labels_list, hit_rates)):
                offset = (i - len(labels_list) / 2 + 0.5) * width
                color = colors_list[i % len(colors_list)]
                bars = ax.bar(x + offset, rates, width=width * 0.9,
                              color=color, edgecolor='white', linewidth=0.6,
                              label=lbl, zorder=3)
                for bar, val in zip(bars, rates):
                    if val > 0:
                        ax.text(bar.get_x() + bar.get_width() / 2,
                                bar.get_height() + 1,
                                f'{val:.0f}%', ha='center', va='bottom',
                                fontsize=8, fontweight='medium')

            ax.set_xticks(x)
            ax.set_xticklabels([f'< {t}' for t in thresholds], fontsize=10)
            ax.set_xlabel('Vina threshold (kcal/mol)')
            ax.set_ylabel('Dual-binding hit rate (%)')
            ax.set_ylim(0, 110)
            ax.legend(fontsize=9, framealpha=0.9)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No dual-binding data')

        return self._finalize(fig, 'fig6_multitarget')

    def _fig6_legacy(self, data, sel) -> Optional[List[Path]]:
        """Legacy fig6 for single-condition selectivity_data format."""
        fig, axes = self._make_figure(2, 2, figsize=(11, 8.5))

        ax = axes[0, 0]
        self._label(ax, 'A')
        ratios = np.array(sel.get('selectivity_ratios', []), dtype=float)
        if len(ratios) > 0:
            self._kde_fill(ax, ratios, color=self.PAL['generated'],
                           fill_color=self.PAL['gen_fill'], lw=2.0)
            med = np.median(ratios)
            ax.axvline(med, color=self.PAL['red'], ls='--', lw=1.5)
            self._stat_box(ax, f'Median = {med:.2f}', loc='upper right')
            ax.set_xlabel(r'Selectivity ratio  $K_{d2} / K_{d1}$')
            ax.set_ylabel('Density')
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No selectivity data')

        ax = axes[0, 1]
        self._label(ax, 'B')
        aff1 = np.array(sel.get('target1_affinity', []), dtype=float)
        aff2 = np.array(sel.get('target2_affinity', []), dtype=float)
        if len(aff1) > 0 and len(aff2) > 0:
            ax.scatter(aff1, aff2, c=self.PAL['generated'], s=28,
                       alpha=0.65, edgecolors='white', linewidths=0.4, zorder=3)
            lims = [min(aff1.min(), aff2.min()), max(aff1.max(), aff2.max())]
            ax.plot(lims, lims, color=self.PAL['oracle'], ls='--', lw=1.5)
            ax.set_xlabel('Target 1 affinity')
            ax.set_ylabel('Target 2 affinity')
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No paired affinity data')

        ax = axes[1, 0]
        self._label(ax, 'C')
        ddg = np.array(sel.get('ddg_values', []), dtype=float)
        if len(ddg) > 1:
            self._kde_fill(ax, ddg, color=self.PAL['generated'],
                           fill_color=self.PAL['gen_fill'], lw=2.0)
            ax.axvline(0, color=self.PAL['subtext'], ls=':', lw=1.0)
            ax.set_xlabel(r'$\Delta\Delta G$  (kcal mol$^{-1}$)')
            ax.set_ylabel('Density')
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No ΔΔG data')

        ax = axes[1, 1]
        self._label(ax, 'D')
        ifp = data.interaction_data
        if ifp and 'fingerprints' in ifp:
            fp = np.array(ifp['fingerprints'])
            im = ax.imshow(fp, aspect='auto', cmap='YlOrRd', interpolation='nearest')
            ax.set_xlabel('Interaction type')
            ax.set_ylabel('Molecule')
            cb = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
            cb.outline.set_linewidth(0.6)
            cb.ax.tick_params(labelsize=9, width=0.6)
            self._style_ax(ax, grid=False)
        else:
            self._empty_panel(ax, 'No interaction\nfingerprint data')

        return self._finalize(fig, 'fig6_multitarget')

    # ══════════════════════════════════════════════════════════════════════
    # Figure 7 — Geometry Distribution Quality  (2×3)
    # ══════════════════════════════════════════════════════════════════════

    # Bond type label mapping: "6-6" → "C-C", "6=8" → "C=O", etc.
    _ELEMENT_MAP = {
        '6': 'C', '7': 'N', '8': 'O', '9': 'F', '15': 'P',
        '16': 'S', '17': 'Cl', '35': 'Br', '53': 'I',
    }

    @classmethod
    def _prettify_bond_label(cls, raw_label: str) -> str:
        """Convert '6-6' → 'C-C', '6=8' → 'C=O', '6:7' → 'C:N'."""
        import re
        parts = re.split(r'([=\-:#?:])', raw_label)
        return ''.join(cls._ELEMENT_MAP.get(p, p) for p in parts)

    def fig7_geometry(self, data) -> Optional[List[Path]]:
        if not data.has_geometry_data():
            logger.info("Fig 7: No geometry data — skipping")
            return None

        geo = data.geometry_metrics  # dict of label -> metrics
        labels = list(geo.keys())
        n_cond = len(labels)

        fig, axes = self._make_figure(2, 3, figsize=(16, 9))

        colors = [self.PAL['blue'], self.PAL['orange'], self.PAL['green'],
                  self.PAL['purple']][:n_cond]

        # ── A  Bond Length JSD per type ──────────────────────────────────
        ax = axes[0, 0]
        self._label(ax, 'A')
        all_bt = set()
        for m in geo.values():
            all_bt.update(m.get('bond_length_jsd_per_type', {}).keys())
        bond_types = sorted(all_bt)

        if bond_types:
            display_labels = [self._prettify_bond_label(bt) for bt in bond_types]
            x = np.arange(len(bond_types))
            width = 0.8 / n_cond
            for i, label in enumerate(labels):
                bl_jsd = geo[label].get('bond_length_jsd_per_type', {})
                vals = [bl_jsd.get(bt, 0) or 0 for bt in bond_types]
                offset = (i - n_cond / 2 + 0.5) * width
                ax.bar(x + offset, vals, width=width * 0.9,
                       color=colors[i], edgecolor='white', linewidth=0.5,
                       label=label, zorder=3)
            ax.set_xticks(x)
            ax.set_xticklabels(display_labels, fontsize=9, rotation=45,
                               ha='right')
            ax.set_ylabel('JS Divergence')
            ax.set_title('Bond Length JSD', fontsize=12)
            ax.legend(fontsize=8, framealpha=0.9)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No bond length data')

        # ── B  Summary JSD comparison (grouped bar) ─────────────────────
        ax = axes[0, 1]
        self._label(ax, 'B')
        metric_keys = ['bond_length_jsd_avg', 'bond_angle_jsd_avg']
        metric_labels = ['Bond Length', 'Bond Angle']

        # Add pair distance JSDs
        for m in geo.values():
            pd_jsd = m.get('pair_distance_jsd', {})
            for k in pd_jsd:
                mk = f'pair_{k}'
                if mk not in metric_keys:
                    metric_keys.append(mk)
                    metric_labels.append(f'Pair {k}')
            break

        x = np.arange(len(metric_labels))
        width = 0.8 / n_cond
        for i, label in enumerate(labels):
            vals = []
            for mk in metric_keys:
                if mk.startswith('pair_'):
                    pd_jsd = geo[label].get('pair_distance_jsd', {})
                    v = pd_jsd.get(mk.replace('pair_', ''), 0)
                else:
                    v = geo[label].get(mk, 0)
                vals.append(v or 0)
            offset = (i - n_cond / 2 + 0.5) * width
            ax.bar(x + offset, vals, width=width * 0.9,
                   color=colors[i], edgecolor='white', linewidth=0.5,
                   label=label, zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels(metric_labels, fontsize=9, rotation=20)
        ax.set_ylabel('JS Divergence')
        ax.set_title('Geometry Quality Summary', fontsize=12)
        ax.legend(fontsize=8, framealpha=0.9)
        self._style_ax(ax)

        # ── C  RMSD distribution ────────────────────────────────────────
        ax = axes[0, 2]
        self._label(ax, 'C')
        rmsd_data = []
        rmsd_labels = []
        for i, label in enumerate(labels):
            m = geo[label]
            r_mean = m.get('rmsd_mean')
            r_med = m.get('rmsd_median')
            r_max = m.get('rmsd_max')
            if r_mean is not None:
                rmsd_data.append([r_mean, r_med, r_max])
                rmsd_labels.append(label)

        if rmsd_data:
            rmsd_arr = np.array(rmsd_data)
            x = np.arange(len(rmsd_labels))
            bar_w = 0.25
            for j, (metric_name, col_idx) in enumerate(
                    [('Mean', 0), ('Median', 1), ('Max', 2)]):
                ax.bar(x + j * bar_w - bar_w, rmsd_arr[:, col_idx],
                       width=bar_w * 0.9,
                       color=[colors[labels.index(l)] for l in rmsd_labels],
                       edgecolor='white', linewidth=0.5, zorder=3,
                       alpha=0.5 + 0.2 * j)
                for xi, val in zip(x, rmsd_arr[:, col_idx]):
                    ax.text(xi + j * bar_w - bar_w, val + 0.05,
                            f'{val:.2f}', ha='center', fontsize=7)

            ax.set_xticks(x)
            ax.set_xticklabels(rmsd_labels, fontsize=9)
            ax.set_ylabel('RMSD (Å)')
            ax.set_title('RMSD vs MMFF-Optimized', fontsize=12)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No RMSD data')

        # ── D  Dihedral planarity ───────────────────────────────────────
        ax = axes[1, 0]
        self._label(ax, 'D')
        planar_vals = []
        planar_labels = []
        for label in labels:
            frac = geo[label].get('dihedral_fraction_planar')
            if frac is not None:
                planar_vals.append(frac * 100)
                planar_labels.append(label)

        if planar_vals:
            x = np.arange(len(planar_labels))
            bar_colors = [colors[labels.index(l)] for l in planar_labels]
            bars = ax.bar(x, planar_vals, width=0.6, color=bar_colors,
                          edgecolor='white', linewidth=0.8, zorder=3)
            for bar, val in zip(bars, planar_vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 1,
                        f'{val:.1f}%', ha='center', fontsize=9, fontweight='medium')
            ax.set_xticks(x)
            ax.set_xticklabels(planar_labels, fontsize=10)
            ax.set_ylabel('Fraction planar (%)')
            ax.set_title('Dihedral Planarity', fontsize=12)
            self._style_ax(ax)
        else:
            self._empty_panel(ax, 'No dihedral data')

        # ── E  Molecule stats ───────────────────────────────────────────
        ax = axes[1, 1]
        self._label(ax, 'E')
        stat_keys = ['avg_atoms', 'avg_rings', 'frac_aromatic']
        stat_names = ['Avg Atoms', 'Avg Rings', 'Frac Aromatic']
        stat_data = {}
        for label in labels:
            stat_data[label] = [geo[label].get(k, 0) or 0 for k in stat_keys]

        if stat_data:
            x = np.arange(len(stat_names))
            width = 0.8 / n_cond
            for i, label in enumerate(labels):
                offset = (i - n_cond / 2 + 0.5) * width
                ax.bar(x + offset, stat_data[label], width=width * 0.9,
                       color=colors[i], edgecolor='white', linewidth=0.5,
                       label=label, zorder=3)
            ax.set_xticks(x)
            ax.set_xticklabels(stat_names, fontsize=10)
            ax.set_ylabel('Value')
            ax.set_title('Molecular Statistics', fontsize=12)
            ax.legend(fontsize=8, framealpha=0.9)
            self._style_ax(ax)

        # ── F  (removed) ────────────────────────────────────────────────
        ax = axes[1, 2]
        ax.axis('off')

        return self._finalize(fig, 'fig7_geometry')

    # ══════════════════════════════════════════════════════════════════════
    # Figure 8 — Similarity & Table 2 Metrics  (2×3)
    # ══════════════════════════════════════════════════════════════════════

    def fig8_similarity_metrics(self, data) -> Optional[List[Path]]:
        if not data.has_table2_data():
            logger.info("Fig 8: No Table 2 data — skipping")
            return None

        t2 = data.table2_metrics  # dict of label -> metrics
        labels = list(t2.keys())
        n_cond = len(labels)

        fig, axes = self._make_figure(2, 3, figsize=(16, 9))

        colors = [self.PAL['blue'], self.PAL['orange'], self.PAL['green'],
                  self.PAL['purple']][:n_cond]

        # ── A  Atom & Mol Stability ─────────────────────────────────────
        ax = axes[0, 0]
        self._label(ax, 'A')
        stab_metrics = ['atom_stability', 'mol_stability']
        stab_labels = ['Atom Stability', 'Mol Stability']
        x = np.arange(len(stab_labels))
        width = 0.8 / n_cond
        for i, label in enumerate(labels):
            vals = [t2[label].get(k, 0) * 100 for k in stab_metrics]
            offset = (i - n_cond / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width=width * 0.9,
                          color=colors[i], edgecolor='white', linewidth=0.5,
                          label=label, zorder=3)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 1,
                        f'{val:.1f}', ha='center', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(stab_labels, fontsize=10)
        ax.set_ylabel('Percentage (%)')
        ax.set_ylim(0, 110)
        ax.set_title('Stability Metrics', fontsize=12)
        ax.legend(fontsize=8, framealpha=0.9)
        self._style_ax(ax)

        # ── B  Validity, Uniqueness, Novelty ────────────────────────────
        ax = axes[0, 1]
        self._label(ax, 'B')
        qual_metrics = ['rdkit_validity', 'uniqueness', 'novelty']
        qual_labels = ['Validity', 'Uniqueness', 'Novelty']
        x = np.arange(len(qual_labels))
        width = 0.8 / n_cond
        for i, label in enumerate(labels):
            vals = [t2[label].get(k, 0) * 100 for k in qual_metrics]
            offset = (i - n_cond / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width=width * 0.9,
                          color=colors[i], edgecolor='white', linewidth=0.5,
                          label=label, zorder=3)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 1,
                        f'{val:.1f}', ha='center', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(qual_labels, fontsize=10)
        ax.set_ylabel('Percentage (%)')
        ax.set_ylim(0, 110)
        ax.set_title('Generation Quality', fontsize=12)
        ax.legend(fontsize=8, framealpha=0.9)
        self._style_ax(ax)

        # ── C  Tanimoto Similarity (Sim.Ref. & Inter.Sim.) ──────────────
        ax = axes[0, 2]
        self._label(ax, 'C')
        sim_metrics = ['sim_ref', 'inter_sim']
        sim_labels = ['Sim. Ref.\n(max Tanimoto)', 'Inter. Sim.\n(pairwise)']
        x = np.arange(len(sim_labels))
        width = 0.8 / n_cond
        for i, label in enumerate(labels):
            vals = [t2[label].get(k, 0) for k in sim_metrics]
            offset = (i - n_cond / 2 + 0.5) * width
            bars = ax.bar(x + offset, vals, width=width * 0.9,
                          color=colors[i], edgecolor='white', linewidth=0.5,
                          label=label, zorder=3)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f'{val:.3f}', ha='center', fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(sim_labels, fontsize=9)
        ax.set_ylabel('Tanimoto Similarity')
        ax.set_title('Tanimoto Similarity', fontsize=12)
        ax.legend(fontsize=8, framealpha=0.9)
        self._style_ax(ax)

        # ── D  Comprehensive comparison radar ───────────────────────────
        ax = axes[1, 0]
        self._label(ax, 'D')
        radar_keys = ['atom_stability', 'mol_stability', 'rdkit_validity',
                      'uniqueness', 'novelty']
        radar_labels = ['Atom Stab', 'Mol Stab', 'Validity', 'Unique', 'Novel']
        n_ep = len(radar_labels)
        angles = np.linspace(0, 2 * np.pi, n_ep, endpoint=False).tolist()
        angles += angles[:1]

        ax.set_visible(False)
        ax_polar = ax.figure.add_subplot(ax.get_subplotspec(), polar=True)

        for i, label in enumerate(labels):
            vals = [t2[label].get(k, 0) for k in radar_keys]
            vals_c = vals + vals[:1]
            color = colors[i]
            ax_polar.fill(angles, vals_c, alpha=0.12, color=color)
            ax_polar.plot(angles, vals_c, color=color, lw=2.0,
                          marker='o', markersize=5, markeredgecolor='white',
                          markeredgewidth=0.6, label=label, zorder=3)

        ax_polar.set_xticks(angles[:-1])
        ax_polar.set_xticklabels(radar_labels, fontsize=9)
        ax_polar.set_ylim(0, 1.05)
        ax_polar.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax_polar.set_yticklabels(['0.25', '0.5', '0.75', '1.0'],
                                  fontsize=8, color=self.PAL['subtext'])
        ax_polar.spines['polar'].set_linewidth(0.6)
        ax_polar.grid(lw=0.4, alpha=0.35)
        ax_polar.legend(fontsize=8, loc='upper right',
                        bbox_to_anchor=(1.3, 1.1))

        # ── E  Full comparison table ────────────────────────────────────
        ax = axes[1, 1]
        self._label(ax, 'E')
        ax.axis('off')

        col_labels = ['Atom\nStab%', 'Mol\nStab%', 'Valid%', 'Uniq%',
                      'Novel%', 'Sim\nRef', 'Inter\nSim']
        table_keys = ['atom_stability', 'mol_stability', 'rdkit_validity',
                      'uniqueness', 'novelty', 'sim_ref', 'inter_sim']
        table_data = []
        row_labels = []
        for label in labels:
            m = t2[label]
            row = []
            for k in table_keys:
                v = m.get(k, 0)
                if k in ('sim_ref', 'inter_sim'):
                    row.append(f'{v:.3f}')
                else:
                    row.append(f'{v * 100:.1f}')
            table_data.append(row)
            row_labels.append(label)

        if table_data:
            table = ax.table(cellText=table_data, rowLabels=row_labels,
                             colLabels=col_labels, loc='center',
                             cellLoc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1.0, 1.6)
            for (row, col), cell in table.get_celld().items():
                cell.set_edgecolor(self.PAL['border'])
                if row == 0:
                    cell.set_facecolor(self.PAL['blue'])
                    cell.set_text_props(color='white', fontweight='bold')
                elif col == -1:
                    cell.set_facecolor(colors[row - 1] if row - 1 < len(colors)
                                       else self.PAL['slate'])
                    cell.set_text_props(color='white', fontweight='bold')
                else:
                    cell.set_facecolor('white')
            ax.set_title('Table 2: Generation Metrics', fontsize=12,
                         fontweight='bold', pad=12)

        # ── F  Novelty vs Diversity scatter ─────────────────────────────
        ax = axes[1, 2]
        self._label(ax, 'F')
        for i, label in enumerate(labels):
            m = t2[label]
            sim_ref = m.get('sim_ref', 0)
            inter_sim = m.get('inter_sim', 0)
            novelty = m.get('novelty', 0)
            ax.scatter(1 - sim_ref, inter_sim, c=colors[i], s=120,
                       edgecolors='white', linewidths=1.0,
                       label=label, zorder=3)
            ax.annotate(label, (1 - sim_ref, inter_sim),
                        textcoords="offset points", xytext=(8, 5),
                        fontsize=9, color=colors[i])

        ax.set_xlabel('Novelty (1 − Sim.Ref)')
        ax.set_ylabel('Internal Similarity')
        ax.set_title('Novelty vs Diversity', fontsize=12)
        ax.set_xlim(0.5, 1.0)
        self._style_ax(ax)

        return self._finalize(fig, 'fig8_similarity_metrics')

    # ══════════════════════════════════════════════════════════════════════
    # Computational helpers  (pure math — no matplotlib)
    # ══════════════════════════════════════════════════════════════════════

    @staticmethod
    def _compute_confidence_curve(uncertainties, errors):
        """Scalia 2020: sort by uncertainty, compute cumulative MAE."""
        n = len(uncertainties)
        if n == 0:
            return [], [], 0.0

        order = np.argsort(uncertainties)
        se = errors[order]

        pcts = np.arange(5, 101, 5)
        maes = [np.mean(se[:max(1, int(n * p / 100))]) for p in pcts]

        oe = errors[np.argsort(errors)]
        oracle = [np.mean(oe[:max(1, int(n * p / 100))]) for p in pcts]

        auco = float(
            np.trapz(np.array(maes) - np.array(oracle), pcts) / 100.0)
        return pcts, maes, auco

    @staticmethod
    def _compute_calibration(uncertainties, errors):
        rhos = np.arange(0.05, 1.01, 0.05)
        covs = [float(np.mean(np.abs(errors) <= rho * uncertainties))
                for rho in rhos]
        ece = float(np.mean(np.abs(np.array(covs) - rhos)))
        return rhos, covs, ece

    @staticmethod
    def _compute_error_calibration(uncertainties, errors, n_bins=10):
        n = len(uncertainties)
        n_bins = max(2, min(n_bins, n))
        order = np.argsort(uncertainties)
        su, se = uncertainties[order], errors[order]
        bs = n // n_bins
        sv, rm = [], []
        for i in range(n_bins):
            s, e = i * bs, (i + 1) * bs if i < n_bins - 1 else n
            sv.append(np.mean(su[s:e]))
            rm.append(np.sqrt(np.mean(se[s:e] ** 2)))
        sv, rm = np.array(sv), np.array(rm)
        denom = np.where(sv > 0, sv, 1.0)
        ence = float(np.mean(np.abs(rm - sv) / denom))
        return sv, rm, ence

    @staticmethod
    def _compute_pareto_front(qed, sa):
        n = len(qed)
        pareto = np.ones(n, dtype=bool)
        for i in range(n):
            for j in range(n):
                if (i != j and qed[j] >= qed[i] and sa[j] <= sa[i]
                        and (qed[j] > qed[i] or sa[j] < sa[i])):
                    pareto[i] = False
                    break
        return pareto

    @staticmethod
    def _compute_fingerprints(mols):
        try:
            from rdkit.Chem import AllChem, DataStructs
            fps = []
            for mol in mols:
                if mol is None:
                    continue
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2,
                                                           nBits=2048)
                arr = np.zeros(2048)
                DataStructs.ConvertToNumpyArray(fp, arr)
                fps.append(arr)
            return np.array(fps) if fps else None
        except Exception:
            return None

    @staticmethod
    def _compute_scaffold_counts(mols):
        try:
            from rdkit import Chem
            from rdkit.Chem.Scaffolds import MurckoScaffold
        except ImportError:
            return {}
        counts = {}
        for mol in mols:
            if mol is None:
                continue
            try:
                core = MurckoScaffold.GetScaffoldForMol(mol)
                smi = Chem.MolToSmiles(core)
                counts[smi] = counts.get(smi, 0) + 1
            except Exception:
                continue
        return counts

    @staticmethod
    def _compute_ring_distribution_from_sizes(ring_sizes):
        if not ring_sizes:
            return {}
        counts = {}
        for s in ring_sizes:
            counts[s] = counts.get(s, 0) + 1
        total = sum(counts.values())
        return {s: c / total for s, c in counts.items()}

    @staticmethod
    def _kl_divergence(p, q):
        p, q = np.array(p, dtype=float), np.array(q, dtype=float)
        eps = 1e-10
        p = p / (p.sum() + eps) + eps
        q = q / (q.sum() + eps) + eps
        return float(np.sum(p * np.log(p / q)))

    def _compute_ref_properties(self, ref_smiles):
        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors, QED
        except ImportError:
            return None
        props = {'mw': [], 'logp': [], 'qed': [], 'tpsa': [],
                 'ring_sizes': []}
        for s in ref_smiles:
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            try:
                props['mw'].append(Descriptors.MolWt(mol))
                props['logp'].append(Descriptors.MolLogP(mol))
                props['qed'].append(QED.qed(mol))
                props['tpsa'].append(Descriptors.TPSA(mol))
                ri = mol.GetRingInfo()
                props['ring_sizes'].extend(len(r) for r in ri.AtomRings())
            except Exception:
                continue
        return props

    # ══════════════════════════════════════════════════════════════════════
    # Panel drawing helpers
    # ══════════════════════════════════════════════════════════════════════

    def _draw_lipinski(self, ax, props):
        mw   = np.array(props.get('mw', []),  dtype=float)
        logp = np.array(props.get('logp', []), dtype=float)
        hbd  = np.array(props.get('hbd', []),  dtype=float)
        hba  = np.array(props.get('hba', []),  dtype=float)

        rules, labels = [], []
        for vals, thresh, name in [
            (mw, 500, 'MW ≤ 500'), (logp, 5, 'LogP ≤ 5'),
            (hbd, 5, 'HBD ≤ 5'), (hba, 10, 'HBA ≤ 10'),
        ]:
            v = vals[~np.isnan(vals)]
            if len(v) > 0:
                rules.append(float(np.mean(v <= thresh) * 100))
                labels.append(name)

        if len(rules) == 4:
            mask = (~np.isnan(mw) & ~np.isnan(logp)
                    & ~np.isnan(hbd) & ~np.isnan(hba))
            if mask.any():
                overall = float(np.mean(
                    (mw[mask] <= 500) & (logp[mask] <= 5)
                    & (hbd[mask] <= 5) & (hba[mask] <= 10)
                ) * 100)
                rules.append(overall)
                labels.append('All Ro5')

        metrics = np.array(rules) if rules else np.array([])
        if len(metrics) == 0:
            self._empty_panel(ax, 'No Lipinski data')
            return

        x = np.arange(len(metrics))

        bars = ax.bar(x, metrics, width=0.65, color=self.PAL['teal'],
                       edgecolor='white', linewidth=0.8, zorder=3)
        ax.axhline(80, color=self.PAL['border'], ls=':', lw=0.8, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9, rotation=30, ha='right')
        ax.set_ylabel('Percentage (%)')
        ax.set_ylim(0, 110)

        for bar, val in zip(bars, metrics):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 2,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9,
                    fontweight='medium', color=self.PAL['text'])
        self._style_ax(ax)

    def _draw_correlation_heatmap(self, ax, props):
        """Property correlation heatmap."""
        keys = ['mw', 'logp', 'qed', 'tpsa']
        available = [k for k in keys if k in props and len(props[k]) > 0]
        if len(available) < 2:
            self._empty_panel(ax, 'Insufficient properties\nfor correlation')
            return

        data_arr = np.column_stack([
            np.array(props[k], dtype=float) for k in available
        ])
        mask = ~np.any(np.isnan(data_arr), axis=1)
        data_arr = data_arr[mask]
        if len(data_arr) < 3:
            self._empty_panel(ax, 'Too few valid\ndata points')
            return

        corr = np.corrcoef(data_arr.T)
        im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1,
                        aspect='equal')
        n = len(available)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        labels = [k.upper() for k in available]
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_yticklabels(labels, fontsize=10)

        for i in range(n):
            for j in range(n):
                color = 'white' if abs(corr[i, j]) > 0.6 else self.PAL['text']
                ax.text(j, i, f'{corr[i, j]:.2f}', ha='center', va='center',
                        fontsize=10, color=color, fontweight='medium')

        cb = plt.colorbar(im, ax=ax, shrink=0.82, pad=0.03)
        cb.set_label('Pearson r', fontsize=10)
        cb.outline.set_linewidth(0.6)
        cb.ax.tick_params(labelsize=9, width=0.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    def _draw_npr_plot(self, ax, mols, data):
        """NPR (Normalized Principal Moments Ratios) shape plot."""
        try:
            from rdkit.Chem import Descriptors3D, AllChem
        except ImportError:
            self._empty_panel(ax, 'RDKit 3D\nnot available')
            return

        npr1_vals, npr2_vals = [], []
        for mol in mols[:200]:
            if mol is None:
                continue
            try:
                mol_h = AllChem.AddHs(mol)
                if AllChem.EmbedMolecule(mol_h, randomSeed=42) != -1:
                    AllChem.MMFFOptimizeMolecule(mol_h)
                    npr1_vals.append(Descriptors3D.NPR1(mol_h))
                    npr2_vals.append(Descriptors3D.NPR2(mol_h))
            except Exception:
                continue

        if len(npr1_vals) >= 3:
            ax.scatter(npr1_vals, npr2_vals, c=self.PAL['generated'],
                       s=25, alpha=0.6, edgecolors='white', linewidths=0.4,
                       zorder=3)
            # Triangle boundary
            ax.plot([0, 0.5, 1, 0], [1, 0.5, 1, 1],
                    color=self.PAL['subtext'], ls='--', lw=1.0, alpha=0.5)
            ax.text(0, 1.02, 'Rod', fontsize=9, ha='center',
                    color=self.PAL['subtext'])
            ax.text(0.5, 0.48, 'Disc', fontsize=9, ha='center',
                    color=self.PAL['subtext'])
            ax.text(1, 1.02, 'Sphere', fontsize=9, ha='center',
                    color=self.PAL['subtext'])
            ax.set_xlabel('NPR1')
            ax.set_ylabel('NPR2')
            self._style_ax(ax, grid=False)
        else:
            self._empty_panel(ax, 'Insufficient 3D\nconformers generated')

    def _draw_top_candidates(self, ax, mols, smiles, props):
        """Top-5 candidates summary table."""
        if not props or 'qed' not in props:
            self._empty_panel(ax, 'No QED scores\nfor ranking')
            return

        qed_vals = np.array(props.get('qed', []), dtype=float)
        valid_idx = np.where(~np.isnan(qed_vals))[0]
        if len(valid_idx) == 0:
            self._empty_panel(ax, 'No valid QED\nscores')
            return

        top_idx = valid_idx[np.argsort(qed_vals[valid_idx])[-5:][::-1]]
        lines = []
        for rank, idx in enumerate(top_idx, 1):
            smi = smiles[idx][:30] + '…' if len(smiles[idx]) > 30 else smiles[idx]
            q = qed_vals[idx]
            lines.append(f'{rank}. QED={q:.3f}  {smi}')

        text = '\n'.join(lines)
        ax.text(0.05, 0.95, text, transform=ax.transAxes,
                fontsize=8.5, fontfamily='monospace', va='top',
                linespacing=1.6,
                bbox=dict(boxstyle='round,pad=0.6',
                          facecolor=self.PAL['bg_subtle'],
                          edgecolor=self.PAL['border'],
                          linewidth=0.6))
        ax.set_title('Top-5 Candidates', fontsize=12, fontweight='bold',
                     pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    def _draw_diversity_metrics(self, ax, smiles, mols):
        """Diversity metrics bar chart."""
        metrics = {}

        # Uniqueness
        n_total = len(smiles)
        n_unique = len(set(smiles))
        metrics['Uniqueness'] = n_unique / max(n_total, 1) * 100

        # Validity (if mols available)
        if mols:
            n_valid = sum(1 for m in mols if m is not None)
            metrics['Validity'] = n_valid / max(n_total, 1) * 100

        # Scaffold diversity
        if mols:
            sc = self._compute_scaffold_counts(mols)
            if sc:
                metrics['Scaffold\nDiversity'] = (
                    len(sc) / max(sum(sc.values()), 1) * 100)

        if not metrics:
            self._empty_panel(ax, 'Cannot compute\ndiversity metrics')
            return

        names = list(metrics.keys())
        vals = list(metrics.values())
        x = np.arange(len(names))

        bars = ax.bar(x, vals, width=0.6, color=self.PAL['teal'],
                       edgecolor='white', linewidth=0.8, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10)
        ax.set_ylabel('Percentage (%)')
        ax.set_ylim(0, 110)

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 2,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=10,
                    fontweight='medium', color=self.PAL['text'])
        self._style_ax(ax)

    def _draw_radar(self, ax, admet, endpoints, data):
        n_ep = len(endpoints)
        angles = np.linspace(0, 2 * np.pi, n_ep, endpoint=False).tolist()
        angles += angles[:1]

        ax.set_visible(False)
        ax_polar = ax.figure.add_subplot(ax.get_subplotspec(), polar=True)

        means = [float(np.nanmean(admet[ep])) for ep in endpoints]
        means_c = means + means[:1]
        ax_polar.fill(angles, means_c, alpha=0.20,
                       color=self.PAL['generated'])
        ax_polar.plot(angles, means_c, color=self.PAL['generated'], lw=2.5,
                      marker='o', markersize=6, markeredgecolor='white',
                      markeredgewidth=0.8, label='Mean', zorder=3)

        n_mols = len(admet[endpoints[0]])
        palette_indiv = [self.PAL['blue'], self.PAL['teal'],
                         self.PAL['purple'], self.PAL['green'],
                         self.PAL['gold']]
        for i in range(min(5, n_mols)):
            vals = ([admet[ep][i] for ep in endpoints]
                    + [admet[endpoints[0]][i]])
            ax_polar.plot(angles, vals, alpha=0.25, lw=0.8,
                          color=palette_indiv[i % len(palette_indiv)])

        ep_labels = [ep.replace('_', '\n').upper() for ep in endpoints]
        ax_polar.set_xticks(angles[:-1])
        ax_polar.set_xticklabels(ep_labels, fontsize=8)
        ax_polar.set_ylim(0, 1.05)
        ax_polar.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax_polar.set_yticklabels(['0.25', '0.5', '0.75', '1.0'],
                                  fontsize=8, color=self.PAL['subtext'])
        ax_polar.spines['polar'].set_linewidth(0.6)
        ax_polar.grid(lw=0.4, alpha=0.35)
        ax_polar.legend(fontsize=9, loc='upper right',
                        bbox_to_anchor=(1.25, 1.1))

    # ══════════════════════════════════════════════════════════════════════
    # Visual primitives & utilities
    # ══════════════════════════════════════════════════════════════════════

    # ── Figure scaffolding ─────────────────────────────────────────────

    def _make_figure(self, nrows, ncols, figsize):
        """Create figure with uniform-sized subplot grid."""
        fig, axes = plt.subplots(
            nrows, ncols, figsize=figsize,
            gridspec_kw={
                'width_ratios':  [1] * ncols,
                'height_ratios': [1] * nrows,
                'hspace': 0.40,
                'wspace': 0.35,
            },
        )
        return fig, axes

    def _finalize(self, fig, name):
        """Finalize figure with tight_layout and save."""
        fig.tight_layout(pad=1.8)
        return self._save_figure(fig, name)

    def _finalize_fig(self, fig, name):
        """For figures using manual GridSpec (no tight_layout)."""
        return self._save_figure(fig, name)

    def _save_figure(self, fig, name) -> List[Path]:
        paths = []
        kw = dict(bbox_inches='tight', facecolor='white', pad_inches=0.20)
        if self.fmt in ('png', 'both'):
            p = self.output_dir / f'{name}.png'
            fig.savefig(str(p), dpi=600, **kw)
            paths.append(p)
            logger.info(f"Saved {p}")
        if self.fmt in ('pdf', 'both'):
            p = self.output_dir / f'{name}.pdf'
            fig.savefig(str(p), **kw)
            paths.append(p)
            logger.info(f"Saved {p}")
        plt.close(fig)
        return paths

    # ── Axis styling ───────────────────────────────────────────────────

    def _style_ax(self, ax, grid=True):
        """Apply clean, publication-grade axis treatment.

        Two visible spines (left + bottom), outward ticks, subtle grid.
        """
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_linewidth(1.2)
        ax.spines['bottom'].set_linewidth(1.2)
        ax.spines['left'].set_color('#333333')
        ax.spines['bottom'].set_color('#333333')
        ax.tick_params(direction='out', width=1.0, length=5.0,
                       colors='#333333', labelcolor='#333333',
                       labelsize=11)
        if grid:
            ax.grid(True, alpha=0.50, lw=1.0, color='#888888', ls='-')
            ax.set_axisbelow(True)

    # ── Panel labels ───────────────────────────────────────────────────

    @staticmethod
    def _label(ax, letter):
        """Bold panel label (A, B, C …) — large, with white outline."""
        ax.text(-0.12, 1.10, letter, transform=ax.transAxes,
                fontsize=18, fontweight='bold', va='top', ha='left',
                color='#111111',
                path_effects=[pe.withStroke(linewidth=3.5,
                                            foreground='white')])

    # ── Empty panel placeholder ────────────────────────────────────────

    def _empty_panel(self, ax, message):
        ax.text(0.5, 0.5, message, transform=ax.transAxes,
                ha='center', va='center', fontsize=11,
                color=self.PAL['subtext'], style='italic',
                multialignment='center',
                bbox=dict(boxstyle='round,pad=0.8',
                          facecolor=self.PAL['bg_subtle'],
                          edgecolor=self.PAL['border'],
                          linewidth=0.6, alpha=0.85))
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # ── Statistical annotation box ─────────────────────────────────────

    def _stat_box(self, ax, text, loc='upper right', fontsize=9):
        """Compact metric annotation with rounded background."""
        ha_map = {'upper right': 'right', 'upper left': 'left',
                  'lower right': 'right', 'lower left': 'left'}
        va_map = {'upper right': 'top', 'upper left': 'top',
                  'lower right': 'bottom', 'lower left': 'bottom'}
        x_map  = {'upper right': 0.96, 'upper left': 0.04,
                  'lower right': 0.96, 'lower left': 0.04}
        y_map  = {'upper right': 0.96, 'upper left': 0.96,
                  'lower right': 0.04, 'lower left': 0.04}

        ax.text(x_map.get(loc, 0.96), y_map.get(loc, 0.96), text,
                transform=ax.transAxes, fontsize=fontsize,
                ha=ha_map.get(loc, 'right'), va=va_map.get(loc, 'top'),
                fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.45',
                          facecolor='white', edgecolor=self.PAL['border'],
                          linewidth=0.6, alpha=0.95))

    # ── KDE with gradient fill ─────────────────────────────────────────

    @staticmethod
    def _kde_fill(ax, values, color, fill_color=None, label=None,
                  lw=1.8, alpha_fill=0.25):
        """Plot KDE with filled area under curve."""
        if fill_color is None:
            fill_color = color
        try:
            from scipy.stats import gaussian_kde
            pad = 0.08 * np.ptp(values) if np.ptp(values) > 0 else 0.5
            x = np.linspace(values.min() - pad, values.max() + pad, 300)
            kde = gaussian_kde(values)
            y = kde(x)
            ax.fill_between(x, 0, y, alpha=alpha_fill, color=fill_color,
                            lw=0)
            ax.plot(x, y, color=color, lw=lw, label=label)
        except (ImportError, np.linalg.LinAlgError):
            ax.hist(values, bins=25, density=True, alpha=0.5,
                    color=fill_color, edgecolor=color, linewidth=0.6,
                    label=label)

    # ── Exponential moving average ─────────────────────────────────────

    @staticmethod
    def _ema(values, alpha=0.9):
        """Exponential moving average for smoothing curves."""
        out = np.empty_like(values, dtype=float)
        out[0] = values[0]
        for i in range(1, len(values)):
            out[i] = alpha * out[i - 1] + (1 - alpha) * values[i]
        return out

    # ── Colour blending ────────────────────────────────────────────────

    @staticmethod
    def _blend(hex_a, hex_b, t):
        """Linearly interpolate between two hex colours."""
        a = np.array([int(hex_a[i:i + 2], 16) for i in (1, 3, 5)])
        b = np.array([int(hex_b[i:i + 2], 16) for i in (1, 3, 5)])
        c = (a * (1 - t) + b * t).astype(int).clip(0, 255)
        return f'#{c[0]:02x}{c[1]:02x}{c[2]:02x}'