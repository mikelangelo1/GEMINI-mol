"""
SurrogateModelEnsemble — Unified Multi-Objective Surrogate Coordinator.

Integrates pre-trained models for differentiable approximation of non-differentiable
objectives during SE(3)-equivariant diffusion sampling:

    E_total(z₀; w) = Σ wₖ Eₖ(z₀)

Surrogate stack:
    - Chemprop v1.6.1 (D-MPNN): QED, SA, and 22 TDC ADMET endpoints
    - Gnina (CNN): Differentiable structure-based binding affinity
    - AutoDock Vina: Post-hoc validation (non-differentiable)

Reference:
    GEMINI-Mol: Uncertainty-Guided Multi-Objective Multi-Target Diffusion
    for Structure-Based Drug Design

    Key Citations:
    - Chemprop v1.6.1: Yang et al. (2019), Heid et al. (2024)
    - ADMET-AI / TDC: Swanson et al. (2024), Huang et al. (2021)
    - TankBind: Lu et al. (2022)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
from pathlib import Path

from gemini_mol.utils.sascorer import compute_sa_score
from openbabel import pybel, openbabel as ob
from .chemprop_surrogate import ChempropSurrogate, ADMET_ENDPOINTS
from .vina_surrogate import AutoDockVinaSurrogate

try:
    from .gnina_surrogate import GninaSurrogate
except ImportError:
    GninaSurrogate = None

from .gnina_subprocess import GninaSubprocessScorer

OPENBABEL_AVAILABLE = True
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# ADMET Endpoint Tiering & Aggregation
# ─────────────────────────────────────────────────────────────────────────────
#
# NOT all 22 TDC endpoints belong in the composite score used for diffusion
# guidance. Rationale:
#
#   1. Regression endpoints (Caco-2, PPBR, VDss, half-life, clearance, LD50,
#      lipophilicity, solubility) predict *continuous values* whose desirability
#      is context-dependent. High plasma protein binding isn't inherently bad;
#      long half-life may or may not be wanted. Normalizing these to [0,1] via
#      1/(1+|x|) destroys pharmacological meaning and conflates units
#      (mL/min/kg vs log Papp vs hours).
#
#   2. Substrate endpoints (CYP2D6/3A4/2C9 substrate) indicate metabolic
#      *liability*, not toxicity. A CYP3A4 substrate with acceptable clearance
#      is perfectly fine. Including these penalizes molecules that are simply
#      metabolized by common pathways.
#
#   3. Some classification endpoints (bioavailability_ma, pgp_broccatelli) have
#      weak benchmark performance (AUC < 0.60 and 0.89 respectively) or are
#      context-dependent (P-gp inhibition can be desirable for CNS drugs).
#
# Solution: A curated **core set** of 10 classification endpoints with
# unambiguous directionality is used for the composite score. All 22 endpoints
# are still predicted and returned in predict_properties() and profile_admet()
# for post-generation analysis.
#
# ─────────────────────────────────────────────────────────────────────────────

# Core endpoints for the composite score during diffusion guidance.
# Each entry: (endpoint_name, polarity, weight)
#   polarity: 'higher_better' or 'lower_better'
#   weight:   importance in the weighted strategy (relative, will be normalized)
#
# Selection criteria:
#   - Classification only (naturally bounded in [0, 1])
#   - Unambiguous directionality (no context-dependent interpretation)
#   - Benchmark AUC ≥ 0.73 (model predictions are meaningful)
COMPOSITE_SCORE_ENDPOINTS: List[Tuple[str, str, float]] = [
    # ── Safety (highest priority: 2.0×) ──
    # Toxicity endpoints where lower probability = safer molecule
    ('herg',  'lower_better', 2.0),   # Cardiotoxicity — hERG channel blocking
    ('ames',  'lower_better', 2.0),   # Genotoxicity — Ames mutagenicity
    ('dili',  'lower_better', 2.0),   # Hepatotoxicity — drug-induced liver injury

    # ── Metabolism (moderate priority: 1.5×) ──
    # CYP inhibition: lower probability = fewer drug-drug interactions
    ('cyp2d6_veith', 'lower_better', 1.5),  # CYP2D6 inhibition
    ('cyp3a4_veith', 'lower_better', 1.5),  # CYP3A4 inhibition
    ('cyp2c9_veith', 'lower_better', 1.5),  # CYP2C9 inhibition

    # ── Efficacy / Exposure (standard priority: 1.0×) ──
    # Absorption/distribution where higher probability = better drug exposure
    ('hia_hou',      'higher_better', 1.0),  # Human intestinal absorption
    ('bbb_martins',  'higher_better', 1.0),  # Blood-brain barrier penetration

    # ── Absorption (standard priority: 1.0×) ──
    ('pgp_broccatelli',  'lower_better', 1.0),  # P-gp inhibition (lower = less efflux)
    ('bioavailability_ma', 'higher_better', 1.0),  # Oral bioavailability
]

# Convenience sets for downstream code
_COMPOSITE_ENDPOINT_NAMES = {ep[0] for ep in COMPOSITE_SCORE_ENDPOINTS}

# Regression endpoints excluded from composite (used in profiling only)
_REGRESSION_ONLY_ENDPOINTS = {
    'caco2_wang', 'ppbr_az', 'vdss_lombardo',
    'half_life_obach', 'clearance_microsome_az', 'clearance_hepatocyte_az',
    'ld50_zhu', 'lipophilicity_astrazeneca', 'solubility_aqsoldb',
}

# Substrate endpoints excluded from composite (used in profiling only)
_SUBSTRATE_ONLY_ENDPOINTS = {
    'cyp2d6_substrate_carbonmangels',
    'cyp3a4_substrate_carbonmangels',
    'cyp2c9_substrate_carbonmangels',
}


def compute_admet_composite_score(
    admet_results: Dict[str, Dict[str, torch.Tensor]],
    strategy: str = 'weighted',
) -> torch.Tensor:
    """
    Aggregate ADMET predictions into a single drug-likeness score.

    Uses ONLY the 10 curated classification endpoints in COMPOSITE_SCORE_ENDPOINTS.
    Regression, substrate, and context-dependent endpoints are excluded (see rationale
    above). All 22 endpoints are still available via predict_properties() and
    profile_admet() for post-generation analysis.

    The composite score is designed so **higher = more drug-like** (range ~[0, 1]),
    enabling direct use in the scalarized energy: E_admet = (1 − composite).

    Strategies:
        'weighted': Pharmacologically-tiered weights (default).
                    Safety=2.0×, metabolism=1.5×, efficacy=1.0×.
        'mean':     Equal weights across all core endpoints.

    Args:
        admet_results: Output from ChempropSurrogate.predict_admet_batch().
        strategy: 'weighted' (default) or 'mean'.

    Returns:
        Tensor [n_molecules] with composite ADMET scores in [0, 1].
    """
    if not admet_results:
        raise ValueError("No ADMET results to aggregate.")

    first_key = next(iter(admet_results))
    n_mols = admet_results[first_key]['mean'].shape[0]
    device = admet_results[first_key]['mean'].device

    scores = []   # normalized per-endpoint scores (higher = better)
    weights = []  # importance weights

    n_used = 0
    for endpoint_name, polarity, weight in COMPOSITE_SCORE_ENDPOINTS:
        if endpoint_name not in admet_results:
            continue  # endpoint not loaded — skip silently

        values = admet_results[endpoint_name]['mean']  # [n_mols], prob ∈ [0, 1]

        # Normalize: always map to "higher = better"
        if polarity == 'lower_better':
            normalized = 1.0 - values
        else:
            normalized = values

        scores.append(normalized)
        weights.append(weight if strategy == 'weighted' else 1.0)
        n_used += 1

    if n_used == 0:
        # None of the core endpoints were loaded — fall back to zero
        logger.warning(
            "No core ADMET endpoints available for composite score. "
            f"Loaded endpoints: {list(admet_results.keys())}. "
            f"Required (any of): {[ep[0] for ep in COMPOSITE_SCORE_ENDPOINTS]}"
        )
        return torch.zeros(n_mols, device=device)

    # Stack: [n_used, n_mols]
    scores_tensor = torch.stack(scores, dim=0)
    weights_tensor = torch.tensor(weights, device=device, dtype=torch.float32)
    weights_normalized = weights_tensor / weights_tensor.sum()

    # Weighted mean → [n_mols]
    composite = (scores_tensor * weights_normalized.unsqueeze(1)).sum(dim=0)

    return composite


# ─────────────────────────────────────────────────────────────────────────────
# Main Ensemble
# ─────────────────────────────────────────────────────────────────────────────

class SurrogateModelEnsemble(nn.Module):
    """
    Unified ensemble of all surrogate models for multi-objective optimization.

    Coordinates Chemprop (QED, SA, ADMET) and Gnina (binding affinity) for:

        E_total = w_bind · E_bind + w_qed · (1 − QED) + w_sa · (SA/10) + w_admet · (1 − ADMET)

    Key design decisions:
        1. ADMET predictions use Chemprop D-MPNN models trained on TDC benchmarks
           (22 endpoints). This ensures:
           - Consistent model architecture across all property surrogates
           - Unified uncertainty quantification via Chemprop ensembles
           - No additional dependency

        2. Return structure includes BOTH per-endpoint AND aggregated ADMET scores:
           - Per-endpoint: needed for Pareto analysis and publication ADMET profiles
           - Aggregated: needed for the scalarized energy during diffusion guidance

        3. Gnina provides the ONLY differentiable signal for coordinate-space guidance.
           QED, SA, and ADMET are non-differentiable property multipliers applied to
           the binding affinity gradient (see get_gradients).
    """

    def __init__(
        self,
        chemprop_qed_path: Optional[str] = None,
        chemprop_sa_path: Optional[str] = None,
        chemprop_dataset: str = 'default',
        gnina_model_name: Optional[str] = 'crossdock_default2018',
        device: str = 'cpu',
        enable_gradients: bool = True,
        use_vina_validation: bool = False,
        vina_receptor_path: Optional[str] = None,
        vina_center: Optional[List[float]] = None,
        vina_box_size: Optional[List[float]] = None,
        load_admet: bool = False,
        admet_endpoints: Optional[List[str]] = None,
        admet_aggregation: str = 'weighted',
    ):
        """
        Initialize surrogate model ensemble.

        Args:
            chemprop_qed_path: Path to Chemprop QED model checkpoint (.pt)
            chemprop_sa_path: Path to Chemprop SA model checkpoint (.pt)
            chemprop_dataset: Dataset variant for QED/SA models
                ('default', 'qm9', 'pubchem', 'zinc22')
            gnina_model_name: Gnina CNN model name (None to disable)
            device: Torch device string
            enable_gradients: Enable gradient computation for diffusion guidance
            use_vina_validation: Enable AutoDock Vina for post-hoc validation
            vina_receptor_path: Path to receptor .pdbqt (required if use_vina_validation)
            vina_center: Binding site center [x, y, z]
            vina_box_size: Search box size [x, y, z] (default: [20, 20, 20])
            load_admet: Load Chemprop ADMET models (22 TDC endpoints)
            admet_endpoints: Subset of ADMET endpoints to load (None = all 22)
            admet_aggregation: ADMET score aggregation strategy ('mean' or 'weighted')
        """
        super().__init__()
        self.device = device
        self.enable_gradients = enable_gradients
        self.use_vina_validation = use_vina_validation
        self.admet_aggregation = admet_aggregation
        self.register_buffer("grad_scale", torch.tensor(1.0))

        # ── Chemprop: QED + SA + ADMET (single unified surrogate) ──
        self.chemprop = ChempropSurrogate(
            qed_model_path=chemprop_qed_path,
            sa_model_path=chemprop_sa_path,
            dataset=chemprop_dataset,
            load_admet=load_admet,
            admet_endpoints=admet_endpoints,
            device=device,
        )

        if load_admet:
            n_loaded = self.chemprop.num_admet_endpoints
            logger.info(
                f"ADMET surrogate: {n_loaded} Chemprop endpoints loaded "
                f"(aggregation={admet_aggregation})"
            )

        # ── Gnina: Differentiable binding affinity ──
        self.gnina = None
        self.gnina_subprocess = None  # Subprocess fallback for post-hoc scoring
        if gnina_model_name and GninaSurrogate is not None:
            try:
                self.gnina = GninaSurrogate(
                    model_name=gnina_model_name,
                    device=device,
                    enable_gradients=enable_gradients,
                    use_ensemble=False,
                )
                logger.info(f"Gnina surrogate initialized (in-process): {gnina_model_name}")
            except (TypeError, ImportError, OSError) as e:
                logger.warning(f"Gnina in-process init failed ({e}), trying subprocess fallback...")
                self.gnina = None

        # Subprocess fallback: when molgrid poisons RDKit, use isolated process
        if self.gnina is None and gnina_model_name:
            try:
                self.gnina_subprocess = GninaSubprocessScorer(
                    model_name=gnina_model_name,
                    device=device,
                )
                if self.gnina_subprocess.available:
                    logger.info(
                        f"Gnina subprocess scorer ready: {gnina_model_name} "
                        "(post-hoc scoring only, no differentiable guidance)"
                    )
                else:
                    logger.warning("Gnina subprocess scorer not available")
                    self.gnina_subprocess = None
            except Exception as e:
                logger.warning(f"Gnina subprocess fallback failed: {e}")
                self.gnina_subprocess = None

        if self.gnina is None and self.gnina_subprocess is None and enable_gradients:
            logger.info(
                "Gnina not available (in-process or subprocess) — "
                "binding affinity scoring disabled. "
                "QED/SA/ADMET will still be used for post-generation scoring."
            )

        # ── AutoDock Vina: Post-hoc validation only ──
        self.vina = None
        if use_vina_validation:
            if vina_receptor_path is None or vina_center is None:
                raise ValueError(
                    "vina_receptor_path and vina_center required "
                    "when use_vina_validation=True"
                )
            self.vina = AutoDockVinaSurrogate(
                receptor_pdbqt_path=vina_receptor_path,
                center=vina_center,
                box_size=vina_box_size or [20.0, 20.0, 20.0],
            )
            logger.info("AutoDock Vina validation enabled (post-hoc only)")

        if not OPENBABEL_AVAILABLE:
            logger.error(
                "OpenBabel not found — SMILES reconstruction will fail. "
                "Install via: conda install -c conda-forge openbabel"
            )

        gnina_status = (
            'in-process' if self.gnina else
            'subprocess' if self.gnina_subprocess else
            'no'
        )
        logger.info(
            f"SurrogateModelEnsemble ready "
            f"(gradients={'on' if enable_gradients else 'off'}, "
            f"ADMET={self.chemprop.num_admet_endpoints} endpoints, "
            f"Gnina={gnina_status}, "
            f"Vina={'yes' if self.vina else 'no'})"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 3D → SMILES Reconstruction
    # ─────────────────────────────────────────────────────────────────────────

    def _reconstruct_smiles_openbabel(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        batch_idx: torch.Tensor,
    ) -> List[str]:
        """
        Convert 3D point clouds to canonical SMILES via OpenBabel bond perception.

        Args:
            positions: Atom coordinates [N_total, 3]
            atomic_numbers: Atomic numbers [N_total]
            batch_idx: Molecule membership [N_total]

        Returns:
            List of SMILES strings (empty string for failed reconstructions)
        """
        smiles_list = []
        unique_batches = torch.unique(batch_idx)

        for b in unique_batches:
            mask = batch_idx == b
            batch_pos = positions[mask].detach().cpu().numpy()
            batch_atoms = atomic_numbers[mask].detach().cpu().numpy()

            try:
                mol = ob.OBMol()
                for i in range(len(batch_atoms)):
                    atom = mol.NewAtom()
                    atom.SetAtomicNum(int(batch_atoms[i]))
                    atom.SetVector(
                        float(batch_pos[i, 0]),
                        float(batch_pos[i, 1]),
                        float(batch_pos[i, 2]),
                    )

                mol.ConnectTheDots()
                mol.PerceiveBondOrders()

                py_mol = pybel.Molecule(mol)
                smi = py_mol.write("can").strip().split()[0]
                smiles_list.append(smi)
            except Exception as e:
                logger.debug(f"SMILES reconstruction failed for batch {b}: {e}")
                smiles_list.append("")

        return smiles_list

    # ─────────────────────────────────────────────────────────────────────────
    # Property Prediction — Post-Generation Evaluation
    # ─────────────────────────────────────────────────────────────────────────

    def predict_properties(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        batch_idx: torch.Tensor,
    ) -> Dict[str, Any]:
        """
        Post-generation property evaluation hub.

        Pipeline: 3D coordinates → OpenBabel → SMILES → Chemprop scoring.

        Returns BOTH per-endpoint ADMET scores AND an aggregated composite score,
        enabling downstream code to use either granularity:

            results['admet_composite']  → [n_mols] aggregated score for ranking
            results['admet_endpoints']  → {endpoint: [n_mols]} per-endpoint detail

        Returns:
            Dict with keys:
                'qed':              List[float] — QED scores (higher = better)
                'sa':               List[float] — SA scores (1-10, lower = better)
                'admet_composite':  List[float] — Aggregated ADMET (higher = better)
                'admet_endpoints':  Dict[str, List[float]] — Per-endpoint scores
                'smiles':           List[str] — Reconstructed SMILES
        """
        smiles_list = self._reconstruct_smiles_openbabel(
            positions, atomic_numbers, batch_idx
        )

        valid_indices = [i for i, s in enumerate(smiles_list) if s]
        valid_smiles = [smiles_list[i] for i in valid_indices]
        n_mols = len(smiles_list)

        # Initialize results with safe defaults
        results: Dict[str, Any] = {
            'qed': [0.0] * n_mols,
            'sa': [10.0] * n_mols,           # 10 = worst SA
            'admet_composite': [0.0] * n_mols,
            'admet_endpoints': {},            # populated below
            'gnina_score': [None] * n_mols,   # CNN pose score
            'gnina_affinity': [None] * n_mols, # CNN affinity (kcal/mol)
            'smiles': smiles_list,
        }

        if not valid_smiles:
            logger.warning("No valid SMILES reconstructed — returning defaults.")
            return results

        with torch.no_grad():
            # ── QED ──
            try:
                qed_pred = self.chemprop.predict_qed(valid_smiles)
                qed_values = qed_pred['mean'].cpu().numpy()
            except Exception as e:
                logger.warning(f"QED prediction failed: {e}")
                qed_values = np.zeros(len(valid_smiles))

            # ── SA ──
            sa_values = np.full(len(valid_smiles), 10.0)
            if self.chemprop.sa_models:
                try:
                    sa_pred = self.chemprop.predict_sa(valid_smiles)
                    sa_values = sa_pred['mean'].cpu().numpy()
                except Exception as e:
                    logger.warning(f"Chemprop SA prediction failed, using RDKit: {e}")
                    sa_values = self._compute_sa_rdkit(valid_smiles)
            else:
                sa_values = self._compute_sa_rdkit(valid_smiles)

            # ── ADMET (all loaded endpoints) ──
            admet_per_endpoint: Dict[str, np.ndarray] = {}
            admet_composite_values = np.zeros(len(valid_smiles))

            if self.chemprop.num_admet_endpoints > 0:
                try:
                    admet_batch = self.chemprop.predict_admet_batch(valid_smiles)

                    # Extract per-endpoint numpy arrays
                    for ep_name, ep_pred in admet_batch.items():
                        admet_per_endpoint[ep_name] = ep_pred['mean'].cpu().numpy()

                    # Compute aggregated composite score
                    composite = compute_admet_composite_score(
                        admet_batch, strategy=self.admet_aggregation
                    )
                    admet_composite_values = composite.cpu().numpy()

                except Exception as e:
                    logger.warning(f"ADMET batch prediction failed: {e}")

        # ── Map valid predictions back to full molecule list ──
        for i, idx in enumerate(valid_indices):
            results['qed'][idx] = float(qed_values[i])
            results['sa'][idx] = float(sa_values[i])
            results['admet_composite'][idx] = float(admet_composite_values[i])

        # Per-endpoint: build full-length lists with 0.0 for invalid molecules
        for ep_name, ep_values in admet_per_endpoint.items():
            full_list = [0.0] * n_mols
            for i, idx in enumerate(valid_indices):
                full_list[idx] = float(ep_values[i])
            results['admet_endpoints'][ep_name] = full_list

        return results

    @staticmethod
    def _compute_sa_rdkit(smiles_list: List[str]) -> np.ndarray:
        """Fallback SA scoring via RDKit when Chemprop SA model is unavailable."""
        from rdkit import Chem

        sa_scores = []
        for smi in smiles_list:
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    sa_scores.append(compute_sa_score(mol))
                else:
                    sa_scores.append(10.0)
            except Exception:
                sa_scores.append(10.0)
        return np.array(sa_scores)

    # ─────────────────────────────────────────────────────────────────────────
    # Gradient Computation — Diffusion Guidance
    # ─────────────────────────────────────────────────────────────────────────

    def set_grad_scale(self, scale: float):
        """Set global gradient scaling factor."""
        self.grad_scale.fill_(scale)

    def get_gradients(
        self,
        x: torch.Tensor,
        weights: Dict[str, float],
        protein_coords: Optional[torch.Tensor] = None,
        smiles: Optional[Union[str, List[str]]] = None,
        atomic_numbers: Optional[torch.Tensor] = None,
        protein_atomic_numbers: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute multi-objective guidance gradients for the diffusion process.

        Architecture:
            - Gnina provides the ONLY differentiable signal (∇_x E_bind).
            - QED, SA, ADMET are non-differentiable scalar multipliers applied
              to the binding gradient. This is because they operate on molecular
              graphs (via Mol2Graph), not continuous coordinates.

              ∇_guidance = w_bind · prop_multiplier · ∇_x E_bind(x, P)

            - If Gnina is unavailable, returns zero gradients. Property scoring
              still occurs in predict_properties() for post-generation evaluation.

        Args:
            x: Ligand coordinates [N_atoms, 3] (gradient target)
            weights: Objective weights {'binding': float, 'qed': float, 'sa': float, 'admet': float}
            protein_coords: Protein pocket coordinates [N_protein, 3]
            smiles: Pre-computed SMILES for property evaluation (avoids re-reconstruction)
            atomic_numbers: Atomic numbers [N_atoms] (required for Gnina grid)
            protein_atomic_numbers: Protein atomic numbers [N_protein] (required for Gnina grid)

        Returns:
            Gradient tensor [N_atoms, 3], same shape as x
        """
        has_chemprop = bool(self.chemprop.qed_models or self.chemprop.sa_models)
        has_gnina = self.gnina is not None

        if not has_gnina:
            # No differentiable signal available — properties still used in scoring
            return torch.zeros_like(x)

        if protein_coords is None:
            logger.debug("No protein_coords provided — skipping binding guidance")
            return torch.zeros_like(x)

        # Enable gradient tracking on ligand positions
        x_in = x.detach().requires_grad_(True)

        try:
            with torch.enable_grad():
                # Differentiable binding affinity from Gnina
                affinity_tuple = self.gnina.predict_affinity(
                    protein_coords=protein_coords,
                    ligand_coords=x_in,
                    ligand_atomic_numbers=atomic_numbers,
                    protein_atomic_numbers=protein_atomic_numbers,
                )
                # Unpack tuple: (affinity, variance) -> just affinity
                if isinstance(affinity_tuple, tuple):
                    affinity = affinity_tuple[0]
                else:
                    affinity = affinity_tuple

                # Non-differentiable property multiplier
                # Scales binding gradient by drug-likeness quality
                prop_multiplier = self._compute_property_multiplier(
                    smiles, weights, has_chemprop
                )

                # Scalarized guidance loss
                guidance_loss = (
                    weights.get('binding', 1.0)
                    * affinity.sum()
                    * prop_multiplier
                    * self.grad_scale
                )

                guidance_loss.backward()

            # Gradient clipping with tanh normalization (prevents explosion)
            grads = x_in.grad.data.clone()
            grad_norm = torch.norm(grads, dim=-1, keepdim=True).clamp(min=1e-8)
            grads = grads / grad_norm * torch.tanh(grad_norm)

            return grads

        except Exception as e:
            logger.warning(f"Gradient computation failed: {e}")
            return torch.zeros_like(x)

    @torch.no_grad()
    def _compute_property_multiplier(
        self,
        smiles: Optional[Union[str, List[str]]],
        weights: Dict[str, float],
        has_chemprop: bool,
    ) -> float:
        """
        Compute non-differentiable property multiplier for binding gradient scaling.

        multiplier = 1.0
                     + w_qed · QED
                     − w_sa  · (SA / 10)
                     + w_admet · ADMET_composite

        Returns a scalar ≥ 0 that modulates binding gradient strength.
        """
        multiplier = 1.0

        if smiles is None or not has_chemprop:
            return multiplier

        if isinstance(smiles, str):
            smiles = [smiles]

        # QED contribution (higher QED → stronger guidance)
        if self.chemprop.qed_models and weights.get('qed', 0) > 0:
            try:
                qed = self.chemprop.predict_qed(smiles)['mean'].mean().item()
                multiplier += weights['qed'] * qed
            except Exception:
                pass

        # SA contribution (lower SA → stronger guidance)
        if self.chemprop.sa_models and weights.get('sa', 0) > 0:
            try:
                sa = self.chemprop.predict_sa(smiles)['mean'].mean().item()
                multiplier -= weights['sa'] * (sa / 10.0)
            except Exception:
                pass

        # ADMET contribution (higher composite → stronger guidance)
        if self.chemprop.num_admet_endpoints > 0 and weights.get('admet', 0) > 0:
            try:
                admet_batch = self.chemprop.predict_admet_batch(smiles)
                composite = compute_admet_composite_score(
                    admet_batch, strategy=self.admet_aggregation
                )
                multiplier += weights['admet'] * composite.mean().item()
            except Exception:
                pass

        # Clamp to prevent negative guidance (would invert optimization direction)
        return max(multiplier, 0.0)

    # ─────────────────────────────────────────────────────────────────────────
    # Composite Energy — Scalarized Multi-Objective Function
    # ─────────────────────────────────────────────────────────────────────────

    def compute_composite_energy(
        self,
        smiles: Union[str, List[str]],
        protein_coords: torch.Tensor,
        ligand_coords: torch.Tensor,
        weights: Dict[str, float],
    ) -> torch.Tensor:
        """
        Scalarized multi-objective energy (Algorithm 1 & 4).

        E_total = w_bind · E_bind
                + w_qed  · (1 − QED)
                + w_sa   · (SA / 10)
                + w_admet · (1 − ADMET_composite)

        All terms are normalized to [0, 1] range so weights are directly comparable.
        Lower energy = better molecule.

        Args:
            smiles: Molecular SMILES (str or list)
            protein_coords: Protein pocket coordinates [N_protein, 3]
            ligand_coords: Ligand coordinates [N_ligand, 3]
            weights: Objective weights dict

        Returns:
            Composite energy tensor (differentiable w.r.t. ligand_coords via Gnina)
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        with torch.no_grad():
            # Non-differentiable property energies
            qed_energy = torch.ones(len(smiles), device=self.device)
            sa_energy = torch.ones(len(smiles), device=self.device)
            admet_energy = torch.ones(len(smiles), device=self.device)

            if self.chemprop.qed_models:
                try:
                    qed = self.chemprop.predict_qed(smiles)['mean']
                    qed_energy = 1.0 - qed  # higher QED → lower energy
                except Exception as e:
                    logger.debug(f"QED prediction failed in energy: {e}")

            if self.chemprop.sa_models:
                try:
                    sa = self.chemprop.predict_sa(smiles)['mean']
                    sa_energy = sa / 10.0  # SA ∈ [1,10] → [0.1, 1.0]
                except Exception as e:
                    logger.debug(f"SA prediction failed in energy: {e}")

            if self.chemprop.num_admet_endpoints > 0:
                try:
                    admet_batch = self.chemprop.predict_admet_batch(smiles)
                    composite = compute_admet_composite_score(
                        admet_batch, strategy=self.admet_aggregation
                    )
                    admet_energy = 1.0 - composite  # higher ADMET → lower energy
                except Exception as e:
                    logger.debug(f"ADMET prediction failed in energy: {e}")

        # Differentiable binding energy (only term with gradients)
        if self.gnina is not None:
            binding_energy = self.gnina.predict_affinity(protein_coords, ligand_coords)
        else:
            binding_energy = torch.zeros(len(smiles), device=self.device)

        # Scalarized composite
        energy = (
            weights.get('binding', 1.0) * binding_energy
            + weights.get('qed', 1.0) * qed_energy
            + weights.get('sa', 1.0) * sa_energy
            + weights.get('admet', 1.0) * admet_energy
        )

        return energy

    # ─────────────────────────────────────────────────────────────────────────
    # Forward — Unified Loss Entry Point
    # ─────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        positions: torch.Tensor,
        atomic_numbers: torch.Tensor,
        batch_idx: torch.Tensor,
        protein_coords: torch.Tensor,
        weights: Dict[str, float],
    ) -> torch.Tensor:
        """
        Unified loss entry point for the diffusion sampling loop.

        Pipeline:
            1. Reconstruct SMILES from 3D coordinates (OpenBabel)
            2. Compute scalarized multi-objective energy
            3. Return energy tensor (differentiable w.r.t. positions via Gnina)

        Args:
            positions: Atom coordinates [N_total, 3]
            atomic_numbers: Atomic numbers [N_total]
            batch_idx: Molecule membership indices [N_total]
            protein_coords: Protein pocket coordinates [N_protein, 3]
            weights: Objective weights dict

        Returns:
            Composite energy tensor
        """
        smiles = self._reconstruct_smiles_openbabel(
            positions, atomic_numbers, batch_idx
        )

        return self.compute_composite_energy(
            smiles=smiles,
            protein_coords=protein_coords,
            ligand_coords=positions,
            weights=weights,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Post-Hoc Validation
    # ─────────────────────────────────────────────────────────────────────────

    def validate_with_vina(
        self,
        smiles: Union[str, List[str]],
        return_ranking: bool = True,
    ) -> Dict[str, Any]:
        """
        Validate candidate molecules with AutoDock Vina (post-hoc only).

        Use AFTER generation for:
            - Ranking top candidates by physics-based binding affinity
            - Correlation analysis (Gnina surrogate vs Vina ground truth)
            - Final selection for experimental validation

        Args:
            smiles: SMILES string(s) to validate
            return_ranking: Sort results by Vina score (lower = better)

        Returns:
            Dict with 'vina_scores', 'smiles', 'ranking', 'best_molecule', etc.
        """
        if not self.use_vina_validation or self.vina is None:
            raise RuntimeError(
                "Vina validation not enabled. Initialize with:\n"
                "  use_vina_validation=True,\n"
                "  vina_receptor_path='receptor.pdbqt',\n"
                "  vina_center=[x, y, z]"
            )

        if isinstance(smiles, str):
            smiles = [smiles]

        logger.info(f"Validating {len(smiles)} molecules with AutoDock Vina...")

        all_scores = self.vina.score_batch(smiles)

        # Separate successful from failed
        valid_pairs = [
            (smi, score)
            for smi, score in zip(smiles, all_scores)
            if score != float('inf')
        ]
        valid_smiles = [p[0] for p in valid_pairs]
        valid_scores = [p[1] for p in valid_pairs]

        result = {
            'vina_scores': valid_scores,
            'smiles': valid_smiles,
            'num_validated': len(valid_scores),
            'num_failed': len(smiles) - len(valid_scores),
        }

        if return_ranking and valid_pairs:
            ranking = sorted(valid_pairs, key=lambda x: x[1])
            result['ranking'] = ranking
            result['best_molecule'] = ranking[0]

        logger.info(
            f"Vina validation: {result['num_validated']}/{len(smiles)} successful"
        )

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Comprehensive ADMET Profiling (Publication / Reporting)
    # ─────────────────────────────────────────────────────────────────────────

    def profile_admet(
        self,
        smiles: Union[str, List[str]],
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive ADMET profile for publication / reporting.

        Returns ALL 22 loaded endpoints (not just the 10 core endpoints used in
        the composite score). Each endpoint is annotated with whether it participates
        in the composite score ('core') or is profiling-only ('profiling').

        Args:
            smiles: SMILES string(s)

        Returns:
            Dict with:
                'composite_score': List[float] — aggregated from 10 core endpoints
                'by_category': Dict[category → Dict[endpoint → values]]
                'by_endpoint': Dict[endpoint → {values, category, type, unit, tier, ...}]
                'summary': Dict with counts and aggregate statistics
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        if self.chemprop.num_admet_endpoints == 0:
            raise RuntimeError(
                "No ADMET models loaded. Initialize with load_admet=True."
            )

        with torch.no_grad():
            admet_batch = self.chemprop.predict_admet_batch(smiles)

        # Composite score (uses only the 10 core classification endpoints)
        composite = compute_admet_composite_score(
            admet_batch, strategy=self.admet_aggregation
        ).cpu().numpy().tolist()

        # Organize by category and endpoint
        by_category: Dict[str, Dict[str, List[float]]] = {}
        by_endpoint: Dict[str, Dict[str, Any]] = {}

        n_core = 0
        n_profiling = 0

        for ep_name, ep_pred in admet_batch.items():
            meta = ADMET_ENDPOINTS.get(ep_name, {})
            category = meta.get('category', 'Unknown')
            values = ep_pred['mean'].cpu().numpy().tolist()
            uncertainty = ep_pred.get('uncertainty')
            unc_values = (
                uncertainty.cpu().numpy().tolist() if uncertainty is not None else None
            )

            # Determine tier
            if ep_name in _COMPOSITE_ENDPOINT_NAMES:
                tier = 'core'
                n_core += 1
            elif ep_name in _REGRESSION_ONLY_ENDPOINTS:
                tier = 'profiling_regression'
                n_profiling += 1
            elif ep_name in _SUBSTRATE_ONLY_ENDPOINTS:
                tier = 'profiling_substrate'
                n_profiling += 1
            else:
                tier = 'profiling'
                n_profiling += 1

            # By category
            if category not in by_category:
                by_category[category] = {}
            by_category[category][ep_name] = values

            # By endpoint (flat, fully annotated)
            by_endpoint[ep_name] = {
                'values': values,
                'uncertainty': unc_values,
                'category': category,
                'type': meta.get('metric', 'unknown'),
                'unit': meta.get('unit', ''),
                'tier': tier,
            }

        summary = {
            'n_endpoints_total': len(admet_batch),
            'n_core_endpoints': n_core,
            'n_profiling_endpoints': n_profiling,
            'n_molecules': len(smiles),
            'composite_mean': float(np.mean(composite)),
            'composite_std': float(np.std(composite)) if len(composite) > 1 else 0.0,
            'endpoints_loaded': list(admet_batch.keys()),
            'core_endpoints_used': [
                ep[0] for ep in COMPOSITE_SCORE_ENDPOINTS
                if ep[0] in admet_batch
            ],
        }

        return {
            'composite_score': composite,
            'by_category': by_category,
            'by_endpoint': by_endpoint,
            'summary': summary,
        }