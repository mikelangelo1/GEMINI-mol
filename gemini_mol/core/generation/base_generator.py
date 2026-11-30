"""
GEMINI-Mol Generator — Main Orchestrator.

Coordinates the complete generation pipeline:
    1. Atom assignment (pocket-aware sizes and types)
    2. Reverse diffusion with uncertainty-guided rejection sampling
    3. Dual multi-objective guidance (learned embedding + surrogate gradients)
    4. Multi-target selectivity control via multi-canonical ensemble
    5. Molecule reconstruction (3D coordinates -> RDKit mols + SMILES)
    6. Post-generation validation and property scoring

Architecture:
    GEMINIMolGenerator delegates to specialized handlers:
        AtomAssigner          — pocket-conditioned initialization
        DiffusionSampler      — noise prediction (backbone + denoiser + obj_emb)
        GuidedReverseDiffusion — DDPM reverse loop with uncertainty rejection
        MultiObjectiveHandler — surrogate gradient guidance
        MultiTargetHandler    — dual-target selectivity
        ValidationRunner      — post-generation quality assessment

    All complex logic lives in handlers. This class is pure orchestration.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from rdkit import Chem

from ...config.generation_config import GenerationConfig
from ...models.se3_gnn_model import GeminiMol, ModelConfig
from ...models.surrogates.ensemble import SurrogateModelEnsemble
from ...modules.uncertainty import UncertaintyCalibrator
from ..diffusion import DiffusionDenoiser, DiffusionScheduler, LIGAND_COORD_SCALE
from ..multi_objective import ObjectiveEmbedding, ObjectiveWeights
from ..multi_target_selectivity import ProteinTarget
from ...infra.tools.rdkit_utils import evaluate_reconstruction
from ...infra.utils.molecule.constants import map_atom_type_only_to_index

from ...infra.utils.molecule.constants import map_atom_type_only_to_index
from .atom_assignment import AtomAssigner, HybridAtomAssigner
from .diffusion_sampler import DiffusionSampler
from .multi_objective_handler import MultiObjectiveHandler
from .multi_target_handler import MultiTargetHandler
from .reverse_diffusion import GuidedReverseDiffusion
from .validation import ValidationRunner

logger = logging.getLogger(__name__)


# Chemically-implausible substructures that the reconstruction occasionally emits (linker-stage
# artifacts): peroxides, hypohalites/O-halogen, N-halogen, halogen-halogen, and >2-catenated
# heteroatom chains (O-O-O / N-N-N). Candidates containing these are ranked BELOW clean ones so
# best-of-both prefers a drug-like reconstruction over an OpenBabel build that happens to connect.
_BAD_SMARTS_STR = [
    "[OX2][OX2]",            # peroxide O-O
    "[#8][F,Cl,Br,I]",       # hypohalite O-halogen
    "[#7][Br,I]",            # N-Br / N-I (unstable)
    "[F,Cl,Br,I][F,Cl,Br,I]", # halogen-halogen
    "[OX2][OX2][OX2]",       # tri-oxygen chain
]


def _count_bad_substructures(mol) -> int:
    """Number of chemically-implausible substructure matches in a molecule (0 = clean)."""
    from rdkit import Chem as _Chem
    global _BAD_SMARTS
    try:
        _BAD_SMARTS
    except NameError:
        _BAD_SMARTS = [p for p in (_Chem.MolFromSmarts(s) for s in _BAD_SMARTS_STR) if p is not None]
    n = 0
    for patt in _BAD_SMARTS:
        try:
            n += len(mol.GetSubstructMatches(patt))
        except Exception:
            pass
    return n


def molecule_tier(mol) -> int:
    """Classify a reconstruction for tiered output (don't discard — tag):
      1 = publication-ready (connected, no reactive/implausible groups)
      2 = connected but carries a flagged reactive group (peroxide, O/N-halogen, ...)
      3 = disconnected / unparseable.
    Tier 1 is the clean publication set; Tier 2 is preserved for review and is naturally excluded
    by a QED threshold (the flagged molecules are overwhelmingly low-QED)."""
    if mol is None:
        return 3
    try:
        smi = Chem.MolToSmiles(mol)
    except Exception:
        return 3
    if not smi or "." in smi:
        return 3
    return 2 if _count_bad_substructures(mol) > 0 else 1


# ═════════════════════════════════════════════════════════════════════════════
# Result Container
# ═════════════════════════════════════════════════════════════════════════════


@dataclass
class GenerationResult:
    """
    Typed container for generation outputs.

    Always populated after generate():
        positions, batch_idx, features, sizes, config, stats

    Populated after reconstruction (reconstruct=True):
        molecules, smiles, reconstruction_metrics

    Populated after validation (validate=True):
        validation_report
    """

    # Raw diffusion output
    positions: torch.Tensor          # [N_atoms, 3] final denoised coordinates
    batch_idx: torch.Tensor          # [N_atoms] molecule assignment
    features: List[torch.Tensor]     # Per-molecule atomic number tensors
    sizes: List[int]                 # Per-molecule atom counts
    config: GenerationConfig         # Config used for this generation
    stats: Dict                      # Diffusion loop diagnostics

    # FG assignments (Optional — populated when HybridAtomAssigner is used)
    fg_types: Optional[List[torch.Tensor]] = field(default_factory=list)
                                     # Per-molecule FG type index tensors [n_atoms]
    fg_local_pos: Optional[List[torch.Tensor]] = field(default=None)
                                     # Per-molecule idealized ring positions [n_atoms, 3]
                                     # from assign_hybrid — used to restore ring geometry
                                     # for reconstruction when diffusion scrambles positions
    # De-novo joint generation: final atom-type diffusion state [N_ligand, K]
    # (continuous; argmax -> add_aromatic class -> element + aromaticity). None for
    # legacy coordinate-only generation.
    ligand_type_t: Optional[torch.Tensor] = field(default=None)
    # Clean t=0 ligand invariant features [N_ligand, H] for the bond head (captured before
    # the epistemic MC-dropout passes overwrite the sampler cache). None for legacy gen.
    ligand_scalar: Optional[torch.Tensor] = field(default=None)
    # Binding-site centre used to map normalised generation coords back to world
    # Angstroms (world = normalised * LIGAND_COORD_SCALE + binding_center).
    binding_center: Optional[torch.Tensor] = field(default=None)

    # D3FG fragment generation metadata, carried on the RESULT (not on self) so it survives
    # multi-batch merges. frag_owner: [N_atoms] per-atom fragment id (-1 = linker); frag_type_arr:
    # [N_fragments] fragment type index per fragment id. Read by _reconstruct's frag_gen branch.
    frag_owner: Optional[np.ndarray] = field(default=None)
    frag_type_arr: Optional[np.ndarray] = field(default=None)

    # Post-reconstruction
    molecules: List[Optional[Chem.Mol]] = field(default_factory=list)
    smiles: List[str] = field(default_factory=list)
    reconstruction_metrics: List[Dict] = field(default_factory=list)

    # Post-validation
    validation_report: Optional[Dict] = None

    @property
    def num_molecules(self) -> int:
        return len(self.sizes)

    @property
    def num_valid(self) -> int:
        return sum(1 for m in self.molecules if m is not None)

    @property
    def num_connected(self) -> int:
        """Molecules with single connected component (no fragments)."""
        return sum(
            1 for m in self.reconstruction_metrics
            if m.get("connected", False)
        )

    @property
    def validity_rate(self) -> float:
        n = self.num_molecules
        return self.num_valid / n if n > 0 else 0.0

    @property
    def connectivity_rate(self) -> float:
        n = self.num_molecules
        return self.num_connected / n if n > 0 else 0.0

    def get_valid_molecules(self) -> List:
        """Return only successfully reconstructed molecules."""
        return [m for m in self.molecules if m is not None]

    def get_valid_smiles(self) -> List[str]:
        """Return SMILES for successfully reconstructed molecules."""
        return [s for s, m in zip(self.smiles, self.molecules) if m is not None and s]


# ═════════════════════════════════════════════════════════════════════════════
# Main Generator
# ═════════════════════════════════════════════════════════════════════════════


class GEMINIMolGenerator:
    """
    GEMINI-Mol generator orchestrating the full molecular generation pipeline.

    Integrates:
        - SE(3)-equivariant diffusion with protein conditioning
        - Uncertainty-guided rejection sampling (Section 3.2, Algorithms 1-2)
        - Multi-objective Pareto optimization (Section 3.3, Equation 11)
            * Learned: ObjectiveEmbedding conditions the denoiser on weight vector
            * Gradient: Surrogate ensemble provides explicit nabla_x f(x) guidance
        - Multi-target selectivity control (Section 3.4, Algorithm 3)
        - Molecule reconstruction with atom-count-aware normalization
    """

    def __init__(
        self,
        model: nn.Module,
        diffusion_denoiser: DiffusionDenoiser,
        diffusion_scheduler: DiffusionScheduler,
        objective_embedding: ObjectiveEmbedding,
        uncertainty_calibrator: UncertaintyCalibrator,
        device: torch.device,
        config: Optional[GenerationConfig] = None,
        surrogate_ensemble: Optional[SurrogateModelEnsemble] = None,
        pre_generation_model: Optional[nn.Module] = None,
    ):
        """
        Args:
            model: GeminiMol backbone (SE3-GNN)
            diffusion_denoiser: Denoiser head with optional objective conditioning
            diffusion_scheduler: DDPM noise schedule with p_sample()
            objective_embedding: Encodes weight vector w -> conditioning signal
            uncertainty_calibrator: Pre-calibrated rejection thresholds
            device: Torch device
            config: Generation configuration (defaults if None)
            surrogate_ensemble: Chemprop + Gnina for gradient guidance (optional)
            pre_generation_model: model for learned initialization (optional)
        """
        self.model = model.to(device)
        self.denoiser = diffusion_denoiser.to(device)
        self.scheduler = diffusion_scheduler.to(device)
        self.obj_emb = objective_embedding.to(device)
        self.calibrator = uncertainty_calibrator
        self.device = device
        self.config = config or GenerationConfig()
        self.surrogates = surrogate_ensemble
        self.pre_gen_model = (
            pre_generation_model.to(device) if pre_generation_model else None
        )

        # Initialize all handlers
        self._init_handlers()

        logger.info(
            f"GEMINIMolGenerator ready | device={device} | "
            f"surrogates={'yes' if self.multi_obj.has_surrogates else 'no'} | "
            f"pre_gen={'yes' if self.pre_gen_model else 'no'}"
        )

    def _init_handlers(self):
        """Initialize all specialized sub-components."""
        # Use HybridAtomAssigner by default (backward compatible)
        self.atom_assigner = HybridAtomAssigner(device=self.device)

        self.sampler = DiffusionSampler(
            model=self.model,
            denoiser=self.denoiser,
            objective_embedding=self.obj_emb,
            device=self.device,
            scheduler=self.scheduler,
        )

        self.uncertainty = GuidedReverseDiffusion(
            model=self.model,
            calibrator=self.calibrator,
            num_mc_samples=getattr(self.config, "num_mc_samples", 10),
            max_rejection_attempts=getattr(self.config, "max_rejection_attempts", 5),
        )

        self.multi_obj = MultiObjectiveHandler(
            surrogate_ensemble=self.surrogates,
            device=self.device,
        )

        self.multi_target = MultiTargetHandler(
            model=self.model,
            denoiser=self.denoiser,
            scheduler=self.scheduler,
            device=self.device,
        )

        self.validator = ValidationRunner()

    # ═════════════════════════════════════════════════════════════════════
    # Main Generation Pipeline
    # ═════════════════════════════════════════════════════════════════════

    def _generate_batch(
        self,
        primary_target: ProteinTarget,
        cfg: GenerationConfig,
        num_molecules: int,
    ) -> GenerationResult:
        """
        Generate a single batch of molecules through the diffusion pipeline.

        This is the core generation logic, called by generate() which may
        split large requests into multiple batches.
        """
        # 1. Multi-canonical ensemble (if dual-target)
        ensemble = None
        if cfg.use_multi_target and getattr(cfg, "secondary_target", None) is not None:
            ensemble = self.multi_target.prepare_ensemble(
                cfg.target_selectivity_ratio
            )

        # 2. Initialize sizes and atom features (the size prior / FG assignment).
        x_init, batch_idx, sizes, features, fg_types, fg_local_pos = self._initialize(
            primary_target, num_molecules, cfg
        )

        # Diffusion init x_T ~ N(0, I) in the pocket-centred normalised frame the model
        # was trained on. FULL Gaussian (NOT centre-of-mass-free): training uses full
        # ligand noise so the reverse process generates the ligand's placement within
        # the pocket; a CoM-free init would pin the molecule at the pocket centre (F-1).
        x_init = torch.randn_like(x_init)

        # Map atomic numbers to model indices using the canonical training mapping
        from ...data.constants import MAP_ATOM_TYPE_ONLY_TO_INDEX
        atom_to_idx = MAP_ATOM_TYPE_ONLY_TO_INDEX

        feature_indices = []
        for mol_feats in features:
            indices = []
            for z in mol_feats:
                z_int = int(z)
                if z_int in atom_to_idx:
                    indices.append(atom_to_idx[z_int])
                else:
                    logger.warning(f"Unknown atomic number {z_int} in initialization. Defaulting to Carbon (Index 0).")
                    indices.append(0) # Default to Carbon
            feature_indices.append(torch.tensor(indices, device=self.device, dtype=torch.long))

        self.sampler.set_ligand_features(feature_indices, fg_types=fg_types, fg_local_pos=fg_local_pos)

        # 3. Build unified noise function (captures all guidance)
        noise_fn = self._build_noise_fn(
            primary_target, cfg, ensemble, batch_idx, features
        )

        # 4. Run reverse diffusion
        diff_result = self.uncertainty.run_reverse_diffusion(
            noise_fn=noise_fn,
            x_init=x_init,
            scheduler=self.scheduler,
            batch_idx=batch_idx,
            use_rejection=getattr(cfg, "use_uncertainty_rejection", True),
            diffusion_sampler=self.sampler,
            fragment_project=(self._fragment_project
                              if getattr(cfg, "use_fragments", False) else None),
        )

        # 5. Build result
        return GenerationResult(
            positions=diff_result["positions"],
            batch_idx=batch_idx,
            features=features,
            sizes=sizes,
            config=cfg,
            stats=diff_result.get("stats", {}),
            fg_types=fg_types if fg_types is not None else [],
            fg_local_pos=fg_local_pos,
            ligand_type_t=diff_result.get("ligand_type_t"),
            ligand_scalar=diff_result.get("ligand_scalar"),
            binding_center=(primary_target.center.detach()
                            if primary_target is not None
                            and getattr(primary_target, "center", None) is not None
                            else None),
            # Capture this batch's fragment ownership so it survives merging (self._gen_owner is
            # overwritten by the next batch's _init_fragment).
            frag_owner=(getattr(self, "_gen_owner", None)
                        if getattr(cfg, "use_fragments", False) else None),
            frag_type_arr=(getattr(self, "_gen_type_arr", None)
                           if getattr(cfg, "use_fragments", False) else None),
        )

    @staticmethod
    def _merge_results(results: List['GenerationResult'], cfg: GenerationConfig) -> 'GenerationResult':
        """Merge multiple GenerationResult batches into one."""
        all_positions = []
        all_batch_idx = []
        all_features = []
        all_sizes = []
        all_stats = {}
        all_fg_types = []
        all_fg_local_pos = []
        offset = 0

        all_scalar = []
        all_type_t = []
        # Fragment metadata merge: owner ids are per-batch (0..n_frags_b-1), so shift each batch's
        # non-linker owners by the cumulative fragment count and concatenate the type arrays. Without
        # this, only the last batch's fragments were addressable -> IndexError / lost aromaticity at
        # N > generation_batch_size.
        all_frag_owner = []
        all_frag_type = []
        frag_offset = 0
        for r in results:
            all_positions.append(r.positions)
            # Shift batch_idx so molecule IDs don't collide
            all_batch_idx.append(r.batch_idx + offset)
            all_features.extend(r.features)
            all_sizes.extend(r.sizes)
            if r.fg_types:
                all_fg_types.extend(r.fg_types)
            if r.fg_local_pos:
                all_fg_local_pos.extend(r.fg_local_pos)
            all_scalar.append(r.ligand_scalar)
            all_type_t.append(r.ligand_type_t)
            if r.frag_owner is not None and r.frag_type_arr is not None:
                own = np.asarray(r.frag_owner)
                all_frag_owner.append(np.where(own >= 0, own + frag_offset, -1))
                all_frag_type.append(np.asarray(r.frag_type_arr))
                frag_offset += len(r.frag_type_arr)
            offset += len(r.sizes)

        # Only carry merged fragment metadata if EVERY batch produced it (else leave None so the
        # frag_gen branch cleanly disables rather than misaligning).
        frag_owner = (np.concatenate(all_frag_owner)
                      if all_frag_owner and len(all_frag_owner) == len(results) else None)
        frag_type_arr = (np.concatenate(all_frag_type)
                         if all_frag_type and len(all_frag_type) == len(results) else None)

        # Concatenate the per-ligand-atom bond-head inputs across batches. Without this the
        # merged result had ligand_scalar=None, so ANY generation larger than one batch
        # silently lost the bond head and fell back to geometry perception (killing predicted
        # aromaticity/connectivity). Concatenate only if every batch produced them.
        ligand_scalar = (torch.cat(all_scalar, dim=0)
                         if all(s is not None for s in all_scalar) else None)
        ligand_type_t = (torch.cat(all_type_t, dim=0)
                         if all(t is not None for t in all_type_t) else None)

        return GenerationResult(
            positions=torch.cat(all_positions, dim=0),
            batch_idx=torch.cat(all_batch_idx, dim=0),
            features=all_features,
            sizes=all_sizes,
            config=cfg,
            stats=all_stats,
            fg_types=all_fg_types if all_fg_types else [],
            fg_local_pos=all_fg_local_pos if all_fg_local_pos else None,
            ligand_scalar=ligand_scalar,
            ligand_type_t=ligand_type_t,
            frag_owner=frag_owner,
            frag_type_arr=frag_type_arr,
        )

    def generate(
        self,
        primary_target: ProteinTarget,
        config: Optional[GenerationConfig] = None,
        secondary_target: Optional[ProteinTarget] = None,
        reconstruct: bool = True,
        validate: bool = False,
    ) -> GenerationResult:
        """
        Algorithm 4: Unified Generation.

        Pipeline:
            1. Initialize atom positions and types (pocket-aware)
            2. Run reverse diffusion T -> 0 with all guidance modes
            3. Reconstruct molecules from final 3D coordinates
            4. Optionally validate with comprehensive scoring

        Supports batched generation via config.generation_batch_size to
        avoid OOM on large pockets. Molecules are generated in chunks
        and results are merged.

        Args:
            primary_target: Protein target for conditional generation
            config: Override generation config (None = use instance default)
            secondary_target: Second target for selectivity (overrides config)
            reconstruct: Convert final positions to RDKit molecules
            validate: Run comprehensive validation on reconstructed molecules

        Returns:
            GenerationResult with positions, molecules, SMILES, metrics
        """
        cfg = config or self.config
        self.model.eval()

        # Override secondary target if provided directly
        if secondary_target is not None:
            cfg = self._config_with_secondary(cfg, secondary_target)

        total = cfg.num_molecules
        batch_size = getattr(cfg, "generation_batch_size", 0) or total

        logger.info(
            f"Generating {total} molecules | "
            f"T={self.scheduler.num_timesteps} | "
            f"batch_size={batch_size} | "
            f"guidance={cfg.guidance_scale} | "
            f"multi_obj={cfg.use_multi_objective} | "
            f"multi_target={cfg.use_multi_target}"
        )

        # Split into batches
        batch_results = []
        generated = 0
        batch_num = 0
        while generated < total:
            chunk = min(batch_size, total - generated)
            batch_num += 1
            logger.info(f"Batch {batch_num}: generating {chunk} molecules ({generated}/{total} done)")
            batch_result = self._generate_batch(primary_target, cfg, chunk)
            batch_results.append(batch_result)
            generated += chunk

        # Merge batches
        if len(batch_results) == 1:
            result = batch_results[0]
        else:
            result = self._merge_results(batch_results, cfg)

        # Reconstruct molecules from 3D coordinates
        if reconstruct:
            self._reconstruct(result)

        # Validate
        if validate and result.molecules:
            result.validation_report = self.validator.validate(
                result.molecules, primary_target
            )

        return result

    # ═════════════════════════════════════════════════════════════════════
    # Initialization
    # ═════════════════════════════════════════════════════════════════════

    def _initialize(
        self,
        target: ProteinTarget,
        num_molecules: int,
        config: GenerationConfig,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[torch.Tensor], Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]]:
        """
        Initialize positions, batch_idx, sizes, and atom features.

        Returns:
            (x_init, batch_idx, sizes, features, fg_types, fg_local_pos)
        """
        if getattr(config, "use_fragments", False):
            return self._init_fragment(target, num_molecules, config)

        if target is not None:
            if self.pre_gen_model is not None:
                # PreGen doesn't support FGs yet
                x, b, s, f = self._init_pregen(target, num_molecules)
                return x, b, s, f, None, None
            return self._init_heuristic(target, num_molecules, config)

        logger.warning("No target provided - using fixed atom count.")
        x, b, s, f = self._init_fixed(num_molecules, config)
        return x, b, s, f, None, None

    def _init_heuristic(
        self, target: ProteinTarget, n: int, config: GenerationConfig
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[torch.Tensor], Optional[List[torch.Tensor]], Optional[List[torch.Tensor]]]:
        """Pocket-size-based atom assignment with scaffold-aware initialization."""

        fg_types = None
        fg_local_pos = None
        # Always use the Hybrid path when HybridAtomAssigner is present.
        # The previous check `getattr(config, "use_ligand_fg", False)` was always
        # False because GenerationConfig has no such field, silently skipping the
        # drug-like FG initialization entirely.
        if isinstance(self.atom_assigner, HybridAtomAssigner):
            logger.info("Using Hybrid Generation (Atoms + Functional Groups)")
            sizes, features, fg_types, fg_local_pos = self.atom_assigner.assign_hybrid(target, n, config)
        else:
            sizes, features = self.atom_assigner.assign(target, n)

        batch_idx = self.atom_assigner.build_batch_index(sizes)

        # Position initialization: x_T ~ N(0, I), matching the forward-diffusion
        # endpoint the model was trained on (PIPELINE_AUDIT.md E-1). The previous
        # "scaffold-aware" init seeded ligand coordinates from idealized aromatic-ring
        # geometry (+0.15A jitter) — a crutch for the undertrained model that (a) fed
        # the model out-of-distribution input at every high-t reverse step, and (b)
        # inflated apparent aromaticity (rings came from the seed, not the model).
        # fg_types / fg_local_pos are still returned for FG conditioning / reconstruction
        # but MUST NOT seed positions.
        x_init = self.atom_assigner.initialize_positions(sizes, target)
        logger.info(f"Init: {sum(sizes)} atoms ~ N(0,I), sizes={sizes}")
        return x_init, batch_idx, sizes, features, fg_types, fg_local_pos

    def _init_pregen(
        self, target: ProteinTarget, n: int
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[torch.Tensor]]:
        """ pre-generation model initialization."""
        p_data = Data(x=target.features, pos=target.center.unsqueeze(0))
        if hasattr(target, "atoms") and target.atoms is not None:
            p_data = target.atoms

        p_batch = Batch.from_data_list([p_data] * n).to(self.device)
        pred_com, pred_sizes = self.pre_gen_model(p_batch)

        sizes = pred_sizes.cpu().tolist()
        batch_idx = self.atom_assigner.build_batch_index(sizes)
        total = sum(sizes)

        # Center at predicted CoM with controlled noise
        x_com = torch.repeat_interleave(
            pred_com, pred_sizes.to(self.device), dim=0
        )
        x_init = x_com + torch.randn(total, 3, device=self.device) * 1.5

        features = [
            torch.full((s,), 6, dtype=torch.long, device=self.device) for s in sizes
        ]
        logger.info(f"PreGen init: {total} atoms, CoM")
        return x_init, batch_idx, sizes, features

    def _init_fixed(
        self, n: int, config: GenerationConfig
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[torch.Tensor]]:
        """Fixed-size initialization for unconditional generation."""
        na = getattr(config, "num_atoms", 25)
        total = n * na
        x_init = torch.randn(total, 3, device=self.device) * 1.5
        batch_idx = torch.arange(n, device=self.device).repeat_interleave(na)
        features = [
            torch.full((na,), 6, dtype=torch.long, device=self.device) for _ in range(n)
        ]
        return x_init, batch_idx, [na] * n, features

    def _init_fragment(self, target, num_molecules, config):
        """D3FG-style init: sample real fragment PLANS (drug-like compositions) and expand to
        atoms. Fragment atoms carry their fragment id in ``self._gen_owner`` (for rigid projection
        during the reverse loop) and their fragment TYPE as fg_types (a valid categorical
        condition — the plan, not a geometry leak). Positions start at the N(0,I) prior."""
        import numpy as _np
        import random as _random
        from ...data.fragment_targets import load_fragment_plans, plan_to_atoms
        from ...data.functional_groups import FG_NAME_TO_INDEX
        others = FG_NAME_TO_INDEX.get('Others', 0)
        if getattr(self, '_frag_plans', None) is None:
            path = getattr(config, 'fragment_plans_path', 'data/fragment_plans.pkl')
            self._frag_plans = load_fragment_plans(path)
        sizes, features, fg_types_list, owner_chunks, type_by_id = [], [], [], [], []
        gfid = 0; attempts = 0
        while len(sizes) < num_molecules and attempts < num_molecules * 40:
            attempts += 1
            els, own, tbid = plan_to_atoms(_random.choice(self._frag_plans))
            if len(els) == 0:
                continue
            sizes.append(int(len(els)))
            features.append(torch.tensor(els, dtype=torch.long, device=self.device))
            fgt = _np.full(len(els), others, dtype=_np.int64)
            for k in range(len(els)):
                if own[k] >= 0:
                    fgt[k] = int(tbid[int(own[k])])
            fg_types_list.append(torch.tensor(fgt, dtype=torch.long, device=self.device))
            owner_chunks.append(_np.where(own >= 0, own + gfid, -1))
            type_by_id.extend(int(x) for x in tbid); gfid += len(tbid)
        self._gen_owner = _np.concatenate(owner_chunks) if owner_chunks else _np.zeros(0, dtype=_np.int64)
        self._gen_type_arr = _np.asarray(type_by_id, dtype=_np.int64)
        batch_idx = self.atom_assigner.build_batch_index(sizes)
        x_init = self.atom_assigner.initialize_positions(sizes, target)
        logger.info(f"Fragment init: {sum(sizes)} atoms, {gfid} fragments across {len(sizes)} mols")
        return x_init, batch_idx, sizes, features, fg_types_list, None

    def _fragment_project(self, x_t):
        """Project every fragment's ligand atoms onto its rigid canonical template (Kabsch), so
        aromatic rings stay exact rigid bodies throughout the reverse process. Linker atoms and
        protein are untouched. Applied after each p_sample step."""
        owner = getattr(self, '_gen_owner', None)
        if owner is None or owner.size == 0:
            return x_t
        from ...data.fragment_targets import project_fragments
        xn = x_t.detach().cpu().numpy()
        if len(owner) != len(xn):
            return x_t
        # x_t is in the NORMALISED frame -> scale the Angstrom templates by LIGAND_COORD_SCALE so
        # projected fragments have the right size (else fragments come out ~2.7x too big).
        proj = project_fragments(xn, owner, self._gen_type_arr, template_scale=LIGAND_COORD_SCALE)
        return torch.as_tensor(proj, device=x_t.device, dtype=x_t.dtype)

    # ═════════════════════════════════════════════════════════════════════
    # Unified Noise Function (Algorithm 4 inner loop)
    # ═════════════════════════════════════════════════════════════════════

    def _build_noise_fn(self, primary_target, config, ensemble, batch_idx, features):
        """
        Build a closure that captures all generation state and returns
        the unified noise prediction for any (x_t, t).

        This is the function passed to GuidedReverseDiffusion.run_reverse_diffusion().
        """
        atomic_numbers = torch.cat(features)

        def noise_fn(x_t: torch.Tensor, t: torch.Tensor) -> Dict[str, torch.Tensor]:
            return self._unified_noise_step(
                x_t=x_t,
                t=t,
                primary_target=primary_target,
                config=config,
                ensemble=ensemble,
                batch_idx=batch_idx,
                atomic_numbers=atomic_numbers,
            )

        return noise_fn

    def _unified_noise_step(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        primary_target: ProteinTarget,
        config: GenerationConfig,
        ensemble,
        batch_idx: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Algorithm 4: Single reverse-step noise prediction with all guidance.

        Multi-objective guidance has two complementary mechanisms:

        A. LEARNED CONDITIONING (ObjectiveEmbedding -> denoiser):
           eps_cond = denoiser(features, t, obj_emb=embed(w))    # knows about w
           eps_uncond = denoiser(features, t, obj_emb=None)       # doesn't know w
           eps_cfg = eps_uncond + s * (eps_cond - eps_uncond)     # CFG amplifies

        B. POST-HOC GRADIENT GUIDANCE (surrogates -> nabla_x f):
           eps_final = eps_cfg + lambda * nabla_x f(x)           # explicit push

        Returns:
            Dict with 'noise_pred' [N_atoms, 3] and 'sigma' [N_atoms, 1]
        """
        # Objective weights for learned conditioning (None if single-objective)
        obj_w = config.objective_weights if config.use_multi_objective else None

        # CFG requires the model to have been trained with conditioning dropout
        # (randomly dropping protein context during training). Without that training,
        # the unconditional prediction is garbage and CFG amplifies the error.
        # Use guidance_scale=1.0 to disable CFG (just use conditional prediction).
        use_cfg = config.guidance_scale != 1.0

        # Both the coordinate-noise and the atom-type-noise streams are produced by
        # the model and combined with the SAME multi-objective (CFG) / multi-target
        # weights, so guidance/selectivity apply jointly to geometry and identity.
        def _mix(uncond, a, b):
            """Apply CFG / dual-target / single-target mixing to one stream."""
            if config.use_multi_target and ensemble is not None:
                if use_cfg:
                    return self.multi_target.mix_scores(uncond, a, b, ensemble,
                                                        config.guidance_scale)
                beta_sum = ensemble.beta_1 + ensemble.beta_2
                return (ensemble.beta_1 * a + ensemble.beta_2 * b) / beta_sum
            if use_cfg:
                return uncond + config.guidance_scale * (a - uncond)
            return a

        cu = tu = None
        if use_cfg:
            cu, tu = self.sampler.predict_noise(
                x_t, t, batch_idx, target=None, objective_weights=None, return_type=True)

        if config.use_multi_target and ensemble is not None:
            c1, t1 = self.sampler.predict_noise(
                x_t, t, batch_idx, target=primary_target, objective_weights=obj_w,
                return_type=True)
            c2, t2 = self.sampler.predict_noise(
                x_t, t, batch_idx, target=config.secondary_target, objective_weights=obj_w,
                return_type=True)
            eps_guided = _mix(cu, c1, c2)
            type_guided = _mix(tu, t1, t2) if (t1 is not None and t2 is not None) else None
        else:
            cc, tc = self.sampler.predict_noise(
                x_t, t, batch_idx, target=primary_target, objective_weights=obj_w,
                return_type=True)
            eps_guided = _mix(cu, cc, cc)
            type_guided = _mix(tu, tc, tc) if tc is not None else None

        # C. Post-hoc surrogate gradient guidance (Equation 11) — COORDINATES only
        # (property gradients are with respect to atom positions).
        if config.use_multi_objective and config.objective_weights is not None:
            eps_guided = self.multi_obj.apply_property_gradients(
                x_t=x_t,
                eps_guided=eps_guided,
                weights=config.objective_weights,
                target=primary_target,
                batch_idx=batch_idx,
                guidance_scale=config.guidance_scale,
                atomic_numbers=atomic_numbers,
            )

        # C2. Uncertainty-corrected AFFINITY guidance (Path C): add the risk-weighted gradient of
        # predicted binding affinity (our differentiable SE(3) ensemble) w.r.t. the ligand coords.
        # x_t here is ligand-only (normalised frame); eps_guided is the predicted clean x0 (same
        # frame), so the delta is added directly. Guidance is skipped at high t and down-weighted
        # where the ensemble is uncertain (the OOD failure mode we measured).
        ag = getattr(self, "_affinity_guidance", None)
        if ag is not None:
            try:
                t_frac = float(t.view(-1)[0].item()) / float(ag.T)
                delta = ag.gradient(x_t, atomic_numbers, batch_idx, t_frac)
                if delta is not None:
                    eps_guided = eps_guided + delta
                    ag.n_applied += 1
            except Exception as _e:
                if getattr(ag, "_dbg", True):
                    import traceback as _tb
                    print(f"[AFFINITY-GUIDANCE ERROR] x_t={tuple(x_t.shape)} "
                          f"z={tuple(atomic_numbers.shape)} b={tuple(batch_idx.shape)}: {_e}", flush=True)
                    _tb.print_exc()
                    ag._dbg = False   # print once

        # C3. Protein-ligand CLASH-repulsion guidance: push generated ligand atoms out of protein
        # van-der-Waals overlap so poses are emitted clash-free (root-cause fix for the +8.6
        # Vina_Score / 8% clashing-atom defect). Analytic, correct-by-construction; added to x0.
        # NB: the push is computed on eps_guided (the predicted CLEAN x0), NOT the noisy x_t — clashes
        # on scattered noisy coords push in meaningless directions (that made clashes WORSE).
        cg = getattr(self, "_clash_guidance", None)
        if cg is not None:
            try:
                t_frac = float(t.view(-1)[0].item()) / float(cg.T)
                delta = cg.gradient(eps_guided, atomic_numbers, batch_idx, t_frac)
                if delta is not None:
                    eps_guided = eps_guided + delta
                    cg.n_applied += 1
            except Exception as _e:
                if getattr(cg, "_dbg", True):
                    import traceback as _tb
                    print(f"[CLASH-GUIDANCE ERROR] x_t={tuple(x_t.shape)}: {_e}", flush=True)
                    _tb.print_exc()
                    cg._dbg = False

        # D. Aleatoric uncertainty
        sigma = self.sampler.predict_aleatoric(x_t, t, batch_idx, primary_target)

        return {"noise_pred": eps_guided, "type_logits": type_guided, "sigma": sigma}

    # ═════════════════════════════════════════════════════════════════════
    # Molecule Reconstruction
    # ═════════════════════════════════════════════════════════════════════

    @staticmethod
    def _score_reconstruction(m) -> tuple:
        """Rank a candidate reconstruction: CONNECTED-and-valid first, then by DRUG-LIKENESS (QED).
        QED already rewards aromatic rings AND penalises over-fusing / high MW, so ranking by QED
        picks the drug-like candidate (e.g. the explicit assembler over an over-fused geometry
        build) instead of just 'most aromatic', which had been selecting complex polycyclics."""
        if m is None:
            return (-1, -1.0)
        # Sanitize a COPY before scoring: the assembler returns an unsanitized RWMol, so scoring it
        # raw (MolToSmiles/QED/GetRingInfo) mis-ranked the clean assembler as invalid and let the
        # artifact-laden geometry build win ~50% of the time. Judge both candidates on equal footing.
        try:
            mm = Chem.Mol(m)
            Chem.SanitizeMol(mm)
            smi = Chem.MolToSmiles(mm)
            connected = bool(smi) and "." not in smi
        except Exception:
            return (0, -1.0)
        if not connected:
            return (0, -1.0)
        try:
            from rdkit.Chem import QED as _QED
            q = _QED.qed(mm)
        except Exception:
            q = 0.0
        # Demote candidates with implausible linker-stage groups (peroxides, O/N-halogen, ...) so a
        # clean drug-like build outranks an OpenBabel one that connected via a bad bond.
        q -= 0.3 * _count_bad_substructures(mm)
        # Demote SPURIOUS SMALL RINGS (3-/4-membered) — almost always distance-perception artifacts
        # (fabricated triangles), not real chemistry. The valence-constrained assembler produces NONE,
        # so this makes the clean assembler outrank an artifact-laden geometry build.
        try:
            small = sum(1 for r in mm.GetRingInfo().AtomRings() if len(r) <= 4)
            q -= 2.0 * small   # > max QED (1.0): any fabricated small ring loses to a clean candidate
        except Exception:
            pass
        return (1, q)

    def _reconstruct(self, result: GenerationResult):
        """Build RDKit molecules from the model's PREDICTED atoms + bonds (joint generation).

        The model jointly diffuses coordinates and atom types and has a trained bond head, so
        connectivity (including aromaticity) is read DIRECTLY from those predictions via
        build_mol_from_graph — not inferred from the generated geometry. This matters because
        the reconstruction-ceiling test showed distance perception recovers ~84% aromatic from
        REAL coordinates but only ~14% from the model's (imperfect, compact) generated geometry,
        whereas the bond head learned the chemistry the geometry can't express. Geometry
        perception (reconstruct_geometry) is kept as the FALLBACK when the type/scalar streams
        are unavailable or the bond-head build fails.

        Populates result.molecules, result.smiles, result.reconstruction_metrics.
        """
        from ...infra.tools.geometry_reconstruct import reconstruct_geometry

        # Generation runs in the normalised, binding-site-centred frame; the conformer is
        # written in world Angstroms (coords * scale + pocket centre).
        positions_norm = result.positions.detach()
        if result.binding_center is not None:
            positions = (positions_norm * LIGAND_COORD_SCALE
                         + result.binding_center.to(positions_norm.device))
        else:
            positions = positions_norm * LIGAND_COORD_SCALE
        batch_idx = result.batch_idx

        # Atom elements + aromaticity + bonds all come from the MODEL, read off a single clean
        # per-ligand-atom invariant feature tensor (scalar). We prefer the clean t=0 scalar
        # captured in the result (the sampler cache may have been clobbered by the post-loop
        # epistemic MC-dropout passes). From scalar, the type head gives the per-atom class
        # (element + aromaticity) and the bond head gives connectivity — neither depends on the
        # fragile diffused-type stream. We use the diffused type stream only if the scalar is
        # unavailable/misaligned, and geometry perception as the final fallback.
        from ...data.constants import MAP_INDEX_TO_ATOM_TYPE_AROMATIC
        scalar = result.ligand_scalar
        if scalar is None:
            scalar = getattr(self.sampler, "last_scalar", None)
        scalar_ok = scalar is not None and scalar.shape[0] == batch_idx.shape[0]
        type_stream = result.ligand_type_t
        stream_ok = type_stream is not None and type_stream.shape[0] == batch_idx.shape[0]

        # Per-atom atom-type CLASS index [N_ligand]: from the type head on the clean scalar
        # (preferred — always aligned), else the diffused type stream.
        type_cls = None
        if scalar_ok and hasattr(self.model, "type_head"):
            try:
                type_cls = self.model.type_head(scalar).argmax(-1)
            except Exception as e:  # pragma: no cover
                logger.debug(f"type_head decode failed: {e}")
                type_cls = None
        if type_cls is None and stream_ok:
            type_cls = type_stream.argmax(-1)

        use_bond_head = scalar_ok and type_cls is not None
        if use_bond_head:
            from ...infra.tools.rdkit_utils import build_mol_from_graph

        molecules = []
        smiles_list = []
        metrics = []

        # Fragment generation: reconstruct with EXPLICIT template bonds (aromaticity by
        # construction) instead of geometry perception, which loses rings when the model places
        # fragments imperfectly. Uses the per-atom fragment ownership stored at init.
        # Prefer the fragment metadata carried on the RESULT (survives multi-batch merges); fall
        # back to the per-instance attributes only for the single-batch legacy path.
        owner_np = result.frag_owner if result.frag_owner is not None else getattr(self, "_gen_owner", None)
        type_arr = result.frag_type_arr if result.frag_type_arr is not None else getattr(self, "_gen_type_arr", None)
        frag_gen = (owner_np is not None and owner_np.size == batch_idx.shape[0]
                    and type_arr is not None)
        if frag_gen:
            from ...data.fragment_targets import assemble_fragment_aware

        for mol_id in range(result.num_molecules):
            mask = batch_idx == mol_id
            xyz = positions[mask].cpu().numpy()
            if frag_gen:
                z = result.features[mol_id].detach().cpu().numpy().tolist()
                owner_m = owner_np[mask.detach().cpu().numpy()]
                # Best-of-both: geometry perception (valid; perceives the rigid rings now the scale
                # is correct) vs explicit-bond assembler (aromaticity guaranteed). Keep the one that
                # is valid-then-most-aromatic (self._score_reconstruction).
                fcands = []
                try: fcands.append(reconstruct_geometry(xyz, z))
                except Exception: pass
                try: fcands.append(assemble_fragment_aware(z, xyz, owner_m, type_arr))
                except Exception: pass
                fcands = [m for m in fcands if m is not None]
                mol = max(fcands, key=self._score_reconstruction) if fcands else None
                # Optional SAFE MMFF relaxation: snap bonds/angles to physical values, but keep the
                # relaxed molecule ONLY if it stays connected and as drug-like (same score) — naive
                # relaxation distorts/breaks the messier (over-fused) molecules, so we reject those.
                _ri = int(getattr(result.config, "relax_iters", 0) or 0)
                if mol is not None and _ri > 0:
                    try:
                        from ...infra.tools.rdkit_utils import mmff_relax
                        rmol = mmff_relax(Chem.Mol(mol), relax_iter=_ri)
                        if rmol is not None and self._score_reconstruction(rmol) >= self._score_reconstruction(mol):
                            mol = rmol
                    except Exception:
                        pass
                metric = evaluate_reconstruction(mol, len(z))
                metric["tier"] = molecule_tier(mol)   # 1=clean 2=flagged-reactive 3=disconnected
                molecules.append(mol); metrics.append(metric)
                smiles_list.append(metric.get("smiles", ""))
                continue
            if type_cls is not None:
                tix = type_cls[mask].tolist()
                z = [MAP_INDEX_TO_ATOM_TYPE_AROMATIC[int(k)][0] for k in tix]
                aromatic = [bool(MAP_INDEX_TO_ATOM_TYPE_AROMATIC[int(k)][1]) for k in tix]
            else:
                z = result.features[mol_id].cpu().numpy().tolist()
                aromatic = None

            # Build BOTH candidates and keep the better one. Once the coordinate geometry is
            # sharp (bond-std ~0.12A, near real), distance-based perception (reconstruct_geometry)
            # recovers far more valid + AROMATIC molecules than the bond head — a direct probe
            # on generated coords showed geometry 8/10 valid & 4/10 aromatic vs bond-head 3/10
            # valid & 0/10 aromatic (7/10 bond-head builds fail sanitize on bad valence, the rest
            # strip aromaticity). The old "bond-head primary" order was justified only when the
            # geometry was too loose to perceive bonds (14% aromatic ceiling); that no longer
            # holds. So score both and pick valid-then-most-aromatic-then-largest.
            cands = []
            if use_bond_head:
                try:
                    bond_mat = self.model.bond_logits(
                        scalar[mask], positions_norm[mask]
                    ).argmax(-1).cpu().numpy()
                    cands.append(build_mol_from_graph(z, aromatic, xyz, bond_mat))
                except Exception as e:  # pragma: no cover - must never crash generation
                    logger.debug(f"Bond-head build failed for mol {mol_id}: {e}")
            try:
                cands.append(reconstruct_geometry(xyz, z))
            except Exception as e:  # pragma: no cover - reconstruction must never crash gen
                logger.debug(f"Geometry reconstruction failed for mol {mol_id}: {e}")
            cands = [m for m in cands if m is not None]
            mol = max(cands, key=self._score_reconstruction) if cands else None
            metric = evaluate_reconstruction(mol, len(z))
            molecules.append(mol)
            metrics.append(metric)
            smiles_list.append(metric.get("smiles", ""))

        result.molecules = molecules
        result.smiles = smiles_list
        result.reconstruction_metrics = metrics


        # Summary
        n_valid = sum(1 for m in metrics if m.get("valid", False))
        n_connected = sum(1 for m in metrics if m.get("connected", False))
        mean_recovery = sum(m.get("atom_recovery", 0) for m in metrics) / max(len(metrics), 1)
        n_aromatic = sum(1 for s in smiles_list if any(c in s for c in ('c', 'n', 'o', 's')))

        # Post-generation chemical-validity & synthesizability screen.
        # Non-destructive: every molecule is annotated with a pass/fail decision
        # and the rules it violated (bridged cages, allenes, macrocycles, high
        # SA, etc.), so downstream code can filter on chemically plausible,
        # synthesizable candidates before docking/reporting.
        try:
            from ...analysis.chem_validity import ChemicalValidityFilter

            screen = ChemicalValidityFilter().screen_many(smiles_list)
            result.chem_validity = [
                {"passed": r.passed, "violations": r.violations,
                 "sa_score": r.sa_score, "smiles": r.smiles}
                for r in screen["reports"]
            ]
            result.passed_smiles = screen["kept_smiles"]
            n_plausible = screen["n_pass"]
        except Exception as e:  # pragma: no cover - screening must never break gen
            logger.debug(f"Chemical-validity screen skipped: {e}")
            n_plausible = None

        logger.info(
            f"Reconstruction: {n_valid}/{result.num_molecules} valid, "
            f"{n_connected} connected, "
            f"{n_aromatic} aromatic, "
            + (f"{n_plausible} chemically plausible, " if n_plausible is not None else "")
            + f"atom recovery {mean_recovery:.1%}"
        )

    # ═════════════════════════════════════════════════════════════════════
    # Calibration
    # ═════════════════════════════════════════════════════════════════════

    def calibrate_uncertainty(self, val_loader):
        """Algorithm 1: Calibrate uncertainty thresholds on validation data."""
        self.uncertainty.calibrate(val_loader, self.scheduler)

    def calibrate_gradient_scales(self, val_batch, objective_weights):
        """Calibrate surrogate gradient magnitudes against diffusion noise."""
        self.multi_obj.calibrate_gradient_scale(
            val_batch, objective_weights, self.sampler.predict_noise
        )

    # ═════════════════════════════════════════════════════════════════════
    # Validation
    # ═════════════════════════════════════════════════════════════════════

    def run_validation(
        self,
        molecules: List,
        target: Optional[ProteinTarget] = None,
        save_path: Optional[str] = None,
    ) -> Dict:
        """Run comprehensive validation on molecules."""
        return self.validator.validate(molecules, target, save_path)

    def validate_generation(
        self,
        result: GenerationResult,
        primary_target: ProteinTarget,
        secondary_target: Optional[ProteinTarget] = None,
    ) -> Dict[str, float]:
        """Post-generation verification (uncertainty + selectivity)."""
        report = {
            "validity_rate": self.uncertainty.get_validity_rate(
                result.positions, result.batch_idx
            ),
        }

        if secondary_target is not None:
            report.update(
                self.multi_target.validate_selectivity(
                    positions=result.positions,
                    batch_idx=result.batch_idx,
                    primary_target=primary_target,
                    secondary_target=secondary_target,
                    desired_ratio=self.config.target_selectivity_ratio,
                )
            )

        return report

    # ═════════════════════════════════════════════════════════════════════
    # Pareto Exploration
    # ═════════════════════════════════════════════════════════════════════

    def explore_pareto_frontier(
        self,
        primary_target: ProteinTarget,
        weight_sets: List[ObjectiveWeights],
        mols_per_weight: int = 5,
    ) -> List[GenerationResult]:
        """
        Explore Pareto frontier by generating with different weight vectors.

        Each weight configuration generates a batch of molecules. The
        collection traces out the achievable property trade-off surface.
        """
        logger.info(
            f"Pareto exploration: {len(weight_sets)} weights x "
            f"{mols_per_weight} molecules"
        )

        results = []
        for i, weights in enumerate(weight_sets):
            logger.info(f"  [{i+1}/{len(weight_sets)}] {weights}")
            cfg = GenerationConfig(
                num_molecules=mols_per_weight,
                use_multi_objective=True,
                objective_weights=weights,
                guidance_scale=self.config.guidance_scale,
            )
            result = self.generate(primary_target, config=cfg)
            results.append(result)

        logger.info("Pareto frontier exploration complete.")
        return results

    # ═════════════════════════════════════════════════════════════════════
    # Checkpointing
    # ═════════════════════════════════════════════════════════════════════

    def save(self, path: Union[str, Path]):
        """Save full generator state for reproducible restoration."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        state = {
            "model_state": self.model.state_dict(),
            "denoiser_state": self.denoiser.state_dict(),
            "obj_emb_state": self.obj_emb.state_dict(),
            "tau_ep": getattr(self.calibrator, "tau_ep", None),
            "tau_al": getattr(self.calibrator, "tau_al", None),
            "gradient_scale": self.multi_obj.gradient_scale,
            "config": self.config,
            "model_config": self.model.config.__dict__,
            "scheduler_config": {
                "num_timesteps": self.scheduler.num_timesteps,
                "beta_start": self.scheduler.beta_start,
                "beta_end": self.scheduler.beta_end,
                "schedule_type": self.scheduler.schedule_type,
            },
        }

        torch.save(state, path / "gemini_generator_state.pt")
        logger.info(f"Generator saved: {path}")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: torch.device,
        surrogate_ensemble: Optional[SurrogateModelEnsemble] = None,
    ) -> "GEMINIMolGenerator":
        """
        Restore generator from saved checkpoint.

        Reconstructs model, denoiser, scheduler, objective embedding,
        and uncertainty calibrator from saved state. Optionally accepts
        a pre-built surrogate ensemble (cannot be serialized).

        Args:
            checkpoint_path: Directory containing gemini_generator_state.pt
            device: Target device
            surrogate_ensemble: Optional pre-built surrogate ensemble

        Returns:
            Restored GEMINIMolGenerator
        """
        path = Path(checkpoint_path)
        state = torch.load(
            path / "gemini_generator_state.pt",
            map_location=device,
            weights_only=False,
        )

        # Reconstruct model
        m_cfg = ModelConfig(**state["model_config"])
        model = GeminiMol(m_cfg)
        model.load_state_dict(state["model_state"])

        # Reconstruct denoiser
        denoiser = DiffusionDenoiser(
            hidden_size=m_cfg.hidden_size,
            objective_embedding_dim=getattr(m_cfg, "objective_embedding_dim", 256),
        )
        if "denoiser_state" in state:
            denoiser.load_state_dict(state["denoiser_state"])

        # Reconstruct scheduler
        sched_cfg = state.get("scheduler_config", {})
        scheduler = DiffusionScheduler(
            num_timesteps=sched_cfg.get("num_timesteps", 1000),
            beta_start=sched_cfg.get("beta_start", 0.0001),
            beta_end=sched_cfg.get("beta_end", 0.02),
            schedule_type=sched_cfg.get("schedule_type", "linear"),
        )

        # Reconstruct objective embedding
        obj_emb = ObjectiveEmbedding(m_cfg.hidden_size)
        if "obj_emb_state" in state:
            obj_emb.load_state_dict(state["obj_emb_state"])

        # Reconstruct calibrator
        calibrator = UncertaintyCalibrator()
        if state.get("tau_ep") is not None:
            calibrator.tau_ep = state["tau_ep"]
        if state.get("tau_al") is not None:
            calibrator.tau_al = state["tau_al"]

        gen_config = state.get("config", GenerationConfig())

        generator = cls(
            model=model,
            diffusion_denoiser=denoiser,
            diffusion_scheduler=scheduler,
            objective_embedding=obj_emb,
            uncertainty_calibrator=calibrator,
            device=device,
            config=gen_config,
            surrogate_ensemble=surrogate_ensemble,
        )

        # Restore calibrated gradient scale
        generator.multi_obj.gradient_scale = state.get("gradient_scale", 1.0)

        logger.info(f"Generator restored from {checkpoint_path}")
        return generator

    # ═════════════════════════════════════════════════════════════════════
    # Helpers
    # ═════════════════════════════════════════════════════════════════════

    @staticmethod
    def _config_with_secondary(
        cfg: GenerationConfig, secondary: ProteinTarget
    ) -> GenerationConfig:
        """Create a copy of config with secondary target and multi-target enabled."""
        # Shallow copy via dataclass replacement
        import dataclasses
        new_cfg = dataclasses.replace(
            cfg,
            use_multi_target=True,
            secondary_target=secondary,
        )
        return new_cfg