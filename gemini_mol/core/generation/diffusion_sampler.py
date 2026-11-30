"""
Diffusion sampling and noise prediction.

Wraps the GeminiMol backbone + DiffusionDenoiser into a clean interface:
    positions + timestep + protein context + objective weights -> noise prediction

The objective embedding encodes the weight vector w = (w_bind, w_qed, w_sa, w_admet)
into a continuous conditioning signal injected into the denoiser. This is the LEARNED
multi-objective mechanism (trained end-to-end) that complements the post-hoc
surrogate gradient guidance in MultiObjectiveHandler.

For classifier-free guidance (CFG) to work, the unconditional branch must
pass objective_conditioning=None so that:
    eps_cfg = eps_uncond + s * (eps_cond - eps_uncond)
amplifies the difference between objective-aware and objective-agnostic predictions.
"""

import logging
from typing import List, Optional

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

from ..multi_objective import ObjectiveEmbedding, ObjectiveWeights
from ..multi_target_selectivity import ProteinTarget
from ..diffusion import LIGAND_COORD_SCALE

logger = logging.getLogger(__name__)


class DiffusionSampler:
    """
    Unified noise prediction interface for the generation pipeline.

    Forward pass:
        1. Build PyG Batch from positions + atom features
        2. Attach protein context as batch-level attributes
        3. GeminiMol backbone -> fused_features + se3_vector_features
        4. ObjectiveEmbedding(w) -> objective_conditioning (or None for uncond)
        5. DiffusionDenoiser(features, t, pos, vec, obj_cond) -> noise [N, 3]
    """

    def __init__(
        self,
        model: nn.Module,
        denoiser: nn.Module,
        objective_embedding: Optional[ObjectiveEmbedding],
        device: torch.device,
        scheduler=None,
    ):
        """
        Args:
            model: GeminiMol backbone (SE3-GNN -> fused features)
            denoiser: DiffusionDenoiser head (features -> noise prediction).
                Must accept optional objective_conditioning parameter.
            objective_embedding: ObjectiveEmbedding module mapping weight
                vectors to conditioning signals. None = single-objective mode.
            device: Torch device
            scheduler: DiffusionScheduler (needed to scale protein positions
                by sqrt(alpha_bar_t) to match training distribution)
        """
        self.model = model
        self.denoiser = denoiser
        self.obj_emb = objective_embedding
        self.device = device
        self.scheduler = scheduler

        # Per-batch atom features. Must be set via set_ligand_features()
        # before calling predict_noise().
        self._ligand_features: Optional[List[torch.Tensor]] = None
        self._ligand_fg_types: Optional[List[torch.Tensor]] = None
        self._ligand_fg_local_pos: Optional[List[torch.Tensor]] = None

        # Current ligand atom-type diffusion state [N_ligand_atoms, K] (continuous,
        # noisy one-hot over add_aromatic classes). Updated once per reverse step by
        # run_reverse_diffusion for joint type+coordinate generation. None => the
        # model falls back to the discrete (non-diffused) atom-type embedding.
        self.ligand_type_t: Optional[torch.Tensor] = None
        # Cached invariant features from the last forward (for the bond head).
        self.last_scalar: Optional[torch.Tensor] = None



    def set_ligand_features(
        self, 
        features: List[torch.Tensor],
        fg_types: Optional[List[torch.Tensor]] = None,
        fg_local_pos: Optional[List[torch.Tensor]] = None,
    ):
        """
        Store per-molecule atom features for the current generation batch.

        Args:
            features: List of LongTensors, one per molecule, containing
                atomic numbers (e.g. [6, 7, 8, 6, 6] for CNOCC).
            fg_types: Optional list of LongTensors containing FG indices.
            fg_local_pos: Optional list of FloatTensors containing local coords.
        """
        self._ligand_features = features
        self._ligand_fg_types = fg_types
        self._ligand_fg_local_pos = fg_local_pos

    def predict_noise(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        batch_idx: torch.Tensor,
        target: Optional[ProteinTarget] = None,
        objective_weights: Optional[ObjectiveWeights] = None,
        return_type: bool = False,
    ):
        """
        Predict the equivariant coordinate noise (and optionally the atom-type noise)
        for the ligand atoms.

        Args:
            x: Ligand atom positions [N_ligand, 3]
            t: Timestep tensor
            batch_idx: Ligand-atom-to-molecule mapping
            target: Protein target (None = unconditional, for CFG)
            objective_weights: Objective weights (learned multi-objective conditioning)
            return_type: if True, also return the clean-type logits (joint generation).

        Returns:
            pred_x0 [N_ligand, 3], or (pred_x0, type_logits [N_ligand, K]) if
            return_type. The categorical atom-type stream is conditioned on the sampler's
            current ``ligand_type_t`` state (one-hot of the discrete class).
        """
        if self._ligand_features is None:
            raise RuntimeError(
                "Call set_ligand_features() before predict_noise()."
            )

        # 1. Build PyG batch (unified graph: protein fixed context + ligand x_t)
        batch = self._build_pyg_batch(x, batch_idx, target, t=t)

        # 2. Attach protein context (some modules look for these attributes)
        if target is not None:
            batch.protein_features = target.features.to(self.device)
            batch.protein_pos = target.center.to(self.device)

        # 2b. Inject the current ligand atom-type diffusion state so the model
        # conditions on the noisy types (joint type+coordinate generation).
        if self.ligand_type_t is not None and hasattr(batch, 'lig_flag'):
            K = self.ligand_type_t.size(1)
            tt = torch.zeros(batch.x.size(0), K, device=self.device,
                             dtype=self.ligand_type_t.dtype)
            tt[batch.lig_flag] = self.ligand_type_t.to(self.device)
            batch.ligand_type_t = tt

        # 3. Backbone forward pass -> features
        # Note: timesteps t need to be expanded/adjusted for protein nodes if they are in the graph?
        # Usually protein has t=0 or ignored. The model handles t broadcasting.
        # But if t is [N_ligand], and batch has [N_prot + N_ligand], we need to pad t.
        
        t_model = t
        if target is not None and isinstance(t, torch.Tensor) and t.dim() > 0:
            # Pad timesteps for protein atoms (protein comes FIRST in graph).
            # During training, protein atoms get the SAME timestep as
            # ligand atoms (via t[batch.batch]). We must replicate this here.
            # Using t=0 for protein would create a train-inference mismatch since
            # the model's attention and message passing learned to process protein
            # features with the same timestep embedding as ligand.
            num_prot = batch.x.size(0) - t.size(0)
            if num_prot > 0:
                # Use the same timestep as ligand atoms (take first ligand's t)
                t_val = t[0]  # All ligand atoms share same t in generation
                t_prot = torch.full((num_prot,), t_val.item(), device=self.device, dtype=t.dtype)
                t_model = torch.cat([t_prot, t])

        model_out = self.model(batch, t_model)

        # x0-parameterisation: the SE(3)-equivariant per-atom vector is the
        # displacement to the clean coordinates (Δ = x0 - x_t), so the predicted
        # clean position is pred_x0 = x_t + Δ. (ε-prediction was ill-conditioned at
        # low t — coord cos plateaued ~0.5 and geometry was never bond-perceivable.)
        # The old non-equivariant Linear denoiser is removed (ARCHITECTURE_AUDIT.md A1).
        coord_disp = model_out.get("se3_vector_features")
        if coord_disp is None:
            raise RuntimeError(
                "Model output missing 'se3_vector_features' (equivariant coord vector)."
            )
        type_logits = model_out.get("type_logits")

        # Extract ligand atoms (batch.lig_flag is True for ligand atoms).
        scalar = model_out.get("se3_features")
        if hasattr(batch, 'lig_flag'):
            sel = batch.lig_flag
            coord_disp = coord_disp[sel]
            if type_logits is not None:
                type_logits = type_logits[sel]
            if scalar is not None:
                scalar = scalar[sel]
        # Cache LIGAND invariant features (aligned with batch_idx) for the bond head.
        self.last_scalar = scalar.detach() if scalar is not None else None

        # Return predicted clean coordinates (x0), which the reverse step consumes
        # via scheduler.p_sample(..., predict_epsilon=False). The displacement is
        # added to the *input* ligand positions x passed to this call.
        pred_x0 = x + coord_disp

        if return_type:
            return pred_x0, type_logits
        return pred_x0

    def predict_aleatoric(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        batch_idx: torch.Tensor,
        target: Optional[ProteinTarget] = None,
    ) -> torch.Tensor:
        """
        Extract aleatoric uncertainty sigma^2 from heteroscedastic model head.

        Returns zeros if the model has no sigma output head.
        """
        self.model.eval()
        with torch.no_grad():
            batch = self._build_pyg_batch(x, batch_idx, target, t=t)

            t_model = t
            if target is not None and isinstance(t, torch.Tensor) and t.dim() > 0:
                num_prot = batch.x.size(0) - t.size(0)
                if num_prot > 0:
                    t_val = t[0]
                    t_prot = torch.full((num_prot,), t_val.item(), device=self.device, dtype=t.dtype)
                    t_model = torch.cat([t_prot, t])
            
            if target is not None:
                batch.protein_features = target.features.to(self.device)
                batch.protein_pos = target.center.to(self.device)

            out = self.model(batch, t_model)
            sigma_all = out.get("sigma", torch.zeros(batch.pos.size(0), 1, device=self.device))
            
            if hasattr(batch, 'lig_flag'):
                return sigma_all[batch.lig_flag]
            return sigma_all

    def _build_pyg_batch(
        self,
        x: torch.Tensor,
        batch_idx: torch.Tensor,
        target: Optional[ProteinTarget] = None,
        t: Optional[torch.Tensor] = None,
    ) -> Batch:
        """
        Build PyG Batch from positions and stored atom features.

        If target is provided, merges protein nodes into the graph.

        During training, add_noise_direct() applies
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * noise
        to ALL atoms. For protein (noise=0), this means:
            prot_pos_t = sqrt(alpha_bar_t) * prot_pos_0
        We must replicate this scaling during generation so the model
        sees protein positions at the same scale it was trained on.
        """
        num_mols = batch_idx.max().item() + 1
        data_list = []

        # Get protein data if available
        protein_data = None
        if target is not None and hasattr(target, 'atoms'):
            protein_data = target.atoms

        for i in range(num_mols):
            mask = batch_idx == i

            # Ligand Data
            lig_x = self._ligand_features[i].to(self.device).long()
            lig_pos = x[mask]
            lig_flag = torch.ones(mask.sum(), dtype=torch.bool, device=self.device)

            if protein_data is not None:
                prot_x = protein_data.x.to(self.device).long()
                prot_pos = protein_data.pos.to(self.device).float()

                # Protein is FIXED context (no sqrt(alpha_bar_t) scaling — C1) and is
                # expressed in the SAME normalised, binding-site-centred frame the
                # model was trained in: (pos - binding_center) / LIGAND_COORD_SCALE
                # (A3/A4). The ligand x_t is already in this normalised frame.
                if target is not None and getattr(target, 'center', None) is not None:
                    prot_pos = (prot_pos - target.center.to(self.device).float()) / LIGAND_COORD_SCALE
                prot_flag = torch.zeros(prot_x.size(0), dtype=torch.bool, device=self.device)
                
                # Concatenate
                combined_x = torch.cat([prot_x, lig_x], dim=0)
                combined_pos = torch.cat([prot_pos, lig_pos], dim=0)
                combined_flag = torch.cat([prot_flag, lig_flag], dim=0)
                
                data = Data(
                    x=combined_x,
                    pos=combined_pos,
                    lig_flag=combined_flag
                )
                
                # Copy structural features if present in protein_data
                # e.g. pos_heavyatom, element_heavyatom, etc.
                for key in ['pos_heavyatom', 'element_heavyatom', 'mask_heavyatom', 
                           'chi_sin', 'chi_cos', 'phi_sin', 'phi_cos', 'psi_sin', 'psi_cos', 'chi_mask',
                           'residue_id']:
                    if hasattr(protein_data, key):
                        # These are usually [N_prot, ...] so they match prot_x
                        # We need to pad them for ligand??
                        # _prepare_node_features handles padding internally via _residue_to_atom
                        # but it expects attributes on the BATCH.
                        # If we put them on Data, PyG batching handles concatenation.
                        # But ligand does not have these.
                        # We should create zero/empty placeholders for ligand if PyG doesn't handle partial attrs.
                        # PyG 2.0+ handles incomplete attributes by not batching them or erroring?
                        # Best to check if we need to pad.
                        pass
                        
                # Actually, GeminiMol extracts them from batch using hasattr.
                # If we add them to Data, they will be batched.
                # Ligand needs them? No, ligand functions check for them.
                # But _residue_to_atom uses batch.residue_id.
                # If ligand part doesn't have it, PyG dataloader usually fails if keys mismatch?
                # No, standard collate handles it?
                # Let's attach protein attributes to the Data object.
                for key, val in protein_data.__dict__.items(): # Access underlying dict if dataclass or Data
                    if key in ['x', 'pos', 'lig_flag', 'batch', 'ptr']: continue
                    # Only copy tensor attributes relevant to model
                    if isinstance(val, torch.Tensor) or str(type(val)).find('Tensor') != -1:
                         setattr(data, key, val.to(self.device))
                         
            else:
                # Ligand Only
                data = Data(
                    x=lig_x,
                    pos=lig_pos,
                    lig_flag=lig_flag,
                )
            
            # Attach FG features if available (Ligand)
            if self._ligand_fg_types is not None:
                data.fg_types = self._ligand_fg_types[i].to(self.device).long()
                
            if self._ligand_fg_local_pos is not None:
                data.fg_local_pos = self._ligand_fg_local_pos[i].to(self.device).float()
            
            data_list.append(data)

        return Batch.from_data_list(data_list).to(self.device)

    def _prepare_pyg_batch(self, x: torch.Tensor, batch_idx: torch.Tensor) -> Batch:
        """Alias for _build_pyg_batch used by UncertaintyQuantifier."""
        return self._build_pyg_batch(x, batch_idx)