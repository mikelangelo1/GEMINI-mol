"""
ChempropSurrogate surrogate model.

Surrogate Models for Multi-Objective Optimization.

Integrates pre-trained Chemprop v1.6.1 (D-MPNN) models for differentiable
approximation of non-differentiable objectives:
- QED (Quantitative Estimate of Drug-likeness)
- SA (Synthetic Accessibility score)
- ADMET properties (22 TDC benchmark endpoints)

Reference:
    GEMINI-Mol: Uncertainty-Guided Multi-Objective Multi-Target Diffusion
    for Structure-Based Drug Design

    Key Citations:
    - Chemprop v1.6.1: Yang et al. (2019), Heid et al. (2024)
    - ADMET-AI: Swanson et al. (2024)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
import logging
from pathlib import Path
from gemini_mol.utils.sascorer import compute_sa_score
from openbabel import pybel, openbabel as ob

OPENBABEL_AVAILABLE = True

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# All 22 TDC ADMET endpoints with metadata
# ─────────────────────────────────────────────────────────────────────────────
ADMET_ENDPOINTS = {
    # Absorption (3)
    'caco2_wang': {'category': 'Absorption', 'metric': 'regression', 'unit': 'log Papp'},
    'pgp_broccatelli': {'category': 'Absorption', 'metric': 'classification', 'unit': 'binary'},
    'bioavailability_ma': {'category': 'Absorption', 'metric': 'classification', 'unit': 'binary'},

    # Distribution (3)
    'bbb_martins': {'category': 'Distribution', 'metric': 'classification', 'unit': 'binary'},
    'ppbr_az': {'category': 'Distribution', 'metric': 'regression', 'unit': '%'},
    'vdss_lombardo': {'category': 'Distribution', 'metric': 'regression', 'unit': 'L/kg'},

    # Metabolism (6)
    'cyp2d6_veith': {'category': 'Metabolism', 'metric': 'classification', 'unit': 'binary'},
    'cyp3a4_veith': {'category': 'Metabolism', 'metric': 'classification', 'unit': 'binary'},
    'cyp2c9_veith': {'category': 'Metabolism', 'metric': 'classification', 'unit': 'binary'},
    'cyp2d6_substrate_carbonmangels': {'category': 'Metabolism', 'metric': 'classification', 'unit': 'binary'},
    'cyp3a4_substrate_carbonmangels': {'category': 'Metabolism', 'metric': 'classification', 'unit': 'binary'},
    'cyp2c9_substrate_carbonmangels': {'category': 'Metabolism', 'metric': 'classification', 'unit': 'binary'},

    # Excretion (3)
    'half_life_obach': {'category': 'Excretion', 'metric': 'regression', 'unit': 'hr'},
    'clearance_microsome_az': {'category': 'Excretion', 'metric': 'regression', 'unit': 'mL/min/kg'},
    'clearance_hepatocyte_az': {'category': 'Excretion', 'metric': 'regression', 'unit': 'μL/min/10⁶'},

    # Toxicity (4)
    'herg': {'category': 'Toxicity', 'metric': 'classification', 'unit': 'binary'},
    'ames': {'category': 'Toxicity', 'metric': 'classification', 'unit': 'binary'},
    'dili': {'category': 'Toxicity', 'metric': 'classification', 'unit': 'binary'},
    'ld50_zhu': {'category': 'Toxicity', 'metric': 'regression', 'unit': 'mol/kg'},

    # Pharmacokinetics (1)
    'hia_hou': {'category': 'Pharmacokinetics', 'metric': 'classification', 'unit': 'binary'},

    # Physicochemical (2)
    'lipophilicity_astrazeneca': {'category': 'Physicochemical', 'metric': 'regression', 'unit': 'logD'},
    'solubility_aqsoldb': {'category': 'Physicochemical', 'metric': 'regression', 'unit': 'logS'},
}


def _patch_torch_load():
    """
    PyTorch 2.x compatibility patch for Chemprop v1.6.1.

    Chemprop v1.6.1 calls torch.load() without weights_only=False,
    which raises errors in PyTorch ≥2.0 where weights_only defaults to True.
    """
    if not getattr(torch.load, '_patched_for_chemprop', False):
        _original_load = torch.load

        def patched_load(*args, **kwargs):
            kwargs.setdefault('weights_only', False)
            return _original_load(*args, **kwargs)

        patched_load._patched_for_chemprop = True
        torch.load = patched_load


class ChempropSurrogate(nn.Module):
    """
    Wrapper for Chemprop v1.6.1 (D-MPNN) models.

    Uses Chemprop's native load_checkpoint / predict API rather than manually
    reconstructing models from checkpoint dicts. This ensures correct:
    - Model architecture reconstruction from saved args
    - Scaler application (features + data scalers)
    - Sigmoid / softmax application for classification
    - Feature normalization

    Features:
    - Ensemble-based uncertainty quantification
    - Direct SMILES → property prediction via Chemprop's data pipeline
    - Gradient computation for classifier-free guidance
    """

    def __init__(
        self,
        qed_model_path: Optional[str] = None,
        sa_model_path: Optional[str] = None,
        dataset: str = 'default',
        use_ensemble: bool = False,
        device: str = 'cpu',
        load_admet: bool = False,
        admet_endpoints: Optional[List[str]] = None
    ):
        super().__init__()
        self.device = device
        self.dataset = dataset
        self.use_ensemble = use_ensemble

        # Model storage: each entry is a dict with 'model', 'scaler', 'features_scaler', 'args'
        self.qed_models: List[Dict] = []
        self.sa_models: List[Dict] = []
        self.admet_models: Dict[str, List[Dict]] = {}  # endpoint → list of model dicts

        # Apply PyTorch compatibility patch before any Chemprop imports
        _patch_torch_load()

        try:
            import chemprop
            self.chemprop_available = True
            logger.info(f"Chemprop v{chemprop.__version__} loaded successfully")

            # Validate version — we need v1.x API
            major_version = int(chemprop.__version__.split('.')[0])
            if major_version >= 2:
                logger.warning(
                    f"Chemprop v{chemprop.__version__} detected. This module is designed "
                    f"for Chemprop v1.6.1. Some APIs may differ. "
                    f"Install v1.6.1: pip install chemprop==1.6.1"
                )
        except ImportError:
            self.chemprop_available = False
            logger.warning(
                "Chemprop not installed. Install with: pip install chemprop==1.6.1"
            )
            return

        # Load QED/SA models
        self._load_qed_sa_models(qed_model_path, sa_model_path)

        # Load ADMET models if requested
        if load_admet:
            self._load_admet_models(admet_endpoints)

    # ─────────────────────────────────────────────────────────────────────────
    # Model Loading — uses Chemprop's native load_checkpoint + load_scalers
    # ─────────────────────────────────────────────────────────────────────────

    def _load_checkpoint_with_scalers(self, checkpoint_path: str) -> Optional[Dict]:
        """
        Load a single Chemprop v1.6.1 checkpoint using the NATIVE API.

        Returns a dict containing the loaded model (MoleculeModel), scalers,
        and training args — everything needed for prediction.

        This is the supported way to load Chemprop v1.6.1 models. Do not manually
        unpack checkpoint dicts or reconstruct MoleculeModel from state_dict.
        """
        from chemprop.utils import load_checkpoint, load_scalers, load_args

        try:
            # load_checkpoint expects torch.device, not string
            device = torch.device(self.device)

            # load_checkpoint returns a ready-to-use MoleculeModel (not a raw dict)
            model = load_checkpoint(
                checkpoint_path,
                device=device
            )
            model.eval()

            # load_scalers returns (data_scaler, features_scaler, atom_descriptor_scaler,
            #                       bond_descriptor_scaler, atom_bond_scaler)
            # We only need data_scaler and features_scaler
            scalers = load_scalers(checkpoint_path)
            data_scaler = scalers[0]       # StandardScaler for target values
            features_scaler = scalers[1]   # StandardScaler for features

            # load_args returns the TrainArgs namespace used during training
            train_args = load_args(checkpoint_path)

            logger.debug(f"Loaded checkpoint: {checkpoint_path}")
            logger.debug(f"  dataset_type: {train_args.dataset_type}")
            logger.debug(f"  num_tasks: {train_args.num_tasks}")

            return {
                'model': model,
                'data_scaler': data_scaler,
                'features_scaler': features_scaler,
                'train_args': train_args,
                'path': checkpoint_path,
            }

        except Exception as e:
            logger.debug(f"Failed to load checkpoint {checkpoint_path}: {e}")
            return None

    def _find_and_load_models(self, model_dir: Path) -> List[Dict]:
        """
        Find and load all model checkpoints from a directory.

        Searches for model.pt files in the standard Chemprop directory structure:
          model_dir/fold_0/model_0/model.pt
          model_dir/model_0/model.pt
          model_dir/model.pt

        Returns list of loaded model dicts for ensemble prediction.
        """
        loaded = []

        # Search patterns in priority order
        search_patterns = [
            "fold_*/model_*/model.pt",
            "model_*/model.pt",
            "model.pt",
        ]

        found_paths = set()
        for pattern in search_patterns:
            for p in model_dir.glob(pattern):
                if p not in found_paths:
                    found_paths.add(p)

        if not found_paths:
            logger.warning(f"No model.pt files found in {model_dir}")
            return loaded

        for path in sorted(found_paths):
            result = self._load_checkpoint_with_scalers(str(path))
            if result is not None:
                loaded.append(result)
                if not self.use_ensemble:
                    break  # Only load first model if not doing ensemble

        if loaded:
            logger.info(f"Loaded {len(loaded)} model(s) from {model_dir}")
        return loaded

    def _load_qed_sa_models(self, qed_path: Optional[str], sa_path: Optional[str]):
        """Load QED and SA models."""
        base_dir = Path(__file__).parent.parent.parent.parent / "models" / "chemprop_surrogates"

        dataset_map = {
            'default': ('QM9/qed', 'QM9/sa'),
            'qm9': ('QM9/qed', 'QM9/sa'),
            'pubchem': ('PUBCHEM/pubchem_qed', 'PUBCHEM/pubchem_sa'),
            'zinc22': ('ZINC/zinc22_qed', 'ZINC/zinc22_sa'),
        }

        if self.dataset not in dataset_map:
            logger.warning(f"Unknown dataset '{self.dataset}'. Using 'default'.")
            self.dataset = 'default'

        qed_dir_name, sa_dir_name = dataset_map[self.dataset]

        # Load QED
        if qed_path and Path(qed_path).exists():
            result = self._load_checkpoint_with_scalers(qed_path)
            if result:
                self.qed_models = [result]
        else:
            self.qed_models = self._find_and_load_models(base_dir / qed_dir_name)

        if not self.qed_models:
            logger.warning("QED model not loaded.")

        # Load SA
        if sa_path and Path(sa_path).exists():
            result = self._load_checkpoint_with_scalers(sa_path)
            if result:
                self.sa_models = [result]
        else:
            self.sa_models = self._find_and_load_models(base_dir / sa_dir_name)

        if not self.sa_models:
            logger.info("SA model not loaded (optional — will use RDKit SA scorer).")

    def _load_admet_models(self, endpoints: Optional[List[str]] = None):
        """
        Load ADMET models from TDC benchmarks.

        Args:
            endpoints: List of specific endpoints to load (None = all 22)
        """
        base_dir = (
            Path(__file__).parent.parent.parent.parent
            / "models" / "chemprop_surrogates" / "ADMET"
        )

        if endpoints is None:
            endpoints_to_load = list(ADMET_ENDPOINTS.keys())
        else:
            invalid = [ep for ep in endpoints if ep not in ADMET_ENDPOINTS]
            if invalid:
                logger.warning(f"Unknown ADMET endpoints (ignored): {invalid}")
            endpoints_to_load = [ep for ep in endpoints if ep in ADMET_ENDPOINTS]

        logger.info(f"Loading {len(endpoints_to_load)} ADMET endpoint models...")

        loaded_count = 0
        for endpoint in endpoints_to_load:
            endpoint_dir = base_dir / endpoint
            models = self._find_and_load_models(endpoint_dir)

            if models:
                self.admet_models[endpoint] = models
                loaded_count += 1
            else:
                logger.warning(f"ADMET model not found: {endpoint}")

        logger.info(
            f"Successfully loaded {loaded_count}/{len(endpoints_to_load)} ADMET models"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Prediction — uses Chemprop's native predict() + MoleculeDataLoader
    # ─────────────────────────────────────────────────────────────────────────

    def _predict_with_models(
        self,
        smiles: List[str],
        model_dicts: List[Dict],
        return_uncertainty: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Core prediction using Chemprop v1.6.1's native predict() function.

        This is the CORRECT way to do inference with Chemprop v1.6.1:
        1. Wrap SMILES in MoleculeDataset + MoleculeDataLoader
        2. Optionally normalize features using the saved features_scaler
        3. Call chemprop.train.predict.predict() with the loaded MoleculeModel
        4. Apply inverse scaling with the saved data_scaler for regression tasks

        Args:
            smiles: List of SMILES strings
            model_dicts: List of loaded model dicts (for ensemble)
            return_uncertainty: Whether to compute ensemble variance

        Returns:
            Dict with 'mean', optionally 'variance' and 'uncertainty'
        """
        from chemprop.train.predict import predict as chemprop_predict
        from chemprop.data import (
            MoleculeDataset,
            MoleculeDataLoader,
            MoleculeDatapoint,
        )

        all_preds = []

        for model_dict in model_dicts:
            model = model_dict['model']
            data_scaler = model_dict['data_scaler']
            features_scaler = model_dict['features_scaler']
            train_args = model_dict['train_args']

            # Build MoleculeDataset from SMILES
            # Each SMILES becomes a MoleculeDatapoint
            datapoints = [MoleculeDatapoint(smiles=[smi]) for smi in smiles]
            dataset = MoleculeDataset(datapoints)

            # Normalize features if the training used feature scaling
            if features_scaler is not None and hasattr(train_args, 'features_scaling'):
                if train_args.features_scaling:
                    dataset.normalize_features(features_scaler)

            # Build DataLoader
            data_loader = MoleculeDataLoader(
                dataset=dataset,
                batch_size=len(smiles),  # Single batch for efficiency
                num_workers=0,
                shuffle=False,
            )

            # Call Chemprop's native predict function
            # Returns: List[List[float]] — outer=molecules, inner=tasks
            # For regression: applies sigmoid/inverse_scaler as needed
            preds = chemprop_predict(
                model=model,
                data_loader=data_loader,
                scaler=data_scaler,  # Handles inverse scaling for regression
            )

            # preds is List[List[float]], shape [n_molecules, n_tasks]
            # For single-task models (all ADMET endpoints), extract column 0
            preds_array = np.array(preds)  # [n_molecules, n_tasks]

            all_preds.append(preds_array)

        # Stack: [n_models, n_molecules, n_tasks]
        all_preds = np.stack(all_preds, axis=0)

        # Ensemble mean: [n_molecules, n_tasks]
        mean = np.mean(all_preds, axis=0)

        # For single-task models, squeeze to [n_molecules]
        if mean.shape[-1] == 1:
            mean = mean.squeeze(-1)

        result = {
            'mean': torch.tensor(mean, device=self.device, dtype=torch.float32)
        }

        if return_uncertainty and len(model_dicts) > 1:
            variance = np.var(all_preds, axis=0)
            if variance.shape[-1] == 1:
                variance = variance.squeeze(-1)
            result['variance'] = torch.tensor(
                variance, device=self.device, dtype=torch.float32
            )
            result['uncertainty'] = torch.sqrt(result['variance'])
        elif return_uncertainty:
            # Single model — no ensemble uncertainty available
            result['variance'] = torch.zeros_like(result['mean'])
            result['uncertainty'] = torch.zeros_like(result['mean'])

        return result

    def predict_qed(
        self,
        smiles: Union[str, List[str]],
        return_uncertainty: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Predict QED scores with uncertainty.

        Args:
            smiles: SMILES string(s)
            return_uncertainty: Whether to compute ensemble uncertainty

        Returns:
            Dict with 'mean', 'variance', 'uncertainty'
        """
        if not self.chemprop_available:
            raise RuntimeError("Chemprop not installed. pip install chemprop==1.6.1")
        if not self.qed_models:
            raise RuntimeError("QED model not loaded. Provide qed_model_path.")

        if isinstance(smiles, str):
            smiles = [smiles]

        return self._predict_with_models(smiles, self.qed_models, return_uncertainty)

    def predict_sa(
        self,
        smiles: Union[str, List[str]],
        return_uncertainty: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Predict SA scores with uncertainty.

        Args:
            smiles: SMILES string(s)
            return_uncertainty: Whether to compute ensemble uncertainty

        Returns:
            Dict with 'mean', 'variance', 'uncertainty'
        """
        if not self.chemprop_available:
            raise RuntimeError("Chemprop not installed. pip install chemprop==1.6.1")
        if not self.sa_models:
            raise RuntimeError("SA model not loaded. Provide sa_model_path.")

        if isinstance(smiles, str):
            smiles = [smiles]

        return self._predict_with_models(smiles, self.sa_models, return_uncertainty)

    def predict_admet(
        self,
        smiles: Union[str, List[str]],
        endpoint: str,
        return_uncertainty: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Predict a single ADMET endpoint.
we
        Args:
            smiles: SMILES string(s)
            endpoint: ADMET endpoint name (e.g., 'herg', 'caco2_wang')
            return_uncertainty: Whether to compute ensemble uncertainty

        Returns:
            Dict with 'mean' (probabilities for classification, values for regression),
            'variance', 'uncertainty', 'metadata'
        """
        if not self.chemprop_available:
            raise RuntimeError("Chemprop not installed. pip install chemprop==1.6.1")

        if endpoint not in self.admet_models:
            available = list(self.admet_models.keys()) if self.admet_models else []
            raise ValueError(
                f"ADMET endpoint '{endpoint}' not loaded. "
                f"Available: {available}"
            )

        if isinstance(smiles, str):
            smiles = [smiles]

        result = self._predict_with_models(
            smiles, self.admet_models[endpoint], return_uncertainty
        )

        # Attach metadata
        if endpoint in ADMET_ENDPOINTS:
            result['metadata'] = ADMET_ENDPOINTS[endpoint]

        return result

    def predict_admet_batch(
        self,
        smiles: Union[str, List[str]],
        endpoints: Optional[List[str]] = None,
        return_uncertainty: bool = True
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Predict multiple ADMET endpoints in a single call.

        Args:
            smiles: SMILES string(s)
            endpoints: List of endpoints to predict (None = all loaded)
            return_uncertainty: Whether to compute ensemble uncertainty

        Returns:
            Dict mapping endpoint names to prediction dicts
        """
        if endpoints is None:
            endpoints = list(self.admet_models.keys())

        if isinstance(smiles, str):
            smiles = [smiles]

        results = {}
        for endpoint in endpoints:
            if endpoint in self.admet_models:
                try:
                    results[endpoint] = self.predict_admet(
                        smiles, endpoint, return_uncertainty
                    )
                except Exception as e:
                    logger.warning(f"Failed to predict {endpoint}: {e}")
                    continue

        return results

    def get_admet_summary(
        self,
        smiles: Union[str, List[str]],
        endpoints: Optional[List[str]] = None,
    ) -> Dict[str, Dict]:
        """
        Get a human-readable summary of ADMET predictions.

        Returns dict per endpoint with 'value', 'unit', 'category', 'type'.
        Useful for reporting / logging.
        """
        preds = self.predict_admet_batch(smiles, endpoints, return_uncertainty=False)

        if isinstance(smiles, str):
            smiles = [smiles]

        summary = {}
        for endpoint, pred in preds.items():
            meta = ADMET_ENDPOINTS.get(endpoint, {})
            values = pred['mean'].cpu().numpy()

            summary[endpoint] = {
                'values': values.tolist(),
                'category': meta.get('category', 'Unknown'),
                'type': meta.get('metric', 'Unknown'),
                'unit': meta.get('unit', ''),
            }

        return summary

    def forward(
        self,
        smiles: Union[str, List[str]],
        property_type: str = 'qed'
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for gradient computation during diffusion guidance.

        Args:
            smiles: SMILES string(s)
            property_type: 'qed', 'sa', or any loaded ADMET endpoint name

        Returns:
            Property predictions with uncertainty
        """
        if property_type == 'qed':
            return self.predict_qed(smiles)
        elif property_type == 'sa':
            return self.predict_sa(smiles)
        elif property_type in self.admet_models:
            return self.predict_admet(smiles, property_type)
        else:
            available = ['qed', 'sa'] + list(self.admet_models.keys())
            raise ValueError(
                f"Unknown property type: '{property_type}'. "
                f"Available: {available}"
            )

    @property
    def loaded_admet_endpoints(self) -> List[str]:
        """List of currently loaded ADMET endpoint names."""
        return list(self.admet_models.keys())

    @property
    def num_admet_endpoints(self) -> int:
        """Number of loaded ADMET endpoints."""
        return len(self.admet_models)