"""
ADMETAISurrogate surrogate model.
"""

"""
Surrogate Models for Multi-Objective Optimization.

Integrates pre-trained models for differentiable approximation of non-differentiable objectives:
- Chemprop v1.6.1 (D-MPNN): QED and SA score prediction
- ADMET-AI: Comprehensive ADMET property prediction (41 endpoints)
- TankBind: Structure-based binding affinity prediction

Reference:
    GEMINI-Mol: Uncertainty-Guided Multi-Objective Multi-Target Diffusion
    for Structure-Based Drug Design

    Key Citations:
    - Chemprop v1.6.1: Yang et al. (2019), Heid et al. (2024)
    - ADMET-AI: Swanson et al. (2024)
    - TankBind: Lu et al. (2022)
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

class ADMETAISurrogate(nn.Module):
    """
    Wrapper for ADMET-AI deep learning platform.

    Predicts 41 ADMET endpoints including:
    - Absorption: Caco-2 permeability, oral bioavailability
    - Distribution: Blood-brain barrier penetration, plasma protein binding
    - Metabolism: CYP450 inhibition (multiple isoforms)
    - Excretion: Clearance, half-life
    - Toxicity: hERG blockade, hepatotoxicity, mutagenicity

    Citation: Swanson et al. (2024)
    """

    def __init__(self, device: str = 'cpu'):
        """
        Initialize ADMET-AI surrogate.

        Args:
            device: Device for inference
        """
        super().__init__()
        self.device = device

        # Force CPU if specified (must be set before importing ADMET-AI)
        import os
        if self.device == 'cpu':
            os.environ['CUDA_VISIBLE_DEVICES'] = ''

        try:
            import admet_ai
            self.admet_available = True
            logger.info(f"ADMET-AI loaded successfully")
        except ImportError:
            self.admet_available = False
            logger.warning(
                "ADMET-AI not installed. Install with: "
                "pip install admet-ai"
            )

        if self.admet_available:
            self._load_model()
        else:
            self.model = None

    def _load_model(self):
        """Load ADMET-AI model."""
        from admet_ai import ADMETModel

        self.model = ADMETModel()
        logger.info(f"ADMET-AI model loaded (device: {self.device})")

    def predict(
        self,
        smiles: Union[str, List[str]],
        endpoints: Optional[List[str]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Predict ADMET properties.

        Args:
            smiles: SMILES string(s)
            endpoints: Specific endpoints to filter (None = all 41)

        Returns:
            Dict mapping endpoint names to predictions

        Raises:
            RuntimeError: If ADMET-AI is not available or model not loaded
        """
        if not self.admet_available:
            raise RuntimeError(
                "ADMET-AI not installed. Install with: pip install admet-ai"
            )

        if self.model is None:
            raise RuntimeError("ADMET-AI model not loaded")

        if isinstance(smiles, str):
            smiles = [smiles]

        # ADMET-AI prediction (predicts all endpoints)
        predictions = self.model.predict(smiles)

        # Convert to tensors and filter for specific endpoints if requested
        result = {}

        # Handle both DataFrame (list of SMILES) and dict (single SMILES) outputs
        if hasattr(predictions, 'to_dict'):  # DataFrame
            predictions_dict = predictions.to_dict('list')
        else:  # dict for single SMILES
            predictions_dict = {k: [v] for k, v in predictions.items()}

        for endpoint, values in predictions_dict.items():
            if endpoints is None or endpoint in endpoints:
                result[endpoint] = torch.tensor(values, device=self.device, dtype=torch.float32)

        return result

    def predict_key_endpoints(
        self,
        smiles: Union[str, List[str]]
    ) -> Dict[str, torch.Tensor]:
        """
        Predict key drug-relevant ADMET endpoints.

        Focuses on:
        - Caco-2 permeability (absorption)
        - CYP450 inhibition (drug-drug interactions)
        - hERG blockade (cardiotoxicity)
        - Plasma protein binding
        - Hepatotoxicity

        Args:
            smiles: SMILES string(s)

        Returns:
            Dict with key endpoint predictions
        """
        key_endpoints = [
            'Caco2_Wang',           # Caco-2 permeability
            'CYP2C9_Veith',         # CYP2C9 inhibition
            'CYP2D6_Veith',         # CYP2D6 inhibition
            'CYP3A4_Veith',         # CYP3A4 inhibition
            'hERG',                 # hERG channel blockade
            'PPB_Zhu',              # Plasma protein binding
            'DILI',                 # Drug-induced liver injury
        ]

        return self.predict(smiles, endpoints=key_endpoints)

    def forward(self, smiles: Union[str, List[str]]) -> Dict[str, torch.Tensor]:
        """Forward pass for gradient computation."""
        return self.predict_key_endpoints(smiles)
