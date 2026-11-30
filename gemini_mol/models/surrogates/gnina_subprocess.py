"""
Subprocess-based Gnina scoring to avoid molgrid/RDKit Boost.Python conflicts.

molgrid's Boost.Python bindings poison RDKit's vector<float> type converters,
breaking QED.qed(), RingInfo.AtomRings(), and SA score calculations.

This module runs gnina scoring in a separate subprocess where molgrid is
imported independently, communicating via JSON over stdin/stdout.

Usage:
    # In main process (safe for RDKit):
    scorer = GninaSubprocessScorer(device='cuda')
    score = scorer.score_smiles('c1ccccc1', 'examples/3TOP.pdb', center=[1.356, -14.241, 0.979])

    # Or score from coordinates:
    score = scorer.score_coords(protein_coords, ligand_coords, protein_types, ligand_types)
"""

import json
import subprocess
import sys
import os
import logging
from pathlib import Path
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)

# Path to the worker script
_WORKER_SCRIPT = Path(__file__).parent / "_gnina_worker.py"


class GninaSubprocessScorer:
    """
    Subprocess-based gnina scoring that avoids molgrid/RDKit conflicts.

    Spawns a persistent worker subprocess that keeps the gnina model loaded
    and processes scoring requests via JSON messages over stdin/stdout.
    """

    def __init__(
        self,
        model_name: str = 'crossdock_default2018',
        device: str = 'cpu',
        python_executable: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.python_executable = python_executable or sys.executable
        self._process = None
        self._available = None

    def _ensure_worker(self):
        """Start or restart the worker subprocess."""
        if self._process is not None and self._process.poll() is None:
            return  # Already running

        if not _WORKER_SCRIPT.exists():
            raise FileNotFoundError(f"Gnina worker script not found: {_WORKER_SCRIPT}")

        try:
            self._process = subprocess.Popen(
                [self.python_executable, str(_WORKER_SCRIPT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={**os.environ, 'GNINA_MODEL': self.model_name, 'GNINA_DEVICE': self.device},
            )
            # Read init status
            response = self._process.stdout.readline().strip()
            if response:
                init_result = json.loads(response)
                if init_result.get('status') == 'ready':
                    self._available = True
                    logger.info(f"Gnina subprocess worker ready (model={self.model_name}, device={self.device})")
                else:
                    self._available = False
                    logger.warning(f"Gnina worker init failed: {init_result.get('error', 'unknown')}")
            else:
                self._available = False
                stderr = self._process.stderr.read()
                logger.warning(f"Gnina worker produced no output. stderr: {stderr[:500]}")
        except Exception as e:
            self._available = False
            logger.warning(f"Failed to start gnina worker: {e}")

    @property
    def available(self) -> bool:
        if self._available is None:
            try:
                self._ensure_worker()
            except Exception:
                self._available = False
        return self._available

    def _send_request(self, request: dict) -> dict:
        """Send a scoring request to the worker and get response."""
        self._ensure_worker()
        if not self._available:
            return {'error': 'Gnina worker not available'}

        try:
            request_json = json.dumps(request) + '\n'
            self._process.stdin.write(request_json)
            self._process.stdin.flush()

            response_line = self._process.stdout.readline().strip()
            if not response_line:
                return {'error': 'No response from worker'}
            return json.loads(response_line)
        except Exception as e:
            self._available = False
            return {'error': str(e)}

    def score_sdf(
        self,
        sdf_path: str,
        protein_pdb: str,
        center: Optional[List[float]] = None,
        box_size: float = 23.5,
    ) -> Dict:
        """
        Score a ligand SDF file against a protein PDB.

        Returns:
            dict with 'affinity' (kcal/mol), 'cnn_score', 'cnn_affinity'
        """
        return self._send_request({
            'action': 'score_sdf',
            'sdf_path': str(sdf_path),
            'protein_pdb': str(protein_pdb),
            'center': center,
            'box_size': box_size,
        })

    def score_smiles(
        self,
        smiles: str,
        protein_pdb: str,
        center: Optional[List[float]] = None,
        box_size: float = 23.5,
    ) -> Dict:
        """
        Score a SMILES string against a protein PDB.
        Generates 3D coords via RDKit in the subprocess.

        Returns:
            dict with 'affinity', 'cnn_score', 'cnn_affinity'
        """
        return self._send_request({
            'action': 'score_smiles',
            'smiles': smiles,
            'protein_pdb': str(protein_pdb),
            'center': center,
            'box_size': box_size,
        })

    def score_batch(
        self,
        smiles_list: List[str],
        protein_pdb: str,
        center: Optional[List[float]] = None,
        box_size: float = 23.5,
    ) -> List[Dict]:
        """Score a batch of SMILES strings."""
        results = []
        for smi in smiles_list:
            result = self.score_smiles(smi, protein_pdb, center, box_size)
            results.append(result)
        return results

    def shutdown(self):
        """Gracefully shut down the worker subprocess."""
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.stdin.write(json.dumps({'action': 'quit'}) + '\n')
                self._process.stdin.flush()
                self._process.wait(timeout=5)
            except Exception:
                self._process.kill()
            self._process = None
            self._available = None

    def __del__(self):
        self.shutdown()
