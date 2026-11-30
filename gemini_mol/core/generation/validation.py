"""
Post-generation molecule validation and analysis.

Provides comprehensive quality assessment:
    1. Chemical properties (QED, SA, validity, uniqueness)
    2. 3D geometry checks (stability, internal clashes)
    3. Protein-ligand interaction analysis via PLIP

Includes fallback scoring (RDKit-only) when the full analysis
infrastructure is unavailable, ensuring validation always works.
"""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from rdkit import Chem

from ..multi_target_selectivity import ProteinTarget

logger = logging.getLogger(__name__)


class ValidationRunner:
    """
    Comprehensive validation of generated molecules.

    Designed to work in two modes:
        Full mode:  Uses gemini_mol.analysis.scoring + geometry + PLIP
        Basic mode: Falls back to RDKit-only scoring when analysis
                    infrastructure is unavailable (e.g. during development)
    """

    def validate(
        self,
        molecules: List[Optional[Chem.Mol]],
        target: Optional[ProteinTarget] = None,
        save_path: Optional[str] = None,
    ) -> Dict:
        """
        Run comprehensive validation on generated molecules.

        Args:
            molecules: List of RDKit molecules (may contain None entries
                for failed reconstructions)
            target: Optional protein target for interaction analysis
            save_path: Optional path to save JSON report

        Returns:
            Validation report dict with 'scoring', 'geometry', 'interaction'
        """
        n_total = len(molecules)
        valid_mols = [m for m in molecules if m is not None]
        n_valid = len(valid_mols)

        logger.info(f"Validating {n_total} molecules ({n_valid} non-None)...")

        # 1. Chemical scoring
        scoring = self._score_chemistry(valid_mols)

        # 2. Geometry validation
        geometry = self._validate_geometry(valid_mols)

        # 3. Interaction analysis (if protein provided)
        interactions = {}
        if target is not None and valid_mols:
            interactions = self._analyze_interactions(valid_mols, target)

        report = {
            "scoring": scoring,
            "geometry": geometry,
            "interaction": interactions,
            "n_input": n_total,
            "n_valid": n_valid,
            "reconstruction_rate": n_valid / max(n_total, 1),
        }

        self._log_summary(report)

        if save_path:
            self._save_report(report, save_path)

        return report

    def _score_chemistry(self, molecules: List[Chem.Mol]) -> Dict:
        """
        Chemical property scoring.

        Attempts to use gemini_mol.analysis.scoring.ComprehensiveScorer.
        Falls back to RDKit-only scoring if unavailable.
        """
        try:
            from ...analysis.scoring import ComprehensiveScorer
            return ComprehensiveScorer().score_batch(molecules)
        except (ImportError, AttributeError):
            return self._basic_scoring(molecules)

    def _basic_scoring(self, molecules: List[Chem.Mol]) -> Dict:
        """RDKit-only fallback scoring."""
        from rdkit.Chem import QED as QED_module, Descriptors

        qed_scores = []
        sa_scores = []
        valid_smiles = []

        for mol in molecules:
            try:
                smi = Chem.MolToSmiles(mol)
                n_frags = smi.count(".") + 1
                if smi and n_frags == 1:
                    valid_smiles.append(smi)
                    qed_scores.append(QED_module.qed(mol))
            except Exception:
                continue

        n_valid = len(valid_smiles)
        n_total = max(len(molecules), 1)
        unique_smiles = set(valid_smiles)

        return {
            "validity": n_valid / n_total,
            "uniqueness": len(unique_smiles) / max(n_valid, 1),
            "mean_qed": float(np.mean(qed_scores)) if qed_scores else 0.0,
            "std_qed": float(np.std(qed_scores)) if qed_scores else 0.0,
            "n_valid": n_valid,
            "n_total": len(molecules),
            "n_unique": len(unique_smiles),
        }

    def _validate_geometry(self, molecules: List[Chem.Mol]) -> Dict:
        """Check 3D geometry stability and internal clashes."""
        try:
            from ...analysis.geometry import GeometryValidator

            stabilities = []
            clashes = []
            for m in molecules:
                stabilities.append(
                    GeometryValidator.check_stability(m)["stability_score"]
                )
                clashes.append(
                    GeometryValidator.check_clashes(m)["internal_clashes"]
                )

            return {
                "mean_stability": float(np.mean(stabilities)),
                "mean_clashes": float(np.mean(clashes)),
            }
        except (ImportError, AttributeError):
            return {}

    def _analyze_interactions(
        self,
        molecules: List[Chem.Mol],
        target: ProteinTarget,
    ) -> Dict:
        """Batch PLIP interaction analysis."""
        try:
            from gemini_mol.infra.tools.interaction import InteractionAnalyzer
        except ImportError:
            return {}

        if not hasattr(target, "pdb_file") or target.pdb_file is None:
            return {}

        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for i, mol in enumerate(molecules):
                try:
                    lig_path = os.path.join(tmp, f"lig_{i}.sdf")
                    w = Chem.SDWriter(lig_path)
                    w.write(mol)
                    w.close()

                    analyzer = InteractionAnalyzer(
                        protein_file=target.pdb_file,
                        ligand_file=lig_path,
                        tmp_dir=tmp,
                    )
                    xml = analyzer.plip_analysis(tmp)
                    parsed = analyzer.plip_parser(xml)
                    if parsed:
                        results.append(parsed)
                except Exception as e:
                    logger.debug(f"PLIP failed for mol {i}: {e}")

        if not results:
            return {}

        keys = [
            "num_hydrophobic", "num_hydrogen", "num_wb",
            "num_pi_stack", "num_pi_cation", "num_halogen", "num_metal",
        ]
        stats = {"num_analyzed": len(results)}
        for k in keys:
            vals = [r.get(k, 0) for r in results]
            stats[f"{k}_mean"] = float(np.mean(vals))
            stats[f"{k}_std"] = float(np.std(vals))

        stats["total_interactions_mean"] = sum(stats[f"{k}_mean"] for k in keys)
        return stats

    def _log_summary(self, report: Dict):
        """Log concise validation summary."""
        s = report.get("scoring", {})
        g = report.get("geometry", {})
        ix = report.get("interaction", {})

        logger.info("Validation summary:")
        logger.info(f"  Reconstruction: {report.get('reconstruction_rate', 0):.1%}")
        logger.info(f"  Validity:       {s.get('validity', 0):.1%}")
        logger.info(f"  Uniqueness:     {s.get('uniqueness', 0):.1%}")
        logger.info(f"  Mean QED:       {s.get('mean_qed', 0):.3f}")

        if g:
            logger.info(f"  Stability:      {g.get('mean_stability', 0):.1%}")
        if ix.get("num_analyzed", 0) > 0:
            logger.info(f"  Interactions:   {ix['total_interactions_mean']:.1f} "
                        f"mean ({ix['num_analyzed']} analyzed)")

    def _save_report(self, report: Dict, path: str):
        """Save report to JSON."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        logger.info(f"Report saved: {path}")