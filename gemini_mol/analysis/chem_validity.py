"""Post-generation chemical-validity and synthesizability screening.

Addresses a documented failure mode of coordinate-based 3D generators: when the
diffusion model places atoms with imperfect geometry, OpenBabel bond perception
over-connects them, producing chemically implausible structures — bridged
polycyclic "cages", cumulated double bonds (allenes), large macrocycles, and
otherwise unsynthesizable skeletons. The original reconstruction pipeline also
counted *disconnected* molecules as "valid".

This module provides an explicit, auditable medicinal-chemistry plausibility
gate applied AFTER reconstruction. Each molecule is checked against a set of
hard rules; the screen returns a pass/fail decision plus the list of violated
rules, so that filtering is transparent and reportable.

Usage
-----
    from gemini_mol.analysis.chem_validity import ChemicalValidityFilter
    filt = ChemicalValidityFilter()
    report = filt.screen("CCO")          # smiles or rdkit Mol
    if report.passed: ...
    summary = filt.screen_many(list_of_smiles)
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Union

from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# --- optional SA score (RDKit Contrib) ---------------------------------------
_SA_OK = False
try:
    from rdkit.Chem import RDConfig

    sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
    import sascorer  # type: ignore

    _SA_OK = True
except Exception:  # pragma: no cover
    sascorer = None  # type: ignore


# SMARTS for atypical bonding patterns
_ALLENE = Chem.MolFromSmarts("[*]=[*]=[*]")        # cumulated double bonds
_RING_TRIPLE = Chem.MolFromSmarts("[R]#[R]")       # triple bond inside a ring

# Permitted (drug-like) element set
_ALLOWED_ELEMENTS = {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "H"}


@dataclass
class ValidityConfig:
    """Thresholds for the plausibility gate. Defaults follow common
    medicinal-chemistry / SBDD-benchmark conventions."""
    min_heavy_atoms: int = 6
    max_heavy_atoms: int = 60
    max_ring_size: int = 7            # reject macrocycles (>7-membered)
    max_bridgehead_atoms: int = 2     # reject bridged polycyclic cages
    max_spiro_atoms: int = 2
    max_rings: int = 6
    max_fused_aliphatic_rings: int = 3
    max_sa_score: float = 6.0         # synthetic accessibility (1=easy,10=hard)
    allow_macrocycles: bool = False
    require_connected: bool = True
    forbid_allenes: bool = True
    forbid_ring_triple: bool = True
    forbid_radicals: bool = True
    forbid_exotic_elements: bool = True


@dataclass
class MoleculeReport:
    smiles: str
    passed: bool
    violations: List[str] = field(default_factory=list)
    sa_score: Optional[float] = None
    n_rings: int = 0
    n_bridgeheads: int = 0
    max_ring_size: int = 0
    n_heavy: int = 0


class ChemicalValidityFilter:
    """Explicit, auditable chemical-plausibility gate for generated molecules."""

    def __init__(self, config: Optional[ValidityConfig] = None):
        self.cfg = config or ValidityConfig()

    # -- single molecule -------------------------------------------------------
    def screen(self, mol_or_smiles: Union[str, Chem.Mol]) -> MoleculeReport:
        cfg = self.cfg
        v: List[str] = []

        # 1. parse + sanitize
        if isinstance(mol_or_smiles, str):
            smiles_in = mol_or_smiles
            mol = Chem.MolFromSmiles(mol_or_smiles) if mol_or_smiles else None
        else:
            mol = mol_or_smiles
            smiles_in = Chem.MolToSmiles(mol) if mol is not None else ""

        if not smiles_in:
            return MoleculeReport(smiles="", passed=False,
                                  violations=["empty_or_failed_reconstruction"])
        if mol is None:
            return MoleculeReport(smiles=smiles_in, passed=False,
                                  violations=["rdkit_sanitize_failed"])

        # 2. connectivity
        n_frags = len(Chem.GetMolFrags(mol))
        if cfg.require_connected and n_frags > 1:
            v.append(f"disconnected({n_frags}_fragments)")

        # 3. size
        n_heavy = mol.GetNumHeavyAtoms()
        if n_heavy < cfg.min_heavy_atoms:
            v.append(f"too_small({n_heavy})")
        if n_heavy > cfg.max_heavy_atoms:
            v.append(f"too_large({n_heavy})")

        # 4. elements
        if cfg.forbid_exotic_elements:
            bad = {a.GetSymbol() for a in mol.GetAtoms()
                   if a.GetSymbol() not in _ALLOWED_ELEMENTS}
            if bad:
                v.append(f"exotic_elements({','.join(sorted(bad))})")

        # 5. radicals
        if cfg.forbid_radicals:
            n_rad = sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())
            if n_rad > 0:
                v.append(f"radicals({n_rad})")

        # 6. atypical bonding
        if cfg.forbid_allenes and _ALLENE is not None and mol.HasSubstructMatch(_ALLENE):
            v.append("cumulated_double_bonds(allene)")
        if cfg.forbid_ring_triple and _RING_TRIPLE is not None and mol.HasSubstructMatch(_RING_TRIPLE):
            v.append("triple_bond_in_ring")

        # 7. ring system anomalies
        ri = mol.GetRingInfo()
        rings = ri.AtomRings()
        n_rings = len(rings)
        ring_sizes = [len(r) for r in rings]
        max_ring = max(ring_sizes) if ring_sizes else 0
        n_bridge = rdMolDescriptors.CalcNumBridgeheadAtoms(mol)
        n_spiro = rdMolDescriptors.CalcNumSpiroAtoms(mol)
        n_arom_rings = rdMolDescriptors.CalcNumAromaticRings(mol)

        if n_rings > cfg.max_rings:
            v.append(f"too_many_rings({n_rings})")
        if not cfg.allow_macrocycles and max_ring > cfg.max_ring_size:
            v.append(f"macrocycle(ring_size={max_ring})")
        if n_bridge > cfg.max_bridgehead_atoms:
            v.append(f"bridged_cage(bridgeheads={n_bridge})")
        if n_spiro > cfg.max_spiro_atoms:
            v.append(f"excess_spiro({n_spiro})")
        if (n_rings - n_arom_rings) > cfg.max_fused_aliphatic_rings and n_bridge >= 2:
            v.append("dense_aliphatic_polycycle")

        # 8. synthesizability
        sa = None
        if _SA_OK:
            try:
                sa = float(sascorer.calculateScore(mol))
                if sa > cfg.max_sa_score:
                    v.append(f"high_SA({sa:.1f})")
            except Exception:
                pass

        return MoleculeReport(
            smiles=smiles_in,
            passed=len(v) == 0,
            violations=v,
            sa_score=sa,
            n_rings=n_rings,
            n_bridgeheads=n_bridge,
            max_ring_size=max_ring,
            n_heavy=n_heavy,
        )

    # -- batch -----------------------------------------------------------------
    def screen_many(self, items: List[Union[str, Chem.Mol]]) -> dict:
        reports = [self.screen(x) for x in items]
        n = len(reports)
        n_pass = sum(r.passed for r in reports)
        # tally violation reasons
        tally: dict = {}
        for r in reports:
            for viol in r.violations:
                key = viol.split("(")[0]
                tally[key] = tally.get(key, 0) + 1
        kept = [r for r in reports if r.passed]
        return {
            "n_input": n,
            "n_pass": n_pass,
            "pass_rate": (n_pass / n) if n else 0.0,
            "violation_tally": dict(sorted(tally.items(), key=lambda x: -x[1])),
            "reports": reports,
            "kept_smiles": [r.smiles for r in kept],
            "mean_sa_kept": (
                sum(r.sa_score for r in kept if r.sa_score is not None)
                / max(sum(1 for r in kept if r.sa_score is not None), 1)
            ),
        }
