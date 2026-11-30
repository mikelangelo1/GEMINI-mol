"""Geometry-based molecule reconstruction.

Build an RDKit molecule from generated 3D coordinates + element types by perceiving
bonds from geometry — the standard structure-based generative-modelling approach (used by
TargetDiff, Pocket2Mol, liGAN): the diffusion model produces *geometry*; chemistry is
recovered by established cheminformatics bond perception.

Pipeline:
  1. OpenBabel ConnectTheDots (covalent-radius connectivity) + PerceiveBondOrders
     (single/double/triple/aromatic from valence + geometry).
  2. Valence repair at the OpenBabel level (assign typical implicit hydrogens) so
     sub-valent heavy atoms do not survive as radicals.
  3. Majority-vote ring aromatisation: a 5-/6-membered ring whose carbons are mostly
     perceived aromatic is promoted to a fully aromatic ring (recovers clean aromatic
     rings from slightly-imperfect planar geometry).
  4. Convert to RDKit, then post-process: repair remaining radicals (upgrade bond orders
     between adjacent radical atoms, else cap with explicit H), drop strained 3-membered
     rings with multiple heteroatoms / O–O, and neutralise spurious positive charges.
  5. Sanitise (kekulisation-tolerant) and keep the largest connected fragment.

No model-predicted bonds — a pairwise head cannot determine the non-local
bond-type/aromaticity, which caps validity; geometry + valence/ring perception decide.

This is our own implementation, written against the public OpenBabel/RDKit APIs. The
valence/aromatisation/3-ring heuristics are re-derived from the well-known fitting
procedure (Ragoza et al., liGAN) — reimplemented here, not copied.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from rdkit import Chem

try:
    from openbabel import openbabel as ob
    _HAS_OB = True
except Exception:                       # pragma: no cover
    _HAS_OB = False

# Single -> double -> triple promotion used by the radical-repair pass.
_BOND_UPGRADE = {
    Chem.BondType.SINGLE: Chem.BondType.DOUBLE,
    Chem.BondType.DOUBLE: Chem.BondType.TRIPLE,
}


def reconstruct_geometry(xyz: Sequence, atomic_nums: Sequence) -> Optional[Chem.Mol]:
    """Reconstruct an RDKit Mol from coordinates [N,3] (Angstroms) + atomic numbers [N].

    Returns the sanitised largest connected component, or None if it cannot be built.
    """
    if not _HAS_OB:
        raise RuntimeError("openbabel is required for geometry reconstruction")
    xyz = np.asarray(xyz, dtype=float)
    if len(xyz) < 1:
        return None

    obmol = ob.OBMol()
    for z, p in zip(atomic_nums, xyz):
        atom = obmol.NewAtom()
        atom.SetAtomicNum(int(z))
        atom.SetVector(float(p[0]), float(p[1]), float(p[2]))
    obmol.ConnectTheDots()              # covalent-radius connectivity from geometry
    obmol.PerceiveBondOrders()          # single/double/triple/aromatic from geometry

    # Valence repair at the OB level: give sub-valent heavy atoms their typical implicit
    # hydrogens so they are not later read as carbon/N radicals (the cause of the bracketed
    # "[C]" SMILES from the bare ConnectTheDots+PerceiveBondOrders path).
    for atom in ob.OBMolAtomIter(obmol):
        ob.OBAtomAssignTypicalImplicitHydrogens(atom)
    _aromatise_rings(obmol)             # majority-vote ring aromatisation

    conv = ob.OBConversion()
    conv.SetOutFormat("mol")
    rdmol = Chem.MolFromMolBlock(conv.WriteString(obmol), sanitize=False)
    if rdmol is None:
        return None

    rdmol = _postprocess(rdmol)
    if rdmol is None or not _sanitize(rdmol):
        return None

    frags = Chem.GetMolFrags(rdmol, asMols=True, sanitizeFrags=False)
    if frags:
        rdmol = max(frags, key=lambda m: m.GetNumAtoms())
    return rdmol


def _aromatise_rings(obmol) -> None:
    """Promote a 5-/6-membered ring to fully aromatic when a majority of its carbons are
    already perceived aromatic, then mark the connecting bonds aromatic. Recovers a clean
    aromatic ring when geometry is slightly off-plane and only some atoms were flagged."""
    for ring in obmol.GetSSSR():
        size = ring.Size()
        if size < 5 or size > 6:
            continue
        idxs = [i for i in range(1, obmol.NumAtoms() + 1) if ring.IsInRing(i)]
        if len(idxs) != size:
            continue
        carbons = [obmol.GetAtom(i) for i in idxs if obmol.GetAtom(i).GetAtomicNum() == 6]
        if not carbons:
            continue
        arom_c = sum(1 for a in carbons if a.IsAromatic())
        if arom_c >= len(carbons) / 2 and arom_c != size:
            for i in idxs:
                obmol.GetAtom(i).SetAromatic(True)
    for bond in ob.OBMolBondIter(obmol):
        if bond.GetBeginAtom().IsAromatic() and bond.GetEndAtom().IsAromatic():
            bond.SetAromatic(True)


def _postprocess(mol: Chem.Mol) -> Optional[Chem.Mol]:
    """RDKit-side cleanup: radical repair, strained-3-ring removal, charge neutralisation."""
    rw = Chem.RWMol(mol)
    try:
        rw.UpdatePropertyCache(strict=False)
    except Exception:
        pass

    # 1. Radical repair. Adjacent under-valent (radical) atoms most likely shared a higher
    #    bond order that geometry rounded down: promote single->double->triple between them.
    nbrs = {a.GetIdx(): [n.GetIdx() for n in a.GetNeighbors()] for a in rw.GetAtoms()}
    for atom in rw.GetAtoms():
        i = atom.GetIdx()
        rad = atom.GetNumRadicalElectrons()
        for j in nbrs[i]:
            if rad <= 0:
                break
            if j <= i:
                continue
            nb = rw.GetAtomWithIdx(j)
            if nb.GetNumRadicalElectrons() <= 0:
                continue
            bond = rw.GetBondBetweenAtoms(i, j)
            up = _BOND_UPGRADE.get(bond.GetBondType())
            if up is None:
                continue
            bond.SetBondType(up)
            nb.SetNumRadicalElectrons(nb.GetNumRadicalElectrons() - 1)
            rad -= 1
        atom.SetNumRadicalElectrons(max(rad, 0))
    # Cap any leftover radicals with explicit hydrogens.
    try:
        rw.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    for atom in rw.GetAtoms():
        rad = atom.GetNumRadicalElectrons()
        if rad > 0:
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + rad)
            atom.SetNumRadicalElectrons(0)

    # 2. Drop chemically implausible 3-membered rings: those with >=2 heteroatoms, or an
    #    O–O edge (peroxide-in-a-ring). Geometry frequently over-connects tight triangles.
    try:
        Chem.GetSymmSSSR(rw)
        ring_atoms = [set(r) for r in rw.GetRingInfo().AtomRings()]
    except Exception:
        ring_atoms = []
    for ring in ring_atoms:
        if len(ring) != 3:
            continue
        syms = {idx: rw.GetAtomWithIdx(idx).GetSymbol() for idx in ring}
        hetero = [idx for idx, s in syms.items() if s != 'C']
        oxygens = [idx for idx, s in syms.items() if s == 'O']
        drop = None
        if len(oxygens) == 2:
            drop = tuple(oxygens)
        elif len(hetero) >= 2:
            drop = (hetero[0], hetero[1])
        if drop is not None and rw.GetBondBetweenAtoms(*drop) is not None:
            rw.RemoveBond(*drop)

    # 3. Neutralise spurious positive formal charges introduced by perception.
    for atom in rw.GetAtoms():
        if atom.GetFormalCharge() > 0:
            atom.SetFormalCharge(0)

    return rw.GetMol()


def _sanitize(mol: Chem.Mol) -> bool:
    """Full RDKit sanitise; fall back to skipping kekulisation if aromaticity perception
    disagrees (OpenBabel and RDKit use different aromaticity models)."""
    try:
        Chem.SanitizeMol(mol)
        return True
    except Exception:
        try:
            Chem.SanitizeMol(
                mol,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
            )
            return True
        except Exception:
            return False
