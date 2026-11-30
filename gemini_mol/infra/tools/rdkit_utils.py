"""
Molecular Reconstruction from 3D Coordinates.

Converts raw atomic positions (from diffusion) into chemically valid RDKit
molecules via OpenBabel bond perception and post-processing.

Pipeline:
    1. normalize_coordinates()  — atom-count-aware scale correction
    2. make_obmol()             — create OpenBabel molecule from xyz + atomic nums
    3. connect_the_dots()       — covalent-radius bond perception
    4. fixup()                  — enforce aromaticity constraints
    5. OB bond order perception — perceive double/triple/aromatic bonds
    6. convert_ob_mol_to_rd_mol() — convert to RDKit with valence fixing
    7. postprocess_rd_mol_1/2() — fix radical electrons, strained 3-rings
    8. clean_frags()            — keep largest connected component
    9. mmff_relax()             — MMFF94 force field geometry refinement

Origin: Adapted from liGAN (https://github.com/mattragoza/liGAN/blob/master/fitting.py)
        GNU General Public License v2.0

Dependencies:
    - RDKit (molecule representation, sanitization, UFF)
    - OpenBabel (bond perception, aromaticity detection)
    - scipy (pairwise distance computation)
    - Utility modules: constants.py, fg_constants.py, frame_fg.py, so3.py, geometry.py
"""

import itertools
import logging
import os
import tempfile
import warnings
from collections import Counter
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from openbabel import openbabel as ob
from rdkit import Geometry
from rdkit.Chem import AllChem as Chem
from rdkit.Chem.rdForceFieldHelpers import (
    UFFHasAllMoleculeParams, UFFOptimizeMolecule,
    MMFFHasAllMoleculeParams, MMFFOptimizeMolecule,
)
from scipy.spatial.distance import pdist, squareform

from ..utils.molecule.constants import (
    map_atomic_number_to_atom_symbol,
    map_atom_type_aromatic_to_index,
    map_atom_type_full_to_index,
    map_atom_type_only_to_index,
    map_index_to_atom_type_aromatic,
    map_index_to_atom_type_full,
    map_index_to_atom_type_only,
    get_atomic_number_from_index,
    is_aromatic_from_index,
)
from ..utils.molecule.fg_constants import (
    class2fg_dict,
    motif_pos_fractory,
    FRAME_FUNC_INDEX,
    ocno_chirality1,
    ocno_chirality2,
    nso2_chirality1,
    nso2_chirality2,
)
from ..utils.so3 import so3vec_to_rotation, rotation_to_so3vec
from ..utils.geometry import construct_3d_basis, rot_tran_to_frame

import torch

logger = logging.getLogger(__name__)


class MolReconsError(Exception):
    """Raised when molecule reconstruction fails irrecoverably."""
    pass


# ═══════════════════════════════════════════════════════════════════════════
# 1. Coordinate Normalization
# ═══════════════════════════════════════════════════════════════════════════


def normalize_coordinates(
    xyz: Union[list, np.ndarray],
    num_atoms: Optional[int] = None,
) -> np.ndarray:
    """
    Normalize 3D coordinates to chemically reasonable scale.

    Uses nearest-neighbor (NN) distance as the ground truth for scale assessment.
    For structure-based drug design, molecules in the pocket coordinate frame have
    correct bond distances (~1.3-1.6 A) but large spatial spread (~20-24 A).
    The old diameter-based heuristic incorrectly shrank these by 60-70%.

    This version only rescales if median NN distance is clearly outside the
    expected bond-length range (0.5-3.0 A), preserving correct geometry from
    the diffusion model.

    Args:
        xyz: Coordinates [N, 3] as list or numpy array
        num_atoms: Number of atoms (unused, kept for API compatibility).

    Returns:
        Normalized numpy array [N, 3], centered at origin, in Angstroms
    """
    xyz_array = np.asarray(xyz, dtype=np.float64)

    # Center at origin (critical for absolute PDB coordinates)
    xyz_array = xyz_array - np.mean(xyz_array, axis=0)

    if len(xyz_array) < 2:
        return xyz_array

    # Compute median nearest-neighbor distance as scale indicator
    from scipy.spatial.distance import cdist
    dists = cdist(xyz_array, xyz_array)
    np.fill_diagonal(dists, np.inf)
    nn_dists = dists.min(axis=1)
    median_nn = float(np.median(nn_dists))

    if median_nn < 1e-6:
        logger.warning("Degenerate coordinates (atoms overlapping). Cannot normalize.")
        return xyz_array

    # Only rescale if NN distances are clearly outside bond-length range
    TARGET_NN = 1.5  # typical C-C single bond length in Angstroms
    if median_nn < 0.5 or median_nn > 3.0:
        scale = TARGET_NN / median_nn
        logger.debug(
            f"Rescaling coordinates: median_nn={median_nn:.3f} A -> "
            f"target={TARGET_NN:.1f} A (scale={scale:.4f})"
        )
        xyz_array *= scale

    return xyz_array


# ═══════════════════════════════════════════════════════════════════════════
# 2. OpenBabel Molecule Construction
# ═══════════════════════════════════════════════════════════════════════════


def make_obmol(
    xyz: Union[list, np.ndarray],
    atomic_numbers: List[int],
) -> Tuple[ob.OBMol, list]:
    """
    Create an OpenBabel molecule from coordinates and atomic numbers.

    Returns the molecule in modify mode (mol.BeginModify() called but
    NOT mol.EndModify() — caller must finalize).

    Args:
        xyz: Atomic positions [N, 3]
        atomic_numbers: Atomic numbers [N] (e.g. [6, 7, 8, 6, 6])

    Returns:
        (ob_mol, atoms_list)
    """
    mol = ob.OBMol()
    mol.BeginModify()
    atoms = []
    for coord, z in zip(xyz, atomic_numbers):
        x, y, z_coord = float(coord[0]), float(coord[1]), float(coord[2])
        atom = mol.NewAtom()
        atom.SetAtomicNum(int(z))
        atom.SetVector(x, y, z_coord)
        atoms.append(atom)
    return mol, atoms


# ═══════════════════════════════════════════════════════════════════════════
# 3. Bond Perception (connect_the_dots)
# ═══════════════════════════════════════════════════════════════════════════


def connect_the_dots(
    mol: ob.OBMol,
    atoms: list,
    indicators: Optional[list],
    covalent_factor: float = 1.3,
    protected_bonds: Optional[set] = None,
):
    """
    Bond perception based on covalent radii.

    Improved version of OpenBabel's ConnectTheDots:
    - More willing to make long bonds to maintain connectivity
    - Respects aromatic indicators
    - Removes hypervalent bonds prioritizing most-stretched first
    - Special handling for sulfone (S with 2+ O neighbors)
    - Protected bonds (e.g. pre-built ring bonds) are never removed

    Args:
        mol: OpenBabel molecule (in modify mode)
        atoms: List of OBAtom objects
        indicators: Per-atom aromaticity flags [N] or None
        covalent_factor: Multiplier for covalent radius bond threshold.
            1.3 = conservative, 1.5 = default, 1.8 = aggressive.
        protected_bonds: Set of (i, j) atom index pairs (0-based) whose bonds
            should never be removed. Used for pre-built aromatic ring bonds.
    """
    if protected_bonds is None:
        protected_bonds = set()
    pt = Chem.GetPeriodicTable()

    if len(atoms) == 0:
        return

    mol.BeginModify()

    # Compute pairwise distances
    coords = np.array([(a.GetX(), a.GetY(), a.GetZ()) for a in atoms])
    dists = squareform(pdist(coords))

    # Create bonds where distance < sum of covalent radii * factor
    for i, j in itertools.combinations(range(len(atoms)), 2):
        # Skip if this pair already has a bond (e.g. pre-built ring bond)
        if atoms[i].GetBond(atoms[j]) is not None:
            continue
        a = atoms[i]
        b = atoms[j]
        a_r = ob.GetCovalentRad(a.GetAtomicNum()) * covalent_factor
        b_r = ob.GetCovalentRad(b.GetAtomicNum()) * covalent_factor
        if dists[i, j] < a_r + b_r:
            flag = 0
            if indicators and indicators[i] and indicators[j]:
                flag = ob.OB_AROMATIC_BOND
            mol.AddBond(a.GetIdx(), b.GetIdx(), 1, flag)

    # Compute max allowed bonds per atom
    atom_maxb = {}
    for (i, a) in enumerate(atoms):
        maxb = min(
            ob.GetMaxBonds(a.GetAtomicNum()),
            pt.GetDefaultValence(a.GetAtomicNum()),
        )
        # Sulfone exception: S with 2+ oxygens can have valence 6
        if a.GetAtomicNum() == 16:
            if count_nbrs_of_elem(a, 8) >= 2:
                maxb = 6
        atom_maxb[a.GetIdx()] = maxb

    # Remove impossible halogen-halogen bonds
    for bond in ob.OBMolBondIter(mol):
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        if atom_maxb[a1.GetIdx()] == 1 and atom_maxb[a2.GetIdx()] == 1:
            mol.DeleteBond(bond)

    def get_bond_info(biter):
        """Return bonds sorted by stretch (most stretched first)."""
        bonds = [b for b in biter]
        binfo = []
        for bond in bonds:
            bdist = bond.GetLength()
            a1 = bond.GetBeginAtom()
            a2 = bond.GetEndAtom()
            ideal = ob.GetCovalentRad(a1.GetAtomicNum()) + ob.GetCovalentRad(a2.GetAtomicNum())
            stretch = bdist / ideal
            binfo.append((stretch, bond))
        binfo.sort(reverse=True, key=lambda t: t[0])
        return binfo

    # Remove geometrically poor bonds (over-stretched or tight-angled)
    # Use a higher stretch threshold for ring bonds to preserve ring structures
    binfo = get_bond_info(ob.OBMolBondIter(mol))
    for stretch, bond in binfo:
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        # Never remove protected bonds (pre-built ring bonds)
        idx_pair = (min(a1.GetIdx() - 1, a2.GetIdx() - 1),
                    max(a1.GetIdx() - 1, a2.GetIdx() - 1))
        if idx_pair in protected_bonds:
            continue
        # Ring bonds get a higher stretch tolerance to preserve ring closure
        is_potential_ring = a1.MemberOfRingCount() > 0 or a2.MemberOfRingCount() > 0
        stretch_cutoff = 1.4 if is_potential_ring else 1.2
        if stretch > stretch_cutoff or forms_small_angle(a1, a2) or forms_small_angle(a2, a1):
            if not reachable(a1, a2):
                continue  # Would disconnect molecule
            mol.DeleteBond(bond)

    # Remove hypervalency-causing bonds (most constrained atoms first)
    hypers = [
        (atom_maxb[a.GetIdx()], a.GetExplicitValence() - atom_maxb[a.GetIdx()], a)
        for a in atoms
    ]
    hypers = sorted(hypers, key=lambda aa: (aa[0], -aa[1]))
    for mb, diff, a in hypers:
        if a.GetExplicitValence() <= atom_maxb[a.GetIdx()]:
            continue
        binfo = get_bond_info(ob.OBAtomBondIter(a))
        for stretch, bond in binfo:
            if stretch < 0.9:
                continue  # Atoms too close to remove bond
            a1 = bond.GetBeginAtom()
            a2 = bond.GetEndAtom()
            # Never remove protected bonds (pre-built ring bonds)
            idx_pair = (min(a1.GetIdx() - 1, a2.GetIdx() - 1),
                        max(a1.GetIdx() - 1, a2.GetIdx() - 1))
            if idx_pair in protected_bonds:
                continue
            if a1.GetExplicitValence() > atom_maxb[a1.GetIdx()] or \
               a2.GetExplicitValence() > atom_maxb[a2.GetIdx()]:
                if not reachable(a1, a2):
                    continue  # Would disconnect
                mol.DeleteBond(bond)
                if a.GetExplicitValence() <= atom_maxb[a.GetIdx()]:
                    break

    # Rescue isolated atoms: force-bond to nearest neighbor if within 3.0 Å
    # This prevents atom loss during fragment cleaning
    for i, a in enumerate(atoms):
        if a.GetExplicitDegree() == 0:
            # Atom has no bonds — find nearest bondable neighbor
            min_dist = 999.0
            best_j = -1
            for j, b in enumerate(atoms):
                if i == j:
                    continue
                if b.GetExplicitValence() >= atom_maxb.get(b.GetIdx(), 4):
                    continue  # Neighbor already at max valence
                d = dists[i, j]
                if d < min_dist:
                    min_dist = d
                    best_j = j
            if best_j >= 0 and min_dist < 2.0:
                mol.AddBond(a.GetIdx(), atoms[best_j].GetIdx(), 1, 0)

    # Merge disconnected fragments: find closest atom pairs between fragments
    # and add bridging bonds if within threshold distance. Capped at 2.2 A (a
    # long single bond) — bridging across larger gaps invents bonds that do not
    # exist and is a major source of fused-cage artefacts. Genuinely separate
    # fragments are better handled downstream by largest-fragment selection.
    MERGE_DIST = 2.2
    MAX_MERGE_ROUNDS = 10
    for _round in range(MAX_MERGE_ROUNDS):
        # BFS to find connected components
        n = len(atoms)
        adj = [[] for _ in range(n)]
        for bond in ob.OBMolBondIter(mol):
            a1_idx = bond.GetBeginAtom().GetIdx()
            a2_idx = bond.GetEndAtom().GetIdx()
            # Map OB atom idx (1-based) to our 0-based list index
            i1 = next((k for k, a in enumerate(atoms) if a.GetIdx() == a1_idx), None)
            i2 = next((k for k, a in enumerate(atoms) if a.GetIdx() == a2_idx), None)
            if i1 is not None and i2 is not None:
                adj[i1].append(i2)
                adj[i2].append(i1)

        visited = [False] * n
        components = []
        for start in range(n):
            if visited[start]:
                continue
            comp = []
            stack = [start]
            while stack:
                node = stack.pop()
                if visited[node]:
                    continue
                visited[node] = True
                comp.append(node)
                for nb in adj[node]:
                    if not visited[nb]:
                        stack.append(nb)
            components.append(comp)

        if len(components) <= 1:
            break  # Fully connected

        # Sort by size descending — first component is the main fragment
        components.sort(key=len, reverse=True)
        main_comp = set(components[0])
        merged_any = False

        for frag in components[1:]:
            # Find closest atom pair between this fragment and main component
            best_dist = 999.0
            best_i, best_j = -1, -1
            for fi in frag:
                for mi in main_comp:
                    d = dists[fi, mi]
                    if d < best_dist:
                        # Check valence capacity
                        fa = atoms[fi]
                        ma = atoms[mi]
                        if (fa.GetExplicitValence() < atom_maxb.get(fa.GetIdx(), 4) and
                                ma.GetExplicitValence() < atom_maxb.get(ma.GetIdx(), 4)):
                            best_dist = d
                            best_i = fi
                            best_j = mi

            if best_i >= 0 and best_dist < MERGE_DIST:
                flag = 0
                if indicators and indicators[best_i] and indicators[best_j]:
                    flag = ob.OB_AROMATIC_BOND
                mol.AddBond(atoms[best_i].GetIdx(), atoms[best_j].GetIdx(), 1, flag)
                main_comp.update(frag)
                merged_any = True

        if not merged_any:
            break  # No more fragments close enough to merge

    mol.EndModify()


# ═══════════════════════════════════════════════════════════════════════════
# 4. Graph Connectivity Helpers
# ═══════════════════════════════════════════════════════════════════════════


def reachable_r(a, b, seenbonds):
    """Recursive DFS: can atom b be reached from a without the direct bond?"""
    for nbr in ob.OBAtomAtomIter(a):
        bond = a.GetBond(nbr).GetIdx()
        if bond not in seenbonds:
            seenbonds.add(bond)
            if nbr == b:
                return True
            elif reachable_r(nbr, b, seenbonds):
                return True
    return False


def reachable(a, b):
    """Return True if atom b is reachable from a without their direct bond."""
    if a.GetExplicitDegree() == 1 or b.GetExplicitDegree() == 1:
        return False  # Only bond for one atom
    seenbonds = set([a.GetBond(b).GetIdx()])
    return reachable_r(a, b, seenbonds)


def forms_small_angle(a, b, cutoff=60):
    """Return True if bond a-b forms a tight angle (<cutoff) with a neighbor of a."""
    for nbr in ob.OBAtomAtomIter(a):
        if nbr != b:
            degrees = b.GetAngle(a, nbr)
            if degrees < cutoff:
                return True
    return False


def count_nbrs_of_elem(atom, atomic_num):
    """Count neighbors of atom with given atomic number."""
    count = 0
    for nbr in ob.OBAtomAtomIter(atom):
        if nbr.GetAtomicNum() == atomic_num:
            count += 1
    return count


def _rescue_disconnected_fragments(mol, atoms, indicators, protected_bonds,
                                   covalent_factor=1.8):
    """Second-pass rescue: add inter-fragment bonds with a higher covalent factor.

    Only adds bonds *between* disconnected fragments (not within them) to avoid
    hypervalency. Respects valence limits.
    """
    pt = Chem.GetPeriodicTable()
    n = len(atoms)
    if n == 0:
        return

    # Build adjacency from current bonds
    adj = [set() for _ in range(n)]
    idx_to_pos = {}
    for k, a in enumerate(atoms):
        idx_to_pos[a.GetIdx()] = k
    for bond in ob.OBMolBondIter(mol):
        i1 = idx_to_pos.get(bond.GetBeginAtom().GetIdx())
        i2 = idx_to_pos.get(bond.GetEndAtom().GetIdx())
        if i1 is not None and i2 is not None:
            adj[i1].add(i2)
            adj[i2].add(i1)

    # BFS to find connected components
    visited = [False] * n
    comp_id = [-1] * n
    components = []
    for start in range(n):
        if visited[start]:
            continue
        comp = []
        stack = [start]
        while stack:
            node = stack.pop()
            if visited[node]:
                continue
            visited[node] = True
            comp_id[node] = len(components)
            comp.append(node)
            for nb in adj[node]:
                if not visited[nb]:
                    stack.append(nb)
        components.append(comp)

    if len(components) <= 1:
        return  # Already connected

    # Compute pairwise distances and max valence
    coords = np.array([(a.GetX(), a.GetY(), a.GetZ()) for a in atoms])
    dists = squareform(pdist(coords))
    atom_maxb = {}
    for k, a in enumerate(atoms):
        atom_maxb[a.GetIdx()] = min(
            ob.GetMaxBonds(a.GetAtomicNum()),
            pt.GetDefaultValence(a.GetAtomicNum()),
        )

    mol.BeginModify()

    # For each pair of atoms in *different* fragments, add bond if within
    # aggressive covalent distance and both atoms have valence capacity
    for i in range(n):
        for j in range(i + 1, n):
            if comp_id[i] == comp_id[j]:
                continue  # Same fragment — skip
            a = atoms[i]
            b = atoms[j]
            if a.GetBond(b) is not None:
                continue  # Already bonded
            if a.GetExplicitValence() >= atom_maxb.get(a.GetIdx(), 4):
                continue
            if b.GetExplicitValence() >= atom_maxb.get(b.GetIdx(), 4):
                continue
            a_r = ob.GetCovalentRad(a.GetAtomicNum()) * covalent_factor
            b_r = ob.GetCovalentRad(b.GetAtomicNum()) * covalent_factor
            if dists[i, j] < a_r + b_r:
                flag = 0
                if indicators and indicators[i] and indicators[j]:
                    flag = ob.OB_AROMATIC_BOND
                mol.AddBond(a.GetIdx(), b.GetIdx(), 1, flag)
                # Update component IDs: merge j's component into i's
                old_comp = comp_id[j]
                new_comp = comp_id[i]
                for k in range(n):
                    if comp_id[k] == old_comp:
                        comp_id[k] = new_comp

    mol.EndModify()


# ═══════════════════════════════════════════════════════════════════════════
# 5. Aromaticity Fixup
# ═══════════════════════════════════════════════════════════════════════════


def fixup(atoms, mol, indicators):
    """
    Enforce aromaticity constraints from indicators.

    Called repeatedly to "beat OpenBabel over the head" with desired
    aromaticity assignments, since OB perception may override them.

    Args:
        atoms: List of OBAtom objects
        mol: OBMol
        indicators: Per-atom aromaticity flags or None
    """
    mol.SetAromaticPerceived(True)
    for i, atom in enumerate(atoms):
        if indicators is not None:
            if indicators[i]:
                atom.SetAromatic(True)
                atom.SetHyb(2)
            else:
                atom.SetAromatic(False)

        # N/O in rings with aromatic neighbors → mark aromatic
        if (atom.GetAtomicNum() in (7, 8)) and atom.IsInRing():
            acnt = 0
            for nbr in ob.OBAtomAtomIter(atom):
                if nbr.IsAromatic():
                    acnt += 1
            if acnt > 1:
                atom.SetAromatic(True)


# ═══════════════════════════════════════════════════════════════════════════
# 6. OpenBabel → RDKit Conversion
# ═══════════════════════════════════════════════════════════════════════════


def calc_valence(rdatom):
    """Calculate valence before sanitization."""
    cnt = 0.0
    for bond in rdatom.GetBonds():
        cnt += bond.GetBondTypeAsDouble()
    return cnt


def convert_ob_mol_to_rd_mol(ob_mol):
    """
    Convert OpenBabel molecule to RDKit molecule with full geometry.

    Handles:
    - Bond order transfer (single/double/triple/aromatic)
    - Formal charge assignment
    - Hypervalency correction (demote double→single, triple→double)
    - NaN coordinate fixup for hydrogens
    - Aromaticity model reconciliation between OB and RDKit
    """
    ob_mol.DeleteHydrogens()
    n_atoms = ob_mol.NumAtoms()
    rd_mol = Chem.RWMol()
    rd_conf = Chem.Conformer(n_atoms)

    for ob_atom in ob.OBMolAtomIter(ob_mol):
        rd_atom = Chem.Atom(ob_atom.GetAtomicNum())
        rd_atom.SetFormalCharge(ob_atom.GetFormalCharge())
        if ob_atom.IsAromatic() and ob_atom.IsInRing() and ob_atom.MemberOfRingSize() <= 6:
            rd_atom.SetIsAromatic(True)
        i = rd_mol.AddAtom(rd_atom)
        ob_coords = ob_atom.GetVector()
        rd_conf.SetAtomPosition(i, Geometry.Point3D(
            ob_coords.GetX(), ob_coords.GetY(), ob_coords.GetZ()
        ))

    rd_mol.AddConformer(rd_conf)

    # Transfer bonds
    for ob_bond in ob.OBMolBondIter(ob_mol):
        i = ob_bond.GetBeginAtomIdx() - 1
        j = ob_bond.GetEndAtomIdx() - 1
        order = ob_bond.GetBondOrder()
        if order == 1:
            rd_mol.AddBond(i, j, Chem.BondType.SINGLE)
        elif order == 2:
            rd_mol.AddBond(i, j, Chem.BondType.DOUBLE)
        elif order == 3:
            rd_mol.AddBond(i, j, Chem.BondType.TRIPLE)
        else:
            raise MolReconsError(f"Unknown bond order: {order}")

        if ob_bond.IsAromatic():
            bond = rd_mol.GetBondBetweenAtoms(i, j)
            bond.SetIsAromatic(True)

    rd_mol = Chem.RemoveHs(rd_mol, sanitize=False)

    # Fix hypervalent double/triple bonds (demote longest first)
    pt = Chem.GetPeriodicTable()
    positions = rd_mol.GetConformer().GetPositions()
    nonsingles = []
    for bond in rd_mol.GetBonds():
        if bond.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            dist = np.linalg.norm(positions[i] - positions[j])
            nonsingles.append((dist, bond))
    nonsingles.sort(reverse=True, key=lambda t: t[0])

    for (d, bond) in nonsingles:
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        if calc_valence(a1) > pt.GetDefaultValence(a1.GetAtomicNum()) or \
           calc_valence(a2) > pt.GetDefaultValence(a2.GetAtomicNum()):
            btype = Chem.BondType.SINGLE
            if bond.GetBondType() == Chem.BondType.TRIPLE:
                btype = Chem.BondType.DOUBLE
            bond.SetBondType(btype)

    # Nitrogen with 4 neighbors gets +1 formal charge
    for atom in rd_mol.GetAtoms():
        if atom.GetAtomicNum() == 7 and atom.GetDegree() == 4:
            atom.SetFormalCharge(1)
            
    # Fix hypervalent atoms by pruning longest bonds until valence is permitted
    # Handles: halogens (max 1), O (max 2), P (max 5), S (max 6), etc.
    rd_mol = Chem.RWMol(rd_mol)
    pt = Chem.GetPeriodicTable()

    while True:
        bonds_to_remove = []
        positions = rd_mol.GetConformer().GetPositions()

        for atom in rd_mol.GetAtoms():
            z = atom.GetAtomicNum()
            max_val = max(pt.GetValenceList(z))  # Use highest allowed valence (e.g., S=6, P=5)
            # Account for formal charge
            effective_val = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())

            if effective_val > max_val:
                # Over-valent: remove longest bond
                bond_info = []
                for b in atom.GetBonds():
                    nbr_idx = b.GetOtherAtomIdx(atom.GetIdx())
                    dist = np.linalg.norm(positions[atom.GetIdx()] - positions[nbr_idx])
                    bond_info.append((dist, b))
                bond_info.sort(key=lambda x: x[0], reverse=True)
                bonds_to_remove.append(bond_info[0][1])
        
        if not bonds_to_remove:
            break
            
        # Remove unique bonds (deduplicate in case both ends are monovalent)
        unique_bonds = set(b.GetIdx() for b in bonds_to_remove)
        for b_idx in unique_bonds:
            # RDKit doesn't support RemoveBond by index easily, need to get atoms
            # But the bond object might be invalid if we deleted another bond?
            # Safe way: get bond by atoms again
            # Actually RWMol.RemoveBond takes atom indices.
            # We need to be careful about index shifts if we were removing atoms (we are not).
            # But we are removing bonds.
            pass

        # Apply removals
        # RWMol.RemoveBond(idx1, idx2)
        for b in bonds_to_remove:
            rd_mol.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            
    # Fix NaN hydrogen positions

    # Fix NaN hydrogen positions
    rd_mol = Chem.AddHs(rd_mol, addCoords=True)
    positions = rd_mol.GetConformer().GetPositions()
    center = np.mean(positions[np.all(np.isfinite(positions), axis=1)], axis=0)
    for atom in rd_mol.GetAtoms():
        i = atom.GetIdx()
        pos = positions[i]
        if not np.all(np.isfinite(pos)):
            rd_mol.GetConformer().SetAtomPosition(i, center)

    # Sanitize (skip Kekulize to avoid false failures)
    try:
        Chem.SanitizeMol(rd_mol, Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE)
    except Exception:
        raise MolReconsError("RDKit sanitization failed after OB conversion")

    # Reconcile aromaticity models between OB and RDKit
    for bond in rd_mol.GetBonds():
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        if bond.GetIsAromatic():
            if not a1.GetIsAromatic() or not a2.GetIsAromatic():
                bond.SetIsAromatic(False)
        elif a1.GetIsAromatic() and a2.GetIsAromatic():
            bond.SetIsAromatic(True)

    return rd_mol


# ═══════════════════════════════════════════════════════════════════════════
# 7. RDKit Post-Processing
# ═══════════════════════════════════════════════════════════════════════════


UPGRADE_BOND_ORDER = {
    Chem.BondType.SINGLE: Chem.BondType.DOUBLE,
    Chem.BondType.DOUBLE: Chem.BondType.TRIPLE,
}


def postprocess_rd_mol_1(rdmol):
    """
    Fix radical electrons by upgrading bond orders to neighbors.

    If atom A has radical electrons and neighbor B also has radicals,
    upgrade the A-B bond (single→double, double→triple). Remaining
    radicals are converted to implicit hydrogens.
    """
    rdmol = Chem.RemoveHs(rdmol)

    # Build neighbor list
    nbh_list = {}
    for bond in rdmol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        nbh_list.setdefault(begin, []).append(end)
        nbh_list.setdefault(end, []).append(begin)

    for atom in rdmol.GetAtoms():
        idx = atom.GetIdx()
        num_radical = atom.GetNumRadicalElectrons()
        if num_radical > 0:
            for j in nbh_list.get(idx, []):
                if j <= idx:
                    continue
                nb_atom = rdmol.GetAtomWithIdx(j)
                nb_radical = nb_atom.GetNumRadicalElectrons()
                if nb_radical > 0:
                    bond = rdmol.GetBondBetweenAtoms(idx, j)
                    if bond.GetBondType() in UPGRADE_BOND_ORDER:
                        bond.SetBondType(UPGRADE_BOND_ORDER[bond.GetBondType()])
                        nb_atom.SetNumRadicalElectrons(nb_radical - 1)
                        num_radical -= 1
            atom.SetNumRadicalElectrons(num_radical)

        # Convert remaining radicals to hydrogens
        num_radical = atom.GetNumRadicalElectrons()
        if num_radical > 0:
            atom.SetNumRadicalElectrons(0)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + num_radical)

    return rdmol


def _flag_aromatic_rings_by_geometry(rw, ri,
                                     planarity_tol=0.25,
                                     bond_lo=1.25, bond_hi=1.50):
    """Flag aromatic rings using conformer geometry + Hückel's rule.

    A 5- or 6-membered ring is treated as aromatic when:
      * every atom is an sp2-capable element (C, N, O, S);
      * (if a conformer exists) the ring is planar and all ring bond lengths
        lie in the conjugated range — this cleanly separates true aromatic
        rings from saturated (cyclohexane) or partially-saturated rings, which
        OpenBabel's bond-order perception cannot reliably distinguish on noisy
        geometry; and
      * its element composition can satisfy Hückel's 4n+2 rule (each C donates
        1 π electron, O/S donate 2, and each N donates 1 (pyridine-type) or 2
        (pyrrole-type) — we accept the ring if 6 π electrons are reachable).

    Returns True if any ring was flagged. Modifies ``rw`` in place.
    """
    SP2_ELEMENTS = {6, 7, 8, 16}
    conf = rw.GetConformer() if rw.GetNumConformers() > 0 else None
    modified = False

    for ring_atoms in ri.AtomRings():
        size = len(ring_atoms)
        if size not in (5, 6):
            continue
        elems = [rw.GetAtomWithIdx(i).GetAtomicNum() for i in ring_atoms]
        if any(z not in SP2_ELEMENTS for z in elems):
            continue

        # Geometry gate: planarity + conjugated bond lengths
        if conf is not None:
            pts = np.array([list(conf.GetAtomPosition(i)) for i in ring_atoms])
            ok_bonds = True
            for k in range(size):
                d = np.linalg.norm(pts[k] - pts[(k + 1) % size])
                if not (bond_lo <= d <= bond_hi):
                    ok_bonds = False
                    break
            if not ok_bonds:
                continue
            centered = pts - pts.mean(axis=0)
            # plane normal = smallest singular vector
            _, _, vh = np.linalg.svd(centered)
            dev = np.abs(centered @ vh[2])
            if dev.max() > planarity_tol:
                continue

        # Hückel π-electron count by element (6 π reachable?)
        base = 0
        n_nitrogen = 0
        for z in elems:
            if z == 6:
                base += 1
            elif z in (8, 16):
                base += 2
            elif z == 7:
                n_nitrogen += 1
        pi_min = base + n_nitrogen * 1
        pi_max = base + n_nitrogen * 2
        if not (pi_min <= 6 <= pi_max):
            continue

        # Skip rings RDKit already perceived as aromatic (Strategy 1) so that a
        # fully-aromatic molecule does not trigger an unnecessary roundtrip.
        if all(rw.GetAtomWithIdx(i).GetIsAromatic() for i in ring_atoms):
            continue

        # Flag aromatic + reset H/radical bookkeeping so RDKit can recompute
        # implicit valence under the aromatic model during the roundtrip.
        for i in ring_atoms:
            a = rw.GetAtomWithIdx(i)
            a.SetIsAromatic(True)
            a.SetNumExplicitHs(0)
            a.SetNoImplicit(False)
            a.SetNumRadicalElectrons(0)
        for k in range(size):
            b = rw.GetBondBetweenAtoms(ring_atoms[k], ring_atoms[(k + 1) % size])
            if b is not None:
                b.SetBondType(Chem.BondType.AROMATIC)
                b.SetIsAromatic(True)

        # Assign pyrrole-type N–H. With π = base + n_N + (#pyrrole-N), reaching
        # 6 π electrons requires (6 - base - n_N) nitrogens to donate a lone
        # pair (pyrrole/N-substituted type); those lacking an exocyclic
        # substituent need an explicit hydrogen (the N–H of pyrrole/indole/
        # imidazole). Without this, RDKit defaults every N to pyridine-type and
        # drops the proton.
        n_need_donor = 6 - base - n_nitrogen  # # of pyrrole-type N required
        if 0 < n_need_donor <= n_nitrogen:
            ring_set = set(ring_atoms)
            # N atoms with an exocyclic heavy substituent (N–R) are already
            # pyrrole-type donors and need no hydrogen; only bare ring N atoms
            # become N–H, and only for the remaining donor shortfall.
            bare_nitrogens = []
            n_substituted_donors = 0
            for i in ring_atoms:
                a = rw.GetAtomWithIdx(i)
                if a.GetAtomicNum() != 7:
                    continue
                heavy_exo = sum(
                    1 for b in a.GetBonds()
                    if b.GetOtherAtomIdx(i) not in ring_set
                    and b.GetOtherAtom(a).GetAtomicNum() > 1
                )
                if heavy_exo > 0:
                    n_substituted_donors += 1
                else:
                    bare_nitrogens.append(a)
            n_h_needed = n_need_donor - n_substituted_donors
            for a in bare_nitrogens[:max(n_h_needed, 0)]:
                a.SetNumExplicitHs(1)
                a.SetNoImplicit(True)

        modified = True

    return modified


def recover_aromaticity(rdmol):
    """
    Attempt to recover aromatic rings after bond order assignment.

    Uses a three-tier strategy:
    1. RDKit native aromaticity perception (fast, often sufficient)
    2. Manual Hückel rule checking and bond-order fixup
    3. SMILES roundtrip — most reliable fallback, completely bypasses
       OB bond-order errors by letting RDKit build aromaticity from scratch.

    This is needed because OpenBabel's PerceiveBondOrders often fails to
    detect aromaticity when generated 3D geometry is imperfect (e.g.,
    ring bonds get single-order despite 1.40Å C-C distances).
    """
    # ── Strategy 1: RDKit native aromaticity perception ──────────────────────
    try:
        Chem.SetAromaticity(rdmol, Chem.AromaticityModel.AROMATICITY_RDKIT)
    except Exception:
        pass

    # NOTE: we do NOT return early when *some* ring is already aromatic — in
    # fused systems (indole, purine) RDKit may perceive the carbocycle but miss
    # an adjacent heterocycle, so Strategy 2 still runs on the remaining rings.

    # ── Strategy 2: geometry-based aromatic ring detection ───────────────────
    # OpenBabel frequently mis-assigns bond orders for aromatic rings on
    # imperfect 3D geometry (especially 5-membered heterocycles such as
    # furan/imidazole and substituted 6-rings), so the previous bond-order-based
    # heuristic failed. Instead we read aromaticity directly from the conformer:
    # a ring is aromatic if it is planar, its bonds lie in the conjugated length
    # range, and its element composition satisfies Hückel's 4n+2 rule. Detected
    # rings are flagged aromatic and the molecule is rebuilt via a SMILES
    # roundtrip, which lets RDKit re-derive the correct hydrogen counts/valence.
    try:
        Chem.FastFindRings(rdmol)
    except Exception:
        try:
            Chem.GetSymmSSSR(rdmol)
        except Exception:
            pass

    ri = rdmol.GetRingInfo()
    rw = Chem.RWMol(rdmol)
    # H/radical bookkeeping (including pyrrole N–H) is handled per-ring inside
    # the detector so that explicitly-assigned pyrrole hydrogens are preserved.
    modified = _flag_aromatic_rings_by_geometry(rw, ri)

    if modified:
        try:
            Chem.SanitizeMol(rw, Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE)
            result = rw.GetMol()
            if any(a.GetIsAromatic() for a in result.GetAtoms()):
                rdmol = result
        except Exception:
            pass  # Fall through to SMILES roundtrip below

    # ── Strategy 3: SMILES roundtrip ─────────────────────────────────────────
    # Most reliable: RDKit rebuilds the molecule from scratch with its
    # own aromaticity model, completely bypassing OB bond-order errors.
    # We preserve the 3D conformer from the original mol.
    try:
        mol_for_smiles = rw if modified else Chem.RWMol(rdmol)
        smi = Chem.MolToSmiles(mol_for_smiles)
        if smi:
            rebuilt = Chem.MolFromSmiles(smi)
            if rebuilt is not None and rebuilt.GetNumAtoms() > 0:
                # Transfer conformer from original mol if atom counts match
                try:
                    conf = rdmol.GetConformer()
                    if rebuilt.GetNumAtoms() == rdmol.GetNumAtoms():
                        new_conf = Chem.Conformer(rebuilt.GetNumAtoms())
                        for i in range(rdmol.GetNumAtoms()):
                            pos = conf.GetAtomPosition(i)
                            new_conf.SetAtomPosition(i, pos)
                        rebuilt = Chem.RWMol(rebuilt)
                        rebuilt.AddConformer(new_conf, assignId=True)
                        rebuilt = rebuilt.GetMol()
                except Exception:
                    pass  # Return rebuilt without conformer
                return rebuilt
    except Exception:
        pass

    return rdmol



def cleanup_strained_rings_ob(mol):
    """
    Fix strained 3-membered rings (OpenBabel version).
    
    Replaces postprocess_rd_mol_2 to avoid RDKit+molgrid conflict.
    - Remove bond between two heteroatoms in a 3-ring
    - Remove O-O bonds in 3-rings
    """
    bonds_to_delete = []
    
    # Collect bonds to delete
    for ring in ob.OBMolRingIter(mol):
        if ring.Size() == 3:
            path = ring._path # tuple of atom indices (1-based)
            atoms = [mol.GetAtom(idx) for idx in path]
            
            # Check for 2 heteroatoms (non-Carbon)
            hetero_indices = [i for i, a in enumerate(atoms) if a.GetAtomicNum() != 6]
            
            if len(hetero_indices) == 2:
                # Remove bond between them
                a1 = atoms[hetero_indices[0]]
                a2 = atoms[hetero_indices[1]]
                bond = mol.GetBond(a1, a2)
                if bond:
                    bonds_to_delete.append(bond)
                    
            # Check for O-O
            o_indices = [i for i, a in enumerate(atoms) if a.GetAtomicNum() == 8]
            if len(o_indices) == 2:
                a1 = atoms[o_indices[0]]
                a2 = atoms[o_indices[1]]
                bond = mol.GetBond(a1, a2)
                if bond:
                    bonds_to_delete.append(bond)

    # Deduplicate and delete
    # OBMol.DeleteBond takes a bond object
    if not bonds_to_delete:
        return

    # Use IDs to deduplicate
    seen_bonds = set()
    mol.BeginModify()
    for bond in bonds_to_delete:
        if bond.GetIdx() not in seen_bonds:
            mol.DeleteBond(bond)
            seen_bonds.add(bond.GetIdx())
    mol.EndModify()


# ═══════════════════════════════════════════════════════════════════════════
# 7b. Build molecule directly from predicted atoms + bonds (de-novo generation)
# ═══════════════════════════════════════════════════════════════════════════

_BOND_CLASS_TO_RDKIT = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}


def build_mol_from_graph(atomic_nums, aromatic_flags, coords, bond_matrix,
                         relax_iters: int = 0):
    """Construct an RDKit molecule directly from MODEL-PREDICTED atoms and bonds.

    Unlike :func:`reconstruct_mol`, this does not infer bonds from distances — it
    uses the predicted bond matrix, so connectivity (incl. aromaticity) comes from
    the model. This is the de-novo joint-generation reconstruction path.

    Args:
        atomic_nums: [M] predicted atomic numbers (already decoded from atom types)
        aromatic_flags: [M] bool, per-atom aromaticity (from the atom-type class)
        coords: [M, 3] generated coordinates (Angstroms, world frame)
        bond_matrix: [M, M] int bond classes (0=none,1=single,2=double,3=triple,4=aromatic)
        relax_iters: optional MMFF relaxation iterations (0 = skip)

    Returns:
        Sanitized RDKit Mol with a 3D conformer, or None if it cannot be built.
    """
    import numpy as _np
    M = len(atomic_nums)
    if M == 0:
        return None
    rw = Chem.RWMol()
    for i in range(M):
        a = Chem.Atom(int(atomic_nums[i]))
        if bool(aromatic_flags[i]):
            a.SetIsAromatic(True)
        rw.AddAtom(a)

    for i in range(M):
        for j in range(i + 1, M):
            c = int(bond_matrix[i][j])
            if c <= 0:
                continue
            bt = _BOND_CLASS_TO_RDKIT.get(c, Chem.BondType.SINGLE)
            rw.AddBond(i, j, bt)
            if c == 4:
                rw.GetBondBetweenAtoms(i, j).SetIsAromatic(True)

    mol = rw.GetMol()
    # attach 3D conformer
    conf = Chem.Conformer(M)
    coords = _np.asarray(coords, dtype=float)
    for i in range(M):
        conf.SetAtomPosition(i, (float(coords[i][0]), float(coords[i][1]), float(coords[i][2])))
    mol.AddConformer(conf, assignId=True)

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        # aromatic flags can be inconsistent; retry treating aromatic bonds as single
        try:
            mol2 = Chem.RWMol(mol)
            for b in mol2.GetBonds():
                if b.GetBondType() == Chem.BondType.AROMATIC:
                    b.SetBondType(Chem.BondType.SINGLE)
                    b.SetIsAromatic(False)
                    b.GetBeginAtom().SetIsAromatic(False)
                    b.GetEndAtom().SetIsAromatic(False)
            mol = mol2.GetMol()
            Chem.SanitizeMol(mol)
        except Exception:
            return None

    if relax_iters > 0:
        try:
            mol = mmff_relax(mol, relax_iter=relax_iters)
        except Exception:
            pass
    return mol


# ═══════════════════════════════════════════════════════════════════════════
# 8. UFF Relaxation
# ═══════════════════════════════════════════════════════════════════════════


def uff_relax(mol, relax_iter=500):
    """
    Geometry optimization with Universal Force Field.

    Returns the input molecule unchanged if UFF parameters are unavailable
    or optimization fails (never returns None).
    """
    if relax_iter <= 0:
        return mol

    if not UFFHasAllMoleculeParams(mol):
        warnings.warn("UFF parameters not available for all atoms. Skipping relaxation.")
        return mol

    try:
        mol = Chem.AddHs(mol, addCoords=(len(mol.GetConformers()) > 0))
        more = UFFOptimizeMolecule(mol, maxIters=relax_iter)
        if more:
            warnings.warn(f"UFF did not converge in {relax_iter} iterations.")
        mol = Chem.RemoveHs(mol)
        return mol
    except (RuntimeError, ValueError):
        return mol


def mmff_relax(mol, relax_iter=500, variant="MMFF94"):
    """
    Geometry optimization with Merck Molecular Force Field (MMFF94).

    MMFF94 provides better bond length and angle accuracy than UFF for organic
    drug-like molecules. Falls back to UFF if MMFF parameters are unavailable.

    Returns the input molecule unchanged if optimization fails (never returns None).
    """
    if relax_iter <= 0:
        return mol

    try:
        mol = Chem.AddHs(mol, addCoords=(len(mol.GetConformers()) > 0))

        if MMFFHasAllMoleculeParams(mol):
            more = MMFFOptimizeMolecule(mol, mmffVariant=variant, maxIters=relax_iter)
            if more:
                warnings.warn(f"MMFF did not converge in {relax_iter} iterations.")
        elif UFFHasAllMoleculeParams(mol):
            warnings.warn("MMFF parameters unavailable, falling back to UFF.")
            more = UFFOptimizeMolecule(mol, maxIters=relax_iter)
            if more:
                warnings.warn(f"UFF did not converge in {relax_iter} iterations.")
        else:
            warnings.warn("No force field parameters available. Skipping relaxation.")

        mol = Chem.RemoveHs(mol)
        return mol
    except (RuntimeError, ValueError):
        return mol


# ═══════════════════════════════════════════════════════════════════════════
# 9. Main Reconstruction Entry Points
# ═══════════════════════════════════════════════════════════════════════════


def reconstruct_mol(
    xyz: Union[list, np.ndarray],
    atomic_nums: List[int],
    aromatic: Optional[List[bool]] = None,
    basic_mode: bool = True,
    relax_iters: int = 200,
    aromatic_groups: Optional[List[List[int]]] = None,
) -> Chem.Mol:
    """
    Reconstruct an RDKit molecule from 3D coordinates and atomic numbers.

    This is the main entry point for the generation pipeline. Handles:
    1. Atom-count-aware coordinate normalization
    2. Adaptive bond perception (covalent_factor=1.5)
    3. OpenBabel aromaticity perception and bond order assignment
    4. RDKit conversion with valence/aromaticity fixing
    5. Post-processing (radical electrons, strained rings)
    6. Optional UFF geometry refinement

    Args:
        xyz: Atomic positions [N, 3] in Angstroms
        atomic_nums: Atomic numbers [N] (e.g. [6, 7, 8, 6])
        aromatic: Per-atom aromaticity flags [N] or None
        basic_mode: If True, ignore aromatic indicators
        relax_iters: UFF relaxation iterations (0 = skip)
        aromatic_groups: List of atom index groups for aromatic rings.
            Each group is a list of 0-based atom indices forming a ring.
            Ring bonds are pre-built and protected from deletion.

    Returns:
        RDKit Mol with 3D conformer, or raises MolReconsError

    Raises:
        MolReconsError: If reconstruction fails
    """
    # 1. Normalize coordinates
    xyz = normalize_coordinates(xyz, num_atoms=len(atomic_nums))

    indicators = None if basic_mode else aromatic

    # 2. Create OpenBabel molecule
    mol, atoms = make_obmol(xyz, atomic_nums)

    # 2.5 Pre-build ring bonds for known aromatic groups.
    # These bonds are added before general bond perception and protected
    # from deletion, guaranteeing ring topology survives cleanup.
    protected_bonds = set()
    if aromatic_groups and not basic_mode:
        for group in aromatic_groups:
            if len(group) < 3:
                continue
            # Add bonds between consecutive atoms in the ring (cyclic)
            for k in range(len(group)):
                i_idx = group[k]
                j_idx = group[(k + 1) % len(group)]
                a_i = atoms[i_idx]
                a_j = atoms[j_idx]
                if a_i.GetBond(a_j) is None:
                    mol.AddBond(a_i.GetIdx(), a_j.GetIdx(), 1, ob.OB_AROMATIC_BOND)
                pair = (min(i_idx, j_idx), max(i_idx, j_idx))
                protected_bonds.add(pair)
        if protected_bonds:
            logger.debug(
                f"Pre-built {len(protected_bonds)} ring bonds for "
                f"{len(aromatic_groups)} aromatic groups"
            )

    # 3. Bond perception with a conservative covalent factor. A high factor
    # (>=1.5) over-connects atoms in dense regions, fusing separate rings into
    # bridged polycyclic "cages"; 1.3 is the standard SBDD-reconstruction value
    # and still captures genuine bonds (e.g. aromatic C-C at 1.39 A).
    fixup(atoms, mol, indicators)
    connect_the_dots(mol, atoms, indicators, covalent_factor=1.3,
                     protected_bonds=protected_bonds)
    fixup(atoms, mol, indicators)

    # 3b. Second-pass: if the molecule still has disconnected fragments, try
    # inter-fragment bonds with a slightly larger factor. Kept modest (1.5, not
    # 1.8) so we do not bridge atoms across chemically implausible distances.
    _rescue_disconnected_fragments(mol, atoms, indicators, protected_bonds,
                                   covalent_factor=1.5)
    fixup(atoms, mol, indicators)

    # 4. OB bond order perception
    mol.AddPolarHydrogens()
    mol.PerceiveBondOrders()
    fixup(atoms, mol, indicators)

    for (i, a) in enumerate(atoms):
        ob.OBAtomAssignTypicalImplicitHydrogens(a)
    fixup(atoms, mol, indicators)

    mol.AddHydrogens()
    fixup(atoms, mol, indicators)

    # 5. Ring aromaticity enforcement
    ring_count = 0
    for ring in ob.OBMolRingIter(mol):
        ring_count += 1
        if ring_count > 100:
            raise MolReconsError("Ring explosion detected (>100 rings). Aborting.")
        if 5 <= ring.Size() <= 6:
            carbon_cnt = 0
            aromatic_ccnt = 0
            for ai in ring._path:
                a = mol.GetAtom(ai)
                if a.GetAtomicNum() == 6:
                    carbon_cnt += 1
                    if a.IsAromatic():
                        aromatic_ccnt += 1
            if aromatic_ccnt >= carbon_cnt / 2 and aromatic_ccnt != ring.Size():
                for ai in ring._path:
                    mol.GetAtom(ai).SetAromatic(True)

    # Mark aromatic bonds
    for bond in ob.OBMolBondIter(mol):
        a1 = bond.GetBeginAtom()
        a2 = bond.GetEndAtom()
        if a1.IsAromatic() and a2.IsAromatic():
            bond.SetAromatic(True)

    mol.PerceiveBondOrders()

    # 6. Cleanup Strained Rings (OpenBabel)
    cleanup_strained_rings_ob(mol)

    # 7. Convert to RDKit
    rd_mol = convert_ob_mol_to_rd_mol(mol)

    # 8. Post-processing
    try:
        rd_mol = postprocess_rd_mol_1(rd_mol)
    except Exception as e:
        raise MolReconsError(f"RDKit post-processing failed: {e}")

    # 9. Aromaticity recovery (compensates for poor OB perception on noisy geometry)
    try:
        rd_mol = recover_aromaticity(rd_mol)
    except Exception:
        pass  # Non-critical

    # 10. MMFF relaxation (better bond/angle accuracy than UFF for drug-like molecules)
    if relax_iters > 0:
        rd_mol = mmff_relax(rd_mol, relax_iter=relax_iters)

    return rd_mol


def raw_obmol_from_generated(data):
    """Create raw OBMol from a PyG data object (training/eval utility)."""
    xyz = data.ligand_context_pos.clone().cpu().tolist()
    atomic_nums = data.ligand_context_element.clone().cpu().tolist()
    mol, atoms = make_obmol(xyz, atomic_nums)
    return mol, atoms


# ═══════════════════════════════════════════════════════════════════════════
# 10. Fragment Cleaning and Validity
# ═══════════════════════════════════════════════════════════════════════════


def ring_type_from_mol(mol):
    """Get ring size distribution."""
    ring_info = mol.GetRingInfo()
    return [len(r) for r in ring_info.AtomRings()]


def clean_frags(mol, threshold=10, filter_ring=False):
    """
    Keep only the largest connected fragment.

    Args:
        mol: RDKit molecule (possibly with multiple fragments)
        threshold: Minimum atoms in largest fragment
        filter_ring: Reject molecules with strained rings (3-ring, 4-ring, >=7-ring)

    Returns:
        Cleaned molecule or None on failure
    """
    mol_frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)

    if len(mol_frags) == 0:
        return None

    mol = max(mol_frags, default=mol, key=lambda m: m.GetNumAtoms())

    if mol.GetNumAtoms() < threshold:
        return None

    if filter_ring:
        ring_type = Counter(ring_type_from_mol(mol))
        if 4 in ring_type:
            return None
        if 3 in ring_type and ring_type[3] > 1:
            return None
        for num in ring_type.keys():
            if num >= 7:
                return None

    return mol


def evaluate_validity(mol, threshold=None, threshold_ratio=0.8):
    """
    Clean fragments and determine validity.

    Args:
        mol: RDKit molecule
        threshold: Minimum atom count (None=no cleaning, <0=auto from ratio)
        threshold_ratio: Auto threshold ratio if threshold < 0

    Returns:
        (cleaned_mol, is_valid)
    """
    if mol is None:
        return None, False

    if threshold is not None:
        threshold = int(threshold)
        if threshold < 0:
            threshold = int(threshold_ratio * mol.GetNumAtoms())
        mol = clean_frags(mol, threshold=threshold, filter_ring=False)
        if mol is None:
            return None, False

    try:
        smiles = Chem.MolToSmiles(mol)
    except Exception:
        return mol, False

    if '.' in smiles:
        return mol, False
    return mol, True


# ═══════════════════════════════════════════════════════════════════════════
# 11. Evaluation Metrics (called by generation module)
# ═══════════════════════════════════════════════════════════════════════════


def evaluate_reconstruction(
    mol: Optional[Chem.Mol],
    expected_atoms: int,
) -> Dict:
    """
    Evaluate quality of a reconstructed molecule.

    Called by GEMINIMolGenerator._reconstruct() to assess each molecule.

    Args:
        mol: Reconstructed RDKit molecule (or None if reconstruction failed)
        expected_atoms: Number of heavy atoms that were input to reconstruction

    Returns:
        Dict with keys:
            valid (bool): Successfully reconstructed
            connected (bool): Single connected component (no '.' in SMILES)
            smiles (str): SMILES string or empty
            atom_recovery (float): Fraction of expected atoms in largest fragment
            num_atoms (int): Actual heavy atom count
            expected_atoms (int): Expected heavy atom count
    """
    if mol is None:
        return {
            "valid": False,
            "connected": False,
            "smiles": "",
            "atom_recovery": 0.0,
            "num_atoms": 0,
            "expected_atoms": expected_atoms,
        }

    try:
        smiles = Chem.MolToSmiles(mol)
    except Exception:
        smiles = ""

    n_frags = smiles.count('.') + 1 if smiles else 0
    connected = n_frags == 1 and smiles != ""

    # Keep largest fragment for atom counting
    if '.' in smiles and smiles:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        if frags:
            largest = max(frags, key=lambda m: m.GetNumAtoms())
            num_heavy = largest.GetNumHeavyAtoms()
        else:
            num_heavy = 0
    else:
        num_heavy = mol.GetNumHeavyAtoms() if mol else 0

    recovery = num_heavy / max(expected_atoms, 1)

    return {
        # A molecule is "valid" only if it sanitized AND is a single connected
        # component. Previously a disconnected (multi-fragment) result was still
        # counted as valid, inflating reported validity rates.
        "valid": connected,
        "connected": connected,
        "smiles": smiles if connected else "",
        "atom_recovery": recovery,
        "num_atoms": num_heavy,
        "expected_atoms": expected_atoms,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 12. OpenBabel XYZ/SDF Fallback
# ═══════════════════════════════════════════════════════════════════════════


def write_xyz_file(coords, atom_types, filename):
    """Write coordinates to XYZ file format."""
    directory = os.path.dirname(filename)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
    filename = filename + '.xyz'
    out = f"{len(coords)}\n\n"
    assert len(coords) == len(atom_types)
    for i in range(len(coords)):
        out += f"{atom_types[i]} {coords[i, 0]:.3f} {coords[i, 1]:.3f} {coords[i, 2]:.3f}\n"
    with open(filename, 'w') as f:
        f.write(out)
    return filename


def obabel_recover_bond(positions, atom_types):
    """
    Fallback bond recovery via OpenBabel file I/O.

    Writes positions to XYZ, converts to SDF via OpenBabel (which adds bonds),
    then reads back with RDKit. Used as alternative to connect_the_dots.
    """
    atom_types = [map_atomic_number_to_atom_symbol[idx] for idx in atom_types]
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_base = os.path.join(tmpdir, "mol")
        xyz_file = write_xyz_file(np.array(positions), atom_types, tmp_base)
        sdf_file = tmp_base + '.sdf'

        obConversion = ob.OBConversion()
        obConversion.SetInAndOutFormats("xyz", "sdf")
        ob_mol = ob.OBMol()
        obConversion.ReadFile(ob_mol, xyz_file)
        obConversion.WriteFile(ob_mol, sdf_file)

        rd_mol = Chem.SDMolSupplier(sdf_file, sanitize=False)[0]
    return rd_mol


# ═══════════════════════════════════════════════════════════════════════════
# 13. Functional Group Reconstruction
# ═══════════════════════════════════════════════════════════════════════════


def atom_from_fg(pos_center, orientation, fg_type):
    """
    Reconstruct atoms from functional group centers, orientations, and types.

    Uses SO3 rotation to place functional group atoms in global frame
    based on predicted center positions and orientations.

    Args:
        pos_center: Functional group center positions [N_fg, 3]
        orientation: SO3 vectors for each FG [N_fg, 3]
        fg_type: Functional group class indices [N_fg]

    Returns:
        (fg_atom_type, fg_atom_pos, fg_atom_aromatic) tensors
    """
    fg_smiles = []
    for key in fg_type:
        if class2fg_dict[key.item()] == 'Others':
            pass
        else:
            fg_smiles.append(class2fg_dict[key.item()])

    fg_local_pos = [motif_pos_fractory[key] for key in fg_smiles]

    # Handle chirality variants
    fg_smiles_raw = []
    for fg in fg_smiles:
        if fg in [ocno_chirality1, ocno_chirality2]:
            fg = 'O=CNO'
        elif fg in [nso2_chirality1, nso2_chirality2]:
            fg = 'NS(=O)=O'
        fg_smiles_raw.append(fg)

    fg_atom_pos = []
    fg_atom_type = []
    fg_atom_aromatic = []

    for i in range(len(fg_smiles_raw)):
        R = so3vec_to_rotation(torch.tensor(orientation[i])).float().unsqueeze(dim=0)
        t = torch.tensor(pos_center[i]).float().unsqueeze(dim=0)
        p = torch.tensor(fg_local_pos[i]).float().unsqueeze(dim=0)
        frame_index = FRAME_FUNC_INDEX[fg_smiles_raw[i]]
        R_p = construct_3d_basis(
            p[:, frame_index[1]], p[:, frame_index[0]], p[:, frame_index[2]]
        )
        standard_v = rotation_to_so3vec(R_p)
        global_fg_pos = rot_tran_to_frame(
            R, t, p,
            frame_index=frame_index,
            mask_atom=torch.ones(1, fg_local_pos[i].shape[0]),
            standard_in_vec=standard_v,
        ).tolist()[0]

        # O=P(O)O has extra atom in template — trim
        if fg_smiles_raw[i] == 'O=P(O)O':
            global_fg_pos = global_fg_pos[:-1]

        fg_atom_pos.append(global_fg_pos)

        # Extract atom types from SMILES
        rd_fg = Chem.MolFromSmiles(fg_smiles_raw[i])
        fg_atoms = [atom.GetAtomicNum() for atom in rd_fg.GetAtoms()]
        fg_atom_type.append(fg_atoms)
        assert len(global_fg_pos) == len(fg_atoms), \
            f"FG {fg_smiles_raw[i]}: pos={len(global_fg_pos)} != atoms={len(fg_atoms)}"

        # Extract aromaticity
        is_aromatic = [rd_fg.GetAtomWithIdx(j).GetIsAromatic() for j in range(rd_fg.GetNumAtoms())]
        fg_atom_aromatic.append(is_aromatic)

    # Concatenate all FG atoms
    if len(fg_atom_pos) > 0:
        fg_atom_pos = torch.from_numpy(np.concatenate(fg_atom_pos, axis=0)).float()
        fg_atom_type = torch.from_numpy(np.concatenate(fg_atom_type, axis=0)).long()
        fg_atom_aromatic = torch.from_numpy(np.concatenate(fg_atom_aromatic, axis=0)).long()
    else:
        fg_atom_pos = torch.tensor(fg_atom_pos).float()
        fg_atom_type = torch.tensor(fg_atom_type).long()
        fg_atom_aromatic = torch.tensor(fg_atom_aromatic).long()

    return fg_atom_type, fg_atom_pos, fg_atom_aromatic


# ═══════════════════════════════════════════════════════════════════════════
# 14. File I/O
# ═══════════════════════════════════════════════════════════════════════════


def save_mol(mol, filename):
    """Save molecule to SDF file."""
    w = Chem.SDWriter(filename)
    w.write(mol)
    w.close()
    return filename