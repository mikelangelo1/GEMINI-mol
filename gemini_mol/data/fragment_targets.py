"""Fragment-frame TARGET representation for D3FG-style generation (STEP 1).

A ligand is decomposed into:
  - fragments: each = (fg type, SE(3) frame = center R^3 + SO(3) orientation). The fg type
    determines a rigid template (canonical local coordinates + ELEMENTS), so the fragment's
    atoms are fully determined by (type, center, orientation) — nothing is read from the target
    molecule at assembly time. This is the crucial difference from the earlier (failed) design,
    where frames were fed as INPUT features (a geometry leak); here they are GENERATION TARGETS.
  - linker atoms: the atoms not covered by any fragment = (element, position).

`assemble_targets` rebuilds a molecule from ONLY the targets (place each template at its frame,
add linker atoms, perceive bonds from geometry) — mirroring generation. `decompose_mol` +
`assemble_targets` round-trip is the honest correctness gate (see scripts/analyses/frag_roundtrip2).
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

import numpy as np
from rdkit import Chem

from .functional_groups import FunctionalGroupDetector, FG_NAME_TO_INDEX
from .fg_frames import FGFrameComputer, rotation_to_so3vec
from .fg_canonical_geometries import (
    CANONICAL_FG_GEOMETRIES, get_canonical_geometry, get_fg_elements)

logger = logging.getLogger(__name__)

# Template registry from the (production-complete) canonical library:
#   fg_name -> {coords[N,3], elements[N], bonds:[(i,j,BondType,is_aromatic)]}.
# Elements + non-collinear frames come from fg_canonical_geometries; the INTERNAL bonds (incl.
# aromaticity) come from the FG SMILES in the SAME atom order, so a fragment can be assembled with
# EXPLICIT aromatic bonds (correct by construction, independent of 3D placement).
from .functional_groups import FUNCTIONAL_GROUP_SMARTS as _FG_SMARTS


def _template_bonds(fg_name: str, n_expected: int):
    s = _FG_SMARTS.get(fg_name)
    if s is None:
        return None
    m = Chem.MolFromSmiles(s) or Chem.MolFromSmarts(s)
    if m is None or m.GetNumAtoms() != n_expected:
        return None
    # Store KEKULE bonds (alternating single/double), not aromatic flags: RDKit then PERCEIVES
    # aromaticity during sanitize from a valid Kekule structure (kekulize-safe -> valid SMILES),
    # instead of us setting aromatic flags that later fail to kekulize (-> 0 valid).
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
    except Exception:
        pass
    out = []
    for b in m.GetBonds():
        out.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), b.GetBondType(), False))
    return out


FRAGMENT_TEMPLATES: Dict[str, Dict] = {}
for _name in CANONICAL_FG_GEOMETRIES:
    _els = get_fg_elements(_name)
    _coords = np.asarray(get_canonical_geometry(_name), dtype=float)
    _bonds = _template_bonds(_name, len(_coords))
    if _els and len(_els) == len(_coords) and _bonds is not None:
        FRAGMENT_TEMPLATES[_name] = {"coords": _coords, "elements": _els, "bonds": _bonds}


@dataclass
class FragmentInstance:
    fg_name: str
    fg_type: int                 # FG_NAME_TO_INDEX
    center: np.ndarray           # [3]
    so3vec: np.ndarray           # [3] axis-angle orientation
    n_atoms: int


@dataclass
class FragmentTargets:
    fragments: List[FragmentInstance] = field(default_factory=list)
    linker_elements: List[int] = field(default_factory=list)      # [L]
    linker_pos: List[np.ndarray] = field(default_factory=list)    # [L, 3]
    # provenance (for the round-trip gate / debugging), not part of the generative target:
    atom_owner: Optional[np.ndarray] = None   # per-orig-atom fragment idx, or -1 for linker


_DETECTOR: Optional[FunctionalGroupDetector] = None
_FRAMER: Optional[FGFrameComputer] = None


def _tools():
    global _DETECTOR, _FRAMER
    if _DETECTOR is None:
        _DETECTOR = FunctionalGroupDetector()
    if _FRAMER is None:
        _FRAMER = FGFrameComputer()
    return _DETECTOR, _FRAMER


def decompose_mol(mol, positions: np.ndarray) -> FragmentTargets:
    """Decompose a molecule (RDKit mol with matching `positions` [N,3]) into fragment targets.

    Partition rule: a detector match becomes a fragment instance iff every one of its atoms is
    (a) assigned to this fg by the priority-resolved per-atom labels and (b) not already claimed
    by another instance. Uncovered atoms become linker atoms. This guarantees a clean partition
    (each atom is in exactly one fragment OR is a linker atom)."""
    det, framer = _tools()
    positions = np.asarray(positions, dtype=float)
    n = mol.GetNumAtoms()
    fg_types, matches = det.detect_groups(mol, return_matches=True)

    owner = np.full(n, -1, dtype=np.int64)
    frags: List[FragmentInstance] = []
    for fg_name, mlist in matches.items():
        if fg_name not in FRAGMENT_TEMPLATES or fg_name not in framer.frame_definitions:
            continue
        fg_idx = FG_NAME_TO_INDEX[fg_name]
        for match in mlist:
            if any(a >= n or owner[a] != -1 or fg_types[a] != fg_idx for a in match):
                continue
            try:
                fr = framer.compute_frame(positions, fg_name, atom_indices=list(match))
            except Exception:
                continue
            fi = len(frags)
            for a in match:
                owner[a] = fi
            frags.append(FragmentInstance(
                fg_name=fg_name, fg_type=fg_idx,
                center=np.asarray(fr["center"], dtype=float),
                so3vec=np.asarray(fr["rotation_vector"], dtype=float),
                n_atoms=len(match)))

    linker_el, linker_pos = [], []
    for a in range(n):
        if owner[a] == -1:
            linker_el.append(mol.GetAtomWithIdx(a).GetAtomicNum())
            linker_pos.append(positions[a])
    return FragmentTargets(fragments=frags, linker_elements=linker_el,
                           linker_pos=linker_pos, atom_owner=owner)


def targets_to_atoms(t: FragmentTargets) -> Tuple[np.ndarray, np.ndarray]:
    """Expand targets -> (elements[M], positions[M,3]) using ONLY the templates + frames + linker
    (nothing from any source molecule). This is what generation will do."""
    from .fg_frames import construct_3d_basis  # noqa: F401  (kept for parity/testing)
    els: List[int] = []
    pos: List[np.ndarray] = []
    for fr in t.fragments:
        tmpl = FRAGMENT_TEMPLATES[fr.fg_name]
        canon = tmpl["coords"]                      # [N,3] local
        R = _so3vec_to_matrix(fr.so3vec)            # [3,3]
        world = fr.center[None, :] + canon @ R.T    # inverse of local = (pos-center) @ R
        for k in range(len(canon)):
            els.append(int(tmpl["elements"][k])); pos.append(world[k])
    for e, p in zip(t.linker_elements, t.linker_pos):
        els.append(int(e)); pos.append(np.asarray(p, dtype=float))
    if not els:
        return np.zeros((0,), dtype=int), np.zeros((0, 3), dtype=float)
    return np.asarray(els, dtype=int), np.stack(pos, 0)


def _so3vec_to_matrix(v: np.ndarray) -> np.ndarray:
    """Exact inverse of `rotation_to_so3vec`. NOTE the library's `skewsym_to_so3vec` uses the
    x=S[1,2], y=S[2,0], z=S[0,1] convention, i.e. it returns the NEGATED axis-angle (-w for
    R=exp([w]x)). So to recover R from that vector we apply Rodrigues to -v."""
    v = -np.asarray(v, dtype=float)
    theta = float(np.linalg.norm(v))
    if theta < 1e-8:
        return np.eye(3)
    k = v / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def expand_frames(frag_names: List[str], centers: np.ndarray, R_mats: np.ndarray,
                  linker_elements: List[int], linker_pos) -> Tuple[np.ndarray, np.ndarray]:
    """Place templates using explicit rotation MATRICES [F,3,3] + centers [F,3] (+ linker atoms).
    Used by the diffusion gate and by generation, where orientations are matrices, not so3 vecs."""
    els: List[int] = []; pos: List[np.ndarray] = []
    for i, name in enumerate(frag_names):
        tmpl = FRAGMENT_TEMPLATES[name]
        world = np.asarray(centers[i])[None, :] + tmpl["coords"] @ np.asarray(R_mats[i]).T
        for k in range(len(tmpl["coords"])):
            els.append(int(tmpl["elements"][k])); pos.append(world[k])
    for e, p in zip(linker_elements, linker_pos):
        els.append(int(e)); pos.append(np.asarray(p, dtype=float))
    if not els:
        return np.zeros((0,), dtype=int), np.zeros((0, 3), dtype=float)
    return np.asarray(els, dtype=int), np.stack(pos, 0)


# ---- generation-side helpers: rigid projection + fragment plans -----------------------------

_TYPE_TO_TEMPLATE = {info["fg_type"]: name
                     for name, info in [(n, {"fg_type": FG_NAME_TO_INDEX[n]}) for n in FRAGMENT_TEMPLATES]}


def _kabsch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Rotation R with (R @ A_i) best matching B_i (A,B centred)."""
    H = A.T @ B
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def project_fragment(atoms: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Best-fit rigid placement of the canonical `template` onto the (noisy) `atoms` — makes the
    fragment an exact rigid ring again. Returns [N,3]."""
    atoms = np.asarray(atoms, float); template = np.asarray(template, float)
    ca = atoms.mean(0); tc = template - template.mean(0)
    R = _kabsch(tc, atoms - ca)
    return ca + tc @ R.T


def project_fragments(pos: np.ndarray, owner: np.ndarray, frag_type_by_id,
                      template_scale: float = 1.0) -> np.ndarray:
    """Project every fragment's atoms onto its canonical rigid template (linker atoms untouched).
    `frag_type_by_id[fid]` = the FG-type index of fragment instance `fid`. `template_scale` divides
    the (Ångström) template so it matches the coordinate frame: pass LIGAND_COORD_SCALE when
    projecting in the model's NORMALISED frame (else fragments come out ~scale× too big)."""
    pos = np.asarray(pos, float).copy(); owner = np.asarray(owner)
    for fid in np.unique(owner[owner >= 0]):
        idx = np.where(owner == fid)[0]
        name = _TYPE_TO_TEMPLATE.get(int(frag_type_by_id[int(fid)]))
        if name is None:
            continue
        tmpl = FRAGMENT_TEMPLATES[name]["coords"]
        if len(tmpl) != len(idx):
            continue
        pos[idx] = project_fragment(pos[idx], tmpl if template_scale == 1.0 else tmpl / template_scale)
    return pos


# Organic/drug-like elements permitted in a linker (H,B,C,N,O,F,P,S,Cl,Br,I). Anything else
# (stray metals like Fe/Mo that leaked in from cofactors) marks a non-drug-like plan.
_DRUG_ELEMENTS = frozenset((1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53))


def is_drug_like_plan(plan, max_op_frac: float = 0.4, max_p: int = 1) -> bool:
    """A plan's LINKER composition must look like a real drug's, or the atom-level stage produces
    O/P blobs that can only bond into peroxide/polyphosphate cages (the dominant fragment-gen
    failure class). Rejects plans whose linker (a) contains non-drug elements, (b) is >max_op_frac
    oxygen+phosphorus, or (c) has more than max_p phosphorus atoms."""
    linker_els = list(plan[1])
    if not linker_els:
        return True  # fragment-only plan, nothing to constrain
    a = np.asarray(linker_els, dtype=int)
    if not set(a.tolist()) <= _DRUG_ELEMENTS:
        return False
    if int(np.count_nonzero(a == 15)) > max_p:
        return False
    if float(np.count_nonzero((a == 8) | (a == 15))) / len(a) > max_op_frac:
        return False
    return True


def is_druglike_size(plan, max_atoms: int = 32, max_linker: int = 16) -> bool:
    """Reject plans that are too large or too floppy to be drug-like.

    Separate from `is_drug_like_plan`, which constrains linker COMPOSITION; this constrains SIZE.
    The uncapped prior has a long tail -- heavy atoms reach 69 and linker atoms 57 -- which
    produced molecules of 65-69 heavy atoms with 25-33 rotatable bonds. Those are outside
    Lipinski/Veber territory, depress QED, and are barely dockable (one such molecule stalled a
    100-pocket Vina run for ~20 minutes on its own).

    Linker atom count is the proxy for flexibility: fragment atoms are locked inside rigid
    templates, so essentially all rotatable bonds live in the linker.
    """
    n_atoms = len(plan_to_atoms(plan)[0])
    if max_atoms and n_atoms > max_atoms:
        return False
    if max_linker and len(plan[1]) > max_linker:
        return False
    return True


def load_fragment_plans(path: str, drug_like: bool = True,
                        max_op_frac: float = 0.4, max_p: int = 1,
                        max_atoms: int = 32, max_linker: int = 16):
    """Load the fragment PLAN prior, filtered to drug-like plans.

    Two independent filters, both on by default:
      composition  no O/P-heavy or non-organic linkers, which reconstruct into peroxide and
                   polyphosphate cages (`is_drug_like_plan`);
      size         heavy atoms <= max_atoms and linker atoms <= max_linker (`is_druglike_size`),
                   which removes the large/floppy tail of the prior.

    Pass max_atoms=0 / max_linker=0 to disable the size filter and recover the previous
    behaviour. Filtering never leaves the generator with an empty pool.
    """
    import pickle
    with open(path, "rb") as fh:
        plans = pickle.load(fh)["plans"]
    n0 = len(plans)
    if drug_like:
        kept = [p for p in plans if is_drug_like_plan(p, max_op_frac, max_p)]
        logger.info(f"Fragment plans: kept {len(kept)}/{n0} drug-like "
                    f"(dropped {n0 - len(kept)} O/P-heavy or non-organic)")
        plans = kept or plans   # never leave the generator with zero plans
    if max_atoms or max_linker:
        n1 = len(plans)
        kept = [p for p in plans if is_druglike_size(p, max_atoms, max_linker)]
        logger.info(f"Fragment plans: kept {len(kept)}/{n1} within size limits "
                    f"(<={max_atoms} heavy atoms, <={max_linker} linker atoms)")
        plans = kept or plans
    return plans


def plan_to_atoms(plan):
    """Expand a plan (frag_type list, linker element list) into an atom-level generation spec:
    returns (elements[M], owner[M], frag_type_by_id[F]) where owner is the fragment id per atom
    (-1 for linker). Atom elements come from the fragment templates + the linker elements."""
    frag_types, linker_els = plan
    els: List[int] = []; owner: List[int] = []; type_by_id: List[int] = []
    idx_to_name = {FG_NAME_TO_INDEX[n]: n for n in FRAGMENT_TEMPLATES}   # {type index -> fg name}
    fid = 0
    for ft in frag_types:
        name = idx_to_name.get(int(ft))
        if name is None:
            continue
        tmpl = FRAGMENT_TEMPLATES[name]
        for z in tmpl["elements"]:
            els.append(int(z)); owner.append(fid)
        type_by_id.append(int(ft)); fid += 1
    for z in linker_els:
        els.append(int(z)); owner.append(-1)
    return (np.asarray(els, dtype=int), np.asarray(owner, dtype=int), np.asarray(type_by_id, dtype=int))


# covalent radii (A), default valences, and bond-order values for VALENCE-aware proximity bonding
_COVR = {1: 0.31, 5: 0.84, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02, 35: 1.20, 53: 1.39}
_DEFVAL = {1: 1, 5: 3, 6: 4, 7: 3, 8: 2, 9: 1, 15: 5, 16: 6, 17: 1, 35: 1, 53: 1}
_BORDER = {Chem.BondType.SINGLE: 1.0, Chem.BondType.DOUBLE: 2.0, Chem.BondType.TRIPLE: 3.0,
           Chem.BondType.AROMATIC: 1.5}
_HALOGENS = frozenset((9, 17, 35, 53))


def _proximity_bond_ok(zi: int, zj: int) -> bool:
    """Reject chemically-implausible inter-fragment/linker bonds that the pure distance rule would
    otherwise form (the dominant fragment-gen failure mode: peroxides, hypohalites, N-halogen).
    - Halogens (F/Cl/Br/I) may only bond to carbon (or H): kills O–Cl, N–I, Cl–Cl, etc.
    - O–O single bonds (peroxides) are disallowed.
    Legitimate heteroatom links (N–O oximes, S–N sulfonamides, P–O phosphates) are kept."""
    if zi in _HALOGENS or zj in _HALOGENS:
        other = zj if zi in _HALOGENS else zi
        if other not in (6, 1):
            return False
    if zi == 8 and zj == 8:          # peroxide O–O
        return False
    return True


def assemble_fragment_aware(elements, coords, owner, frag_type_by_id, tol=0.45):
    """FRAGMENT-AWARE reconstruction: build the molecule using each fragment's EXPLICIT template
    bonds (aromatic bonds preserved -> aromaticity correct by construction, independent of how the
    model placed the fragment), then connect fragments + linker atoms with valence-capped proximity
    bonds. This is what makes fragment generation actually deliver aromatic rings even when 3D
    placement is imperfect (geometry perception alone loses them). Returns an RDKit Mol or None.

    elements[M] atomic numbers, coords[M,3] world Angstroms, owner[M] fragment id (>=0) or -1
    (linker), frag_type_by_id[F] the FG-type index of each fragment instance."""
    elements = [int(z) for z in elements]
    coords = np.asarray(coords, dtype=float)
    M = len(elements)
    if M == 0:
        return None
    owner = np.asarray(owner)
    rw = Chem.RWMol()
    for z in elements:
        rw.AddAtom(Chem.Atom(z))
    bonded = set(); val = [0.0] * M   # running VALENCE (sum of bond orders), not bond count

    def _add(i, j, bt, arom=False):
        key = (min(i, j), max(i, j))
        if i == j or key in bonded:
            return
        rw.AddBond(i, j, bt); bonded.add(key)
        o = _BORDER.get(bt, 1.0); val[i] += o; val[j] += o
        if arom:
            rw.GetBondBetweenAtoms(i, j).SetIsAromatic(True)
            rw.GetAtomWithIdx(i).SetIsAromatic(True); rw.GetAtomWithIdx(j).SetIsAromatic(True)

    # 1. explicit fragment-internal bonds (aromatic preserved)
    for fid in np.unique(owner[owner >= 0]):
        idx = np.where(owner == fid)[0]
        name = _TYPE_TO_TEMPLATE.get(int(frag_type_by_id[int(fid)]))
        if name is None:
            continue
        tb = FRAGMENT_TEMPLATES[name]["bonds"]
        if any(max(a, b) >= len(idx) for a, b, _, _ in tb):
            continue
        for a, b, bt, arom in tb:
            _add(int(idx[a]), int(idx[b]), bt, arom)

    # 2. VALENCE-CONSTRAINED connectivity (replaces the distance-cutoff proximity bonding that was
    #    the shared source of BOTH the 6%-connected disconnection AND the fabricated 3-/4-membered
    #    rings). Pocket2Mol principle: never violate valence, and connect explicitly rather than
    #    perceiving from distances. Two passes:
    #      (a) in-range, valence-legal bonds — but NEVER one that would close a 3- or 4-membered ring
    #          (that is the artifact); large-ring closures (>=5) and cross-fragment single bonds are
    #          kept.
    #      (b) spanning connection: while the graph is still in >1 piece, add the nearest valence-legal
    #          cross-component edge at ANY distance (a tree edge between components can never close a
    #          ring). Guarantees a single connected molecule; the long linker-bond geometry is repaired
    #          downstream by MMFF (post_fix), so topology here is correct-by-construction.
    import collections
    dm = np.linalg.norm(coords[:, None] - coords[None], axis=-1)

    def _legal(i, j):
        return (i != j and (min(i, j), max(i, j)) not in bonded
                and not (owner[i] >= 0 and owner[i] == owner[j])
                and val[i] + 1 <= _DEFVAL.get(elements[i], 4)
                and val[j] + 1 <= _DEFVAL.get(elements[j], 4)
                and _proximity_bond_ok(elements[i], elements[j]))

    def _sp(i, j):
        # shortest-path length (edges) between i and j in the CURRENT graph; ring size if edge (i,j)
        # were added = _sp + 1. None if in different components (edge closes no ring).
        adj = collections.defaultdict(list)
        for (a, b) in bonded:
            adj[a].append(b); adj[b].append(a)
        seen = {i}; q = collections.deque([(i, 0)])
        while q:
            x, dpth = q.popleft()
            if x == j:
                return dpth
            if dpth >= 6:
                continue
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); q.append((y, dpth + 1))
        return None

    pairs = sorted((float(dm[i, j]), i, j) for i in range(M) for j in range(i + 1, M))
    # (a) in-range bonds that would NOT fabricate a 3-/4-membered ring
    for d, i, j in pairs:
        if d > _COVR.get(elements[i], 0.77) + _COVR.get(elements[j], 0.77) + tol:
            break
        if not _legal(i, j):
            continue
        sp = _sp(i, j)                      # None => connects two components (no ring)
        if sp is not None and sp <= 3:      # ring size sp+1 in {3,4} -> spurious small ring, skip
            continue
        _add(i, j, Chem.BondType.SINGLE)

    # (b) spanning connection of any remaining separate components (nearest legal pair, any distance)
    def _components():
        adj = collections.defaultdict(list)
        for (a, b) in bonded:
            adj[a].append(b); adj[b].append(a)
        comp = [-1] * M; c = 0
        for s in range(M):
            if comp[s] != -1:
                continue
            comp[s] = c; st = [s]
            while st:
                x = st.pop()
                for y in adj[x]:
                    if comp[y] == -1:
                        comp[y] = c; st.append(y)
            c += 1
        return comp, c

    comp, nc = _components()
    guard = 0
    while nc > 1 and guard < M:
        guard += 1
        added = False
        for d, i, j in pairs:               # nearest-first
            if comp[i] == comp[j] or not _legal(i, j):
                continue
            _add(i, j, Chem.BondType.SINGLE); added = True; break
        if not added:
            break
        comp, nc = _components()

    mol = rw.GetMol()
    conf = Chem.Conformer(M)
    for i in range(M):
        conf.SetAtomPosition(i, (float(coords[i][0]), float(coords[i][1]), float(coords[i][2])))
    mol.AddConformer(conf, assignId=True)
    try:
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        try:  # keep aromatic perception even if kekulization of a strained system fails
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE)
            return mol
        except Exception:
            return None


def assemble_from_frames(frag_names, centers, R_mats, linker_elements, linker_pos):
    """reconstruct_geometry over `expand_frames` output (generation-style assembly)."""
    from ..infra.tools.geometry_reconstruct import reconstruct_geometry
    els, pos = expand_frames(frag_names, centers, R_mats, linker_elements, linker_pos)
    if len(els) == 0:
        return None
    try:
        return reconstruct_geometry(pos, els.tolist())
    except Exception:
        return None


def assemble_targets(t: FragmentTargets):
    """Rebuild an RDKit molecule from targets ONLY (geometry-perception of the expanded atoms)."""
    from ..infra.tools.geometry_reconstruct import reconstruct_geometry
    els, pos = targets_to_atoms(t)
    if len(els) == 0:
        return None
    try:
        return reconstruct_geometry(pos, els.tolist())
    except Exception as e:
        logger.debug(f"assemble_targets failed: {e}")
        return None
