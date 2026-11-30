"""
Atom number and type assignment for molecular generation.

Samples molecular sizes from pocket geometry and assigns atom types from
a chemical distribution learned from drug-like molecule databases (CrossDocked2020).

Critical design constraint:
    Initial position noise standard deviation MUST match the diffusion
    scheduler's coordinate scale. Drug-like molecules have diameter ~8-12 A
    for 20-40 heavy atoms. The forward diffusion process at t=T produces
    N(0, 1) noise in the coordinate frame. If the initial noise cloud is
    too large, the reverse process generates spatially diffuse point clouds
    that bond perception cannot reconstruct.
"""

import logging
from typing import List, Tuple, Optional, Dict

import numpy as np
import torch

from ..multi_target_selectivity import ProteinTarget
from ...infra.tools.eval_atom_num import get_space_size, sample_atom_num, sample_atom_num_empirical
from ...infra.tools.eval_atom_type import ATOM_TYPE_DISTRIBUTION

logger = logging.getLogger(__name__)

# Typical drug-like atom type distribution (from CrossDocked2020)
# Atomic numbers: C=6, N=7, O=8, F=9, S=16, Cl=17, etc.
_DEFAULT_TYPES = np.array(list(ATOM_TYPE_DISTRIBUTION.keys()), dtype=np.int64)
_DEFAULT_PROBS = np.array(list(ATOM_TYPE_DISTRIBUTION.values()), dtype=np.float64)
_DEFAULT_PROBS /= _DEFAULT_PROBS.sum()


class AtomAssigner:
    """
    Assigns atom counts and types for molecular generation.

    The position_noise_std parameter is the single most important hyperparameter
    for generation quality. It controls the spatial extent of the initial noise
    cloud. Setting it too high (~3-5 A) produces diffuse point clouds where
    pairwise distances exceed covalent bonding thresholds, causing reconstruction
    to produce fragmented SMILES like "C.C.C.S.SS.SSS".

    Recommended values:
        1.0 A — conservative, tightly packed initial clouds
        1.5 A — default, matches typical diffusion scheduler noise scale
        2.0 A — maximum for drug-like molecules (<50 atoms)
    """

    def __init__(
        self,
        device: torch.device,
        position_noise_std: float = 1.5,
        atom_types: Optional[np.ndarray] = None,
        atom_probs: Optional[np.ndarray] = None,
    ):
        """
        Args:
            device: Torch device for all tensor operations
            position_noise_std: Standard deviation (Angstroms) for initial
                position noise. Must match diffusion scheduler's noise scale.
            atom_types: Array of atomic numbers to sample from
            atom_probs: Probability distribution over atom_types
        """
        self.device = device
        self.position_noise_std = position_noise_std
        
        # Use defaults if not provided
        if atom_types is None:
            self.atom_types = _DEFAULT_TYPES.copy()
        else:
            self.atom_types = np.asarray(atom_types, dtype=np.int64)
            
        if atom_probs is None:
            self.atom_probs = _DEFAULT_PROBS.copy()
        else:
            self.atom_probs = np.asarray(atom_probs, dtype=np.float64)
            self.atom_probs /= self.atom_probs.sum()

    def _extract_pocket_positions(self, target: ProteinTarget) -> np.ndarray:
        """
        Extract pocket atom positions for size estimation.
        
        Args:
            target: ProteinTarget containing pocket information
            
        Returns:
            Numpy array of atom positions [N, 3]
        """
        if hasattr(target, "pos") and target.pos is not None:
            pos = target.pos
            if torch.is_tensor(pos):
                return pos.detach().cpu().numpy()
            return np.asarray(pos)
            
        # Fallback: try to reconstruct from features if they contain coordinates (unlikely/unsafe)
        raise ValueError(
            "ProteinTarget has no atom positions for pocket size estimation. "
            "Ensure 'pos' attribute is populated in ProteinTarget."
        )

    def assign(
        self,
        target: ProteinTarget,
        num_molecules: int,
    ) -> Tuple[List[int], List[torch.Tensor]]:
        """
        Sample molecule sizes and atom types based on pocket geometry.

        Size is sampled from a pocket-conditioned distribution learned from
        CrossDocked2020. Atom types are sampled i.i.d. from the global
        chemical distribution.

        Args:
            target: Protein target with pocket geometry
            num_molecules: Number of molecules to generate

        Returns:
            (sizes, atom_features) where:
                sizes[i]: number of heavy atoms in molecule i
                atom_features[i]: LongTensor of atomic numbers [n_atoms_i]
        """
        pocket_pos = self._extract_pocket_positions(target)
        space_size = get_space_size(pocket_pos)

        sizes: List[int] = []
        features: List[torch.Tensor] = []

        for _ in range(num_molecules):
            # empirical marginal (drug-sized ~23); the pocket bins under-size our 10A-capped pocket
            n = sample_atom_num_empirical(space_size)
            sizes.append(n)
            z = np.random.choice(self.atom_types, size=n, p=self.atom_probs)
            features.append(torch.tensor(z, dtype=torch.long, device=self.device))

        logger.debug(
            f"Atom assignment: {num_molecules} molecules, sizes={sizes}, "
            f"pocket_space={space_size:.1f} A"
        )
        return sizes, features

    def build_batch_index(self, sizes: List[int]) -> torch.Tensor:
        """
        Create [total_atoms] tensor mapping each atom to its molecule index.

        Example: sizes=[3, 2] -> [0, 0, 0, 1, 1]
        """
        return torch.cat([
            torch.full((s,), i, dtype=torch.long, device=self.device)
            for i, s in enumerate(sizes)
        ])

    def initialize_positions(
        self,
        sizes: List[int],
        target: ProteinTarget,
    ) -> torch.Tensor:
        """
        Initialize atomic positions as pure Gaussian noise x_T ~ N(0, I).

        During training, forward diffusion at t=T produces:
            x_T = sqrt(alpha_bar_T) * x_0 + sqrt(1-alpha_bar_T) * epsilon
        With linear schedule (beta_start=0.0001, beta_end=0.02, T=1000):
            alpha_bar_T ≈ 4e-5, so x_T ≈ epsilon ~ N(0, I)

        Training positions are in ABSOLUTE PDB coordinates (not centered).
        At t=T, ligand positions collapse to ~N(0, 1) regardless of pocket
        location. The model learns to denoise FROM near-origin TO the pocket.

        Therefore generation must also start from N(0, 1), NOT from
        pocket_center + noise (which would be a massive distributional
        mismatch at the very first reverse step).

        Args:
            sizes: Atom counts per molecule
            target: Protein target (provides pocket center — used for context,
                    but NOT for position initialization)

        Returns:
            Position tensor [total_atoms, 3] — standard normal noise
        """
        total = sum(sizes)
        # x_T ~ N(0, I) matching the forward diffusion endpoint
        return torch.randn(total, 3, device=self.device)


class HybridAtomAssigner(AtomAssigner):
    """
    Extended assigner for Hybrid Generation (Atoms + Functional Groups).
    
    Samples both individual atoms and functional group tokens.
    Initializes FG frames (rotation matrices) and positions.
    """
    
    def __init__(
        self,
        device: torch.device,
        position_noise_std: float = 1.5,
        atom_types: np.ndarray = None,
        atom_probs: np.ndarray = None,
        fg_probs: Optional[np.ndarray] = None,
    ):
        super().__init__(device, position_noise_std, atom_types, atom_probs)
        
        # Load FG definitions
        from ...data.functional_groups import NUM_FG_TYPES, FG_LIST
        self.num_fg_types = NUM_FG_TYPES
        
        # Drug-like FG distribution based on ChEMBL/CrossDocked2020 analysis.
        # Aromatic scaffolds collectively account for ~65-70% of drug fragments.
        # FG_LIST order (indices 0-25):
        #  0=benzene, 1=naphthalene, 2=pyrazole, 3=imidazole, 4=pyridine,
        #  5=pyrimidine, 6=purine, 7=quinoline, 8=benzimidazole, 9=indole,
        # 10=thiophene, 11=thiazole, 12=amide, 13=carboxyl, 14=acetal,
        # 15=uracil, 16=sulfonamide, 17=guanidine, 18=urea, 19=hydroxamic_acid,
        # 20=carbamate, 21=nitro, 22=phosphate, 23=phosphonate, 24=sulfone,
        # 25=Others
        if fg_probs is None:
            DRUG_LIKE_FG_PROBS = {
                # Aromatic rings — dominant drug scaffolds
                'benzene':       0.35,   # Most common ring in drugs
                'pyridine':      0.12,   # Bioisostere of benzene; very common
                'pyrimidine':    0.05,   # Common in kinase inhibitors
                'thiophene':     0.04,   # Common in CNS drugs
                'imidazole':     0.04,   # Histidine mimic; common
                'pyrazole':      0.04,   # Common scaffold
                'indole':        0.03,   # Tryptophan analog
                'naphthalene':   0.03,   # Fused ring scaffold
                'quinoline':     0.02,
                'benzimidazole': 0.02,
                'thiazole':      0.02,
                'purine':        0.01,
                # Functional groups — important drug warheads
                'amide':         0.08,   # Peptide bond; ubiquitous
                'carboxyl':      0.04,
                'sulfonamide':   0.03,
                'urea':          0.02,
                'carbamate':     0.01,
                'nitro':         0.01,
                'guanidine':     0.01,
                'hydroxamic_acid': 0.005,
                'sulfone':       0.005,
                # Rare/avoid in sampling — minimal weight
                'uracil':        0.002,
                'acetal':        0.002,
                'phosphate':     0.001,  # keep near-zero, not drug-like
                'phosphonate':   0.001,
                # Others (single atoms not in any FG)
                'Others':        0.001,  # Minimise 'Others'; linker atoms come from single-atom sampler
            }
            # Build ordered array matching FG_LIST order
            probs = np.array(
                [DRUG_LIKE_FG_PROBS.get(fg_name, 0.001) for fg_name in FG_LIST],
                dtype=np.float64,
            )
            probs /= probs.sum()  # Normalize
            self.fg_probs = probs
        else:
            self.fg_probs = np.asarray(fg_probs, dtype=np.float64)
            self.fg_probs /= self.fg_probs.sum()

    def assign_hybrid(
        self,
        target: ProteinTarget,
        num_molecules: int,
        config = None
    ) -> Tuple[List[int], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """
        Sample molecule sizes, atom types, and FG types.
        Uses fragment-based generation: samples FGs and expands them to atoms.
        
        Returns:
            (sizes, atom_features, fg_types, fg_frames)
        """
        pocket_pos = self._extract_pocket_positions(target)
        space_size = get_space_size(pocket_pos)
        
        # Hardcoded compositions for common FGs (simplification)
        # atomic numbers: C=6, N=7, O=8, S=16, F=9, Cl=17
        fg_compositions = {
            'benzene': [6]*6,
            'naphthalene': [6]*10,
            'pyrazole': [6, 6, 7, 7, 6], # ccnnc
            'imidazole': [6, 6, 7, 6, 7], # ccncn
            'pyridine': [6]*5 + [7],
            'pyrimidine': [6]*4 + [7]*2,
            'amide': [7, 6, 8], # N-C=O
            'carboxyl': [8, 6, 8], # O=C-O
            'nitro': [7, 8, 8], # N(=O)O
            'sulfonamide': [7, 16, 8, 8], # NS(=O)=O
            'generic_ring': [6]*6, # Fallback
            'generic_group': [6, 7, 8] # Fallback
        }
        
        # Canonical local coordinates (idealized geometry centered at origin)
        def ring_coords(n, r=1.4):
            angles = np.linspace(0, 2*np.pi, n, endpoint=False)
            return np.stack([r*np.cos(angles), r*np.sin(angles), np.zeros(n)], axis=1)

        fg_coords = {
            'benzene': ring_coords(6, 1.40),
            'pyridine': ring_coords(6, 1.39),
            'pyrimidine': ring_coords(6, 1.39),
            'generic_ring': ring_coords(6, 1.40),
            'amide': np.array([[-1.2, 0, 0], [0, 0, 0], [1.2, 0.5, 0]]), # N-C=O approx
            'carboxyl': np.array([[-1.3, 0.5, 0], [0, 0, 0], [1.2, 0, 0]]), # O-C=O
            'nitro': np.array([[-1.2, 0, 0], [0, 0, 0], [1.2, 0.5, 0]]), # O-N=O
            'sulfonamide': np.array([[-1.6, 0, 0], [0, 0, 0], [1.4, 0.8, 0], [1.4, -0.8, 0]]), # N-S(=O)=O
        }
        
        from ...data.functional_groups import FG_NAME_TO_INDEX, OTHERS_INDEX, FG_LIST
        
        sizes: List[int] = []
        atom_features: List[torch.Tensor] = []
        fg_types_list: List[torch.Tensor] = []
        fg_local_pos_list: List[torch.Tensor] = []
        
        for _ in range(num_molecules):
            n_target = sample_atom_num_empirical(space_size)

            mol_atoms = [] # List of atomic numbers
            mol_fg_types = [] # List of FG indices
            # assembled_pos: per-atom positions in molecule frame (chained FGs)
            assembled_pos = []
            
            current_count = 0
            # Track where the next FG attachment point is.
            # Each FG is placed so that its centroid is ~bond_offset Angstroms
            # from the previous FG's centroid, building a chain of rings/groups.
            attachment_point = np.zeros(3)  # Start at origin
            BOND_OFFSET = 2.5  # Angstroms between FG centroids (C-C aromatic + linker)
            
            # 1. Sample FGs until we reach ~70% of target size.
            while current_count < n_target * 0.70:
                fg_idx = np.random.choice(np.arange(self.num_fg_types), p=self.fg_probs)
                fg_name = FG_LIST[fg_idx] if fg_idx < len(FG_LIST) else 'Others'
                
                if fg_name == 'Others':
                    continue
                    
                composition = fg_compositions.get(fg_name, fg_compositions.get('generic_group'))
                coords = fg_coords.get(fg_name)
                if coords is None:
                    n = len(composition)
                    if n == 6: coords = ring_coords(6)
                    elif n == 5: coords = ring_coords(5)
                    else: coords = np.random.randn(n, 3) * 0.5
                
                if len(coords) != len(composition):
                    coords = np.zeros((len(composition), 3))
                
                # Place this FG's centroid at attachment_point
                # coords is centered at origin, so just translate
                placed_coords = coords + attachment_point
                
                mol_atoms.extend(composition)
                mol_fg_types.extend([fg_idx] * len(composition))
                assembled_pos.append(placed_coords)
                current_count += len(composition)
                
                # Next FG attaches at a random direction from current centroid
                direction = np.random.randn(3)
                direction /= np.linalg.norm(direction) + 1e-8
                attachment_point = attachment_point + direction * BOND_OFFSET
            
            # 2. Fill remainder with single atoms chained from attachment point
            remaining = max(1, n_target - current_count)
            z_single = np.random.choice(self.atom_types, size=remaining, p=self.atom_probs)
            mol_atoms.extend(z_single)
            mol_fg_types.extend([OTHERS_INDEX] * remaining)
            # Place single atoms linearly branching from last attachment
            single_coords = np.stack([
                attachment_point + np.random.randn(3) * 0.5 + i * 1.5 * np.array([1, 0, 0])
                for i in range(remaining)
            ], axis=0)
            assembled_pos.append(single_coords)
            
            # Concatenate assembled positions
            local_pos_arr = np.concatenate(assembled_pos, axis=0)
            
            sizes.append(len(mol_atoms))
            atom_features.append(torch.tensor(mol_atoms, dtype=torch.long, device=self.device))
            fg_types_list.append(torch.tensor(mol_fg_types, dtype=torch.long, device=self.device))
            fg_local_pos_list.append(torch.tensor(local_pos_arr, dtype=torch.float32, device=self.device))

        return sizes, atom_features, fg_types_list, fg_local_pos_list
    
    def initialize_hybrid_positions(
        self,
        sizes: List[int], # Total size (atoms + FGs) per molecule
        target: ProteinTarget,
    ) -> torch.Tensor:
        """Initialize positions for all nodes (atoms + FGs)."""
        return self.initialize_positions(sizes, target)

    def initialize_fg_frames(
        self,
        num_fgs_per_mol: List[int],
    ) -> List[torch.Tensor]:
        """
        Initialize random SO(3) rotation matrices for functional groups.
        
        Returns:
            List of [N_fg, 3, 3] rotation matrices
        """
        frames = []
        for n in num_fgs_per_mol:
            if n == 0:
                frames.append(torch.empty(0, 3, 3, device=self.device))
                continue
                
            # Sample random rotations (Gram-Schmidt on random matrices)
            rand_mat = torch.randn(n, 3, 3, device=self.device)
            q, r = torch.linalg.qr(rand_mat)
            d = torch.diagonal(r, dim1=-2, dim2=-1).sign()
            q *= d.unsqueeze(-1)  # Ensure positive determinant
            frames.append(q)
            
        return frames