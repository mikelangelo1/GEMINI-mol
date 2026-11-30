"""
Protein structure parser for PDB files.

Provides clean parsing of protein structures into structured dictionaries
suitable for molecular modeling tasks. Supports both atom-level and
residue-level representations with full sidechain heavy atom extraction.
"""

import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)


# Mapping of element symbols to atomic numbers
ELEMENT_TO_ATOMIC_NUM = {
    'H': 1, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'P': 15, 'S': 16,
    'Cl': 17, 'Br': 35, 'I': 53, 'Fe': 26, 'Zn': 30, 'Ca': 20,
    'Mg': 12, 'Na': 11, 'K': 19
}

# Standard amino acid 3-letter codes to integers
AA_NAME_TO_NUMBER = {
    'ALA': 0, 'ARG': 1, 'ASN': 2, 'ASP': 3, 'CYS': 4,
    'GLN': 5, 'GLU': 6, 'GLY': 7, 'HIS': 8, 'ILE': 9,
    'LEU': 10, 'LYS': 11, 'MET': 12, 'PHE': 13, 'PRO': 14,
    'SER': 15, 'THR': 16, 'TRP': 17, 'TYR': 18, 'VAL': 19,
    'UNK': 20  # Unknown
}

# Common modified/non-standard residues mapped to their standard parent so
# they are not treated as unknown (UNK). MSE (selenomethionine) is by far the
# most common in the PDB; the others appear in modified/chemically altered chains.
MODIFIED_RESIDUE_MAP = {
    'MSE': 'MET',  # selenomethionine
    'SEC': 'CYS',  # selenocysteine
    'CSO': 'CYS',  # S-hydroxycysteine
    'CME': 'CYS',  # S,S-(2-hydroxyethyl)thiocysteine
    'PTR': 'TYR',  # phosphotyrosine
    'SEP': 'SER',  # phosphoserine
    'TPO': 'THR',  # phosphothreonine
    'MLY': 'LYS',  # N-dimethyl-lysine
    'HYP': 'PRO',  # hydroxyproline
    'PCA': 'GLU',  # pyroglutamate
}

# Backbone atom names (standard for proteins)
BACKBONE_NAMES = {'N', 'CA', 'C', 'O'}


class PDBProteinParser:
    """
    Parser for PDB protein files.

    Extracts atomic coordinates, elements, residue information, and structural
    features from PDB format files. Supports both atom-level and residue-level

    Example:
        >>> parser = PDBProteinParser("protein.pdb")
        >>> protein_dict = parser.to_dict_atom()
        >>> print(protein_dict['pos'].shape)  # (num_atoms, 3)
        >>> residue_dict = parser.to_dict_residue()
        >>> print(residue_dict['amino_acid'].shape)  # (num_residues,)
    """

    def __init__(self, data: str, mode: str = 'auto'):
        """
        Initialize parser and parse PDB file.

        Args:
            data: Either path to PDB file or PDB content as string
            mode: Parsing mode
                - 'auto': Detect automatically (checks for .pdb extension)
                - 'path': Treat data as file path
                - 'content': Treat data as PDB content string

        Raises:
            FileNotFoundError: If PDB file doesn't exist
            ValueError: If parsing fails
        """
        super().__init__()

        if mode not in ('auto', 'path', 'content'):
            raise ValueError(
                f"Invalid mode '{mode}'. Expected one of 'auto', 'path', 'content'."
            )

        # Load PDB content
        if (data[-4:].lower() == '.pdb' and mode == 'auto') or mode == 'path':
            with open(data, 'r') as f:
                self.block = f.read()
        else:
            self.block = data

        # Periodic table for atomic properties
        try:
            from rdkit import Chem
            self.ptable = Chem.GetPeriodicTable()
        except ImportError:
            logger.warning("RDKit not available - atomic weights will not be computed")
            self.ptable = None

        # Molecule properties
        self.title: Optional[str] = None

        # Atom-level properties
        self.atoms: List[Dict] = []  # Raw atom records
        self.element: List[int] = []  # Atomic numbers
        self.atomic_weight: List[float] = []
        self.pos: List[np.ndarray] = []  # 3D coordinates
        self.atom_name: List[str] = []
        self.is_backbone: List[bool] = []
        self.atom_to_aa_type: List[int] = []  # Amino acid type for each atom

        # Residue-level properties
        self.residues: List[Dict] = []  # Residue metadata
        self.amino_acid: List[int] = []  # AA type codes
        self.center_of_mass: List[np.ndarray] = []
        self.pos_CA: List[np.ndarray] = []  # CA positions
        self.pos_C: List[np.ndarray] = []   # C positions
        self.pos_N: List[np.ndarray] = []   # N positions
        self.pos_O: List[np.ndarray] = []   # O positions

        # Sidechain heavy atom properties (optional - extracted if enabled)
        self.pos_heavyatom: List[np.ndarray] = []  # (15, 3) per residue
        self.mask_heavyatom: List[np.ndarray] = []  # (15,) bool per residue
        self.element_heavyatom: List[np.ndarray] = []  # (15,) atomic nums

        # Torsion angle properties (optional - extracted if enabled)
        self.chi: List[np.ndarray] = []  # (4,) per residue
        self.chi_alt: List[np.ndarray] = []  # (4,) alternate angles
        self.chi_mask: List[np.ndarray] = []  # (4,) bool mask
        self.chi_complete: List[bool] = []  # Whether all chi present
        self.phi: List[float] = []  # Backbone phi angle per residue
        self.phi_mask: List[bool] = []
        self.psi: List[float] = []  # Backbone psi angle per residue
        self.psi_mask: List[bool] = []

        # Parse the structure
        self._parse()

    @property
    def molecule_name(self) -> Optional[str]:
        """Descriptive molecule name (from the PDB TITLE, else HEADER record)."""
        return self.title

    def _enum_formatted_atom_lines(self):
        """
        Enumerate and parse ATOM records from PDB block.

        Yields dictionaries with parsed atom information.
        """
        for line in self.block.splitlines():
            if line[0:6].strip() == 'ATOM':
                # Extract element symbol
                element_symb = line[76:78].strip().capitalize()
                if len(element_symb) == 0:
                    element_symb = line[13:14]

                yield {
                    'line': line,
                    'type': 'ATOM',
                    'atom_id': int(line[6:11]),
                    'atom_name': line[12:16].strip(),
                    'res_name': line[17:20].strip(),
                    'chain': line[21:22].strip(),
                    'res_id': int(line[22:26]),
                    'res_insert_id': line[26:27].strip(),
                    'x': float(line[30:38]),
                    'y': float(line[38:46]),
                    'z': float(line[46:54]),
                    'occupancy': float(line[54:60]),
                    'segment': line[72:76].strip(),
                    'element_symb': element_symb,
                    'charge': line[78:80].strip(),
                }
            elif line[0:6].strip() == 'HEADER':
                yield {
                    'type': 'HEADER',
                    'value': line[10:].strip()
                }
            elif line[0:6].strip() == 'TITLE':
                yield {
                    'type': 'TITLE',
                    'value': line[10:].strip()
                }
            elif line[0:6].strip() == 'ENDMDL':
                break  # Some PDBs have multiple models - only use first

    def _parse(self) -> None:
        """
        Parse PDB block and extract atom and residue information.

        Raises:
            ValueError: If no atoms are found or parsing fails
        """
        residues_tmp = {}

        title_record = None
        for atom in self._enum_formatted_atom_lines():
            if atom['type'] == 'HEADER':
                # HEADER holds the classification; use it only if no TITLE record.
                if self.title is None:
                    self.title = atom['value'].lower()
                continue
            if atom['type'] == 'TITLE':
                # TITLE is the descriptive molecule name; prefer it (multi-line
                # TITLE records are concatenated) and preserve original case.
                title_record = (title_record + ' ' + atom['value']
                                if title_record else atom['value'])
                self.title = title_record
                continue

            # Store raw atom record
            self.atoms.append(atom)

            # Get atomic number
            if self.ptable:
                atomic_number = self.ptable.GetAtomicNumber(atom['element_symb'])
            else:
                atomic_number = ELEMENT_TO_ATOMIC_NUM.get(atom['element_symb'], 6)

            next_ptr = len(self.element)
            self.element.append(atomic_number)

            # Get atomic weight
            if self.ptable:
                self.atomic_weight.append(self.ptable.GetAtomicWeight(atomic_number))
            else:
                # Approximate weights if RDKit unavailable
                weight_map = {1: 1.008, 6: 12.011, 7: 14.007, 8: 15.999, 16: 32.06}
                self.atomic_weight.append(weight_map.get(atomic_number, 12.011))

            # Position
            self.pos.append(np.array([atom['x'], atom['y'], atom['z']], dtype=np.float32))

            # Atom name and backbone classification
            self.atom_name.append(atom['atom_name'])
            self.is_backbone.append(atom['atom_name'] in BACKBONE_NAMES)

            # Map atom to amino acid type. Normalize common modified residues
            # (e.g. selenomethionine MSE -> MET) to their standard parent so
            # they are not silently treated as UNK.
            res_name = MODIFIED_RESIDUE_MAP.get(atom['res_name'], atom['res_name'])
            aa_type = AA_NAME_TO_NUMBER.get(res_name, 20)  # 20 = UNK
            self.atom_to_aa_type.append(aa_type)

            # Build residue grouping
            chain_res_id = '%s_%s_%d_%s' % (
                atom['chain'], atom['segment'], atom['res_id'], atom['res_insert_id']
            )
            if chain_res_id not in residues_tmp:
                residues_tmp[chain_res_id] = {
                    'name': res_name,
                    'atoms': [next_ptr],
                    'chain': atom['chain'],
                    'segment': atom['segment'],
                }
            else:
                assert residues_tmp[chain_res_id]['name'] == res_name
                assert residues_tmp[chain_res_id]['chain'] == atom['chain']
                residues_tmp[chain_res_id]['atoms'].append(next_ptr)

        if len(self.element) == 0:
            raise ValueError("No atoms found in PDB data")

        # Process residues
        self.residues = [r for _, r in residues_tmp.items()]
        for residue in self.residues:
            # Compute center of mass
            sum_pos = np.zeros([3], dtype=np.float32)
            sum_mass = 0.0
            for atom_idx in residue['atoms']:
                sum_pos += self.pos[atom_idx] * self.atomic_weight[atom_idx]
                sum_mass += self.atomic_weight[atom_idx]
                # Store backbone atom positions
                if self.atom_name[atom_idx] in BACKBONE_NAMES:
                    residue['pos_%s' % self.atom_name[atom_idx]] = self.pos[atom_idx]
            residue['center_of_mass'] = sum_pos / sum_mass

        # Extract residue-level arrays
        for residue in self.residues:
            # Amino acid type
            self.amino_acid.append(AA_NAME_TO_NUMBER.get(residue['name'], 20))

            # Center of mass
            self.center_of_mass.append(residue['center_of_mass'])

            # Backbone atom positions (use center_of_mass as fallback if missing)
            for name in BACKBONE_NAMES:
                pos_key = 'pos_%s' % name
                if pos_key in residue:
                    getattr(self, pos_key).append(residue[pos_key])
                else:
                    getattr(self, pos_key).append(residue['center_of_mass'])

        logger.debug(
            f"Parsed {len(self.element)} atoms and {len(self.residues)} residues from PDB"
        )

    def _extract_heavy_atoms(self) -> None:
        """
        Extract sidechain heavy atom positions for all residues.

        Uses protein_constants to get expected heavy atom names for each
        residue type and creates fixed-size (15, 3) arrays with masks.
        """
        try:
            from ..protein_constants import (
                get_heavy_atom_names,
                get_heavy_atom_elements,
                get_aa_from_name,
                MAX_NUM_HEAVY_ATOMS,
            )
        except ImportError:
            logger.warning(
                "protein_constants not available - skipping heavy atom extraction"
            )
            return

        for residue in self.residues:
            # Get residue type
            aa_type = get_aa_from_name(residue['name'])
            expected_atoms = get_heavy_atom_names(aa_type)
            expected_elements = get_heavy_atom_elements(aa_type)

            # Initialize arrays
            pos_heavy = np.zeros((MAX_NUM_HEAVY_ATOMS, 3), dtype=np.float32)
            mask_heavy = np.zeros(MAX_NUM_HEAVY_ATOMS, dtype=bool)
            element_heavy = np.zeros(MAX_NUM_HEAVY_ATOMS, dtype=np.int64)

            # Build atom name -> position mapping for this residue
            atom_map = {}
            for atom_idx in residue['atoms']:
                atom_name = self.atom_name[atom_idx]
                atom_map[atom_name] = (
                    self.pos[atom_idx],
                    self.element[atom_idx]
                )

            # Fill in heavy atom positions
            for i, (expected_name, expected_element) in enumerate(
                zip(expected_atoms, expected_elements)
            ):
                if expected_name == '':
                    # Unused position
                    continue

                if expected_name in atom_map:
                    pos_heavy[i] = atom_map[expected_name][0]
                    mask_heavy[i] = True
                    element_heavy[i] = atom_map[expected_name][1]
                else:
                    # Atom missing in structure (use zeros, mask=False)
                    element_heavy[i] = expected_element

            # Store arrays
            self.pos_heavyatom.append(pos_heavy)
            self.mask_heavyatom.append(mask_heavy)
            self.element_heavyatom.append(element_heavy)

        logger.debug(
            f"Extracted heavy atom positions for {len(self.residues)} residues"
        )

    def _extract_torsion_angles(self) -> None:
        """
        Extract sidechain and backbone torsion angles using BioPython.

        Requires BioPython's internal coordinate system. This is the
        approach for geometric protein features.
        """
        try:
            from ..torsion_angles import add_torsion_angles_to_parser
        except ImportError:
            logger.warning(
                "torsion_angles module not available - skipping angle extraction"
            )
            return

        try:
            add_torsion_angles_to_parser(self)
        except Exception as e:
            logger.warning(f"Failed to extract torsion angles: {e}")

    def to_dict_atom(self) -> Dict[str, np.ndarray]:
        """
        Convert parsed protein data to atom-level dictionary.

        Returns dictionary with numpy arrays suitable for further processing
        and transformation into PyTorch tensors.

        Returns:
            Dictionary with keys:
                - element: (N,) atomic numbers
                - molecule_name: str, protein title/name
                - pos: (N, 3) atom coordinates
                - is_backbone: (N,) boolean mask for backbone atoms
                - atom_name: (N,) atom names (list of strings)
                - atom_to_aa_type: (N,) amino acid type for each atom
                - residue_id: (N,) residue index for each atom (for residue-level feature mapping)

        Example:
            >>> parser = PDBProteinParser("protein.pdb")
            >>> data = parser.to_dict_atom()
            >>> print(data['element'].shape)  # (num_atoms,)
            >>> print(data['pos'].shape)  # (num_atoms, 3)
        """
        # Create residue_id: maps each atom to its residue index
        # This is needed to map residue-level structural features to atoms
        residue_id = []
        current_residue_idx = 0
        atoms_per_residue = {}

        for atom in self.atoms:
            res_key = (atom['chain'], atom['res_id'], atom['res_insert_id'])
            if res_key not in atoms_per_residue:
                atoms_per_residue[res_key] = current_residue_idx
                current_residue_idx += 1
            residue_id.append(atoms_per_residue[res_key])

        return {
            'element': np.array(self.element, dtype=np.int64),
            'molecule_name': self.title,
            'pos': np.array(self.pos, dtype=np.float32),
            'is_backbone': np.array(self.is_backbone, dtype=bool),
            'atom_name': self.atom_name,  # Keep as list of strings
            'atom_to_aa_type': np.array(self.atom_to_aa_type, dtype=np.int64),
            'residue_id': np.array(residue_id, dtype=np.int64),  # NEW: for residue-level feature mapping
        }

    def to_dict_residue(
        self,
        include_sidechain: bool = False,
        include_torsion: bool = False
    ) -> Dict[str, np.ndarray]:
        """
        Convert parsed protein data to residue-level dictionary.

        Returns dictionary with residue-level structural information.

        Args:
            include_sidechain: If True, extract and include sidechain heavy atoms
                              (requires protein_constants module)
            include_torsion: If True, extract and include torsion angles
                            (requires BioPython and torsion_angles module)

        Returns:
            Dictionary with keys:
                - amino_acid: (M,) amino acid type codes
                - center_of_mass: (M, 3) residue centers of mass
                - pos_CA: (M, 3) CA atom positions
                - pos_C: (M, 3) C atom positions
                - pos_N: (M, 3) N atom positions
                - pos_O: (M, 3) O atom positions

            If include_sidechain=True, also includes:
                - pos_heavyatom: (M, 15, 3) heavy atom positions
                - mask_heavyatom: (M, 15) bool mask for present atoms
                - element_heavyatom: (M, 15) atomic numbers

            If include_torsion=True, also includes:
                - chi: (M, 4) sidechain chi angles in radians
                - chi_alt: (M, 4) alternate chi angles (pi-periodic)
                - chi_mask: (M, 4) bool mask for present chi angles
                - chi_complete: (M,) bool whether all chi angles present
                - phi: (M,) backbone phi angles in radians
                - phi_mask: (M,) bool mask
                - psi: (M,) backbone psi angles in radians
                - psi_mask: (M,) bool mask

        Example:
            >>> parser = PDBProteinParser("protein.pdb")
            >>> data = parser.to_dict_residue()
            >>> print(data['amino_acid'].shape)  # (num_residues,)
            >>>
            >>> # With sidechain
            >>> data_sc = parser.to_dict_residue(include_sidechain=True)
            >>> print(data_sc['pos_heavyatom'].shape)  # (num_residues, 15, 3)
            >>>
            >>> # With torsion angles
            >>> data_torsion = parser.to_dict_residue(include_torsion=True)
            >>> print(data_torsion['chi'].shape)  # (num_residues, 4)
        """
        result = {
            'molecule_name': self.title,
            'amino_acid': np.array(self.amino_acid, dtype=np.int64),
            'center_of_mass': np.array(self.center_of_mass, dtype=np.float32),
            'pos_CA': np.array(self.pos_CA, dtype=np.float32),
            'pos_C': np.array(self.pos_C, dtype=np.float32),
            'pos_N': np.array(self.pos_N, dtype=np.float32),
            'pos_O': np.array(self.pos_O, dtype=np.float32),
        }

        if include_sidechain:
            # Extract heavy atoms if not already done
            if len(self.pos_heavyatom) == 0:
                self._extract_heavy_atoms()

            if len(self.pos_heavyatom) > 0:
                result['pos_heavyatom'] = np.stack(self.pos_heavyatom, axis=0)
                result['mask_heavyatom'] = np.stack(self.mask_heavyatom, axis=0)
                result['element_heavyatom'] = np.stack(self.element_heavyatom, axis=0)
            else:
                logger.warning(
                    "Sidechain extraction failed - heavy atom arrays not available"
                )

        if include_torsion:
            # Extract torsion angles if not already done
            if len(self.chi) == 0:
                self._extract_torsion_angles()

            if len(self.chi) > 0:
                result['chi'] = np.stack(self.chi, axis=0)
                result['chi_alt'] = np.stack(self.chi_alt, axis=0)
                result['chi_mask'] = np.stack(self.chi_mask, axis=0)
                result['chi_complete'] = np.array(self.chi_complete, dtype=bool)
                result['phi'] = np.array(self.phi, dtype=np.float32)
                result['phi_mask'] = np.array(self.phi_mask, dtype=bool)
                result['psi'] = np.array(self.psi, dtype=np.float32)
                result['psi_mask'] = np.array(self.psi_mask, dtype=bool)
            else:
                logger.warning(
                    "Torsion angle extraction failed - angle arrays not available"
                )

        return result

    def query_residues_ligand(self, ligand: Dict[str, np.ndarray], radius: float,
                               criterion: str = 'center_of_mass') -> List[Dict]:
        """
        Query residues within radius of any ligand atom.

        Args:
            ligand: Dictionary with 'pos' key containing ligand atom positions
            radius: Distance threshold in Angstroms
            criterion: Residue position criterion ('center_of_mass', 'pos_CA', etc.)

        Returns:
            List of selected residue dictionaries
        """
        selected = []
        sel_idx = set()

        # For each ligand atom, find nearby residues
        for center in ligand['pos']:
            for i, residue in enumerate(self.residues):
                distance = np.linalg.norm(residue[criterion] - center, ord=2)
                if distance < radius and i not in sel_idx:
                    selected.append(residue)
                    sel_idx.add(i)

        return selected

    def residues_to_pdb_block(self, residues: List[Dict], name: str = 'POCKET') -> str:
        """
        Convert selected residues back to PDB format string.

        Args:
            residues: List of residue dictionaries
            name: Name for the structure

        Returns:
            PDB format string
        """
        block = f"HEADER    {name}\n"
        block += f"COMPND    {name}\n"
        for residue in residues:
            for atom_idx in residue['atoms']:
                block += self.atoms[atom_idx]['line'] + "\n"
        block += "END\n"
        return block

    def get_num_atoms(self) -> int:
        """Get total number of atoms."""
        return len(self.element)

    def get_num_residues(self) -> int:
        """Get total number of residues."""
        return len(self.residues)
