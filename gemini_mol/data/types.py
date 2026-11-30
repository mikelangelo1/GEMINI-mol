"""
Data type definitions for GEMINI-Mol datasets.
"""

from torch_geometric.data import Data


class ProteinLigandData(Data):
    """
    Data class for protein-ligand pairs.

    Extends PyTorch Geometric's Data class with specific attributes
    for protein-ligand molecular complexes.

    Attributes:
        protein_pos: Protein atom positions
        protein_x: Protein atom features
        protein_element: Protein atomic numbers
        protein_edge_index: Protein bond connectivity
        ligand_pos: Ligand atom positions
        ligand_x: Ligand atom features
        ligand_element: Ligand atomic numbers
        ligand_edge_index: Ligand bond connectivity
        id: Sample identifier
        protein_filename: Source protein file
        ligand_filename: Source ligand file
    """

    def __init__(
        self,
        protein_pos=None,
        protein_x=None,
        protein_element=None,
        protein_edge_index=None,
        ligand_pos=None,
        ligand_x=None,
        ligand_element=None,
        ligand_edge_index=None,
        id=None,
        protein_filename=None,
        ligand_filename=None,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.protein_pos = protein_pos
        self.protein_x = protein_x
        self.protein_element = protein_element
        self.protein_edge_index = protein_edge_index
        self.ligand_pos = ligand_pos
        self.ligand_x = ligand_x
        self.ligand_element = ligand_element
        self.ligand_edge_index = ligand_edge_index
        self.id = id
        self.protein_filename = protein_filename
        self.ligand_filename = ligand_filename
        # num_nodes will be set by PyGConverter for PyG batching

    def __inc__(self, key, value, *args, **kwargs):
        """
        Define how indices should be incremented during batching.

        This is called by PyG's collate function to handle edge indices correctly.
        Edge indices need to be incremented by the number of nodes in previous graphs.
        """
        # Unified edge_index: increment by total number of atoms (protein + ligand)
        if key == 'edge_index':
            if hasattr(self, 'num_nodes') and self.num_nodes is not None:
                return self.num_nodes
            # Fallback: compute from pos
            if hasattr(self, 'pos') and self.pos is not None:
                return self.pos.size(0)
            return 0

        # Protein edge indices increment by number of protein atoms
        if 'protein' in key and ('index' in key or 'edge' in key):
            if hasattr(self, 'protein_pos') and self.protein_pos is not None:
                return self.protein_pos.size(0)
            return 0

        # Ligand edge indices increment by number of ligand atoms
        if 'ligand' in key and ('index' in key or 'bond_index' in key):
            if hasattr(self, 'ligand_pos') and self.ligand_pos is not None:
                return self.ligand_pos.size(0)
            return 0

        # Default: no increment
        return 0

    def __cat_dim__(self, key, value, *args, **kwargs):
        """
        Define concatenation dimension for each attribute during batching.

        Returns:
            - None for attributes that shouldn't be batched (metadata, variable-length 1D arrays)
            - 1 for edge indices (concatenate along edge dimension, not [src/tgt] dimension)
            - 0 for node/edge attributes (concatenate along nodes/edges dimension)
            - -1 for global attributes
        """
        # Don't batch string metadata
        if key in ['protein_filename', 'ligand_filename', 'id', 'protein_molecule_name']:
            return None

        # Don't batch variable-length 1D arrays that are atom-level metadata
        # (These have different lengths per structure and can't be concatenated)
        if key in ['ligand_nbh_list', 'protein_atom_name', 'protein_is_backbone',
                   'protein_atom_to_aa_type']:
            return None

        # Don't batch global scalars (like center of mass)
        if key in ['ligand_center_of_mass']:
            return None

        # Edge indices: concatenate along dim=1 (edge dimension)
        # Shape is [2, num_edges], so we concatenate the num_edges part
        if 'index' in key or 'bond_index' in key:
            return 1

        # Default: concatenate along first dimension (for pos, features, etc.)
        return 0

    @classmethod
    def from_protein_ligand_dicts(cls, protein_dict, ligand_dict):
        """
        Create ProteinLigandData from protein and ligand dictionaries.

        Args:
            protein_dict: Dictionary with protein data
            ligand_dict: Dictionary with ligand data

        Returns:
            ProteinLigandData instance
        """
        return cls(
            protein_pos=protein_dict.get('pos'),
            protein_element=protein_dict.get('element'),
            ligand_pos=ligand_dict.get('pos'),
            ligand_element=ligand_dict.get('element'),
        )


__all__ = ['ProteinLigandData']