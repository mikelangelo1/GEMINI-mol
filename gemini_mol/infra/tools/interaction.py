"""Protein-ligand interaction profiling via PLIP.

Requires the `plip` command-line tool on PATH:

    pip install plip
"""

import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from rdkit import Chem

from .rdkit_utils import uff_relax

INTERACTION_PATTERNS = (
    'num_hydrophobic',
    'num_hydrogen',
    'num_wb',
    'num_pi_stack',
    'num_pi_cation',
    'num_halogen',
    'num_metal',
)


def read_sdf(path):
    return list(Chem.SDMolSupplier(path))


def merge_lig_pkt(pdb_file, sdf_file, out_name, mol=None, uff_relax_iter=500):
    """Write a single PDB holding the pocket and the ligand, for PLIP to read.

    The ligand is taken from `mol` when given, otherwise from the first record
    of `sdf_file`, and is UFF-relaxed before merging.
    """
    protein = Chem.MolFromPDBFile(pdb_file)
    ligand = mol if mol is not None else read_sdf(sdf_file)[0]
    ligand = uff_relax(ligand, relax_iter=uff_relax_iter)

    Chem.MolToPDBFile(Chem.CombineMols(protein, ligand), out_name)


class InteractionAnalyzer:
    """Counts non-covalent contacts in a protein-ligand complex.

    Pass `tmp_dir` an already-created scratch directory; the merged complex is
    written there and the caller owns its lifetime.
    """

    def __init__(self, protein_file, ligand_file, tmp_dir='./tmp'):
        self.tmp_dir = os.path.realpath(tmp_dir)
        os.makedirs(self.tmp_dir, exist_ok=True)

        fd, stem = tempfile.mkstemp(dir=self.tmp_dir)
        os.close(fd)
        os.remove(stem)

        self.merged_pdb_file_path = stem + '_merged.pdb'
        merge_lig_pkt(protein_file, ligand_file, self.merged_pdb_file_path)

    def plip_parser(self, xml_file):
        """Read PLIP's XML report into interaction counts, or None if empty."""
        report = ET.parse(xml_file).getroot()
        sites = report.findall('bindingsite/interactions')
        if not sites:
            return None
        interactions = sites[0]

        return {
            'num_hydrophobic': len(interactions.findall('hydrophobic_interactions/*')),
            'num_hydrogen': len(interactions.findall('hydrogen_bonds/*')),
            'num_wb': len(interactions.findall('water_bridges/*')),
            'num_pi_stack': len(interactions.findall('pi_stacks/*')),
            'num_pi_cation': len(interactions.findall('pi_cation_interactions/*')),
            'num_halogen': len(interactions.findall('halogen_bonds/*')),
            'num_metal': len(interactions.findall('metal_complexes/*')),
        }

    def plip_analysis(self, out_dir):
        """Run PLIP and return the path of the XML report."""
        out_dir_tmp = os.path.join(
            out_dir, os.path.basename(self.merged_pdb_file_path)[:-4]
        )
        os.makedirs(out_dir_tmp, exist_ok=True)
        self._run_plip(['-x'], out_dir_tmp)
        return os.path.join(out_dir_tmp, 'report.xml')

    def plip_analysis_visual(self, out_dir):
        """Run PLIP with PyMOL session output and return the report path."""
        self._run_plip(['-tpy'], out_dir)
        return os.path.join(out_dir, 'report.xml')

    def _run_plip(self, flags, out_dir):
        subprocess.run(
            ['plip', '-f', self.merged_pdb_file_path, '-o', out_dir, *flags],
            capture_output=True,
            check=False,
        )

    def patter_analysis(self, ori_report, gen_report):
        """Compare a generated complex against a reference one.

        Returns per-pattern recall capped at 1.0 (None where the reference has
        no contacts of that type), plus the total contact counts for each.
        """
        compare = {}
        num_ori = 0
        num_gen = 0

        for pattern in INTERACTION_PATTERNS:
            if ori_report[pattern] == 0 and gen_report[pattern] == 0:
                continue
            num_ori += ori_report[pattern]
            num_gen += gen_report[pattern]
            if ori_report[pattern] == 0:
                compare[pattern] = None
            else:
                compare[pattern] = min(gen_report[pattern] / ori_report[pattern], 1)

        return compare, num_ori, num_gen
