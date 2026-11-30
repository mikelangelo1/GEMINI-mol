"""
CLI for generating molecules with GEMINI-Mol models.
"""

# Do not import molgrid at module level — it poisons RDKit's Boost.Python
# type converters, breaking QED, SA scores, and RingInfo.AtomRings().

import argparse
import yaml
import logging
from pathlib import Path
from easydict import EasyDict
from rdkit import Chem

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)


from ..core.generation import GEMINIMolGenerator, GenerationConfig
from ..core.multi_target_selectivity import ProteinTarget
from ..utils.base_evaluator import ModelFactory
from ..utils.common_utils import ValidationUtils, FileUtils
from ..utils.data_utils import pdb_to_pocket_data
from ..api.training_pipeline import TrainingPipeline
from ..core.multi_objective import ObjectiveEmbedding
from ..modules.uncertainty.quantifier import UncertaintyCalibrator
import torch
from typing import Dict, Any, List
import numpy as np
from torch_geometric.data import Batch, Data


def _save_molecule_image(mol, filepath: str, width: int = 600, height: int = 400):
    """
    Save a publication-quality 2D depiction of a molecule.

    Uses rdMolDraw2D for clean rendering:
    - Proper 2D coordinate layout (CoordGen)
    - Only heteroatom labels shown (C/H hidden, standard chemistry style)
    - Clean bond rendering with stereochemistry wedges
    - White background, anti-aliased
    """
    from rdkit.Chem import AllChem, Draw, rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    # Work on a copy to avoid modifying the original
    mol_2d = Chem.RWMol(mol)

    # Generate clean 2D coordinates
    try:
        rdDepictor.SetPreferCoordGen(True)  # Use CoordGen for better layouts
        rdDepictor.Compute2DCoords(mol_2d)
    except Exception:
        try:
            AllChem.Compute2DCoords(mol_2d)
        except Exception:
            pass  # Fall back to whatever coords exist

    # Remove explicit hydrogens for cleaner depiction
    try:
        mol_2d = Chem.RemoveHs(mol_2d)
    except Exception:
        pass

    # Draw with rdMolDraw2D (SVG-quality PNG)
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.bondLineWidth = 2.0
    opts.padding = 0.15
    opts.additionalAtomLabelPadding = 0.1

    drawer.DrawMolecule(mol_2d)
    drawer.FinishDrawing()

    with open(filepath, 'wb') as f:
        f.write(drawer.GetDrawingText())


def reconstruct_molecules(results: Dict[str, Any], output_dir: Path) -> List[Dict[str, Any]]:
    """
    Reconstruct RDKit molecules from generation results.

    Args:
        results: Generation results with positions, features, batch_idx
        output_dir: Directory to save molecule files

    Returns:
        List of molecule dictionaries with properties
    """
    from ..data.constants import MAP_INDEX_TO_ATOM_TYPE_ONLY
    from ..infra.tools.rdkit_utils import reconstruct_mol, clean_frags
    from rdkit import Chem
    from rdkit.Chem import Descriptors, QED, Draw

    # Parse results
    positions = results.positions
    batch_idx = results.batch_idx
    features_list = results.features

    # Convert tensors if needed
    if torch.is_tensor(positions):
        positions = positions.cpu().numpy()
    if torch.is_tensor(batch_idx):
        batch_idx = batch_idx.cpu().numpy()

    # Extract molecules by batch index
    molecules = []
    num_mols = len(features_list)

    for mol_idx in range(num_mols):
        try:
            # Get atoms for this molecule
            mask = (batch_idx == mol_idx)
            mol_positions = positions[mask]
            mol_features = features_list[mol_idx]

            # Convert features to atomic numbers
            if torch.is_tensor(mol_features):
                mol_features = mol_features.cpu().numpy()

            # FEATURES ARE ALREADY ATOMIC NUMBERS (fixed in base_generator)
            # Do not map them again.
            atomic_nums = [int(z) for z in mol_features]

            print(f"   Reconstructing molecule {mol_idx + 1}: {len(atomic_nums)} atoms")

            # Build aromatic indicators from fg_types if available.
            # Atoms assigned to aromatic FGs (benzene, pyridine, etc.) get True,
            # which tells OpenBabel to use aromatic bond-order perception.
            aromatic_indicators = None
            use_aromaticity = False
            if hasattr(results, 'fg_types') and results.fg_types and mol_idx < len(results.fg_types):
                from ..data.functional_groups import FG_LIST
                AROMATIC_FG_NAMES = {
                    'benzene', 'naphthalene', 'pyrazole', 'imidazole', 'pyridine',
                    'pyrimidine', 'purine', 'quinoline', 'benzimidazole', 'indole',
                    'thiophene', 'thiazole', 'uracil',
                }
                AROMATIC_FG_INDICES = {
                    i for i, name in enumerate(FG_LIST) if name in AROMATIC_FG_NAMES
                }
                fg = results.fg_types[mol_idx]
                if fg is not None:
                    if torch.is_tensor(fg):
                        fg_np = fg.cpu().numpy()
                    else:
                        fg_np = np.array(fg)
                    if len(fg_np) == len(atomic_nums):
                        aromatic_indicators = [
                            int(idx) in AROMATIC_FG_INDICES for idx in fg_np
                        ]
                        use_aromaticity = any(aromatic_indicators)

            # Build aromatic group index lists for ring bond pre-building.
            mol_aromatic_groups = None
            if use_aromaticity and aromatic_indicators:
                mol_aromatic_groups = []
                i_grp = 0
                while i_grp < len(fg_np):
                    fg_val = int(fg_np[i_grp])
                    if fg_val in AROMATIC_FG_INDICES:
                        j_grp = i_grp + 1
                        while (j_grp < len(fg_np)
                               and int(fg_np[j_grp]) == fg_val):
                            j_grp += 1
                        grp = list(range(i_grp, j_grp))
                        if len(grp) >= 3:
                            mol_aromatic_groups.append(grp)
                        i_grp = j_grp
                    else:
                        i_grp += 1

            # Reconstruct molecule with bonds
            try:
                rd_mol = reconstruct_mol(
                    xyz=mol_positions.tolist(),
                    atomic_nums=atomic_nums,
                    aromatic=aromatic_indicators,
                    basic_mode=(not use_aromaticity),  # False = use aromatic indicators
                    aromatic_groups=mol_aromatic_groups,
                )

                if rd_mol is None:
                    print(f"   Molecule {mol_idx + 1}: Failed RDKit conversion")
                    continue

                # Sanitize the raw molecule
                try:
                    Chem.SanitizeMol(rd_mol)
                except:
                    pass  # Continue with unsanitized

                # Get raw SMILES before cleaning
                try:
                    raw_smiles = Chem.MolToSmiles(rd_mol)
                except Exception:
                    raw_smiles = ""

                # Clean fragments: keep only the largest connected component
                # This removes floating CH4, H2O, single-atom debris
                n_raw = rd_mol.GetNumAtoms()
                rd_mol_clean = clean_frags(rd_mol, threshold=3, filter_ring=False)
                if rd_mol_clean is None:
                    print(f"   Molecule {mol_idx + 1}: No fragment with ≥3 atoms")
                    continue

                # Re-sanitize the cleaned molecule
                try:
                    Chem.SanitizeMol(rd_mol_clean)
                except:
                    pass

                n_clean = rd_mol_clean.GetNumAtoms()
                if n_clean < n_raw:
                    print(f"   Molecule {mol_idx + 1}: Cleaned {n_raw} → {n_clean} atoms (removed {n_raw - n_clean} isolated)")

                # Use the cleaned molecule for everything downstream
                rd_mol = rd_mol_clean

                # Save 2D Image (publication-quality) of cleaned molecule
                try:
                    image_path = output_dir / f"molecule_{mol_idx + 1}.png"
                    _save_molecule_image(rd_mol, str(image_path))
                except Exception as e:
                    print(f"   Molecule {mol_idx + 1}: Failed to save image - {e}")

                # Compute properties on cleaned molecule
                try:
                    smiles = Chem.MolToSmiles(rd_mol)
                except Exception:
                    smiles = "INVALID"

                mw = 0.0
                logp = 0.0
                qed_score = 0.0
                sa_score = 0.0
                num_atoms = rd_mol.GetNumAtoms()
                connected = '.' not in smiles and smiles != "INVALID"

                if smiles != "INVALID":
                    # Build a clean mol from SMILES for reliable property computation
                    # The 3D reconstructed mol can have conformer artifacts that break QED/SA
                    prop_mol = Chem.MolFromSmiles(smiles)
                    if prop_mol is None:
                        prop_mol = rd_mol  # Fallback to reconstructed mol

                    try:
                        mw = Descriptors.MolWt(prop_mol)
                    except Exception:
                        pass

                    try:
                        logp = Descriptors.MolLogP(prop_mol)
                    except Exception:
                        pass

                    try:
                        qed_score = QED.qed(prop_mol)
                    except Exception as e:
                        print(f"   QED failed for molecule {mol_idx + 1}: {e}")

                    try:
                        from gemini_mol.utils.sascorer import compute_sa_score
                        sa_score = compute_sa_score(prop_mol)
                    except Exception:
                        pass

                # Save SDF of cleaned molecule
                sdf_path = output_dir / f"molecule_{mol_idx + 1}.sdf"
                writer = Chem.SDWriter(str(sdf_path))
                writer.write(rd_mol)
                writer.close()

                molecules.append({
                    'id': mol_idx + 1,
                    'smiles': smiles,
                    'raw_smiles': raw_smiles,
                    'num_atoms': num_atoms,
                    'num_atoms_raw': n_raw,
                    'connected': connected,
                    'molecular_weight': float(mw),
                    'logp': float(logp),
                    'qed': float(qed_score),
                    'sa': float(sa_score),
                    'sdf_path': str(sdf_path),
                    'mol': rd_mol
                })

                status = "connected" if connected else "fragmented"
                print(f"   {status} Molecule {mol_idx + 1}: {smiles} (MW={mw:.1f}, QED={qed_score:.2f})")

            except Exception as e:
                print(f"   Molecule {mol_idx + 1}: Reconstruction failed - {e}")
                
                # Save raw XYZ for debugging
                try:
                    fail_path = output_dir / f"failed_molecule_{mol_idx + 1}.xyz"
                    with open(fail_path, 'w') as f:
                        f.write(f"{len(atomic_nums)}\n")
                        f.write(f"Failed molecule {mol_idx + 1} - {e}\n")
                        for z, pos in zip(atomic_nums, mol_positions):
                            # Convert atomic num to symbol if possible, or use 'C'
                            # atomic_nums are ints here.
                            # Need map_atomic_number_to_atom_symbol
                            symbol = 'C' # Default
                            # We don't have the map imported here easily unless we import it.
                            # It's in gemini_mol/data/constants.py
                            # But let's just use "Atom_Z" or try to import map.
                            # Actually, reconstruct_mol uses atomic_nums.
                            f.write(f"{z} {pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}\n")
                    print(f"      Saved raw coordinates to {fail_path}")
                except Exception as save_err:
                    print(f"      Failed to save debug XYZ: {save_err}")
                
                continue

        except Exception as e:
            print(f"   Molecule {mol_idx + 1}: Processing failed - {e}")
            continue

    return molecules


def _postprocess_base_generator_molecules(results, output_dir) -> List[Dict[str, Any]]:
    """
    Post-process RDKit molecules from base_generator._reconstruct().

    Cleans fragments (preferring aromatic ones), computes properties,
    saves SDF/images, and returns molecule dicts in the format expected
    by the rest of the pipeline.
    """
    from rdkit.Chem import Descriptors, QED
    from rdkit import Chem as _Chem

    molecules = []
    for mol_idx, rd_mol in enumerate(results.molecules):
        try:
            if rd_mol is None:
                continue

            n_raw = rd_mol.GetNumAtoms()

            # Clean: prefer largest aromatic fragment, else largest overall
            mol_frags = _Chem.GetMolFrags(rd_mol, asMols=True, sanitizeFrags=False)
            if not mol_frags:
                continue
            arom_frags = [f for f in mol_frags
                         if any(a.GetIsAromatic() for a in f.GetAtoms())]
            if arom_frags:
                rd_mol = max(arom_frags, key=lambda m: m.GetNumAtoms())
            else:
                rd_mol = max(mol_frags, key=lambda m: m.GetNumAtoms())

            if rd_mol.GetNumAtoms() < 5:
                print(f"   Molecule {mol_idx + 1}: Too small ({rd_mol.GetNumAtoms()} atoms)")
                continue

            try:
                _Chem.SanitizeMol(rd_mol)
            except Exception:
                pass

            smiles = _Chem.MolToSmiles(rd_mol)
            n_clean = rd_mol.GetNumAtoms()
            if n_clean < n_raw:
                print(f"   Molecule {mol_idx + 1}: Cleaned {n_raw} → {n_clean} atoms")

            # Properties from canonical SMILES
            prop_mol = _Chem.MolFromSmiles(smiles) or rd_mol
            mw = Descriptors.MolWt(prop_mol)
            logp = Descriptors.MolLogP(prop_mol)
            qed_val = QED.qed(prop_mol)
            try:
                from gemini_mol.utils.sascorer import compute_sa_score
                sa_val = compute_sa_score(prop_mol)
            except Exception:
                sa_val = 0.0

            connected = '.' not in smiles

            # Save SDF
            sdf_path = output_dir / f"molecule_{mol_idx + 1}.sdf"
            writer = _Chem.SDWriter(str(sdf_path))
            writer.write(rd_mol)
            writer.close()

            # Save 2D image
            try:
                image_path = output_dir / f"molecule_{mol_idx + 1}.png"
                _save_molecule_image(rd_mol, str(image_path))
            except Exception:
                pass

            status = "connected" if connected else "fragmented"
            print(f"   {status} Molecule {mol_idx + 1}: {smiles} (MW={mw:.1f}, QED={qed_val:.2f})")

            molecules.append({
                'id': mol_idx + 1,
                'smiles': smiles,
                'num_atoms': n_clean,
                'num_atoms_raw': n_raw,
                'connected': connected,
                'molecular_weight': float(mw),
                'logp': float(logp),
                'qed': float(qed_val),
                'sa': float(sa_val),
                'sdf_path': str(sdf_path),
                'mol': rd_mol,
            })
        except Exception as e:
            print(f"   Molecule {mol_idx + 1}: Post-processing failed: {e}")

    return molecules


def dict_to_protein_target(protein_dict: Dict[str, Any], pdb_name: str = "protein") -> ProteinTarget:
    """
    Convert protein data dictionary to ProteinTarget object.

    Args:
        protein_dict: Dictionary from pdb_to_pocket_data()
        pdb_name: Name for the protein target

    Returns:
        ProteinTarget object
    """
    from ..data.constants import MAP_ATOM_TYPE_ONLY_TO_INDEX

    # Extract center - may be a list, tuple, or tensor
    center = protein_dict.get('center')
    if center is not None:
        if not isinstance(center, torch.Tensor):
            center = torch.tensor(center, dtype=torch.float32)
    else:
        # Use mean of positions if no center provided
        center = protein_dict['pos'].mean(dim=0)

    from torch_geometric.data import Data as PyGData

    target = ProteinTarget(
        name=pdb_name,
        features=protein_dict['x'],  # Protein atom features
        center=center,
        size=protein_dict.get('bbox_size', 15.0),
        pos=protein_dict.get('pos'),  # Protein atom positions (for surrogate models)
        atom_types=protein_dict.get('element'),  # Protein atomic numbers
    )

    # Build PyG Data object so diffusion sampler can include protein in the graph
    # Map atomic numbers → element indices (0-7) via MAP_ATOM_TYPE_ONLY_TO_INDEX
    # During training, pyg_converter._finalize_data() maps protein_element through this same map.
    # Previously this used protein_dict['x'] (AA type indices 0-20), which gave the model
    # garbage embeddings since protein_embedding was trained on element indices 0-7.
    if 'element' in protein_dict and 'pos' in protein_dict:
        element = protein_dict['element']  # atomic numbers [N]
        if not torch.is_tensor(element):
            element = torch.tensor(element, dtype=torch.long)
        prot_indices = torch.ones_like(element, dtype=torch.long) * MAP_ATOM_TYPE_ONLY_TO_INDEX[6]  # default: Carbon
        for atomic_num, idx in MAP_ATOM_TYPE_ONLY_TO_INDEX.items():
            prot_indices[element == atomic_num] = idx
        target.atoms = PyGData(
            x=prot_indices,             # Element type indices [N] (0-7), matching training
            pos=protein_dict['pos'],    # [N, 3]
        )

    return target


def load_config_with_includes(config_path: str) -> EasyDict:
    """
    Load YAML config with !include directive support.
    Recursively resolves !include directives in config files.
    """
    def include_constructor(loader, node):
        """Handle !include directive."""
        include_path = loader.construct_scalar(node)
        # Resolve relative to the config file directory
        config_dir = Path(config_path).parent
        include_file = config_dir / include_path

        with open(include_file, 'r') as f:
            return yaml.safe_load(f)

    # Register custom constructor for SafeLoader
    # Note: We need to register it on the Loader class, but be careful not to conflict
    # if it's already registered. 
    try:
        yaml.add_constructor('!include', include_constructor, Loader=yaml.SafeLoader)
    except Exception:
        # Might be already registered
        pass

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return EasyDict(config)


def main():
    """Main generation function."""
    parser = argparse.ArgumentParser(description="Generate molecules with GEMINI-Mol")
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    parser.add_argument("--output-dir", type=str, default="generated_molecules", help="Output directory")
    parser.add_argument("--num-molecules", type=int, default=100, help="Number of molecules to generate")
    parser.add_argument("--generation-batch-size", type=int, default=10,
                        help="Molecules per diffusion batch (lower = less VRAM, default: 10)")
    parser.add_argument("--multi-target", action="store_true", help="Enable multi-target generation")
    parser.add_argument("--target-proteins", type=str, nargs="+", help="Target protein PDB files")

    # Protein pocket arguments
    parser.add_argument("--center", type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        help="Binding site center coordinates (X Y Z)")
    parser.add_argument("--bbox-size", type=float, default=15.0,
                        help="Binding pocket size in Angstroms (default: 15.0)")
    # Secondary target pocket (for --multi-target)
    parser.add_argument("--center2", type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        help="Secondary target binding site center (X Y Z)")
    parser.add_argument("--bbox-size2", type=float, default=None,
                        help="Secondary target pocket size (default: same as --bbox-size)")

    # Surrogate model arguments
    parser.add_argument("--use-surrogate-models", action="store_true",
                        help="Enable multi-objective optimization with surrogate models")
    parser.add_argument("--chemprop-qed", type=str, help="Path to Chemprop QED model (.pt)")
    parser.add_argument("--chemprop-sa", type=str, help="Path to Chemprop SA model (.pt)")
    parser.add_argument("--gnina-model", type=str, default='crossdock_default2018',
                        help="Gnina model name (e.g., 'crossdock_default2018', 'dense') or path to custom model")
    parser.add_argument("--objective-weights", type=str,
                        help="Objective weights as JSON: '{\"binding\":0.4,\"qed\":0.3,\"sa\":0.2,\"admet\":0.1}'")
    parser.add_argument("--no-uncertainty-rejection", action="store_true",
                        help="Disable uncertainty rejection sampling (ablation A4).")
    parser.add_argument("--target-selectivity-ratio", type=float, default=10.0,
                        help="Selectivity ratio R for dual-target generation (used with --multi-target). "
                             "1.0 = balanced, >1 = primary target preferred. Default 10.0.")

    args = parser.parse_args()
    print("DEBUG: Parsed args", flush=True)

    # Validate inputs
    if not ValidationUtils.validate_file_exists(args.model_path, "model checkpoint"):
        return

    if not ValidationUtils.validate_file_exists(args.config, "config file"):
        return

    # Load configuration
    try:
        config = load_config_with_includes(args.config)
    except Exception as e:
        print(f"Failed to load config: {e}")
        return


    # Create output directory
    output_dir = FileUtils.create_output_directories(args.output_dir)

    # Model creation handled later via TrainingPipeline factory

    # Initialize surrogate models if requested
    surrogate_ensemble = None
    objective_weights = None

    if args.use_surrogate_models:
        try:
            from ..models.surrogates.ensemble import SurrogateModelEnsemble
            import json

            print("Initializing surrogate models...", flush=True)

            # Auto-detect model paths if not provided
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            models_dir = Path(__file__).parent.parent.parent / "models"

            # Use provided paths or None (ChempropSurrogate will auto-detect)
            chemprop_qed = args.chemprop_qed
            chemprop_sa = args.chemprop_sa
            gnina_model = args.gnina_model

            surrogate_ensemble = SurrogateModelEnsemble(
                chemprop_qed_path=chemprop_qed,
                chemprop_sa_path=chemprop_sa,
                gnina_model_name=gnina_model,
                device=str(device),
                enable_gradients=True,
                # Todo: Fix Vina integration later
                # use_vina_validation = True,
                # vina_receptor_path=args.vina_receptor if hasattr(args, 'vina_receptor') else None,
                # vina_center=args.center if hasattr(args, 'center') else None,
                # vina_box_size=[args.bbox_size] * 3 if hasattr(args, 'bbox_size') else None,
                load_admet=True,
                admet_endpoints=None,
                admet_aggregation='weighted',
            )

            # Parse objective weights
            if args.objective_weights:
                objective_weights = json.loads(args.objective_weights)
            else:
                objective_weights = {'binding': 0.25, 'qed': 0.25, 'sa': 0.25, 'admet': 0.25}

            print(f"Surrogate models initialized:")
            print(f"   - Chemprop QED: {'loaded' if surrogate_ensemble.chemprop.qed_models else 'unavailable'}")
            print(f"   - Chemprop SA: {'loaded' if surrogate_ensemble.chemprop.sa_models else 'unavailable'}")
            gnina_mode = (
                'loaded (in-process)' if surrogate_ensemble.gnina else
                'loaded (subprocess)' if surrogate_ensemble.gnina_subprocess else 'unavailable'
            )
            print(f"   - Gnina (binding): {gnina_mode}")
            print(f"   Objective weights: {objective_weights}")

        except Exception as e:
            import traceback
            print(f"Failed to load surrogate models: {e}")
            print(f"   Traceback: {traceback.format_exc()}")
            print("   Continuing with standard generation...")
            surrogate_ensemble = None

    # Initialize GEMINIMolGenerator
    print("Initializing GEMINI-Mol Generator...", flush=True)

    try:
        # Build components using TrainingPipeline factory
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        components = TrainingPipeline._build_components(config, device, inference_mode=True)
        
        model = components['model']
        diffusion_denoiser = components['diffusion_denoiser']
        diffusion_scheduler = components['diffusion_scheduler']
        
        # Load weights (now safe)
        checkpoint = torch.load(args.model_path, map_location=device)
        print(f"DEBUG: Checkpoint keys: {list(checkpoint.keys())}")
        denoiser_found = False
        if 'diffusion_denoiser_state_dict' in checkpoint:
             print("DEBUG: diffusion_denoiser_state_dict FOUND")
             denoiser_found = True
        elif 'denoiser_state_dict' in checkpoint:
             print("DEBUG: denoiser_state_dict FOUND")
             denoiser_found = True
        elif 'denoiser_state' in checkpoint:
             print("DEBUG: denoiser_state FOUND")
             denoiser_found = True
        
        if not denoiser_found:
             print("DEBUG: NO DENOISER STATE FOUND! Will use random initialization.")
             denoiser_keys = [k for k in checkpoint.keys() if 'denoiser' in k]
             print(f"DEBUG: Keys containing 'denoiser': {denoiser_keys}")
        
        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        elif 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'], strict=False)
        else:
            # Maybe it's the state dict itself
            model.load_state_dict(checkpoint, strict=False)
            
        # Try to load denoiser if present
        if 'diffusion_denoiser_state_dict' in checkpoint:
            diffusion_denoiser.load_state_dict(checkpoint['diffusion_denoiser_state_dict'], strict=False)
        elif 'denoiser_state_dict' in checkpoint:
            diffusion_denoiser.load_state_dict(checkpoint['denoiser_state_dict'], strict=False)
        elif 'denoiser_state' in checkpoint:
             diffusion_denoiser.load_state_dict(checkpoint['denoiser_state'], strict=False)
             
        # Initialize other required components
        # Infer objective_embedding_dim from config or use default (256)
        # This must match what DiffusionDenoiser was trained with
        objective_embedding_dim = config.get('objective_embedding_dim', 256)
        if hasattr(config, 'diffusion') and hasattr(config.diffusion, 'objective_embedding_dim'):
            objective_embedding_dim = config.diffusion.objective_embedding_dim
        
        objective_embedding = ObjectiveEmbedding(
            embedding_dim=objective_embedding_dim
        ).to(device)
        
        uncertainty_calibrator = UncertaintyCalibrator(
            num_timesteps=config.diffusion.num_timesteps
        )

        generator = GEMINIMolGenerator(
            model=model,
            diffusion_denoiser=diffusion_denoiser,
            diffusion_scheduler=diffusion_scheduler,
            objective_embedding=objective_embedding,
            uncertainty_calibrator=uncertainty_calibrator,
            device=device,
            config=None # Will use defaults or override later
        )
        print("Generator initialized")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Failed to initialize generator: {e}")
        return

    # Configure surrogate models if provided
    if args.use_surrogate_models and surrogate_ensemble:
        generator.surrogates = surrogate_ensemble
        generator.multi_obj.surrogates = surrogate_ensemble
        print("Surrogate models configured in generator")

    if args.multi_target:
        # Multi-target generation using paper's approach
        if not args.target_proteins or len(args.target_proteins) < 2:
            print("Multi-target generation requires at least 2 protein PDB files")
            return

        print(f"Multi-target generation: {len(args.target_proteins)} targets")

        # Primary target pocket parameters
        center1 = tuple(args.center) if args.center else None
        bbox_size1 = args.bbox_size

        # Secondary target pocket parameters (fall back to primary if not specified)
        center2 = tuple(args.center2) if args.center2 else None
        bbox_size2 = args.bbox_size2 if args.bbox_size2 is not None else bbox_size1

        # Load primary target
        primary_pdb = args.target_proteins[0]
        print(f"   Primary target: {primary_pdb}")
        if center1:
            print(f"   Binding site center: ({center1[0]:.2f}, {center1[1]:.2f}, {center1[2]:.2f})")
        print(f"   Pocket size: {bbox_size1:.1f} Å", flush=True)

        primary_dict = pdb_to_pocket_data(
            primary_pdb,
            center=center1,
            bbox_size=bbox_size1
        )
        primary_target = dict_to_protein_target(primary_dict, Path(primary_pdb).stem)

        # Load secondary target
        secondary_pdb = args.target_proteins[1]
        print(f"   Secondary target: {secondary_pdb}")
        if center2:
            print(f"   Binding site center: ({center2[0]:.2f}, {center2[1]:.2f}, {center2[2]:.2f})")
        print(f"   Pocket size: {bbox_size2:.1f} Å", flush=True)

        secondary_dict = pdb_to_pocket_data(
            secondary_pdb,
            center=center2,
            bbox_size=bbox_size2
        )
        secondary_target = dict_to_protein_target(secondary_dict, Path(secondary_pdb).stem)

        # Configure dual-target generation
        if args.use_surrogate_models and objective_weights is not None:
            from ..core.multi_objective import ObjectiveWeights as OW
            gen_config = GenerationConfig.default_unified(
                weights=OW(
                    binding=objective_weights.get('binding', 0.25),
                    qed=objective_weights.get('qed', 0.25),
                    sa=objective_weights.get('sa', 0.25),
                    admet=objective_weights.get('admet', 0.25),
                ),
                selectivity_ratio=args.target_selectivity_ratio,
            )
        else:
            gen_config = GenerationConfig.default_dual_target(selectivity_ratio=args.target_selectivity_ratio)
        gen_config.num_molecules = args.num_molecules
        gen_config.generation_batch_size = args.generation_batch_size
        if args.no_uncertainty_rejection:
            gen_config.use_uncertainty_rejection = False

        results = generator.generate(
            primary_target=primary_target,
            secondary_target=secondary_target,
            config=gen_config
        )

    else:
        # Single-target generation
        if args.use_surrogate_models and objective_weights is not None:
            # Multi-objective optimization
            print("Multi-objective generation mode")
            from ..core.multi_objective import ObjectiveWeights

            weights = ObjectiveWeights(
                binding=objective_weights.get('binding', 0.25),
                qed=objective_weights.get('qed', 0.25),
                sa=objective_weights.get('sa', 0.25),
                admet=objective_weights.get('admet', 0.25)
            )

            gen_config = GenerationConfig.default_multi_objective()
            gen_config.objective_weights = weights
        else:
            # Single-objective (binding affinity only)
            print("Single-objective generation mode")
            gen_config = GenerationConfig.default_binding_only()

        gen_config.num_molecules = args.num_molecules
        gen_config.generation_batch_size = args.generation_batch_size
        if args.no_uncertainty_rejection:
            gen_config.use_uncertainty_rejection = False

        # Load protein target if provided
        protein_batch = None
        if args.target_proteins and len(args.target_proteins) > 0:
            center = tuple(args.center) if args.center else None
            bbox_size = args.bbox_size

            print(f"   Loading protein: {args.target_proteins[0]}")
            if center:
                print(f"   Binding site center: ({center[0]:.2f}, {center[1]:.2f}, {center[2]:.2f})")
            print(f"   Pocket size: {bbox_size:.1f} Å")

            protein_dict = pdb_to_pocket_data(
                args.target_proteins[0],
                center=center,
                bbox_size=bbox_size
            )
            protein_batch = dict_to_protein_target(protein_dict, Path(args.target_proteins[0]).stem)

        # Calibrate gradient scales when surrogates are in use
        # This prevents binding gradients (magnitude ~100) from crushing diffusion noise (magnitude ~1)
        if args.use_surrogate_models and protein_batch is not None:
            print("Calibrating surrogate gradient scales...", flush=True)
            try:
                # Create dummy batch of random atoms in pocket
                dummy_pos = torch.randn(20, 3, device=device) + protein_batch.center.unsqueeze(0)
                dummy_data = Data(
                    pos=dummy_pos, 
                    # random atomic numbers (C, N, O)
                    x=torch.tensor([6, 7, 8]*7, device=device)[:20],
                    protein_pos=protein_batch.pos,
                    protein_atom_types=protein_batch.atom_types
                )
                dummy_batch = Batch.from_data_list([dummy_data])
                
                # Calibrate
                generator.calibrate_gradient_scales(dummy_batch, gen_config.objective_weights)
            except Exception as e:
                print(f"Gradient calibration failed: {e}")
                print("   Continuing with default scale=1.0 (WARNING: might cause collapse)")
        
        print("DEBUG: Starting generation...", flush=True)
        results = generator.generate(
            primary_target=protein_batch,
            config=gen_config
        )

    # Use molecules already reconstructed by base_generator._reconstruct()
    # (with ring geometry restoration and protected ring bonds).
    # Only fall back to re-reconstruction if base_generator didn't produce any.
    if hasattr(results, 'molecules') and results.molecules and any(m is not None for m in results.molecules):
        print("\nUsing ring-aware reconstructed molecules...")
        molecules = _postprocess_base_generator_molecules(results, output_dir)
    else:
        print("\nReconstructing molecules from coordinates...")
        molecules = reconstruct_molecules(results, output_dir)

    results.molecules = molecules

    # Convert to dict for saving (handle non-serializable types)
    from dataclasses import asdict
    
    def result_converter(obj):
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if hasattr(obj, 'dtype'): # Numpy scalars
             return obj.item()
        if isinstance(obj, Chem.Mol):
             return None # Skip Mol objects in JSON
        return str(obj)

    results_dict = asdict(results)

    # Save uncertainty data recorded during diffusion (for publication figures)
    try:
        if hasattr(generator, 'uncertainty') and hasattr(generator.uncertainty, 'generation_data'):
            gen_unc = generator.uncertainty.generation_data
            if gen_unc and len(gen_unc.get('epistemic', [])) > 0:
                # Register molecular properties for effectiveness curves (Fig 4C)
                if molecules:
                    mol_props = []
                    for mol_data in molecules:
                        mol_props.append({
                            'qed': mol_data.get('qed', 0.0),
                            'sa': mol_data.get('sa', 5.0),
                        })
                    generator.uncertainty.register_molecule_properties(mol_props)

                results_dict['uncertainty_data'] = gen_unc
                n_mols = len(gen_unc['epistemic'])
                n_evo = len(gen_unc.get('evolution_data', {}).get('timesteps', []))
                print(f"   Saved uncertainty data ({n_mols} molecules, {n_evo} evolution steps)")
    except Exception as e:
        print(f"   Note: Could not save uncertainty data: {e}")

    # Score molecules with surrogate models (Chemprop QED/SA/ADMET)
    if surrogate_ensemble is not None and molecules:
        try:
            # Collect all valid SMILES for batch scoring
            valid_smiles = []
            valid_indices = []
            for i, mol_data in enumerate(molecules):
                smi = mol_data.get('smiles', '')
                if smi and smi != 'INVALID':
                    valid_smiles.append(smi)
                    valid_indices.append(i)

            if valid_smiles:
                print(f"   Scoring {len(valid_smiles)} molecules with surrogates...")

                # Batch QED prediction
                try:
                    qed_pred = surrogate_ensemble.chemprop.predict_qed(valid_smiles)
                    for j, idx in enumerate(valid_indices):
                        molecules[idx]['qed_surrogate'] = float(qed_pred['mean'][j].cpu().item())
                    print(f"   Chemprop QED scored")
                except Exception as e:
                    print(f"   Chemprop QED failed: {e}")

                # Batch SA prediction
                try:
                    sa_pred = surrogate_ensemble.chemprop.predict_sa(valid_smiles)
                    for j, idx in enumerate(valid_indices):
                        molecules[idx]['sa_surrogate'] = float(sa_pred['mean'][j].cpu().item())
                    print(f"   Chemprop SA scored")
                except Exception as e:
                    print(f"   Chemprop SA failed: {e}")

                # Batch ADMET predictions (all 22 endpoints)
                try:
                    if surrogate_ensemble.chemprop.num_admet_endpoints > 0:
                        admet = surrogate_ensemble.chemprop.predict_admet_batch(valid_smiles)
                        for j, idx in enumerate(valid_indices):
                            mol_admet = {}
                            for ep, pred in admet.items():
                                mol_admet[ep] = float(pred['mean'][j].cpu().item())
                            molecules[idx]['admet'] = mol_admet
                        print(f"   ADMET scored ({len(admet)} endpoints)")
                except Exception as e:
                    print(f"   ADMET scoring failed: {e}")

                # Gnina CNN scoring (subprocess fallback if in-process unavailable)
                gnina_scorer = surrogate_ensemble.gnina_subprocess or (
                    surrogate_ensemble.gnina if surrogate_ensemble.gnina else None
                )
                if gnina_scorer is not None and hasattr(args, 'target_proteins') and args.target_proteins:
                    try:
                        protein_pdb = args.target_proteins[0]
                        center = list(args.center) if args.center else None
                        bbox = args.bbox_size if hasattr(args, 'bbox_size') and args.bbox_size else 23.5

                        if hasattr(gnina_scorer, 'score_smiles'):
                            # Subprocess scorer
                            for j, idx in enumerate(valid_indices):
                                result = gnina_scorer.score_smiles(
                                    valid_smiles[j], protein_pdb, center=center, box_size=bbox
                                )
                                if 'error' not in result:
                                    molecules[idx]['gnina_cnn_score'] = result.get('cnn_score')
                                    molecules[idx]['gnina_cnn_affinity'] = result.get('cnn_affinity')
                            scored = sum(1 for m in molecules if 'gnina_cnn_score' in m)
                            print(f"   Gnina CNN scored ({scored}/{len(valid_smiles)} molecules)")
                        else:
                            print(f"   Gnina available (in-process, used for guidance)")
                    except Exception as e:
                        print(f"   Gnina scoring failed: {e}")

            # Also store as flat list for backward compat
            surrogate_scores = []
            for mol_data in molecules:
                scores = {}
                if 'qed_surrogate' in mol_data:
                    scores['qed_predicted'] = mol_data['qed_surrogate']
                if 'sa_surrogate' in mol_data:
                    scores['sa_predicted'] = mol_data['sa_surrogate']
                if 'admet' in mol_data:
                    scores['admet'] = mol_data['admet']
                if 'gnina_cnn_score' in mol_data:
                    scores['gnina_cnn_score'] = mol_data['gnina_cnn_score']
                    scores['gnina_cnn_affinity'] = mol_data.get('gnina_cnn_affinity')
                surrogate_scores.append(scores)
            results_dict['surrogate_scores'] = surrogate_scores

            print(f"   Saved surrogate scores for {len(valid_smiles)} molecules")
        except Exception as e:
            import traceback
            print(f"   Surrogate scoring failed: {e}")
            traceback.print_exc()

    # Save results
    FileUtils.save_json_data(results_dict, output_dir / "generation_results.json", default_converter=result_converter)
    
    # Save combined SDF
    combined_sdf_path = output_dir / "generated_molecules.sdf"
    valid_count = 0
    with Chem.SDWriter(str(combined_sdf_path)) as w:
        for mol_data in molecules:
             if 'mol' in mol_data and mol_data['mol']:
                 w.write(mol_data['mol'])
                 valid_count += 1
    
    print(f"\nGenerated {valid_count} valid molecules")
    print(f"Combined SDF saved to: {combined_sdf_path}")
    print(f"Results saved to: {output_dir}")

    # Print summary
    if molecules:
        print("\nGeneration Summary:")
        for mol in molecules:
            print(f"   Molecule {mol['id']}: {mol['smiles']}")
            line = f"      MW={mol['molecular_weight']:.1f}, LogP={mol['logp']:.2f}, QED={mol['qed']:.2f}, SA={mol.get('sa', 0.0):.2f}"
            if 'qed_surrogate' in mol:
                line += f", QED(surr)={mol['qed_surrogate']:.2f}"
            if 'sa_surrogate' in mol:
                line += f", SA(surr)={mol['sa_surrogate']:.2f}"
            print(line)
            if 'gnina_cnn_score' in mol:
                print(f"      Gnina: CNN_score={mol['gnina_cnn_score']:.3f}, CNN_affinity={mol.get('gnina_cnn_affinity', 0):.2f} kcal/mol")
            if 'admet' in mol:
                # Show key ADMET properties
                admet = mol['admet']
                key_props = ['bbb_martins', 'hia_hou', 'bioavailability_ma', 'ames', 'herg', 'dili', 'ld50_zhu']
                admet_str = ", ".join(f"{k}={admet[k]:.2f}" for k in key_props if k in admet)
                if admet_str:
                    print(f"      ADMET: {admet_str}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Failed to initialize generator: {e}")
        exit(1)
