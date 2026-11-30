#!/usr/bin/env python
"""
Gnina scoring worker — runs in a subprocess to isolate molgrid imports.

molgrid's Boost.Python bindings poison RDKit's vector<float> type converters,
breaking QED.qed(), RingInfo.AtomRings(), and SA score calculations in the
parent process. This worker keeps molgrid in a separate Python interpreter.

Protocol: JSON messages over stdin/stdout, one per line.
  Init:    Worker prints {"status": "ready"} or {"status": "error", "error": "..."}
  Request: Parent writes {"action": "score_smiles", "smiles": "...", ...}
  Response: Worker prints {"cnn_score": ..., "cnn_affinity": ..., ...}
  Quit:    Parent writes {"action": "quit"}, worker exits.
"""

import json
import sys
import os
import tempfile
import traceback
import logging

logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
logger = logging.getLogger("gnina_worker")


def init_gnina():
    """Load the gnina model. Returns (model, is_ensemble) or raises."""
    model_name = os.environ.get('GNINA_MODEL', 'crossdock_default2018')
    device = os.environ.get('GNINA_DEVICE', 'cpu')

    # These imports happen ONLY in this subprocess
    import molgrid  # noqa: F401
    from gninatorch.gnina import setup_gnina_model
    import torch

    model, is_ensemble = setup_gnina_model(model_name)
    model = model.to(device)
    model.eval()

    return model, is_ensemble, device, model_name


def score_from_files(model, receptor_path, ligand_path, center, box_size, device):
    """Score a protein-ligand pair from file paths using molgrid ExampleProvider."""
    import molgrid
    import torch

    # Create a temporary .types manifest
    with tempfile.NamedTemporaryFile(mode='w', suffix='.types', delete=False) as f:
        f.write(f"0 {receptor_path} {ligand_path}\n")
        manifest_path = f.name

    try:
        settings = molgrid.ExampleProviderSettings(data_root="")
        ep = molgrid.ExampleProvider(
            settings,
            molgrid.defaultGninaReceptorTyper,
            molgrid.defaultGninaLigandTyper,
        )
        ep.populate(manifest_path)

        batch = ep.next_batch(1)
        # Always use dimension=23.5 — the gnina CNN models have a fixed architecture
        # that expects this exact grid size. Using a different dimension produces
        # grids with wrong spatial dimensions that can't be fed to the model.
        gmaker = molgrid.GridMaker(resolution=0.5, dimension=23.5)
        n_channels = ep.num_types()
        dims = gmaker.grid_dimensions(n_channels)

        grid = torch.zeros((1, *dims), dtype=torch.float32, device=device)
        gmaker.forward(batch, grid)

        with torch.no_grad():
            output = model(grid)

        # output is (pose_log, affinity) or (pose_log, affinity, variance)
        # Each may be [batch] or [batch, n_classes]. Take first element for single sample.
        def _scalar(t):
            t = t.squeeze()
            if t.dim() > 0:
                return float(t[0].item())
            return float(t.item())

        if len(output) == 3:
            pose_log, affinity, variance = output
            return {
                'cnn_score': float(torch.sigmoid(torch.tensor(_scalar(pose_log))).item()),
                'cnn_affinity': _scalar(affinity),
                'variance': _scalar(variance),
            }
        else:
            pose_log, affinity = output
            return {
                'cnn_score': float(torch.sigmoid(torch.tensor(_scalar(pose_log))).item()),
                'cnn_affinity': _scalar(affinity),
            }

    finally:
        if os.path.exists(manifest_path):
            os.remove(manifest_path)


def smiles_to_sdf(smiles, output_path):
    """Convert SMILES to 3D SDF file using RDKit (safe in this subprocess)."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    mol = Chem.AddHs(mol)
    result = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    if result != 0:
        # Retry with random coords
        result = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3(), useRandomCoords=True)
        if result != 0:
            raise ValueError(f"Could not generate 3D coords for: {smiles}")

    AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    mol = Chem.RemoveHs(mol)

    writer = Chem.SDWriter(output_path)
    writer.write(mol)
    writer.close()
    return output_path


def handle_score_smiles(model, request, device):
    """Handle score_smiles action: SMILES -> 3D -> score."""
    smiles = request['smiles']
    protein_pdb = request['protein_pdb']
    center = request.get('center')
    box_size = request.get('box_size', 23.5)

    # Generate 3D coords
    with tempfile.NamedTemporaryFile(suffix='.sdf', delete=False) as f:
        sdf_path = f.name

    try:
        smiles_to_sdf(smiles, sdf_path)
        result = score_from_files(model, protein_pdb, sdf_path, center, box_size, device)
        result['smiles'] = smiles
        return result
    finally:
        if os.path.exists(sdf_path):
            os.remove(sdf_path)


def handle_score_sdf(model, request, device):
    """Handle score_sdf action: SDF file -> score."""
    sdf_path = request['sdf_path']
    protein_pdb = request['protein_pdb']
    center = request.get('center')
    box_size = request.get('box_size', 23.5)

    return score_from_files(model, protein_pdb, sdf_path, center, box_size, device)


def main():
    """Main worker loop: init model, then process JSON requests."""
    try:
        model, is_ensemble, device, model_name = init_gnina()
        response = {
            'status': 'ready',
            'model': model_name,
            'device': device,
            'ensemble': is_ensemble,
        }
    except Exception as e:
        response = {
            'status': 'error',
            'error': str(e),
            'traceback': traceback.format_exc(),
        }
        sys.stdout.write(json.dumps(response) + '\n')
        sys.stdout.flush()
        sys.exit(1)

    # Send ready signal
    sys.stdout.write(json.dumps(response) + '\n')
    sys.stdout.flush()

    # Process requests
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
        except json.JSONDecodeError as e:
            sys.stdout.write(json.dumps({'error': f'Invalid JSON: {e}'}) + '\n')
            sys.stdout.flush()
            continue

        action = request.get('action', '')

        if action == 'quit':
            break

        try:
            if action == 'score_smiles':
                result = handle_score_smiles(model, request, device)
            elif action == 'score_sdf':
                result = handle_score_sdf(model, request, device)
            else:
                result = {'error': f'Unknown action: {action}'}
        except Exception as e:
            result = {'error': str(e), 'traceback': traceback.format_exc()}

        sys.stdout.write(json.dumps(result) + '\n')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
