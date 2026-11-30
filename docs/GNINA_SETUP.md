# Gnina Integration Setup

## Overview

GEMINI-Mol now integrates **Gnina 1.3** (PyTorch version) for binding affinity prediction during molecule generation. Gnina combines AutoDock Vina sampling with deep CNN scoring functions.

## Installation Status

**Completed:**
- `molgrid` (v0.5.5) - Grid-based molecular representation
- `gninatorch` (v0.0.2) - PyTorch implementation of Gnina scoring
- Pre-trained models copied to: the gninatorch package's `weights/` directory inside your environment's site-packages
- Added to `pyproject.toml` dependencies

## Available Models

### Pre-trained Models (Included)

| Model Name | Description | Size | Use Case |
|-----------|-------------|------|----------|
| `crossdock_default2018` | CrossDocked2020 trained | 0.39M params | **Recommended for general use** |
| `dense` | Dense architecture | 0.70M params | More expressive, slower |
| `default2017` | Original Gnina model | 0.39M params | Legacy support |

### Ensemble Models (Add `_ensemble` suffix)

Example: `crossdock_default2018_ensemble` loads 4 models and returns variance for uncertainty quantification.

## Usage

### 1. Quick Test (Verify Installation)

```python
from gninatorch.gnina import setup_gnina_model

model, is_ensemble = setup_gnina_model('crossdock_default2018')
print(f"Gnina loaded: {type(model).__name__}")
```

### 2. Use with GEMINI-Mol Generation

#### Option A: QED + SA (No Binding Affinity)

```bash
python -m gemini_mol.cli.generate \
  --model-path outputs/train-3/best_model.pth \
  --config configs/gen_standard.yaml \
  --num-molecules 10 \
  --output-dir test_gen/qed_sa \
  --target-proteins examples/3TOP.pdb \
  --center 1.356 -14.241 0.979 \
  --bbox-size 22.034 \
  --use-surrogate-models
```

**Expected output:**
```
Surrogate models initialized:
   - Chemprop QED: 
   - Chemprop SA: 
   - Gnina (binding): 
   - ADMET-AI: 
```

#### Option B: QED + SA + Gnina (Full Stack)

```bash
python -m gemini_mol.cli.generate \
  --model-path outputs/train-3/best_model.pth \
  --config configs/gen_standard.yaml \
  --num-molecules 10 \
  --output-dir test_gen/full_stack \
  --target-proteins examples/3TOP.pdb \
  --center 1.356 -14.241 0.979 \
  --bbox-size 22.034 \
  --use-surrogate-models \
  --gnina-model crossdock_default2018
```

**Expected output:**
```
Surrogate models initialized:
   - Chemprop QED: 
   - Chemprop SA: 
   - Gnina (binding): 
   - ADMET-AI: 
Gnina model loaded: crossdock_default2018 (ensemble: False, device: cuda)
```

### 3. Programmatic Usage

```python
from gemini_mol.models.surrogates import GninaSurrogate
import torch

# Initialize
gnina = GninaSurrogate(
    model_name='crossdock_default2018',
    device='cuda',
    enable_gradients=True,  # For differentiable guidance
    use_ensemble=False
)

# Predict affinity from pre-computed grid
grid = torch.randn(1, 28, 48, 48, 48).cuda()  # [batch, channels, H, W, D]
affinity, variance = gnina.predict_affinity_from_grid(grid)

print(f"Predicted affinity: {affinity.item():.2f} kcal/mol")
```

## Current Limitations

### Coordinate-to-Grid Conversion Not Implemented

The current implementation provides the **interface** for Gnina integration but does not yet convert raw 3D coordinates to the grid format required by Gnina models.

**Why?**
- Gnina requires 3D voxelized grids (28 channels: 14 protein + 14 ligand atom types)
- Conversion requires `molgrid.CoordinateSet` and `molgrid.GridMaker`
- This is a non-trivial preprocessing step best done offline for performance

**Workarounds:**

1. **Post-generation validation** (Recommended for now):
   ```bash
   # Use AutoDock Vina CLI for binding affinity validation
   vina --receptor protein.pdbqt \
        --ligand generated_mol.sdf \
        --center_x 1.356 --center_y -14.241 --center_z 0.979 \
        --size_x 22 --size_y 22 --size_z 22 \
        --score_only
   ```

2. **Future: Pre-compute grids offline**:
   - Generate grids using `molgrid` before generation
   - Load pre-computed grids during inference
   - See: https://gnina.github.io/libmolgrid/

3. **Real-time guidance** (Future work):
   - Implement `molgrid` conversion in `GninaSurrogate.predict_affinity()`
   - This will enable true classifier-free guidance with binding affinity

## Implementation Status

| Feature | Status | Priority |
|---------|--------|----------|
| Gnina model loading | Done | - |
| Pre-trained weights | Done | - |
| Grid-based prediction | Done | - |
| Coordinate-to-grid conversion | ⏳ TODO | High |
| Real-time guidance | ⏳ TODO | Medium |
| Ensemble uncertainty | Done | - |

## References

### Papers
- **GNINA 1.3**: McNutt et al., "GNINA 1.3: the next increment in molecular docking with deep learning", *J. Cheminformatics* 17:28 (2025)
- **Original CNN scoring**: Ragoza et al., "Protein-Ligand Scoring with Convolutional Neural Networks", *J. Chem. Inf. Model.* 57(4):942-957 (2017)
- **libmolgrid**: Sunseri & Koes, "libmolgrid: Graphics Processing Unit Accelerated Molecular Gridding for Deep Learning Applications", *J. Chem. Inf. Model.* 60(3):1079-1084 (2020)

### Code & Documentation
- **gnina-torch**: https://github.com/RMeli/gnina-torch
- **GNINA**: https://github.com/gnina/gnina
- **libmolgrid docs**: https://gnina.github.io/libmolgrid/

## Next Steps

1. Verify SA training completes (DONE)
2. Install Gnina dependencies (DONE)
3. Update surrogate ensemble (DONE)
4. ⏳ Test QED+SA generation
5. ⏳ Implement molgrid conversion for real-time Gnina scoring
6. ⏳ Benchmark Gnina vs Vina post-validation
7. ⏳ Document performance and accuracy tradeoffs

## Support

For issues with:
- **Gnina models**: https://github.com/RMeli/gnina-torch/issues
- **GEMINI-Mol integration**: File issue at gemini-mol repo
- **molgrid conversion**: See libmolgrid examples at https://github.com/gnina/libmolgrid
