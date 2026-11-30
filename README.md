# GEMINI-Mol

<p align="center">
  <img src="assets/gemimi-hero-github.jpg" alt="GEMINI-Mol" width="100%"/>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.9+-blue.svg" alt="Python 3.9+"/></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.0+-red.svg" alt="PyTorch"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"/></a>
</p>

**De novo** structure-based drug design powered by SE3-equivariant transformers and diffusion models. Generate novel 3D molecules from protein binding pockets with uncertainty quantification and multi-objective optimization.

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/mikelangelo1/GEMINI-mol.git
cd GEMINI-mol

# Create environment
conda env create -f environment.yml
conda activate gemini-mol

# Install package
pip install -e .
```

### Smoke test

Fetch the dataset first (see [Data](#data)), then take a small slice of it and
run the training pipeline end to end:

```bash
# Carve a 100-complex subset out of data/ into data_sample/
python create_sample_data.py --sample-size 100

# Train on it (~20 min on an RTX 4090)
python -m gemini_mol.cli.train \
    --config configs/train-quick-test-cli.yaml \
    --output-dir outputs/sample_training

# Generate from the resulting checkpoint
python -m gemini_mol.cli.generate \
    --model-path outputs/sample_training/best_model.pth \
    --num-molecules 100
```

Point `dataset.raw_path` in the config at `data_sample` to use the subset.

## Data

### Pre-processed Dataset (Recommended)

The easiest way to get started is to use our pre-processed LMDB dataset:

**CrossDocked v1.1** (166,500 protein-ligand pairs, 3.8GB)
- Pre-processed LMDB: [`crossdocked_v1.1_processed.lmdb`](https://drive.google.com/drive/folders/1j21cc7-97TedKh_El5E34yI8o5ckI7eK?usp=share_link)
- Train/val/test split: [`crossdocked_v1.1_split.pt`](https://drive.google.com/drive/folders/1j21cc7-97TedKh_El5E34yI8o5ckI7eK?usp=share_link)

```bash
# Download and organize
mkdir -p data
cd data

# Download from Google Drive (or use gdown)
gdown 1j21cc7-97TedKh_El5E34yI8o5ckI7eK  # crossdocked_v1.1_processed.lmdb
gdown <SPLIT_FILE_ID>                     # crossdocked_v1.1_split.pt

# Verify
ls -lh
# crossdocked_v1.1_processed.lmdb  (3.8GB)
# crossdocked_v1.1_split.pt        (small)
```

**Dataset Statistics:**
- **Total samples**: 166,500 protein-ligand complexes
- **Atom distribution**: 71% C, 16% N, 9% O, 4% other (S, P, F, Cl)
- **Avg. ligand size**: 22 atoms
- **Avg. pocket size**: 320 atoms
- **Split**: 100K train / 33K val / 33K test

### Processing from Scratch (Optional)

If you want to process the dataset yourself:

#### 1. Download CrossDocked2020 v1.1

```bash
# Download from official source (~23GB compressed)
wget https://bits.csb.pitt.edu/files/crossdock2020/CrossDocked2020_v1.1.tgz
tar -xzf CrossDocked2020_v1.1.tgz -C data/
```

#### 2. Filter by RMSD

Keep only high-quality structures (RMSD < 1.0Å):

```bash
python scripts/clean_crossdocked_v1.2.py \
  --source data/CrossDocked2020 \
  --dest data/crossdocked_v1.1_rmsd1.0 \
  --rmsd_thr 1.0
```

This creates:
- `data/crossdocked_v1.1_rmsd1.0/index.pkl` - filtered index
- `data/crossdocked_v1.1_rmsd1.0/` - cleaned PDB/SDF files

#### 3. Extract Binding Pockets

Clip proteins to 10Å around ligands:

```bash
python scripts/extract_pockets_v1.2.py \
  --source data/crossdocked_v1.1_rmsd1.0 \
  --dest data/crossdocked_v1.1_pocket10
```

#### 4. Train/Val/Test Split

The split is not generated here. `crossdocked_v1.1_split.pt` (equivalently
`split_by_name.pt`) is the standard CrossDocked split by protein name, and is
included in the pre-processed download above so that results stay comparable
with published work on this dataset. Point `split_path` in your data config at
it.

#### 5. Generate LMDB

```bash
python scripts/generate_lmdb.py --source data/crossdocked_v1.1_pocket10
```

This writes `data/crossdocked_v1.1_pocket10_processed.lmdb` and its
`_name2id.pt` index beside the source directory. Add `--validate` to run the
protein and ligand validators while building.

### Data Format

The LMDB stores Python dictionaries with the following structure:

```python
{
  # Protein
  'protein_element': np.array([6, 7, 8, ...]),  # Atomic numbers
  'protein_pos': np.array([[x, y, z], ...]),     # 3D coordinates
  'protein_atom_to_aa_type': np.array([...]),    # Amino acid types
  'protein_is_backbone': np.array([...]),        # Backbone flags
  
  # Ligand
  'ligand_element': np.array([6, 7, 8, ...]),    # Atomic numbers
  'ligand_pos': np.array([[x, y, z], ...]),      # 3D coordinates
  'ligand_bond_index': np.array([[...], [...]]), # Bond connectivity
  'ligand_bond_type': np.array([...]),           # Bond types
  'ligand_atom_feature': np.array([...]),        # Atom features (optional)
  
  # Metadata
  'protein_filename': str,
  'ligand_filename': str,
}
```

### Custom Datasets

To use your own protein-ligand data:

1. Organize as: `your_dataset/{protein_id}/{ligand_id}_ligand.sdf` and `{protein_id}_pocket.pdb`
2. Create `index.pkl` with list of `(protein_path, ligand_path)` tuples
3. Run LMDB generation: `python scripts/generate_lmdb.py --source your_dataset --dest your_dataset.lmdb`
4. Update config: `dataset.raw_path: "your_dataset"`

## Key Features

- **De Novo Generation**: Generate complete 3D molecules from protein pockets
- **Multi-Target Inhibitors**: Design molecules binding multiple targets simultaneously
- **Uncertainty Quantification**: Epistemic + aleatoric uncertainty with calibrated rejection sampling
- **Multi-Objective Optimization**: Balance binding affinity, drug-likeness (QED), and synthesizability (SA)
- **SE3-Equivariant**: Rotation/translation invariant 3D molecular geometry
- **Scaling**: Mixed precision, gradient checkpointing and multi-GPU training

## Usage

---

### 1. Training

```
python -m gemini_mol.cli.train --config <YAML> [OPTIONS]
```

**CLI flags**

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--config` | str | **required** | Path to YAML config file |
| `--output-dir` | str | `outputs` | Checkpoints, logs, and metrics |
| `--device` | str | auto | Force device (`cuda`, `cuda:0`, `cpu`) |
| `--resume` | str | — | Resume from a `.pth` checkpoint |
| `--calibrate-uncertainty` | flag | — | Calibrate uncertainty thresholds after training |
| `--no-wandb` | flag | — | Disable Weights & Biases logging |
| `--debug` | flag | — | Verbose debug logging |

#### Single-target training

```bash
# Quick smoke-test (~20 min, 50 samples)
python -m gemini_mol.cli.train \
  --config configs/train-quick-test-cli.yaml \
  --output-dir outputs/quick-test

# Standard CrossDocked training
python -m gemini_mol.cli.train \
  --config configs/train-standard.yaml \
  --output-dir outputs/train-standard

# Functional-group-aware hybrid training
python -m gemini_mol.cli.train \
  --config configs/train-fg-hybrid.yaml \
  --output-dir outputs/train-fg-hybrid \
  --calibrate-uncertainty

# Resume from checkpoint
python -m gemini_mol.cli.train \
  --config configs/train-standard.yaml \
  --output-dir outputs/train-standard \
  --resume outputs/train-standard/checkpoint_epoch_50.pth

# Train with post-training uncertainty calibration
python -m gemini_mol.cli.train \
  --config configs/train-standard.yaml \
  --output-dir outputs/train-unc \
  --calibrate-uncertainty
```

#### Multi-GPU distributed training

```bash
torchrun --nproc_per_node=4 -m gemini_mol.cli.train \
  --config configs/train-standard.yaml \
  --output-dir outputs/train-distributed
```

#### Config presets

| Config | Description |
|--------|-------------|
| `train-quick-test-cli.yaml` | Minimal smoke-test (50 samples) |
| `train-standard.yaml` | Baseline CrossDocked training |
| `train-fg.yaml` | Functional-group conditioned |
| `train-fg-hybrid.yaml` | Hybrid FG + scaffold features |
| `train-categorical.yaml` | Categorical atom-type encoding |
| `train-normalized.yaml` | Normalised coordinate space |
| `train-optimized.yaml` | Tuned hyperparams for production |

---

### 2. Generation

```
python -m gemini_mol.cli.generate --model-path <MODEL> --config <YAML> [OPTIONS]
```

**CLI flags**

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--model-path` | str | **required** | Trained `.pth` checkpoint |
| `--config` | str | **required** | Generation config YAML |
| `--num-molecules` | int | `100` | Molecules to generate |
| `--output-dir` | str | `generated_molecules` | Output directory |
| `--target-proteins` | str (1+) | — | One or more PDB files |
| `--center` | float x 3 | — | Binding site centre `X Y Z` |
| `--bbox-size` | float | `15.0` | Pocket bounding-box size (Angstrom) |
| `--multi-target` | flag | — | Enable dual-target mode |
| `--use-surrogate-models` | flag | — | Enable surrogate-guided multi-objective optimisation |
| `--chemprop-qed` | str | auto | Path to Chemprop QED model `.pt` |
| `--chemprop-sa` | str | auto | Path to Chemprop SA model `.pt` |
| `--gnina-model` | str | `crossdock_default2018` | Gnina CNN model name or path |
| `--objective-weights` | JSON str | equal | `'{"binding":0.4,"qed":0.3,"sa":0.2,"admet":0.1}'` |

#### Single-target — binding only

```bash
# Auto-detect pocket from PDB
python -m gemini_mol.cli.generate \
  --model-path outputs/train-3/best_model.pth \
  --config configs/gen_standard.yaml \
  --num-molecules 50 \
  --output-dir results/1hny \
  --target-proteins examples/1hny.pdb

# Explicit binding-site centre and pocket size
python -m gemini_mol.cli.generate \
  --model-path outputs/train-3/best_model.pth \
  --config configs/gen_standard.yaml \
  --num-molecules 100 \
  --output-dir results/3top \
  --target-proteins examples/3TOP.pdb \
  --center 1.356 -14.241 0.979 \
  --bbox-size 22.034
```

#### Single-target — multi-objective with surrogates

```bash
# Equal weights across QED, SA, binding, ADMET
python -m gemini_mol.cli.generate \
  --model-path outputs/train-3/best_model.pth \
  --config configs/gen_standard.yaml \
  --num-molecules 100 \
  --output-dir results/3top-mo \
  --target-proteins examples/3TOP.pdb \
  --center 1.356 -14.241 0.979 \
  --bbox-size 22.034 \
  --use-surrogate-models

  python -m gemini_mol.cli.generate \
  --model-path outputs/train-fg-hybrid/best_model.pth \
  --config configs/gen-fg-hybrid.yaml \
  --num-molecules 100 \
  --output-dir results/3top-mo \
  --target-proteins examples/3TOP.pdb \
  --center 1.356 -14.241 0.979 \
  --bbox-size 22.034 \
  --use-surrogate-models

# Custom weights + explicit surrogate paths
python -m gemini_mol.cli.generate \
  --model-path outputs/train-fg-hybrid/best_model.pth \
  --config configs/gen-fg-hybrid.yaml \
  --num-molecules 2 \
  --output-dir results/3top-mo-custom \
  --target-proteins examples/3TOP.pdb \
  --center 1.356 -14.241 0.979 \
  --bbox-size 22.034 \
  --use-surrogate-models \
  --chemprop-qed models/chemprop_surrogates/QM9/qed/fold_0/model_0/model.pt \
  --chemprop-sa models/chemprop_surrogates/QM9/sa/fold_0/model_0/model.pt \
  --gnina-model crossdock_default2018 \
  --objective-weights '{"binding":0.4,"qed":0.3,"sa":0.2,"admet":0.1}'
```

### Resume training
```bash
python -m gemini_mol.cli.train --config configs/train-fg-hybrid.yaml --resume outputs/train-fg-hybrid/best_model.pth
```

#### Multi-target inhibitor generation

```bash
# Dual-target: 3TOP + 1HNY
python -m gemini_mol.cli.generate \
  --model-path outputs/train-3/best_model.pth \
  --config configs/gen_standard.yaml \
  --num-molecules 50 \
  --output-dir results/dual-target \
  --multi-target \
  --target-proteins examples/3TOP.pdb examples/1hny.pdb

# Dual-target with surrogate scoring
python -m gemini_mol.cli.generate \
  --model-path outputs/train-3/best_model.pth \
  --config configs/gen_standard.yaml \
  --num-molecules 50 \
  --output-dir results/dual-target-mo \
  --multi-target \
  --target-proteins examples/3TOP.pdb examples/1hny.pdb \
  --use-surrogate-models \
  --objective-weights '{"binding":0.5,"qed":0.2,"sa":0.2,"admet":0.1}'
```

#### Calculate binding-site centre

```bash
python examples/calculate_binding_site.py examples/3TOP.pdb \
  --residues A:1420 A:1526 A:1279 A:1584 A:1157 \
  --atoms CA CB
# Output: --center 1.356 -14.241 0.979 --bbox-size 22.034
```

---

### 3. Evaluation

```
python -m gemini_mol.cli.evaluate --model-path <MODEL> [OPTIONS]
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--model-path` | str | **required** | Trained `.pth` checkpoint |
| `--data-dir` | str | `data` | Dataset directory |
| `--output-dir` | str | `evaluation_results` | Output directory |
| `--device` | str | auto | Force device |
| `--training-dir` | str | auto | Training output dir (inferred from model path) |
| `--generation-results` | str | — | Path to `generation_results.json` |

```bash
# Auto-inferred training directory
python -m gemini_mol.cli.evaluate \
  --model-path outputs/train-3/best_model.pth \
  --output-dir results/eval

# With explicit generation results
python -m gemini_mol.cli.evaluate \
  --model-path outputs/train-3/best_model.pth \
  --generation-results results/3top/generation_results.json \
  --output-dir results/eval-3top
```

---

### 4. Visualisation

```
python -m gemini_mol.cli.visualize (--model-path <MODEL> | --results-dir <DIR>) [OPTIONS]
```

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--model-path` | str | — | Trained `.pth` (mutually exclusive with `--results-dir`) |
| `--results-dir` | str | — | Existing evaluation results directory |
| `--output-dir` | str | `visualization_results` | Output directory |
| `--config` | str | — | Visualisation config YAML |
| `--training-dir` | str | auto | Training output directory |
| `--generation-results` | str | — | Path to `generation_results.json` |
| `--publication` | flag | — | Generate 6 publication-quality analytical figures |
| `--publication-only` | flag | — | Only publication-ready figures |
| `--reference-smiles` | str | — | Reference SMILES file for distribution comparison |
| `--format` | choice | `both` | `png`, `pdf`, or `both` |
| `--dpi` | int | `300` | Figure resolution |
| `--no-molecular` | flag | — | Skip molecular structure rendering |
| `--no-performance` | flag | — | Skip performance analysis panels |
| `--no-training` | flag | — | Skip training convergence panels |
| `-v` / `--verbose` | flag | — | Debug logging |
| `--dry-run` | flag | — | Preview what would be generated |

#### Full visualisation suite

```bash
python -m gemini_mol.cli.visualize \
  --model-path outputs/train-3/best_model.pth \
  --training-dir outputs/train-3 \
  --generation-results results/3top/generation_results.json \
  --output-dir results/viz-full
```

#### Publication figures only (Nature / Science style)

Generates 6 multi-panel figures: (1) training convergence, (2) uncertainty calibration,
(3) generation quality, (4) multi-objective optimisation, (5) drug-likeness, (6) multi-target selectivity.

```bash
python -m gemini_mol.cli.visualize \
  --model-path outputs/train-3/best_model.pth \
  --training-dir outputs/train-3 \
  --generation-results results/3top/generation_results.json \
  --publication \
  --format both \
  --output-dir results/pub-figures

# With reference SMILES for distributional comparison
python -m gemini_mol.cli.visualize \
  --model-path outputs/train-3/best_model.pth \
  --generation-results results/3top/generation_results.json \
  --publication \
  --reference-smiles data/crossdocked_reference.smi \
  --output-dir results/pub-figures
```

#### From existing evaluation results

```bash
python -m gemini_mol.cli.visualize \
  --results-dir results/eval \
  --publication-only \
  --output-dir results/pub-from-eval
```

#### Selective / fast modes

```bash
# Skip slow molecular rendering
python -m gemini_mol.cli.visualize \
  --model-path outputs/train-3/best_model.pth \
  --no-molecular \
  --output-dir results/viz-fast

# Dry run
python -m gemini_mol.cli.visualize \
  --model-path outputs/train-3/best_model.pth \
  --publication --dry-run
```

---

## Architecture

### Three Core Components

1. **SE3-Equivariant Transformer** - 3D geometry with rotation/translation invariance
2. **Unified Graph Neural Network** - Adaptive fusion of multiple GNN architectures
3. **Diffusion Models** - Denoising diffusion for high-quality molecular generation

### Generation-time mechanisms

- **Uncertainty-guided rejection sampling** — epistemic and aleatoric
  uncertainty, with a time-dependent rejection threshold
  (`gemini_mol/modules/uncertainty/`)
- **Multi-objective Pareto optimization** — binding, QED and SA
  (`gemini_mol/core/multi_objective.py`)
- **Multi-target selectivity control** — affinity ratios between two pockets
  (`gemini_mol/core/multi_target_selectivity.py`)

---

## Configuration

### Training config (`configs/train-standard.yaml`)

```yaml
model:
  type: "combined_se3_unified"
  hidden_size: 128
  scalar_dim: 64
  vector_size: 32
  num_layers: 12
  num_heads: 8
  dropout: 0.1
  use_checkpointing: false       # true saves ~40% VRAM
  enable_uncertainty: true
  enable_consistency_loss: true
  enable_geometric_features: true
  enable_attention: true
  embedding_dim: 128
  num_fg_types: 26
  use_protein_sidechain: false
  use_protein_torsion: false
  use_ligand_embeddings: true
  use_ligand_fg: false
  use_ligand_fg_frames: false
  use_ligand_scaffolds: false

se3_transformer:
  num_atom_types: 8              # H, C, N, O, F, P, S, Cl
  num_edge_features: 16
  num_degrees: 3
  div: 4
  n_heads: 8

unified_model:
  node_input_size: 256           # embedding_dim + timestep_dim
  edge_input_size: 9
  hidden_layers: [512, 256, 128]
  activation: "gelu"

fusion:
  method: "adaptive"
  dropout: 0.1

diffusion:
  num_timesteps: 1000
  beta_start: 0.0001
  beta_end: 0.02
  noise_schedule: "linear"
  loss_type: "mse"
  predict_epsilon: true

dataset: !include common/data_crossdocked_standard.yaml

training:
  seed: 42
  ema_decay: 0.9999
  batch_size: 8
  gradient_accumulation_steps: 2  # effective batch = 16
  num_workers: 6
  pin_memory: true
  epochs: 100
  val_freq: 5
  pos_noise_std: 0.1
  max_grad_norm: 1.0
  learning_rate: 1.e-4
  weight_decay: 0.01
  min_lr: 1.e-6
  save_interval: 10
  save_best: true
  warmup_epochs: 5
  cosine_restarts: false
  mixed_precision: false
  use_wandb: true
  experiment_name: "gemini-mol-standard"
  wandb_project: "gemini-mol"
  early_stopping:
    patience: 15
    min_delta: 0.001
    monitor: "val_loss"
    mode: "min"

optimizer:
  type: "adamw"
  lr: 1.e-4
  weight_decay: 0.01
  betas: [0.9, 0.999]
  eps: 1.e-8

scheduler:
  type: "cosine_annealing"
  T_max: 100
  eta_min: 1.e-6

hardware:
  device: "cuda"
  mixed_precision: true
  compile_model: false
  dataloader_pin_memory: true
  persistent_workers: true
```

### Generation config (`configs/gen_standard.yaml`)

```yaml
generation:
  num_molecules: 10
  num_atoms: 20
  guidance_scale: 1.0
  num_mc_samples: 10              # Monte Carlo samples for epistemic uncertainty
  max_rejection_attempts: 10      # per-sample rejection budget
  target_selectivity_ratio: 1.0   # dual-target Kd2/Kd1
  use_multi_target: false
  use_multi_objective: false
```

`GenerationConfig` fields (Python dataclass):

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `num_molecules` | int | `1` | Molecules to generate |
| `num_atoms` | int | `25` | Atoms per molecule (fixed mode) |
| `guidance_scale` | float | `3.0` | Classifier-free guidance w_cfg |
| `use_uncertainty_rejection` | bool | `True` | Uncertainty-guided rejection (Section 3.2) |
| `max_rejection_attempts` | int | `5` | Max rejection retries per sample |
| `num_mc_samples` | int | `10` | MC forward passes for epistemic uncertainty |
| `uncertainty_threshold_percentile` | float | `70.0` | Rejection percentile cutoff |
| `use_multi_objective` | bool | `False` | Multi-objective Pareto (Section 3.3) |
| `objective_weights` | ObjectiveWeights | balanced | See table below |
| `gradient_guidance_scale` | float | `1.0` | Property-gradient guidance strength |
| `use_multi_target` | bool | `False` | Multi-target selectivity (Section 3.4) |
| `target_selectivity_ratio` | float | `1.0` | Desired Kd2/Kd1 ratio |
| `use_pre_generation` | bool | `False` | Use pre-generation for atom count/CoM |

**ObjectiveWeights presets**

| Preset | binding | qed | sa | lipinski |
|--------|---------|-----|-----|---------|
| `balanced()` | 1.0 | 0.5 | 0.5 | 0.3 |
| `binding_focused()` | 2.0 | 0.2 | 0.2 | 0.1 |
| `drug_likeness_focused()` | 0.5 | 1.0 | 1.0 | 0.8 |

---

### Surrogate model ensemble

The `SurrogateModelEnsemble` coordinates three surrogate backends for multi-objective guidance during diffusion sampling.

**Scalarised energy function:**

```
E_total = w_bind * E_bind + w_qed * (1 - QED) + w_sa * (SA/10) + w_admet * (1 - ADMET_composite)
```

| Backend | What it predicts | Differentiable? | Role |
|---------|-----------------|-----------------|------|
| **Gnina** (CNN) | Binding affinity | Yes | Only source of coordinate-space gradients |
| **Chemprop** (D-MPNN) | QED, SA | No | Scalar multiplier on binding gradient |
| **Chemprop ADMET** (D-MPNN) | 22 TDC endpoints | No | Composite ADMET score for guidance |
| **AutoDock Vina** | Binding affinity | No | Post-hoc validation only |

`SurrogateModelEnsemble` constructor:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `chemprop_qed_path` | str | auto | Chemprop QED model `.pt` |
| `chemprop_sa_path` | str | auto | Chemprop SA model `.pt` |
| `chemprop_dataset` | str | `"default"` | Dataset variant (`default`, `qm9`, `pubchem`, `zinc22`) |
| `gnina_model_name` | str | `"crossdock_default2018"` | Gnina CNN model (`crossdock_default2018`, `dense`, or path) |
| `device` | str | `"cpu"` | Torch device |
| `enable_gradients` | bool | `True` | Enable gradient computation for diffusion guidance |
| `use_vina_validation` | bool | `False` | Enable Vina for post-hoc validation |
| `vina_receptor_path` | str | — | Receptor `.pdbqt` (required if Vina enabled) |
| `vina_center` | list[float] | — | Binding site centre `[x, y, z]` |
| `vina_box_size` | list[float] | `[20, 20, 20]` | Search box size |
| `load_admet` | bool | `False` | Load 22 Chemprop ADMET endpoint models |
| `admet_endpoints` | list[str] | all 22 | Subset of endpoints to load |
| `admet_aggregation` | str | `"weighted"` | Composite strategy: `"weighted"` or `"mean"` |

---

### ADMET endpoints (22 TDC benchmarks)

All 22 endpoints are predicted and returned in `predict_properties()` / `profile_admet()`.
Only the **10 core classification** endpoints participate in the composite score used during diffusion guidance.

**Core endpoints (composite score)**

| Endpoint | Category | Polarity | Weight | What it measures |
|----------|----------|----------|--------|-----------------|
| `herg` | Toxicity | lower = safer | 2.0x | hERG channel cardiotoxicity |
| `ames` | Toxicity | lower = safer | 2.0x | Ames mutagenicity |
| `dili` | Toxicity | lower = safer | 2.0x | Drug-induced liver injury |
| `cyp2d6_veith` | Metabolism | lower = fewer DDI | 1.5x | CYP2D6 inhibition |
| `cyp3a4_veith` | Metabolism | lower = fewer DDI | 1.5x | CYP3A4 inhibition |
| `cyp2c9_veith` | Metabolism | lower = fewer DDI | 1.5x | CYP2C9 inhibition |
| `hia_hou` | Pharmacokinetics | higher = better | 1.0x | Human intestinal absorption |
| `bbb_martins` | Distribution | higher = better | 1.0x | Blood-brain barrier penetration |
| `pgp_broccatelli` | Absorption | lower = less efflux | 1.0x | P-gp inhibition |
| `bioavailability_ma` | Absorption | higher = better | 1.0x | Oral bioavailability |

**Profiling-only endpoints (reported, not in composite)**

| Endpoint | Category | Type | Unit |
|----------|----------|------|------|
| `caco2_wang` | Absorption | regression | log Papp |
| `ppbr_az` | Distribution | regression | % |
| `vdss_lombardo` | Distribution | regression | L/kg |
| `half_life_obach` | Excretion | regression | hr |
| `clearance_microsome_az` | Excretion | regression | mL/min/kg |
| `clearance_hepatocyte_az` | Excretion | regression | uL/min/10^6 |
| `ld50_zhu` | Toxicity | regression | mol/kg |
| `lipophilicity_astrazeneca` | Physicochemical | regression | logD |
| `solubility_aqsoldb` | Physicochemical | regression | logS |
| `cyp2d6_substrate_carbonmangels` | Metabolism | classification | binary |
| `cyp3a4_substrate_carbonmangels` | Metabolism | classification | binary |
| `cyp2c9_substrate_carbonmangels` | Metabolism | classification | binary |

## Performance

| Dataset | Hardware | Memory | Time/Epoch | Total Training |
|---------|----------|--------|------------|----------------|
| 50 samples | RTX 4090 | 8GB | 2 min | 20 min |
| 1K samples | RTX 4090 | 12GB | 15 min | 2.5 hrs |
| 10K samples | RTX 4090 | 20GB | 2.5 hrs | 10 days |
| 22.5M (full) | 4× RTX 4090 | 80GB | 8 hrs | 33 days |
| 22.5M (full) | A100 80GB | 60GB | 4 hrs | 17 days |

**Inference**: ~0.1s per molecule, ~4GB GPU memory

## Documentation

- **[configs/](configs/)**: Example configuration files
- **[examples/](examples/)**: Runnable example scripts
- **[docs/GNINA_SETUP.md](docs/GNINA_SETUP.md)**: Installing gnina for binding-affinity scoring
- **[docs/TEST_SURROGATES.md](docs/TEST_SURROGATES.md)**: Checking the surrogate models are wired up
- **[docs/affinity_net_design.md](docs/affinity_net_design.md)**: SE(3) affinity net design notes

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black gemini_mol/
flake8 gemini_mol/
```

## Citation

```bibtex
@software{gemini-mol,
  title  = {GEMINI-Mol: De Novo Structure-Based Drug Design with
            SE(3)-Equivariant Diffusion},
  author = {Oluwasola Michael},
  url    = {https://github.com/mikelangelo1/GEMINI-mol},
  year   = {2026}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details

## Acknowledgments

- PyTorch Geometric for graph neural network infrastructure
- RDKit for molecular cheminformatics
- CrossDocked dataset for protein-ligand pairs

---

**Questions?** Please open an issue.
