# GEMINI-Mol Examples

Runnable scripts demonstrating the main workflows. Each expects the package to
be installed (`pip install -e .` from the repository root) and, where a
checkpoint is needed, a model you have trained yourself.

## 1. Complete pipeline

**File**: `gemini_mol_complete_example.py`

Walks through the three generation-time mechanisms in one script:
uncertainty-guided rejection sampling, multi-objective Pareto optimization, and
multi-target selectivity control.

```bash
python examples/gemini_mol_complete_example.py
```

## 2. Generation with surrogate models

**Files**: `generate_with_surrogates_example.py`, `generate_with_surrogates.sh`

Generation driven by the surrogate ensemble: Chemprop for QED and SA, ADMET-AI
for ADMET endpoints, and gnina for binding affinity. The shell script shows the
equivalent CLI invocation.

```bash
python examples/generate_with_surrogates_example.py
# or
bash examples/generate_with_surrogates.sh
```

The surrogates are optional dependencies:

```bash
pip install -e ".[surrogate]"
```

gnina is not on PyPI; see [../docs/GNINA_SETUP.md](../docs/GNINA_SETUP.md). To
check the surrogates are wired up, see
[../docs/TEST_SURROGATES.md](../docs/TEST_SURROGATES.md).

## 3. Finding a binding site

**File**: `calculate_binding_site.py`

Computes the pocket centre and bounding box from named active-site residues,
giving you the `--center` and `--bbox-size` values that generation needs.

```bash
python examples/calculate_binding_site.py examples/3TOP.pdb \
    --residues A:123 A:145 A:178
```

## 4. Pre-generation initialization

**File**: `demo_pregeneration.py`

Uses `PreGenerationModel` to predict a molecule's centre of mass and atom count
before diffusion starts, rather than sampling them blindly.

```bash
python examples/demo_pregeneration.py
```

## Included structures

`1hny.pdb` and `3TOP.pdb` are provided so the binding-site example can be run
without downloading anything.

## Troubleshooting

**`obabel: command not found`** — openbabel is not on PyPI:

```bash
conda install -c conda-forge openbabel
```

**"Receptor file must be in PDBQT format"** — convert it:

```bash
obabel receptor.pdb -O receptor.pdbqt -xr
```

Problems with GEMINI-Mol itself:
<https://github.com/mikelangelo1/GEMINI-mol/issues>
