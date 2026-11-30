# GEMINI-Mol Examples

This directory contains example scripts demonstrating key features of GEMINI-Mol.

## Available Examples

### 1. Complete Pipeline Example
**File**: `gemini_mol_complete_example.py`

Demonstrates the complete GEMINI-Mol pipeline including:
- Model initialization
- Molecule generation
- Multi-target inhibitor design
- Evaluation and visualization

**Usage**:
```bash
python examples/gemini_mol_complete_example.py
```

---

### 2. Visualization Example
**File**: `visualization_example.py`

Shows how to use GEMINI-Mol's visualization tools for:
- Training curves
- Molecular property distributions
- 3D structure rendering
- Publication-ready figures

**Usage**:
```bash
python examples/visualization_example.py
```

---

### 3. Hybrid Docking Validation
**File**: `validate_hybrid_docking.py`

Demonstrates the **recommended workflow** for molecular docking validation:
1. Use **TankBind** for fast scoring during generation (differentiable)
2. Validate top candidates with **AutoDock Vina** (gold standard)
3. Report correlation between methods

This hybrid approach combines the speed of neural docking with the reliability of physics-based docking.

#### Prerequisites

1. **TankBind** (for fast generation scoring):
   ```bash
   git clone https://github.com/luwei0917/TankBind.git
   cd TankBind
   pip install -e .
   ```

2. **AutoDock Vina** (for validation):
   ```bash
   conda install -c conda-forge vina openbabel
   ```

3. **Receptor PDBQT file**:
   ```bash
   # Convert PDB to PDBQT using openbabel
   obabel receptor.pdb -O receptor.pdbqt -xr
   ```

#### Usage

**Basic Example** (with example molecules):
```bash
python examples/validate_hybrid_docking.py \
    --receptor examples/receptor.pdbqt \
    --tankbind-model models/TankBind/saved_models/re_dock.pt \
    --center 10.0 20.0 30.0 \
    --box-size 20.0 20.0 20.0 \
    --output-dir validation_results
```

**With Custom Molecules**:
```bash
# Create a file with candidate SMILES (one per line)
echo "CCO" > candidates.txt
echo "CC(=O)Oc1ccccc1C(=O)O" >> candidates.txt

python examples/validate_hybrid_docking.py \
    --receptor receptor.pdbqt \
    --tankbind-model models/TankBind/saved_models/re_dock.pt \
    --smiles-file candidates.txt \
    --center 10.0 20.0 30.0 \
    --box-size 20.0 20.0 20.0 \
    --num-validate 100 \
    --exhaustiveness 16 \
    --output-dir validation_results
```

**Finding the Binding Site**:
```bash
# Use P2Rank to identify binding sites
wget https://github.com/rdk/p2rank/releases/download/2.3/p2rank_2.3.tar.gz
tar -xzf p2rank_2.3.tar.gz
./p2rank_2.3/prank predict -f receptor.pdb

# P2Rank will output predicted binding sites with coordinates
# Use the center of the top-ranked pocket for --center
```

#### Output

The script generates:
- `final_ranking.csv` - Ranked molecules with both TankBind and Vina scores
- `correlation_plot.png` - Scatter plot showing TankBind vs Vina correlation
- `correlation_results.txt` - Statistical analysis (Spearman ρ, Pearson r)

#### Interpreting Results

**Good Correlation** (ρ > 0.7):
- TankBind predictions are reliable
- Can confidently use TankBind for generation
- Vina scores provide validation

**Moderate Correlation** (0.4 < ρ < 0.7):
- TankBind is useful for ranking
- Vina validation is important for final selection
- Report both metrics in publications

**Poor Correlation** (ρ < 0.4):
- Consider using only Vina for final ranking
- TankBind may still be useful for generation (gradients)
- Investigate potential issues (protein flexibility, scoring function)

#### For ICML 2025 Submission

When reporting results in your paper:

1. **Methods section**:
   - "We use TankBind (Lu et al., 2022) for fast, differentiable scoring during molecule generation"
   - "Top candidates were validated using AutoDock Vina 1.2 (Eberhardt et al., 2021)"

2. **Results section**:
   - Report correlation: "TankBind and Vina scores showed strong correlation (Spearman ρ = X.XX, p < 0.001)"
   - Use Vina scores for final ranking
   - Include correlation plot in supplementary materials

3. **Discussion**:
   - Explain hybrid approach balances speed and reliability
   - Cite precedent: DiffDock, DiffSBDD, etc. use similar approaches

---

## Example Protein Structures

- `1hny.pdb` - Example protein structure (HIV protease)
- `3TOP.pdb` - Example protein structure (kinase)

To prepare for docking:
```bash
# Convert to PDBQT
obabel 1hny.pdb -O 1hny.pdbqt -xr

# Find binding sites
./p2rank_2.3/prank predict -f 1hny.pdb
```

---

## Citation

If you use these examples in your research, please cite:

```bibtex
@article{lu2022tankbind,
  title={TankBind: Trigonometry-aware neural networks for drug-protein binding structure prediction},
  author={Lu, Wei and Wu, Qifeng and Zhang, Jixian and Rao, Jiahua and Li, Chengtao and Zheng, Shuangjia},
  journal={Advances in Neural Information Processing Systems},
  year={2022}
}

@article{eberhardt2021autodock,
  title={AutoDock Vina 1.2.0: New docking methods, expanded force field, and python bindings},
  author={Eberhardt, Jerome and Santos-Martins, Diogo and Tillack, Andreas F and Forli, Stefano},
  journal={Journal of Chemical Information and Modeling},
  volume={61},
  number={8},
  pages={3891--3898},
  year={2021}
}
```

---

## Troubleshooting

### TankBind Issues

**Error**: `ModuleNotFoundError: No module named 'tankbind'`

**Solution**:
```bash
cd TankBind
pip install -e .
```

### AutoDock Vina Issues

**Error**: `obabel: command not found`

**Solution**:
```bash
conda install -c conda-forge openbabel
```

**Error**: `Receptor file must be in PDBQT format`

**Solution**: Convert PDB to PDBQT:
```bash
obabel receptor.pdb -O receptor.pdbqt -xr
```

### Binding Site Issues

**Error**: "No binding site coordinates provided"

**Solution**: Use P2Rank to identify binding sites:
```bash
wget https://github.com/rdk/p2rank/releases/download/2.3/p2rank_2.3.tar.gz
tar -xzf p2rank_2.3.tar.gz
./p2rank_2.3/prank predict -f receptor.pdb
```

Or use known binding site from PDB:
```bash
# View PDB file and find ligand coordinates
grep "HETATM" receptor.pdb | grep "LIG"
# Use center of ligand as binding site center
```

---

## Support

For issues with specific tools:
- **GEMINI-Mol**: https://github.com/your-org/GEMINI-Mol/issues
- **TankBind**: https://github.com/luwei0917/TankBind/issues
- **AutoDock Vina**: https://github.com/ccsb-scripps/AutoDock-Vina/issues
