# Testing Surrogate Models - Quick Guide

## Status Check

Run this to see SA training progress:
```bash
tail -f sa_training.log
```

Expected: ~30 epochs, ~5-10 minutes

---

## Test 1: QED-Only Generation (Works Now!)

Test with just QED model (SA is optional):

```bash
python -m gemini_mol.cli.generate \
  --model-path outputs/train-3/best_model.pth \
  --config configs/gen_standard.yaml \
  --num-molecules 5 \
  --output-dir test_gen/qed_only \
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

**What this tests:**
- Surrogate ensemble loads correctly
- QED model works
- Generation completes without SA
- Post-generation QED scoring works

---

## Test 2: QED+SA Generation (After Training)

Once SA training completes:

```bash
python -m gemini_mol.cli.generate \
  --model-path outputs/train-3/best_model.pth \
  --config configs/gen_standard.yaml \
  --num-molecules 10 \
  --output-dir test_gen/qed_sa_full \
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

**What this tests:**
- Both QED and SA models load
- Multi-objective evaluation works
- Molecules optimized for drug-likeness AND synthesizability

---

## Test 3: Compare Results

```bash
# Check QED scores
grep "qed" test_gen/qed_only/generation_results.json
grep "qed" test_gen/qed_sa_full/generation_results.json

# Check SA scores
grep "sa" test_gen/qed_sa_full/generation_results.json
```

**Expected:**
- QED+SA molecules should have better SA scores (< 4.0)
- QED+SA molecules should maintain high QED (> 0.5)

---

## Test 4: Validate with Vina (Optional)

If you have AutoDock Vina installed:

```bash
# Prepare receptor
prepare_receptor4 -r examples/3TOP.pdb -o 3TOP.pdbqt

# Score best molecule
vina --receptor 3TOP.pdbqt \
     --ligand test_gen/qed_sa_full/molecule_1.sdf \
     --center_x 1.356 --center_y -14.241 --center_z 0.979 \
     --size_x 22 --size_y 22 --size_z 22 \
     --score_only
```

---

## Success Criteria

### QED-Only Test Passes If:
1. Generation completes without errors
2. QED model loads successfully
3. Generated molecules have QED scores
4. Output files created

### QED+SA Test Passes If:
1. Both models load successfully
2. Generation completes
3. Molecules have both QED and SA scores
4. SA scores reasonable (1-10 range)
5. Better SA scores than QED-only

### Full Stack Works If:
1. Models load automatically (no manual paths needed)
2. Generation is faster than without surrogates
3. Molecule quality metrics improve
4. No crashes or warnings

---

## Troubleshooting

### "SA model not found"
```bash
# Check if model.pt exists
ls -lh models/chemprop_surrogates/QM9/sa/fold_0/model_0/model.pt

# If not, training still running
tail -f sa_training.log
```

### "No surrogate models available"
- Make sure you used `--use-surrogate-models` flag
- Check if this is just a debug message (can be ignored)

### Generation is slow
- Normal! Post-generation evaluation takes time
- QED+SA adds ~1-2s per molecule
- This is evaluation only, not guidance

### Scores seem wrong
- QED range: 0-1 (higher is better, drug-like)
- SA range: 1-10 (lower is better, easier to synthesize)
- These are predictions, not ground truth

---

## What's NOT Being Tested

**Binding affinity guidance** - Gnina/TankBind not integrated
- Molecules are NOT optimized for binding during generation
- Use Vina/Gnina CLI for post-validation

**ADMET properties** - Not installed
- Install with: `pip install admet-ai`
- Optional for most use cases

---

## Next Steps After Testing

1. If QED works → You have working surrogate models!
2. If QED+SA works → Full multi-objective optimization ready!
3. Analyze generated molecules for drug-likeness
4. Compare with/without surrogate guidance
5. Use Gnina CLI for binding validation (see GNINA_INTEGRATION.md)

---

## Current Architecture Summary

```
GEMINI-Mol Generation Pipeline:
┌─────────────────────────────────────┐
│ 1. Diffusion Model (Core)          │
│    - Generates 3D coordinates       │
│    - No property guidance (yet)     │
└──────────┬──────────────────────────┘
           │
           ↓
┌─────────────────────────────────────┐
│ 2. Post-Generation Evaluation      │
│    Chemprop QED                  │
│    Chemprop SA (training...)     │
│    Gnina binding (future)        │
│    ADMET-AI (optional)           │
└─────────────────────────────────────┘
```

**Key Point:** Surrogates currently used for **evaluation**, not **guidance**.
- Generation is structure-based (pocket geometry)
- Surrogates rank/filter outputs
- Future: Real-time guidance with Gnina PyTorch
