#!/bin/bash
# Example: Generate molecules with multi-objective optimization using surrogate models

# Generate molecules with Chemprop (QED/SA), ADMET-AI, and TankBind
python -m gemini_mol.cli.generate \
    --model-path outputs/best_model.pth \
    --config configs/train-config.yaml \
    --output-dir generated_molecules \
    --num-molecules 100 \
    --use-surrogate-models \
    --chemprop-qed models/chemprop_qed/model.pt \
    --chemprop-sa models/chemprop_sa/model.pt \
    --tankbind-model models/TankBind/saved_models/re_dock.pt \
    --objective-weights '{"binding":0.4,"qed":0.3,"sa":0.2,"admet":0.1}'

# Or use balanced weights (default):
# python -m gemini_mol.cli.generate \
#     --model-path outputs/best_model.pth \
#     --config configs/train-config.yaml \
#     --use-surrogate-models \
#     --chemprop-qed models/chemprop_qed/model.pt \
#     --chemprop-sa models/chemprop_sa/model.pt \
#     --tankbind-model models/TankBind/saved_models/re_dock.pt
