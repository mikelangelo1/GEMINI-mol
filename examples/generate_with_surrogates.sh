#!/bin/bash
# Generate molecules with multi-objective optimization, scoring candidates with
# Chemprop (QED and SA), ADMET-AI and gnina (binding affinity).
#
# The paths below are placeholders: point --model-path at your trained
# checkpoint, --config at the config it was trained with, and the --chemprop-*
# flags at your surrogate checkpoints. See docs/GNINA_SETUP.md for gnina.
set -euo pipefail

python -m gemini_mol.cli.generate \
    --model-path outputs/best_model.pth \
    --config configs/train-standard.yaml \
    --output-dir generated_molecules \
    --num-molecules 100 \
    --use-surrogate-models \
    --chemprop-qed models/chemprop_qed/model.pt \
    --chemprop-sa models/chemprop_sa/model.pt \
    --gnina-model crossdock_default2018 \
    --objective-weights '{"binding":0.4,"qed":0.3,"sa":0.2,"admet":0.1}'

# Omit --objective-weights to use the balanced default.
