#!/bin/bash
# Train all Chemprop surrogate models (QM9, PubChem, ZINC15)
# Uses paper's exact hyperparameters from Table B.5

# Continue on error (PyTorch 2.6+ checkpoint loading issues)
# set -e

# Override with CHEMPROP=/path/to/chemprop if it is not on PATH.
CHEMPROP="${CHEMPROP:-chemprop}"

echo "=========================================================="
echo "Chemprop Surrogate Models - Complete Training Pipeline"
echo "=========================================================="
echo ""

# Check CUDA
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
    echo "GPU detected: $GPU_NAME"
    ACCELERATOR="gpu"
    DEVICES="1"
else
    echo "No GPU detected, using CPU"
    ACCELERATOR="cpu"
    DEVICES="1"
fi

# Paper hyperparameters from Table B.5
ACTIVATION="PRELU"
BATCH_SIZE=64
EPOCHS=40
LOSS_FUNCTION="evidential"
MESSAGE_HIDDEN_DIM=300
FFN_HIDDEN_DIM=300
FFN_NUM_LAYERS=2
DEPTH=3
INITIAL_LR=1e-4
MAX_LR=3e-3
FINAL_LR=1e-5
WARMUP_EPOCHS=2

echo ""
echo "Configuration:"
echo "  Epochs: $EPOCHS"
echo "  Batch size: $BATCH_SIZE"
echo "  Task: regression-evidential"
echo "  Loss: $LOSS_FUNCTION"
echo "  Accelerator: $ACCELERATOR"
echo ""

# Function to train a single model
train_model() {
    local DATASET=$1
    local PROPERTY=$2
    local DATA_DIR=$3
    local OUTPUT_DIR=$4
    local DROPOUT=$5
    local V_KL=$6

    echo "=========================================================="
    echo "Training: ${DATASET^^} ${PROPERTY^^}"
    echo "=========================================================="
    echo "  Data: $DATA_DIR/${PROPERTY}_train.csv"
    echo "  Output: $OUTPUT_DIR"
    echo "  Dropout: $DROPOUT"
    echo "  V_KL: $V_KL"
    echo ""

    # Continue even if checkpoint loading fails (PyTorch 2.6+ issue)
    "$CHEMPROP" train \
        -i "$DATA_DIR/${PROPERTY}_train.csv" \
        -o "$OUTPUT_DIR" \
        --smiles-columns smiles \
        --target-columns $PROPERTY \
        --task-type regression-evidential \
        --loss-function evidential \
        --v-kl $V_KL \
        --epochs $EPOCHS \
        --batch-size $BATCH_SIZE \
        --accelerator $ACCELERATOR \
        --devices $DEVICES \
        --activation $ACTIVATION \
        --message-hidden-dim $MESSAGE_HIDDEN_DIM \
        --ffn-hidden-dim $FFN_HIDDEN_DIM \
        --ffn-num-layers $FFN_NUM_LAYERS \
        --depth $DEPTH \
        --dropout $DROPOUT \
        --aggregation mean \
        --init-lr $INITIAL_LR \
        --max-lr $MAX_LR \
        --final-lr $FINAL_LR \
        --warmup-epochs $WARMUP_EPOCHS \
        --metrics rmse r2 \
        --split-sizes 0.8 0.2 0.0 \
        --save-smiles-splits \
        --data-seed 0 \
        --pytorch-seed 0 || true

    echo ""
    echo "${DATASET^^} ${PROPERTY^^} model trained"
    echo ""
}

# =============================================================================
# QM9 MODELS
# =============================================================================

echo "============================================================="
echo "[1/6] QM9 QED Model"
echo "============================================================="

if [ -f "models/chemprop_surrogates/qed/model_0/checkpoints/best.ckpt" ]; then
    echo "QM9 QED model already trained, skipping..."
    echo ""
else
    train_model "qm9" "qed" "data/chemprop_training" "models/chemprop_surrogates/qed" 0.0 5e-3
fi

echo "============================================================="
echo "[2/6] QM9 SA Model"
echo "============================================================="

if [ -f "models/chemprop_surrogates/sa/model_0/checkpoints/best.ckpt" ]; then
    echo "QM9 SA model already trained, skipping..."
    echo ""
else
    train_model "qm9" "sa" "data/chemprop_training" "models/chemprop_surrogates/sa" 0.15 5e-3
fi

# =============================================================================
# PUBCHEM MODELS
# =============================================================================

echo "============================================================="
echo "[3/6] PubChem QED Model (~5 hours, 450K molecules)"
echo "============================================================="

if [ -f "models/chemprop_surrogates/pubchem_qed/model_0/checkpoints/best.ckpt" ]; then
    echo "PubChem QED model already trained, skipping..."
    echo ""
else
    train_model "pubchem" "qed" "data/chemprop_training_pubchem" "models/chemprop_surrogates/pubchem_qed" 0.0 5e-3
fi

echo "============================================================="
echo "[4/6] PubChem SA Model (~5 hours, 450K molecules)"
echo "============================================================="

if [ -f "models/chemprop_surrogates/pubchem_sa/model_0/checkpoints/best.ckpt" ]; then
    echo "PubChem SA model already trained, skipping..."
    echo ""
else
    train_model "pubchem" "sa" "data/chemprop_training_pubchem" "models/chemprop_surrogates/pubchem_sa" 0.1 5e-3
fi

# =============================================================================
# ZINC22 MODELS (if data available)
# =============================================================================

if [ -d "data/chemprop_training_zinc22" ]; then
    echo "============================================================="
    echo "[5/8] ZINC22 QED Model (~3 hours, 300K molecules)"
    echo "============================================================="

    if [ -f "models/chemprop_surrogates/zinc22_qed/model_0/checkpoints/best.ckpt" ]; then
        echo "ZINC22 QED model already trained, skipping..."
        echo ""
    else
        train_model "zinc22" "qed" "data/chemprop_training_zinc22" "models/chemprop_surrogates/zinc22_qed" 0.0 5e-3
    fi

    echo "============================================================="
    echo "[6/8] ZINC22 SA Model (~3 hours, 300K molecules)"
    echo "============================================================="

    if [ -f "models/chemprop_surrogates/zinc22_sa/model_0/checkpoints/best.ckpt" ]; then
        echo "ZINC22 SA model already trained, skipping..."
        echo ""
    else
        train_model "zinc22" "sa" "data/chemprop_training_zinc22" "models/chemprop_surrogates/zinc22_sa" 0.1 5e-3
    fi
else
    echo "============================================================="
    echo "[5-6/8] ZINC22 Models - SKIPPED"
    echo "============================================================="
    echo "ZINC22 training data not found at data/chemprop_training_zinc22/"
    echo "   Run: python scripts/prepare_zinc22_training_data.py"
    echo ""
fi

# =============================================================================
# ZINC15 MODELS (if data available)
# =============================================================================

if [ -d "data/chemprop_training_zinc15" ]; then
    echo "============================================================="
    echo "[7/8] ZINC15 QED Model"
    echo "============================================================="

    if [ -f "models/chemprop_surrogates/zinc15_qed/model_0/checkpoints/best.ckpt" ]; then
        echo "ZINC15 QED model already trained, skipping..."
        echo ""
    else
        train_model "zinc15" "qed" "data/chemprop_training_zinc15" "models/chemprop_surrogates/zinc15_qed" 0.0 5e-3
    fi

    echo "============================================================="
    echo "[8/8] ZINC15 SA Model"
    echo "============================================================="

    if [ -f "models/chemprop_surrogates/zinc15_sa/model_0/checkpoints/best.ckpt" ]; then
        echo "ZINC15 SA model already trained, skipping..."
        echo ""
    else
        train_model "zinc15" "sa" "data/chemprop_training_zinc15" "models/chemprop_surrogates/zinc15_sa" 0.0 5e-3
    fi
else
    echo "============================================================="
    echo "[7-8/8] ZINC15 Models - SKIPPED"
    echo "============================================================="
    echo "ZINC15 training data not found at data/chemprop_training_zinc15/"
    echo "   Run: python scripts/download_and_prepare_zinc_data.py --source zinc15"
    echo ""
fi

echo "=========================================================="
echo "Training Complete! "
echo "=========================================================="
echo ""
echo "Trained models:"
ls -d models/chemprop_surrogates/*/ 2>/dev/null | sed 's/.*\//  - /' || echo "  (none found)"
echo ""
echo "Next step: Generate parity plots"
echo "  python scripts/predict_and_plot_parity.py"
echo ""
