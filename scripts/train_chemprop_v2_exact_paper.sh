#!/bin/bash
# Train Chemprop v2.2.1 models using EXACT hyperparameters from Table B.5
#
# Paper: "Uncertainty-Aware Multi-Objective RL-Guided Diffusion Models"
# Reference: Table B.5 - Hyperparameters for surrogate models
#
# Chemprop v2 Features:
#   - Native evidential learning support
#   - PyTorch Lightning integration
#   - Modern API with better defaults
#
# Total models: 2 (QED + SA)

# Override with CHEMPROP=/path/to/chemprop if it is not on PATH.
CHEMPROP="${CHEMPROP:-chemprop}"

set -e

echo "=================================================="
echo "Chemprop v2 Training - Exact Paper Configuration"
echo "Table B.5 Hyperparameters"
echo "=================================================="

# Parse arguments
DATASET=${1:-qm9}

# Configuration from Table B.5
DATA_DIR="data/chemprop_training"
OUTPUT_DIR="models/chemprop_surrogates"

# Hyperparameters from Table B.5 (same across all datasets)
ACTIVATION="PRELU"
BATCH_SIZE=64
EPOCHS=40
LOSS_FUNCTION="evidential"
MESSAGE_HIDDEN_DIM=300  # Same as hidden_size in v1
FFN_HIDDEN_DIM=300
FFN_NUM_LAYERS=2
DEPTH=3  # Message passing depth
INITIAL_LR=1e-4
MAX_LR=3e-3
FINAL_LR=1e-5
WARMUP_EPOCHS=2

# Check CUDA compatibility
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
    echo "GPU detected: $GPU_NAME"
    echo "   Using GPU for training"
    ACCELERATOR="gpu"
    DEVICES="1"
else
    echo "No GPU detected, using CPU"
    ACCELERATOR="cpu"
    DEVICES="1"
fi

# Check if training data exists
if [ ! -f "$DATA_DIR/qed_train.csv" ]; then
    echo "Training data not found"
    echo "Run: bash scripts/train_chemprop_paper_config.sh $DATASET"
    exit 1
fi

echo ""
echo "Configuration:"
echo "  Dataset: $DATASET"
echo "  Epochs: $EPOCHS"
echo "  Task type: regression-evidential"
echo "  Loss function: $LOSS_FUNCTION (evidential learning)"
echo "  Activation: $ACTIVATION"
echo "  Batch size: $BATCH_SIZE"
echo "  Message hidden dim: $MESSAGE_HIDDEN_DIM"
echo "  FFN hidden dim: $FFN_HIDDEN_DIM"
echo "  Depth: $DEPTH"
echo "  Learning rates: $INITIAL_LR → $MAX_LR → $FINAL_LR"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "=================================================="
echo "[1/2] Training QED model (evidential learning)"
echo "=================================================="

# QED-specific hyperparameters from Table B.5
case $DATASET in
  qm9)
    QED_DROPOUT=0.0
    QED_V_KL=5e-3  # evidential_regularization in v2
    ;;
  zinc15)
    QED_DROPOUT=0.0
    QED_V_KL=5e-3
    ;;
  pubchem)
    QED_DROPOUT=0.0
    QED_V_KL=1e-2  # PubChem uses higher regularization
    ;;
  *)
    QED_DROPOUT=0.0
    QED_V_KL=5e-3
    ;;
esac

"$CHEMPROP" train \
    -i "$DATA_DIR/qed_train.csv" \
    -o "$OUTPUT_DIR/qed" \
    --smiles-columns smiles \
    --target-columns qed \
    --task-type regression-evidential \
    --loss-function evidential \
    --v-kl $QED_V_KL \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --accelerator $ACCELERATOR \
    --devices $DEVICES \
    --activation $ACTIVATION \
    --message-hidden-dim $MESSAGE_HIDDEN_DIM \
    --ffn-hidden-dim $FFN_HIDDEN_DIM \
    --ffn-num-layers $FFN_NUM_LAYERS \
    --depth $DEPTH \
    --dropout $QED_DROPOUT \
    --aggregation mean \
    --init-lr $INITIAL_LR \
    --max-lr $MAX_LR \
    --final-lr $FINAL_LR \
    --warmup-epochs $WARMUP_EPOCHS \
    --metrics rmse r2 \
    --split-sizes 0.8 0.1 0.1 \
    --save-smiles-splits \
    --data-seed 0 \
    --pytorch-seed 0

echo ""
echo "QED model trained"
echo ""

echo "=================================================="
echo "[2/2] Training SA model (evidential learning)"
echo "=================================================="

# SA-specific hyperparameters from Table B.5
case $DATASET in
  qm9)
    SA_DROPOUT=0.15
    ;;
  zinc15)
    SA_DROPOUT=0.0
    ;;
  pubchem)
    SA_DROPOUT=0.1
    ;;
  *)
    SA_DROPOUT=0.0
    ;;
esac

SA_V_KL=5e-3  # Same for all datasets

"$CHEMPROP" train \
    -i "$DATA_DIR/sa_train.csv" \
    -o "$OUTPUT_DIR/sa" \
    --smiles-columns smiles \
    --target-columns sa \
    --task-type regression-evidential \
    --loss-function evidential \
    --v-kl $SA_V_KL \
    --epochs $EPOCHS \
    --batch-size $BATCH_SIZE \
    --accelerator $ACCELERATOR \
    --devices $DEVICES \
    --activation $ACTIVATION \
    --message-hidden-dim $MESSAGE_HIDDEN_DIM \
    --ffn-hidden-dim $FFN_HIDDEN_DIM \
    --ffn-num-layers $FFN_NUM_LAYERS \
    --depth $DEPTH \
    --dropout $SA_DROPOUT \
    --aggregation mean \
    --init-lr $INITIAL_LR \
    --max-lr $MAX_LR \
    --final-lr $FINAL_LR \
    --warmup-epochs $WARMUP_EPOCHS \
    --metrics rmse r2 \
    --split-sizes 0.8 0.1 0.1 \
    --save-smiles-splits \
    --data-seed 0 \
    --pytorch-seed 0

echo ""
echo "SA model trained"
echo ""

echo "=================================================="
echo "Training Complete! "
echo "=================================================="
echo ""
echo "Dataset: $DATASET"
echo "Total models: 2 (QED + SA)"
echo "Task type: regression-evidential"
echo ""
echo "Model files:"
echo "  QED: $OUTPUT_DIR/qed/model_0/best.pt"
echo "  SA:  $OUTPUT_DIR/sa/model_0/best.pt"
echo ""
echo "Evidential learning provides:"
echo "  - Predictive mean (μ)"
echo "  - Aleatoric uncertainty (σ²_aleatoric)"
echo "  - Epistemic uncertainty (σ²_epistemic)"
echo "  - Total uncertainty: σ²_total = σ²_aleatoric + σ²_epistemic"
echo ""
echo "Usage in GEMINI-Mol:"
echo ""
echo "  conda activate gemini-mol"
echo ""
echo "  python -m gemini_mol.cli.generate \\"
echo "    --model-path outputs/best_model.pth \\"
echo "    --config configs/train-config.yaml \\"
echo "    --use-surrogate-models \\"
echo "    --chemprop-qed $OUTPUT_DIR/qed/model_0/best.pt \\"
echo "    --chemprop-sa $OUTPUT_DIR/sa/model_0/best.pt \\"
echo "    --objective-weights '{\"binding\":0.4,\"qed\":0.3,\"sa\":0.2,\"admet\":0.1}'"
echo ""
echo "=================================================="
