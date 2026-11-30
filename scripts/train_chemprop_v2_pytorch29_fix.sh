#!/bin/bash
# Train Chemprop v2.2.1 models with PyTorch 2.9.1 compatibility fix
# Workaround: Use --split-sizes 0.8 0.2 0.0 to skip test set evaluation
# that fails with PyTorch 2.6+ weights_only security change

# Override with CHEMPROP=/path/to/chemprop if it is not on PATH.
CHEMPROP="${CHEMPROP:-chemprop}"

set -e

echo "=================================================="
echo "Chemprop v2 Training - PyTorch 2.9.1 Compatible"
echo "Table B.5 Hyperparameters"
echo "=================================================="

# Parse arguments
DATASET=${1:-qm9}

# Configuration from Table B.5
DATA_DIR="data/chemprop_training"
OUTPUT_DIR="models/chemprop_surrogates"

# Hyperparameters from Table B.5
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

# Check CUDA compatibility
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

# Check if training data exists
if [ ! -f "$DATA_DIR/qed_train.csv" ]; then
    echo "Training data not found in $DATA_DIR"
    exit 1
fi

echo ""
echo "Configuration:"
echo "  Dataset: $DATASET"
echo "  Epochs: $EPOCHS"
echo "  Task type: regression-evidential"
echo "  Loss function: $LOSS_FUNCTION"
echo "  Split: train=80%, val=20%, test=0% (PyTorch 2.9 fix)"
echo ""

mkdir -p "$OUTPUT_DIR"

echo "=================================================="
echo "[1/2] Training QED model"
echo "=================================================="

case $DATASET in
  qm9)
    QED_DROPOUT=0.0
    QED_V_KL=5e-3
    ;;
  zinc15)
    QED_DROPOUT=0.0
    QED_V_KL=5e-3
    ;;
  pubchem)
    QED_DROPOUT=0.0
    QED_V_KL=1e-2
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
    --split-sizes 0.8 0.2 0.0 \
    --save-smiles-splits \
    --data-seed 0 \
    --pytorch-seed 0

echo ""
echo "QED model trained"
echo ""

echo "=================================================="
echo "[2/2] Training SA model"
echo "=================================================="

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

SA_V_KL=5e-3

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
    --split-sizes 0.8 0.2 0.0 \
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
echo ""
echo "Model files:"
echo "  QED: $OUTPUT_DIR/qed/model_0/checkpoints/best*.ckpt"
echo "  SA:  $OUTPUT_DIR/sa/model_0/checkpoints/best*.ckpt"
echo ""
echo "Note: Test set evaluation skipped due to PyTorch 2.9.1"
echo "      Models can be evaluated separately using chemprop predict"
echo "=================================================="
