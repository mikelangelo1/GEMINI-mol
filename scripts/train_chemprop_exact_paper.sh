#!/bin/bash
# Train Chemprop models using EXACT hyperparameters from Table B.5
#
# Paper: "Uncertainty-Aware Multi-Objective RL-Guided Diffusion Models"
# Reference: Table B.5 - Hyperparameters for surrogate models
#
# Key findings:
#   - ensemble_size = 1 (not 3 or 5!)
#   - loss_function = evidential (for uncertainty quantification)
#   - activation = PReLU
#   - epochs = 40
#
# Total models: 2 (QED + SA) - TankBind handles binding separately

set -e

echo "=================================================="
echo "Chemprop Training - Exact Paper Configuration"
echo "Table B.5 Hyperparameters"
echo "=================================================="

# Parse arguments
DATASET=${1:-qm9}

# Configuration from Table B.5
DATA_DIR="data/chemprop_training"
OUTPUT_DIR="models/chemprop_surrogates"

# Hyperparameters from Table B.5 (same across all datasets)
ACTIVATION="PReLU"
BATCH_SIZE=64
EPOCHS=40
ENSEMBLE_SIZE=1  # Paper uses 1 model per property, NOT ensembles!
LOSS_FUNCTION="evidential"
HIDDEN_SIZE=300
FFN_HIDDEN_SIZE=300
FFN_NUM_LAYERS=2
INITIAL_LR=1e-4
MAX_LR=3e-3
FINAL_LR=1e-5
WARMUP_EPOCHS=2

# Check CUDA compatibility
if command -v nvidia-smi &> /dev/null; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1)
    echo "GPU detected: $GPU_NAME"
    echo "   Using GPU for training"
    USE_CUDA=""
else
    echo "No GPU detected, using CPU"
    USE_CUDA="--no-cuda"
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
echo "  Ensemble size: $ENSEMBLE_SIZE (1 model per property)"
echo "  Loss function: $LOSS_FUNCTION (evidential learning)"
echo "  Activation: $ACTIVATION"
echo "  Batch size: $BATCH_SIZE"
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
    QED_EVIDENTIAL_REG=5e-3
    ;;
  zinc15)
    QED_DROPOUT=0.0
    QED_EVIDENTIAL_REG=5e-3
    ;;
  pubchem)
    QED_DROPOUT=0.0
    QED_EVIDENTIAL_REG=1e-2  # PubChem uses higher regularization
    ;;
  *)
    QED_DROPOUT=0.0
    QED_EVIDENTIAL_REG=5e-3
    ;;
esac

chemprop_train \
    --data_path "$DATA_DIR/qed_train.csv" \
    --separate_val_path "$DATA_DIR/qed_val.csv" \
    --separate_test_path "$DATA_DIR/qed_test.csv" \
    --dataset_type regression \
    --save_dir "$OUTPUT_DIR/qed" \
    --epochs $EPOCHS \
    --ensemble_size $ENSEMBLE_SIZE \
    --num_workers 4 \
    --batch_size $BATCH_SIZE \
    --activation "$ACTIVATION" \
    --hidden_size $HIDDEN_SIZE \
    --ffn_hidden_size $FFN_HIDDEN_SIZE \
    --ffn_num_layers $FFN_NUM_LAYERS \
    --dropout $QED_DROPOUT \
    --loss_function $LOSS_FUNCTION \
    --evidential_regularization $QED_EVIDENTIAL_REG \
    --init_lr $INITIAL_LR \
    --max_lr $MAX_LR \
    --final_lr $FINAL_LR \
    --warmup_epochs $WARMUP_EPOCHS \
    --aggregation mean \
    --metric rmse \
    --save_smiles_splits \
    $USE_CUDA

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

SA_EVIDENTIAL_REG=5e-3  # Same for all datasets

chemprop_train \
    --data_path "$DATA_DIR/sa_train.csv" \
    --separate_val_path "$DATA_DIR/sa_val.csv" \
    --separate_test_path "$DATA_DIR/sa_test.csv" \
    --dataset_type regression \
    --save_dir "$OUTPUT_DIR/sa" \
    --epochs $EPOCHS \
    --ensemble_size $ENSEMBLE_SIZE \
    --num_workers 4 \
    --batch_size $BATCH_SIZE \
    --activation "$ACTIVATION" \
    --hidden_size $HIDDEN_SIZE \
    --ffn_hidden_size $FFN_HIDDEN_SIZE \
    --ffn_num_layers $FFN_NUM_LAYERS \
    --dropout $SA_DROPOUT \
    --loss_function $LOSS_FUNCTION \
    --evidential_regularization $SA_EVIDENTIAL_REG \
    --init_lr $INITIAL_LR \
    --max_lr $MAX_LR \
    --final_lr $FINAL_LR \
    --warmup_epochs $WARMUP_EPOCHS \
    --aggregation mean \
    --metric rmse \
    --save_smiles_splits \
    $USE_CUDA

echo ""
echo "SA model trained"
echo ""

echo "=================================================="
echo "Training Complete! "
echo "=================================================="
echo ""
echo "Dataset: $DATASET"
echo "Total models: 2 (QED + SA)"
echo "Loss function: evidential (uncertainty-aware)"
echo ""
echo "Model files:"
echo "  QED: $OUTPUT_DIR/qed/fold_0/model_0/model.pt"
echo "  SA:  $OUTPUT_DIR/sa/fold_0/model_0/model.pt"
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
echo "    --chemprop-qed $OUTPUT_DIR/qed/fold_0/model_0/model.pt \\"
echo "    --chemprop-sa $OUTPUT_DIR/sa/fold_0/model_0/model.pt \\"
echo "    --objective-weights '{\"binding\":0.4,\"qed\":0.3,\"sa\":0.2,\"admet\":0.1}'"
echo ""
echo "=================================================="
