#!/bin/bash
# Train Chemprop models for QED and SA prediction
#
# Usage:
#   bash scripts/train_chemprop_qed_sa.sh

set -e

echo "=================================================="
echo "Training Chemprop QED/SA Surrogate Models"
echo "=================================================="

# Configuration
DATA_DIR="data/chemprop_training"
OUTPUT_DIR="models/chemprop_surrogates"
EPOCHS=30
ENSEMBLE_SIZE=3  # Train 3 models per property (6 total: QED×3 + SA×3)

# Check if training data exists
if [ ! -f "$DATA_DIR/qed_train.csv" ]; then
    echo "Training data not found at $DATA_DIR"
    echo "Run: python scripts/prepare_chemprop_qed_sa_data.py first"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo ""
echo "[1/2] Training QED model..."
echo "=================================================="

chemprop_train \
    --data_path "$DATA_DIR/qed_train.csv" \
    --separate_val_path "$DATA_DIR/qed_val.csv" \
    --separate_test_path "$DATA_DIR/qed_test.csv" \
    --dataset_type regression \
    --save_dir "$OUTPUT_DIR/qed" \
    --epochs $EPOCHS \
    --ensemble_size $ENSEMBLE_SIZE \
    --num_workers 4 \
    --batch_size 50 \
    --hidden_size 300 \
    --depth 3 \
    --dropout 0.1 \
    --aggregation mean \
    --metric rmse \
    --save_smiles_splits \
    --quiet

echo ""
echo "QED model trained: $OUTPUT_DIR/qed"
echo ""

echo "[2/2] Training SA model..."
echo "=================================================="

chemprop_train \
    --data_path "$DATA_DIR/sa_train.csv" \
    --separate_val_path "$DATA_DIR/sa_val.csv" \
    --separate_test_path "$DATA_DIR/sa_test.csv" \
    --dataset_type regression \
    --save_dir "$OUTPUT_DIR/sa" \
    --epochs $EPOCHS \
    --ensemble_size $ENSEMBLE_SIZE \
    --num_workers 4 \
    --batch_size 50 \
    --hidden_size 300 \
    --depth 3 \
    --dropout 0.1 \
    --aggregation mean \
    --metric rmse \
    --save_smiles_splits \
    --quiet

echo ""
echo "SA model trained: $OUTPUT_DIR/sa"
echo ""

echo "=================================================="
echo "Training Complete!"
echo "=================================================="
echo ""
echo "Model files:"
echo "  QED: $OUTPUT_DIR/qed/fold_0/model_0/model.pt"
echo "  SA:  $OUTPUT_DIR/sa/fold_0/model_0/model.pt"
echo ""
echo "To use in GEMINI-Mol:"
echo ""
echo "  python -m gemini_mol.cli.generate \\"
echo "    --model-path outputs/best_model.pth \\"
echo "    --config configs/train-config.yaml \\"
echo "    --use-surrogate-models \\"
echo "    --chemprop-qed $OUTPUT_DIR/qed/fold_0/model_0/model.pt \\"
echo "    --chemprop-sa $OUTPUT_DIR/sa/fold_0/model_0/model.pt \\"
echo "    --tankbind-model models/TankBind/saved_models/re_dock.pt"
echo ""
