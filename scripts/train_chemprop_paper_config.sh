#!/bin/bash
# Train Chemprop models using paper's exact configuration
# Based on Table B.3 from the paper
#
# Dataset sizes:
#   ZINC15: 198,626 molecules (158,900 train / 19,862 val / 19,864 test)
#   QM9: 132,251 molecules (105,800 train / 13,225 val / 13,226 test)
#   PubChem: 444,287 molecules (355,429 train / 44,428 val / 44,430 test)

set -e

echo "=================================================="
echo "Chemprop Training - Paper Configuration"
echo "=================================================="
echo ""
echo "This script trains 6 models (QED×3 + SA×3)"
echo "matching the paper's dataset distribution."
echo ""

# Parse arguments
DATASET=${1:-qm9}  # Default to QM9

case $DATASET in
  qm9)
    echo "Dataset: QM9 (132,251 molecules)"
    MAX_MOLECULES=135000  # Slightly more to account for filtering
    ;;
  zinc15)
    echo "Dataset: ZINC15 (198,626 molecules) Paper's choice"
    MAX_MOLECULES=200000
    ;;
  pubchem)
    echo "Dataset: PubChem (444,287 molecules)"
    MAX_MOLECULES=450000
    ;;
  *)
    echo "Unknown dataset: $DATASET"
    echo "Usage: $0 [qm9|zinc15|pubchem]"
    exit 1
    ;;
esac

echo ""
echo "=================================================="
echo "Step 1: Preparing training data"
echo "=================================================="

# Prepare data if needed
if [ ! -f "data/chemprop_training/qed_train.csv" ]; then
    echo "Downloading and preparing $DATASET dataset..."

    python scripts/download_and_prepare_zinc_data.py \
      --source $DATASET \
      --output-dir data/chemprop_training \
      --max-molecules $MAX_MOLECULES \
      --train-split 0.8 \
      --val-split 0.1

    echo "Data preparation complete"
else
    echo "Training data already exists, skipping download"
fi

echo ""
echo "=================================================="
echo "Step 2: Training Chemprop models (6 models total)"
echo "=================================================="

# Configuration
DATA_DIR="data/chemprop_training"
OUTPUT_DIR="models/chemprop_surrogates"
EPOCHS=30
ENSEMBLE_SIZE=3  # 3 models per property (6 total)

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo ""
echo "[1/2] Training QED ensemble (3 models)..."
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
    --save_smiles_splits

echo ""
echo "QED ensemble trained (3 models)"
echo ""

echo "[2/2] Training SA ensemble (3 models)..."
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
    --save_smiles_splits

echo ""
echo "SA ensemble trained (3 models)"
echo ""

echo "=================================================="
echo "Training Complete! "
echo "=================================================="
echo ""
echo "Dataset: $DATASET"
echo "Total models: 6 (QED×3 + SA×3)"
echo ""
echo "Model locations:"
echo "  QED models:"
echo "    - $OUTPUT_DIR/qed/fold_0/model_0/model.pt"
echo "    - $OUTPUT_DIR/qed/fold_0/model_1/model.pt"
echo "    - $OUTPUT_DIR/qed/fold_0/model_2/model.pt"
echo "  SA models:"
echo "    - $OUTPUT_DIR/sa/fold_0/model_0/model.pt"
echo "    - $OUTPUT_DIR/sa/fold_0/model_1/model.pt"
echo "    - $OUTPUT_DIR/sa/fold_0/model_2/model.pt"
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
