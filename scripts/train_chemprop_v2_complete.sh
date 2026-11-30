#!/bin/bash
# Complete Chemprop v2 training pipeline
# Downloads data + trains models with paper's exact hyperparameters
#
# Usage:
#   bash scripts/train_chemprop_v2_complete.sh qm9       # 132K molecules (~1.5 hours)
#   bash scripts/train_chemprop_v2_complete.sh zinc15    # 199K molecules (~2.5 hours) 
#   bash scripts/train_chemprop_v2_complete.sh pubchem   # 444K molecules (~5 hours)

set -e

DATASET=${1:-qm9}

echo "=================================================="
echo "Chemprop v2 Complete Training Pipeline"
echo "=================================================="
echo ""
echo "Dataset: $DATASET"
echo "Chemprop version: 2.2.1"
echo "Evidential learning: enabled"
echo ""

# Step 1: Download and prepare data (if needed)
if [ ! -f "data/chemprop_training/qed_train.csv" ]; then
    echo "=================================================="
    echo "Step 1: Downloading and preparing data"
    echo "=================================================="

    case $DATASET in
      qm9)
        MAX_MOLECULES=135000
        ;;
      zinc15)
        MAX_MOLECULES=200000
        ;;
      pubchem)
        MAX_MOLECULES=450000
        ;;
      *)
        echo "Unknown dataset: $DATASET"
        echo "Usage: $0 [qm9|zinc15|pubchem]"
        exit 1
        ;;
    esac

    python scripts/download_and_prepare_zinc_data.py \
      --source $DATASET \
      --output-dir data/chemprop_training \
      --max-molecules $MAX_MOLECULES \
      --train-split 0.8 \
      --val-split 0.1

    echo ""
    echo "Data preparation complete"
    echo ""
else
    echo "Training data already exists, skipping download"
    echo ""
fi

# Step 2: Train Chemprop models
echo "=================================================="
echo "Step 2: Training Chemprop models"
echo "=================================================="
echo ""

bash scripts/train_chemprop_v2_exact_paper.sh $DATASET

echo ""
echo "=================================================="
echo "Pipeline Complete! "
echo "=================================================="
