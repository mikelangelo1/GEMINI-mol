#!/bin/bash
# Complete data preparation pipeline for CrossDocked v1.2

set -e

echo "CrossDocked v1.2 Data Preparation Pipeline"
echo "=========================================="
echo ""

# Configuration
SOURCE_DIR="data/CrossDocked2020_v1.2"
CLEANED_DIR="data/crossdocked_v1.2_rmsd1.0"
POCKET_DIR="data/crossdocked_v1.2_rmsd1.0_pocket10"
RMSD_THRESHOLD=1.0
POCKET_RADIUS=10.0

# Step 1: Clean and filter by RMSD
echo "Step 1: Cleaning and filtering dataset (RMSD < ${RMSD_THRESHOLD})"
echo "This may take 1-2 hours..."
echo ""

conda run -n gemini-mol python scripts/clean_crossdocked_v1.2.py \
  --source "$SOURCE_DIR" \
  --dest "$CLEANED_DIR" \
  --rmsd_thr "$RMSD_THRESHOLD" \
  --types_file "$SOURCE_DIR/types/cdonly_it2_tt_v1.2_0_train0.types"

echo ""
echo "Step 1 complete!"
echo ""

# Step 2: Extract binding pockets
echo "Step 2: Extracting binding pockets (radius ${POCKET_RADIUS}Å)"
echo "This may take 1-2 hours..."
echo ""

conda run -n gemini-mol python scripts/extract_pockets_v1.2.py \
  --source "$CLEANED_DIR" \
  --dest "$POCKET_DIR" \
  --pocket_radius "$POCKET_RADIUS"

echo ""
echo "Step 2 complete!"
echo ""

# Step 3: Process into LMDB
echo "Step 3: Processing into LMDB format"
echo "This may take 2-3 hours..."
echo ""

conda run -n gemini-mol python -m gemini_mol.data.dataset \
  --raw_path "$POCKET_DIR" \
  --config configs/train-fg-hybrid.yaml

echo ""
echo "Step 3 complete!"
echo ""

# Step 4: Verify atom distribution
echo "Step 4: Verifying atom type distribution"
echo ""

LMDB_PATH="${POCKET_DIR}_processed.lmdb"
if [ -f "$LMDB_PATH" ]; then
    conda run -n gemini-mol python check_atoms.py "$LMDB_PATH"
else
    echo "LMDB file not found at $LMDB_PATH"
    echo "Please check the processing step"
fi

echo ""
echo "=========================================="
echo "DATA PREPARATION COMPLETE!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Verify atom distribution shows ~67% carbon (not sulfur!)"
echo "2. Update training config to use: $POCKET_DIR"
echo "3. Start training with clean data"
