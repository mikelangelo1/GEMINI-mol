#!/bin/bash
#
# Example Script: Generate Reference Statistics with Different Subset Sizes
#
# This script demonstrates how to generate reference statistics for GEMINI-Mol
# with different subset sizes and compare them.
#

set -e  # Exit on error

# Configuration
DATASET_PATH="data"  # LMDB files are directly in data/ directory
BASE_OUTPUT_DIR="outputs/reference_statistics"
ORIGINAL_STATS="gemini_mol/infra/tools"

# Create base output directory
mkdir -p "$BASE_OUTPUT_DIR"

echo "================================================================================"
echo "GEMINI-Mol Reference Statistics Generation Examples"
echo "================================================================================"
echo ""
echo "Dataset: $DATASET_PATH"
echo "Output: $BASE_OUTPUT_DIR"
echo ""

# ============================================================================
# Example 1: Reproduce Original Statistics (100K molecules)
# ============================================================================

echo "Example 1: Reproduce Original Statistics (100K molecules)"
echo "--------------------------------------------------------------------------------"
echo "This generates statistics from 100K molecules (same as original) and"
echo "compares with existing statistics to validate reproduction."
echo ""

python ./generate_reference_statistics.py \
    --dataset-path "$DATASET_PATH" \
    --subset-size 100000 \
    --output-dir "$BASE_OUTPUT_DIR/stats_100k" \
    --compare-with "$ORIGINAL_STATS" \
    --seed 42

echo ""
echo "Example 1 complete"
echo "   Output: $BASE_OUTPUT_DIR/stats_100k"
echo "   Expected JS divergence: < 0.01 (very similar)"
echo ""
echo "Press Enter to continue to Example 2..."
read

# ============================================================================
# Example 2: Smaller Subset for Fast Iteration (50K molecules)
# ============================================================================

echo ""
echo "Example 2: Smaller Subset for Fast Iteration (50K molecules)"
echo "--------------------------------------------------------------------------------"
echo "This generates statistics from 50K molecules for faster development cycles."
echo ""

python scripts/generate_reference_statistics.py \
    --dataset-path "$DATASET_PATH" \
    --subset-size 50000 \
    --output-dir "$BASE_OUTPUT_DIR/stats_50k" \
    --compare-with "$BASE_OUTPUT_DIR/stats_100k" \
    --seed 42

echo ""
echo "Example 2 complete"
echo "   Output: $BASE_OUTPUT_DIR/stats_50k"
echo "   Expected JS divergence: < 0.05 (similar, some variance due to smaller N)"
echo ""
echo "Press Enter to continue to Example 3..."
read

# ============================================================================
# Example 3: Larger Subset for Production (200K molecules)
# ============================================================================

echo ""
echo "Example 3: Larger Subset for Production (200K molecules)"
echo "--------------------------------------------------------------------------------"
echo "This generates statistics from 200K molecules for more robust production use."
echo "WARNING: This may take ~100 minutes and require 20GB memory."
echo ""
echo "Skip this example? (y/N)"
read -r skip_example3

if [[ "$skip_example3" != "y" && "$skip_example3" != "Y" ]]; then
    python scripts/generate_reference_statistics.py \
        --dataset-path "$DATASET_PATH" \
        --subset-size 200000 \
        --output-dir "$BASE_OUTPUT_DIR/stats_200k" \
        --compare-with "$BASE_OUTPUT_DIR/stats_100k" \
        --seed 42

    echo ""
    echo "Example 3 complete"
    echo "   Output: $BASE_OUTPUT_DIR/stats_200k"
    echo "   Expected JS divergence: < 0.02 (very similar, more robust)"
else
    echo "Skipped Example 3"
fi

echo ""
echo "Press Enter to continue to Example 4..."
read

# ============================================================================
# Example 4: Multiple Random Seeds for Robustness Testing
# ============================================================================

echo ""
echo "Example 4: Multiple Random Seeds for Robustness Testing"
echo "--------------------------------------------------------------------------------"
echo "This generates statistics with 3 different random seeds to assess variance."
echo ""

SEEDS=(42 123 999)
for seed in "${SEEDS[@]}"; do
    echo "Generating with seed $seed..."
    python scripts/generate_reference_statistics.py \
        --dataset-path "$DATASET_PATH" \
        --subset-size 50000 \
        --output-dir "$BASE_OUTPUT_DIR/stats_50k_seed${seed}" \
        --seed "$seed"
    echo ""
done

# Compare seed variance
echo "Comparing statistics from different seeds..."
echo ""
echo "Seed 123 vs Seed 42:"
python scripts/generate_reference_statistics.py \
    --dataset-path "$DATASET_PATH" \
    --subset-size 50000 \
    --output-dir "$BASE_OUTPUT_DIR/stats_50k_seed123_comparison" \
    --compare-with "$BASE_OUTPUT_DIR/stats_50k_seed42" \
    --seed 123

echo ""
echo "Example 4 complete"
echo "   Outputs: $BASE_OUTPUT_DIR/stats_50k_seed*"
echo "   Expected JS divergence: < 0.05 (random sampling variance)"
echo ""

# ============================================================================
# Summary and Recommendations
# ============================================================================

echo ""
echo "================================================================================"
echo "Summary of Generated Statistics"
echo "================================================================================"
echo ""

# List all generated statistics
echo "Generated statistics directories:"
find "$BASE_OUTPUT_DIR" -name "metadata.json" -exec dirname {} \; | sort

echo ""
echo "To view atom type distribution:"
echo "  cat $BASE_OUTPUT_DIR/stats_100k/eval_atom_type.py"
echo ""
echo "To view functional groups:"
echo "  cat $BASE_OUTPUT_DIR/stats_100k/eval_fg_type.py"
echo ""
echo "To view metadata:"
echo "  cat $BASE_OUTPUT_DIR/stats_100k/metadata.json"
echo ""

echo "================================================================================"
echo "Recommendations"
echo "================================================================================"
echo ""
echo "1. For Development:"
echo "   Use stats_50k for faster iteration and testing"
echo "   cp -r $BASE_OUTPUT_DIR/stats_50k/* gemini_mol/infra/tools/"
echo ""
echo "2. For Production:"
echo "   Use stats_100k (validated baseline) or stats_200k (more robust)"
echo "   cp -r $BASE_OUTPUT_DIR/stats_200k/* gemini_mol/infra/tools/"
echo ""
echo "3. Before Deployment:"
echo "   a. Check JS divergence < 0.05 compared to original"
echo "   b. Test molecule generation with new statistics"
echo "   c. Validate that molecule quality metrics are stable"
echo "   d. Document the change in your experiment notes"
echo ""
echo "4. Backup Current Statistics:"
echo "   cp -r gemini_mol/infra/tools gemini_mol/infra/tools.backup_$(date +%Y%m%d)"
echo ""

echo "================================================================================"
echo "Examples Complete!"
echo "================================================================================"
echo ""
echo "For more information, see:"
echo "  - REFERENCE_STATISTICS_GENERATION_GUIDE.md"
echo "  - HOW_REFERENCE_STATISTICS_WERE_GENERATED.md"
echo ""
