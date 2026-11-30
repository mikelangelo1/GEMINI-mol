#!/bin/bash
# Download ZINC22 lead-like molecules using rsync
#
# Criteria:
# - Lead-like: Heavy atoms 15-20 (typical MW 250-350)
# - Mid-range LogP: 1-4
# - Neutral charge: 0 (N in ZINC22 naming)
# - Format: SMILES (.smi.gz files are smallest)
#
# Target: ~200K molecules

set -e

OUTPUT_DIR="data/chemprop_source/zinc15"
mkdir -p "$OUTPUT_DIR"

echo "=========================================================="
echo "ZINC22 Lead-Like Molecules Download (rsync)"
echo "=========================================================="
echo ""
echo "Criteria:"
echo "  - Heavy atoms: 15-20 (lead-like size)"
echo "  - LogP: 1.0-4.0 (mid-range)"
echo "  - Charge: Neutral (0)"
echo "  - Format: SMILES"
echo ""
echo "Target: ~200,000 molecules"
echo ""

# ZINC22 naming convention:
# H?? = Heavy atom count (15-20 for lead-like)
# P??? = LogP * 100 (P100-P400 for LogP 1.0-4.0)
# Charge: N = neutral (0)
# Format: .smi.gz (SMILES, smallest)

# Lead-like heavy atom counts to download
# H16-H19 with LogP 1.0-4.0
HEAVY_ATOMS=(
    "H16"  # 16 heavy atoms, ~MW 240-280
    "H17"  # 17 heavy atoms, ~MW 260-300
    "H18"  # 18 heavy atoms, ~MW 280-320
    "H19"  # 19 heavy atoms, ~MW 300-340
)

BASE_URL="rsync://files2.docking.org/ZINC22-2D"

total_downloaded=0
total_size=0

echo "Starting rsync downloads..."
echo ""

for hac in "${HEAVY_ATOMS[@]}"; do
    echo "----------------------------------------"
    echo "Downloading: $hac (LogP 1.0-3.99)"
    echo "----------------------------------------"

    # Create output subdirectory
    mkdir -p "$OUTPUT_DIR/$hac"

    # rsync pattern to download LogP 1.0-3.99 files
    # Pattern: H??P1??.smi.gz, H??P2??.smi.gz, H??P3??.smi.gz
    echo "Command: rsync -L -a --progress \\"
    echo "  --include='${hac}P1*.smi.gz' \\"
    echo "  --include='${hac}P2*.smi.gz' \\"
    echo "  --include='${hac}P3*.smi.gz' \\"
    echo "  --exclude='*' \\"
    echo "  $BASE_URL/$hac/ $OUTPUT_DIR/$hac/"
    echo ""

    # Download with rsync
    rsync -L -a --progress \
          --include="${hac}P1*.smi.gz" \
          --include="${hac}P2*.smi.gz" \
          --include="${hac}P3*.smi.gz" \
          --exclude="*" \
          "$BASE_URL/$hac/" \
          "$OUTPUT_DIR/$hac/"

    if [ $? -eq 0 ]; then
        # Count downloaded files
        n_files=$(find "$OUTPUT_DIR/$hac" -name "*.smi.gz" 2>/dev/null | wc -l)

        if [ $n_files -gt 0 ]; then
            size=$(du -sh "$OUTPUT_DIR/$hac" | cut -f1)
            echo "Downloaded $n_files files ($size)"
            total_downloaded=$((total_downloaded + n_files))
        else
            echo "No files downloaded for $hac"
        fi
    else
        echo "Failed to download $hac"
    fi

    echo ""
done

echo "=========================================================="
echo "Download Summary"
echo "=========================================================="
echo "Total files downloaded: $total_downloaded"

total_dir_size=$(du -sh "$OUTPUT_DIR" 2>/dev/null | cut -f1 || echo "0")
echo "Total size: $total_dir_size"
echo "Location: $OUTPUT_DIR"
echo ""

# Count molecules
if [ $total_downloaded -gt 0 ]; then
    echo "Counting molecules in downloaded files..."
    total_mols=0

    for smi_file in $(find "$OUTPUT_DIR" -name "*.smi.gz" 2>/dev/null); do
        # Count lines in SMILES files
        n_mols=$(zcat "$smi_file" 2>/dev/null | wc -l || echo 0)
        total_mols=$((total_mols + n_mols))
    done

    echo "Total molecules: ~$total_mols"
    echo ""

    if [ $total_mols -ge 150000 ]; then
        echo "Target achieved! Downloaded sufficient molecules"
    else
        echo "Downloaded $total_mols molecules (target: ~200K)"
        echo ""
        echo "To download more, add these tranches:"
        echo "  - H15/H15P200 (smaller molecules)"
        echo "  - H20/H20P200 (larger molecules)"
        echo "  - H19/H19P100 (lower LogP)"
    fi
else
    echo "No files downloaded"
    echo ""
    echo "Troubleshooting:"
    echo "  1. Check if rsync is installed: rsync --version"
    echo "  2. Test connection: rsync rsync://files.docking.org/ZINC22-2D/"
    echo "  3. Check firewall settings for rsync (port 873)"
fi

echo ""
echo "=========================================================="
echo ""
echo "Next steps:"
echo "  1. Combine downloaded SMILES files:"
echo "     zcat $OUTPUT_DIR/*/*.smi.gz > $OUTPUT_DIR/zinc22_combined.smi"
echo ""
echo "  2. Prepare training data:"
echo "     python scripts/download_and_prepare_zinc_data.py \\"
echo "       --source zinc15 \\"
echo "       --output-dir data/chemprop_training_zinc15 \\"
echo "       --max-molecules 200000"
echo ""
