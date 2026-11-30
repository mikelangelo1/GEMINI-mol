#!/bin/bash
# Download ZINC15 3D lead-like molecules matching paper criteria
#
# Filters:
# - 3D structures (SDF format)
# - Lead-like: MW 250-400 Da
# - Mid-range LogP: 1-4
# - Neutral charge (0)
# - In-stock and purchasable
# - Standard reactivity
#
# Target: ~200K molecules (paper used 198,626)

set -e

OUTPUT_DIR="data/chemprop_source/zinc15"
mkdir -p "$OUTPUT_DIR"

echo "=========================================================="
echo "ZINC15 Lead-Like Molecules Download"
echo "=========================================================="
echo ""
echo "Criteria:"
echo "  - MW: 250-400 Da (lead-like)"
echo "  - LogP: 1-4 (mid-range)"
echo "  - Charge: Neutral (0)"
echo "  - Availability: In-stock"
echo "  - Reactivity: Standard"
echo ""
echo "Target: ~200,000 molecules"
echo ""

# ZINC15 3D tranche naming:
# Format: {MW}{LogP}{optional_filters}.sdf.gz
# MW:  C=200-250, D=250-300, E=300-350, F=350-400, G=400-450
# LogP: B=0-1, C=1-2, D=2-3, E=3-4, F=4-5
# Default = neutral, standard reactivity, in-stock

# Base URL for ZINC15 3D tranches
BASE_URL="https://zinc15.docking.org/3D"

# Lead-like tranches (MW 250-400, LogP 1-4)
# Selected to get ~200K total molecules
TRANCHES=(
    # MW 250-300 Da (D), LogP 1-4 (C-E)
    "DCBB"  # MW:250-300, LogP:1-2, RBONDS:2-4  (~15K)
    "DCBC"  # MW:250-300, LogP:1-2, RBONDS:4-6  (~12K)
    "DDBB"  # MW:250-300, LogP:2-3, RBONDS:2-4  (~18K)
    "DDBC"  # MW:250-300, LogP:2-3, RBONDS:4-6  (~14K)
    "DDBD"  # MW:250-300, LogP:2-3, RBONDS:6-8  (~10K)
    "DEBB"  # MW:250-300, LogP:3-4, RBONDS:2-4  (~12K)
    "DEBC"  # MW:250-300, LogP:3-4, RBONDS:4-6  (~9K)

    # MW 300-350 Da (E), LogP 1-4 (C-E)
    "ECBB"  # MW:300-350, LogP:1-2, RBONDS:2-4  (~10K)
    "ECBC"  # MW:300-350, LogP:1-2, RBONDS:4-6  (~8K)
    "EDBB"  # MW:300-350, LogP:2-3, RBONDS:2-4  (~13K)
    "EDBC"  # MW:300-350, LogP:2-3, RBONDS:4-6  (~11K)
    "EDBD"  # MW:300-350, LogP:2-3, RBONDS:6-8  (~8K)
    "EEBB"  # MW:300-350, LogP:3-4, RBONDS:2-4  (~11K)
    "EEBC"  # MW:300-350, LogP:3-4, RBONDS:4-6  (~9K)

    # MW 350-400 Da (F), LogP 2-4 (D-E)
    "FDBB"  # MW:350-400, LogP:2-3, RBONDS:2-4  (~10K)
    "FDBC"  # MW:350-400, LogP:2-3, RBONDS:4-6  (~8K)
    "FDBD"  # MW:350-400, LogP:2-3, RBONDS:6-8  (~7K)
    "FEBB"  # MW:350-400, LogP:3-4, RBONDS:2-4  (~9K)
    "FEBC"  # MW:350-400, LogP:3-4, RBONDS:4-6  (~8K)
    "FEBD"  # MW:350-400, LogP:3-4, RBONDS:6-8  (~6K)
)

# Track download statistics
total_downloaded=0
total_failed=0
total_size=0

echo "Downloading ${#TRANCHES[@]} tranches..."
echo ""

for tranche in "${TRANCHES[@]}"; do
    url="${BASE_URL}/${tranche}.sdf.gz"
    output_file="${OUTPUT_DIR}/${tranche}.sdf.gz"

    # Skip if already downloaded
    if [ -f "$output_file" ]; then
        size=$(stat -f%z "$output_file" 2>/dev/null || stat -c%s "$output_file" 2>/dev/null || echo 0)
        size_mb=$((size / 1024 / 1024))
        echo "$tranche already downloaded (${size_mb}MB)"
        total_downloaded=$((total_downloaded + 1))
        total_size=$((total_size + size))
        continue
    fi

    echo "Downloading: $tranche"
    echo "  URL: $url"

    # Download with wget (resume support, retry on failure)
    if wget -c --timeout=300 --tries=5 --retry-connrefused \
            --progress=bar:force -O "$output_file" "$url" 2>&1 | \
            grep --line-buffered "%" | \
            sed -u 's/.*\([0-9]\+%\).*\([0-9.]\+[KMG]\).*/  \1 (\2)/'; then

        size=$(stat -f%z "$output_file" 2>/dev/null || stat -c%s "$output_file" 2>/dev/null || echo 0)
        size_mb=$((size / 1024 / 1024))

        if [ $size -gt 1000 ]; then
            echo "  Downloaded successfully (${size_mb}MB)"
            total_downloaded=$((total_downloaded + 1))
            total_size=$((total_size + size))
        else
            echo "  Download failed or file too small"
            rm -f "$output_file"
            total_failed=$((total_failed + 1))
        fi
    else
        echo "  Failed to download (may not exist or server error)"
        rm -f "$output_file"
        total_failed=$((total_failed + 1))
    fi

    echo ""
done

echo "=========================================================="
echo "Download Summary"
echo "=========================================================="
echo "Successfully downloaded: $total_downloaded/${#TRANCHES[@]} tranches"
echo "Failed downloads: $total_failed"

total_size_mb=$((total_size / 1024 / 1024))
echo "Total size: ${total_size_mb}MB"
echo "Location: $OUTPUT_DIR"
echo ""

# Count molecules in downloaded files
if [ $total_downloaded -gt 0 ]; then
    echo "Counting molecules in downloaded files..."
    total_mols=0

    for gz_file in "$OUTPUT_DIR"/*.sdf.gz; do
        if [ -f "$gz_file" ]; then
            filename=$(basename "$gz_file")
            # Count molecule delimiters in SDF format
            mols=$(zcat "$gz_file" 2>/dev/null | grep -c '^$$$$' || echo 0)

            if [ $mols -gt 0 ]; then
                total_mols=$((total_mols + mols))
                echo "  $filename: $mols molecules"
            fi
        fi
    done

    echo ""
    echo "Total molecules: ~$total_mols"
    echo ""

    if [ $total_mols -ge 150000 ]; then
        echo "Target met! Downloaded sufficient molecules for training"
    else
        echo "Downloaded $total_mols molecules (target: ~200K)"
        echo "   You may want to download additional tranches"
        echo ""
        echo "Suggested additional tranches:"
        echo "  - DCBA (MW:250-300, LogP:1-2, RBONDS:0-2)"
        echo "  - DDBA (MW:250-300, LogP:2-3, RBONDS:0-2)"
        echo "  - GEBB (MW:400-450, LogP:3-4, RBONDS:2-4)"
    fi
else
    echo "No files downloaded successfully"
    echo ""
    echo "Troubleshooting:"
    echo "  1. Check internet connection"
    echo "  2. Verify ZINC15 server is accessible:"
    echo "     curl -I https://zinc15.docking.org/3D/DDBB.sdf.gz"
    echo "  3. Try downloading a single tranche manually:"
    echo "     wget https://zinc15.docking.org/3D/DDBB.sdf.gz"
fi

echo ""
echo "=========================================================="
echo ""
echo "Next step:"
echo "  python scripts/download_and_prepare_zinc_data.py \\"
echo "    --source zinc15 \\"
echo "    --output-dir data/chemprop_training_zinc15 \\"
echo "    --max-molecules 200000"
echo ""
