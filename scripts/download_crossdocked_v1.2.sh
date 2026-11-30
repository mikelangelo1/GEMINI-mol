#!/bin/bash
# Download CrossDocked v1.2 dataset
# Source: https://bits.csb.pitt.edu/files/crossdock2020/v1.2/

set -e

BASE_URL="https://bits.csb.pitt.edu/files/crossdock2020/v1.2"
DATA_DIR="data/CrossDocked2020_v1.2"

# Create data directory
mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

echo "CrossDocked v1.2 Download Options:"
echo "1. Full dataset (recommended for production)"
echo "2. Downsampled dataset (faster, good for testing)"
echo ""
read -p "Select option (1 or 2): " OPTION

if [ "$OPTION" == "1" ]; then
    echo "Downloading FULL CrossDocked v1.2 dataset..."
    
    # Main dataset (structures)
    echo "Downloading CrossDocked2020_v1.2.tgz..."
    wget -c "${BASE_URL}/CrossDocked2020_v1.2.tgz"
    
    # Types file (atom types, features)
    echo "Downloading CrossDocked2020_v1.2_types.tar.gz..."
    wget -c "${BASE_URL}/CrossDocked2020_v1.2_types.tar.gz"
    
    # Molcache files (optional, for faster loading)
    echo "Downloading molcache files..."
    wget -c "${BASE_URL}/crossdock2020_1.2_lig.molcache2"
    wget -c "${BASE_URL}/crossdock2020_1.2_rec.molcache2"
    
    echo "Extracting files..."
    tar -xzf CrossDocked2020_v1.2.tgz
    tar -xzf CrossDocked2020_v1.2_types.tar.gz
    
elif [ "$OPTION" == "2" ]; then
    echo "Downloading DOWNSAMPLED CrossDocked v1.2 dataset..."
    
    # Downsampled types
    echo "Downloading downsampled_CrossDocked2020_v1.2_types.tar.gz..."
    wget -c "${BASE_URL}/downsampled_CrossDocked2020_v1.2_types.tar.gz"
    
    # Downsampled molcache
    echo "Downloading downsampled molcache files..."
    wget -c "${BASE_URL}/downsampled_crossdock2020_1.2_lig.molcache2"
    wget -c "${BASE_URL}/downsampled_crossdock2020_1.2_rec.molcache2"
    
    echo "Extracting files..."
    tar -xzf downsampled_CrossDocked2020_v1.2_types.tar.gz
    
else
    echo "Invalid option. Exiting."
    exit 1
fi

echo ""
echo "Download complete!"
echo "Data location: $(pwd)"
echo ""
echo "Next steps:"
echo "1. Verify atom type encoding with: conda run -n gemini-mol python ../../check_atoms.py <lmdb_path>"
echo "2. Process data if needed"
echo "3. Update training config to point to new data"
