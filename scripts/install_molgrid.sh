#!/bin/bash
# Install molgrid and Gnina for binding affinity prediction
# Requires: CUDA toolkit, CMake, Boost

set -e

echo "Installing molgrid and Gnina..."

# Check prerequisites
if ! command -v nvcc &> /dev/null; then
    echo "CUDA toolkit not found. Install with:"
    echo "   sudo apt install nvidia-cuda-toolkit"
    exit 1
fi

if ! command -v cmake &> /dev/null; then
    echo "CMake not found. Install with:"
    echo "   conda install cmake"
    exit 1
fi

# Create build directory
mkdir -p ~/gnina_build
cd ~/gnina_build

# 1. Install libmolgrid from source
echo "Building libmolgrid..."
if [ ! -d "libmolgrid" ]; then
    git clone https://github.com/gnina/libmolgrid.git
fi
cd libmolgrid
mkdir -p build && cd build

cmake .. \
    -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
    -DCUDA_ARCH_LIST="7.5;8.0;8.6" \
    -DPYTHON_EXECUTABLE=$(which python)

make -j$(nproc)
make install

# 2. Install Python bindings
cd ../python
pip install .

# 3. Verify installation
python -c "import molgrid; print('molgrid installed successfully')"

echo "Installation complete!"
echo ""
echo "Note: Gnina CNN models will be auto-downloaded on first use"
