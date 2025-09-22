 #!/bin/bash

# Build MindSpore custom_plugin_pass plugin library
# Usage: ./scripts/build_plugin_pass.sh

set -e

echo "=== Building MindSpore Custom Plugin Pass ==="

# Check if in correct directory
if [ ! -f "setup.py" ]; then
    echo "Error: Please run this script from the ms_custom_ops root directory"
    exit 1
fi

# Check if custom_pass directory exists
if [ ! -d "ccsrc/custom_pass" ]; then
    echo "Error: custom_pass directory not found"
    exit 1
fi

# Set build directory
BUILD_DIR="build/plugin_pass"
CUSTOM_PASS_DIR="ccsrc/custom_pass"

echo "Building custom_pass as dynamic library..."

# Create build directory
mkdir -p $BUILD_DIR

# Build dynamic library
cd $BUILD_DIR
cmake -S ../../$CUSTOM_PASS_DIR -B . \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_INSTALL_PREFIX=./install

make -j$(nproc)

echo "=== Plugin Pass Library Built Successfully! ==="
echo ""
echo "Build artifacts:"
echo "  - $BUILD_DIR/libcustom_pass.so: Plugin library"
echo "  - $BUILD_DIR/install/include/: Header files"
echo ""
echo "To use as MindSpore plugin:"
echo "  1. Copy libcustom_pass.so to your MindSpore plugin directory"
echo "  2. Set MINDSPORE_PLUGIN_PATH environment variable"
echo "  3. Import and use in your MindSpore custom pass"