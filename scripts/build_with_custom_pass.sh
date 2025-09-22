 #!/bin/bash

# Build ms_custom_ops with custom_pass
# Usage: ./scripts/build_with_custom_pass.sh

set -e

echo "=== Building ms_custom_ops with custom_pass ==="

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

# Clean previous builds
echo "Cleaning previous builds..."
rm -rf build/
rm -rf *.egg-info/

# Build project
echo "Building ms_custom_ops with custom_pass integration..."
python3 setup.py build_ext --inplace

echo "=== Build completed successfully! ==="
echo ""
echo "Build artifacts:"
echo "  - ms_custom_ops.so: Main extension module"
echo "  - libcustom_pass.so: Custom pass library"
echo "  - include/custom_pass/: Custom pass headers"
echo ""
echo "To install: python3 setup.py install"
echo "To test: python3 -c 'import ms_custom_ops; print(\"Import successful!\")'"