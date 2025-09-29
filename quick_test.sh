#!/bin/bash
# Quick test script - verifies basic functionality

echo "=================================="
echo "MPC Quick Test Script"
echo "=================================="
echo ""

# Check if we're in the right directory
if [ ! -f "demo.py" ]; then
    echo "❌ Error: demo.py not found. Are you in the project root?"
    exit 1
fi

echo "✓ Found demo.py"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3."
    exit 1
fi

echo "✓ Python 3 found: $(python3 --version)"
echo ""

# Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt

if [ $? -ne 0 ]; then
    echo "❌ Failed to install dependencies"
    exit 1
fi

echo "✓ Dependencies installed"
echo ""

# Run quick test
echo "Running quick demo..."
echo "=================================="
python3 demo.py --quick --no-tests

if [ $? -eq 0 ]; then
    echo ""
    echo "=================================="
    echo "✅ SUCCESS! Everything is working!"
    echo "=================================="
    echo ""
    echo "Next steps:"
    echo "  • Run full demo: python3 demo.py"
    echo "  • Try examples individually: python3 examples/simple_pendulum.py"
    echo "  • Open tutorial: jupyter notebook notebooks/mpc_tutorial.ipynb"
else
    echo ""
    echo "=================================="
    echo "❌ Test failed. Check the error messages above."
    echo "=================================="
    exit 1
fi
