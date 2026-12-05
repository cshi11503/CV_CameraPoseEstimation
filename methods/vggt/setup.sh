#!/bin/bash

set -e

# Navigate to the directory containing this script
cd "$(dirname "$0")"

# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Upgrade pip
python -m pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.8 support for RTX 5090
pip install torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128

# Install VGGT and project dependencies
pip install -r requirements.txt

echo "VGGT environment setup complete!"

# Verify installation
python -c "import torch; print('PyTorch:', torch.__version__)"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python -c "import torch; print('GPU:', torch.cuda.get_device_name(0))"
python -c "from vggt.models.vggt import VGGT; print('VGGT imported successfully')"
