#!/bin/bash

echo "Setting up environment for original LLaMA3 training..."

# Create virtual environment via uv
uv venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Done

echo "Environment ready. To train:"
echo "python train.py --config config.yaml"
echo "To view logs: tensorboard --logdir ./logs"