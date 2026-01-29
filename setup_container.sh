#!/bin/sh

# Update package list
apt update

# essentials
apt install -y wget htop tree tmux

# libraries
apt install -y libxcb1 libgl1 libglib2.0-0

# INFO: xformers 18 req but skip since we only do inference on samv2

# Install these specific Python packages
pip install huggingface-hub==0.36.0 tokenizers==0.21.1 transformers==4.55.4
