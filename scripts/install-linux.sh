#!/usr/bin/env bash
set -euo pipefail
python3 -m pip install --upgrade pip
python3 -m pip install .
echo 'NetGPU installed. Install a compatible CUDA-enabled PyTorch build separately if this host has an NVIDIA GPU.'
