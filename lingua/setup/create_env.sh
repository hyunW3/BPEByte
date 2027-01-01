#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.

#SBATCH --job-name=env_creation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:00:00

# Exit immediately if a command exits with a non-zero status
set -e

# Start timer
start_time=$(date +%s)

# Get the current date
current_date=$(date +%y%m%d)

# Create environment name with the current date
env_prefix=lingua_$current_date

# Create the conda environment

# CONDA_ROOT: your conda installation (e.g. ~/miniconda3)
CONDA_ROOT="${CONDA_ROOT:-$HOME/miniconda3}"
source $CONDA_ROOT/etc/profile.d/conda.sh
conda create -n $env_prefix python=3.12 -y -c conda-forge
conda activate $env_prefix

echo "Currently in env $(which python)"

# Install packages
# PyTorch 2.7.0 built for CUDA 12.8, and the xformers build matching it
pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install xformers==0.0.30 --index-url https://download.pytorch.org/whl/cu128
pip install --requirement requirements.txt
# If `import torch` fails with "libcusparseLt.so.0: cannot open shared object file", add the pip-installed
# NVIDIA libraries to the loader path:
#   export LD_LIBRARY_PATH=$(python -c 'import nvidia,os;d=os.path.dirname(nvidia.__file__);print(":".join(os.path.join(d,x,"lib") for x in os.listdir(d)))'):$LD_LIBRARY_PATH

# End timer
end_time=$(date +%s)

# Calculate elapsed time in seconds
elapsed_time=$((end_time - start_time))

# Convert elapsed time to minutes
elapsed_minutes=$((elapsed_time / 60))

echo "Environment $env_prefix created and all packages installed successfully in $elapsed_minutes minutes!"


