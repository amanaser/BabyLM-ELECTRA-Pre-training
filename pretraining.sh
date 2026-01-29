#!/bin/bash
#SBATCH --job-name=electra_pretrain
#SBATCH --output=logs/electra_%j.out
#SBATCH --error=logs/electra_%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40:1
#SBATCH --time=24:00:00
#SBATCH --mem=32G

# Create logs directory if it doesn't exist
mkdir -p logs

# Activate your virtual environment
# source activate nlp_env

# Run the pre-training script
python pretraining.py

