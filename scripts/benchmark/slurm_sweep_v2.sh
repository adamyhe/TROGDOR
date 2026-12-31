#!/bin/bash -l
#SBATCH --job-name=trogdor_v2_sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -C "GPU_CC:8.0|GPU_CC:8.6|GPU_CC:8.9|GPU_CC:9.0"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=gpu,akundaje,owners
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

mkdir -p logs

module load math devel viz \
    py-pytorch/2.10.0_py314 \
    py-pandas/2.3.3_py314 \
    py-scikit-learn/1.8.0_py314 \
    py-numba/0.63.1_py314 \
    py-matplotlib/3.10.8_py314

.venv/bin/python scripts/benchmark/sweep_v2_peak_calling.py \
    --manifest data/dbnascent_cap_manifest.tsv \
    --splits val \
    --chroms chr8 chr9 \
    --device cuda \
    "$@"
