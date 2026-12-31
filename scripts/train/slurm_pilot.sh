#!/bin/bash -l
#SBATCH --job-name=trogdor_v2_pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH -C "GPU_CC:8.0|GPU_CC:8.6|GPU_CC:8.9|GPU_CC:9.0"
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=gpu,akundaje,owners
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

mkdir -p logs

module load math devel viz \
    py-pytorch/2.10.0_py314 \
    py-pandas/2.3.3_py314 \
    py-scikit-learn/1.8.0_py314 \
    py-numba/0.63.1_py314 \
    py-matplotlib/3.10.8_py314

TASK="${TASK:-multitask}"
RUN_NAME="${RUN_NAME:-pilot_${TASK}_${SLURM_JOB_ID:-local}}"
OUT_DIR="${OUT_DIR:-models/${RUN_NAME}}"
WANDB_GROUP="${WANDB_GROUP:-pilot_v2_131kb}"
WANDB_MODE="${WANDB_MODE:-online}"
NPROC="${SLURM_GPUS_ON_NODE:-1}"

nvidia-smi -L

.venv/bin/python -m torch.distributed.run \
    --standalone \
    --nproc_per_node="${NPROC}" \
    scripts/train/train_pilot.py \
    --manifest data/dbnascent_cap_manifest.tsv \
    --task "${TASK}" \
    --output_dir "${OUT_DIR}" \
    --run_name "${RUN_NAME}" \
    --wandb_group "${WANDB_GROUP}" \
    --wandb_mode "${WANDB_MODE}" \
    --wandb_tags "${TASK}" mammal 131kb \
    --window_size 131072 \
    --crop_size 98304 \
    --output_stride 4 \
    --tile_bp 1024 \
    --steps_per_epoch 2048 \
    --epochs 25 \
    --batch_size 16 \
    --num_workers 6 \
    "$@"
