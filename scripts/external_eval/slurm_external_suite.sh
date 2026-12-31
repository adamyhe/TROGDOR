#!/usr/bin/env bash
#SBATCH --job-name=trogdor_ext
#SBATCH --partition=akundaje,owners,gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="GPU_CC:8.0|GPU_CC:8.6|GPU_CC:8.9|GPU_CC:9.0"
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ext_suite_%x_%j.out
#SBATCH --error=logs/ext_suite_%x_%j.err

set -euo pipefail

cd /oak/stanford/groups/akundaje/ayhe/TROGDOR
mkdir -p logs data/external_eval_results

module load math devel viz \
    py-pytorch/2.10.0_py314 \
    py-pandas/2.3.3_py314 \
    py-scikit-learn/1.8.0_py314 \
    py-numba/0.63.1_py314 \
    py-matplotlib/3.10.8_py314

export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader || true

MODE="${1:-all}"
case "${MODE}" in
  paired)
    .venv/bin/python scripts/external_eval/run_external_suite.py \
      --tracks paired_cap protocol_pair \
      --only_cached_pairs \
      --out_suffix _paired \
      --emit_beds
    ;;
  chro)
    .venv/bin/python scripts/external_eval/run_external_suite.py \
      --tracks discovery_chro protocol_pair \
      --only_cached_pairs \
      --out_suffix _chro \
      --emit_beds
    ;;
  tol)
    .venv/bin/python scripts/external_eval/run_external_suite.py \
      --tracks discovery_treeoflife \
      --out_suffix _tol \
      --emit_beds
    ;;
  all)
    .venv/bin/python scripts/external_eval/run_external_suite.py \
      --tracks paired_cap discovery_chro discovery_treeoflife protocol_pair \
      --emit_beds
    ;;
  *)
    echo "Unknown mode: ${MODE} (expected: paired | chro | tol | all)" >&2
    exit 2
    ;;
esac
