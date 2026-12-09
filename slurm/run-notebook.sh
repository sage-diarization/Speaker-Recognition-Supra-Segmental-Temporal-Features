#!/bin/bash
# Executes a notebook of doc/ on a cluster node: installs the locked
# environment, stages VoxCeleb1 (only) onto node-local /scratch, runs every cell.
# Usage: bash slurm/run-notebook.sh doc/<notebook>.ipynb
set -eo pipefail
NOTEBOOK="$1"
report() { printf '::orx:: %s\n' "$1"; }

report '{"phase":"install"}'
# orx starts this script in a non-login shell, where Lmod is not initialized yet.
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load python
module load uv
unset PIP_TARGET PYTHONPATH
export HF_HOME="$HOME/.cache/huggingface"   # the cached checkpoints (the cluster default on /scratch is wiped)
uv sync --frozen
# The locked torch is a CUDA 13 build without kernels for P40 (sm_61) and V100 (sm_70): swap in the same version's
# CUDA 12.6 build on those GPUs (the notebook then runs with --no-sync, which keeps it).
CC=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -1 || true)
echo "GPU: ${CC:-none}"
SYNC=--frozen
if [ -n "$CC" ] && awk -v c="${CC##*, }" 'BEGIN { exit !(c < 7.5) }'; then
    uv pip install --python "${UV_PROJECT_ENVIRONMENT:-.venv}" --reinstall-package torch --reinstall-package torchaudio \
        "torch==2.14.1+cu126" "torchaudio==2.11.0+cu126" --index-url https://download.pytorch.org/whl/cu126
    SYNC=--no-sync
fi

report '{"phase":"stage"}'
VOXCELEB_PACKAGE="${VOXCELEB_PACKAGE:-$HOME/datasets/voxceleb1}"
export VOX1="/scratch/${SLURM_JOB_ID:-$$}/voxceleb1"
mkdir -p "$VOX1"
trap 'rm -rf "/scratch/${SLURM_JOB_ID:-$$}"' EXIT
NTHREADS=${SLURM_CPUS_PER_TASK:-4}
printf '%s\0' "$VOXCELEB_PACKAGE"/*.tar | xargs -0 -P "$NTHREADS" -I{} tar xf {} -C "$VOX1"
[ -d "$VOX1/wav" ] && [ -f "$VOX1/veri_test2.txt" ] || { echo "VoxCeleb1 staging failed"; exit 1; }
du -sh "$VOX1"

cd "$(dirname "$NOTEBOOK")"
NB_BATCH=1 PYTHONUNBUFFERED=1 uv run $SYNC --with nbclient --with ipykernel \
    python ../slurm/execute_notebook.py "$(basename "$NOTEBOOK")"
