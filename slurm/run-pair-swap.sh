#!/bin/bash
# Runs the pair-swap test (src/pair_swap.py) on a cluster node: installs the
# locked environment, stages VoxCeleb1 onto node-local /scratch, embeds and
# scores, and copies the outputs to ~/orx-results/<experiment>/<run>.
# Usage: bash slurm/run-pair-swap.sh configs/pair-swap.yaml
set -eo pipefail
CONFIG="$1"
report() { printf '::orx:: %s\n' "$1"; }

report '{"phase":"install"}'
# orx starts this script in a non-login shell, where Lmod is not initialized yet.
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load python
module load uv
unset PIP_TARGET PYTHONPATH
export HF_HOME="$HOME/.cache/huggingface"
uv sync --frozen
nvidia-smi --query-gpu=name,memory.total --format=csv || true

report '{"phase":"stage"}'
VOXCELEB_PACKAGE="${VOXCELEB_PACKAGE:-$HOME/datasets/voxceleb1}"
SCRATCH="/scratch/${SLURM_JOB_ID:-$$}"
export VOX1="$SCRATCH/voxceleb1"
export OUTPUT_DIR="$SCRATCH/output"
RESULTS="$HOME/orx-results/${ORX_EXPERIMENT:-pair-swap}/${ORX_RUN_ID:-$$}"
mkdir -p "$VOX1" "$OUTPUT_DIR"
trap 'mkdir -p "$RESULTS"; cp -r "$OUTPUT_DIR"/. "$RESULTS"/ 2>/dev/null; echo "outputs in $RESULTS"; rm -rf "$SCRATCH"' EXIT
NTHREADS=${SLURM_CPUS_PER_TASK:-4}
(( NTHREADS > 16 )) && NTHREADS=16
printf '%s\0' "$VOXCELEB_PACKAGE"/*.tar | xargs -0 -P "$NTHREADS" -I{} tar xf {} -C "$VOX1"
[ -d "$VOX1/wav" ] && [ -f "$VOX1/list_test_hard2.txt" ] || { echo "VoxCeleb1 staging failed"; exit 1; }

# One math-library thread per process: each DataLoader worker would otherwise start one per core (numpy/BLAS in the
# w2v-BERT feature extractor), oversubscribing the CPUs about 30-fold. The GPU does the heavy work in the main process.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONUNBUFFERED=1 uv run --frozen python -m src.pair_swap "$CONFIG"
