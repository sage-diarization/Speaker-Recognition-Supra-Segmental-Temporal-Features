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
# GPUs older than the A100 (V100: sm_70, P40: sm_61) aren't supported by the locked CUDA 13 build of torch:
# swap in the CUDA 12.6 builds of the same versions. Later uv calls use --no-sync so they keep them.
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '.')
if [ -n "$CAP" ] && [ "$CAP" -lt 80 ]; then
    echo "GPU compute capability $CAP: installing the CUDA 12.6 builds of torch and torchaudio"
    # uv pip doesn't find the environment uv sync built (the cluster's uv module puts it under /scratch): name it.
    VENV_PYTHON=$(uv run --frozen --no-sync python -c "import sys; print(sys.executable)")
    uv pip install --python "$VENV_PYTHON" --reinstall-package torch --reinstall-package torchaudio \
        --index https://download.pytorch.org/whl/cu126 --default-index https://pypi.org/simple \
        "torch==2.14.1+cu126" "torchaudio==2.11.0+cu126"
fi
uv run --frozen --no-sync python -c "import torch; x = torch.ones(2, device='cuda'); print('torch', torch.__version__, 'runs on', torch.cuda.get_device_name(), (x * 2).sum().item())"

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
PYTHONUNBUFFERED=1 uv run --frozen --no-sync python -m src.pair_swap "$CONFIG"
