#!/bin/bash
# Runs the prosody-transplant sweep (doc/prosody-transplant-poc.ipynb, via
# doc/run_prosody_sweep.py) on a cluster node and copies its tables and figures
# to ~/orx-results/<experiment>/<run>. CMU ARCTIC is downloaded once into
# ~/.cache/datasets/cmu_arctic by the notebook itself.
# Usage: bash slurm/run-prosody-sweep.sh <model: resnet34|w2vbert>
# The given model is the primary one; ResNet34 is scored on the same signals too. L2-ARCTIC is
# pooled in when its archive is on the cluster ($L2ARCTIC_ARCHIVE): it is unpacked to /scratch.
set -eo pipefail
export PROSODY_MODEL="$1"
export PROSODY_EXTRA_MODELS="${PROSODY_EXTRA_MODELS:-resnet34}"
report() { printf '::orx:: %s\n' "$1"; }

report '{"phase":"install"}'
# orx starts this script in a non-login shell, where Lmod is not initialized yet.
type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh
module load python
module load uv
unset PIP_TARGET PYTHONPATH
export HF_HOME="$HOME/.cache/huggingface"
uv sync --frozen
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv || true
# The locked torch is a CUDA 13 build, which no longer runs on GPUs below compute capability 8.0
# (V100, P40). There, swap in the CUDA 12.6 builds of the same torch/torchaudio versions. Python
# then runs from .venv directly: `uv run` would sync the environment back to the lock.
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d .)
if [ -n "$CAP" ] && [ "$CAP" -lt 80 ]; then
    TORCH=$(.venv/bin/python -c "import importlib.metadata as m; print(m.version('torch').split('+')[0])")
    AUDIO=$(.venv/bin/python -c "import importlib.metadata as m; print(m.version('torchaudio').split('+')[0])")
    uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
        --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple \
        "torch==${TORCH}+cu126" "torchaudio==${AUDIO}+cu126"
fi
.venv/bin/python -c "import torch; x = torch.ones(8, device='cuda'); print('torch', torch.__version__, 'runs on', torch.cuda.get_device_name(), float(x.sum()))"

SCRATCH="/scratch/${SLURM_JOB_ID:-$$}"
export OUTPUT_DIR="$SCRATCH/output"
RESULTS="$HOME/orx-results/${ORX_EXPERIMENT:-prosody-sweep}/${ORX_RUN_ID:-$$}"
mkdir -p "$OUTPUT_DIR"
trap 'mkdir -p "$RESULTS"; cp -r "$OUTPUT_DIR"/. "$RESULTS"/ 2>/dev/null; echo "outputs in $RESULTS"; rm -rf "$SCRATCH"' EXIT

L2ARCTIC_ARCHIVE="${L2ARCTIC_ARCHIVE:-$HOME/datasets/l2arctic_a_16k.zip}"
if [ -f "$L2ARCTIC_ARCHIVE" ]; then
    report '{"phase":"stage"}'
    export L2ARCTIC_ROOT="$SCRATCH/l2_arctic"
    .venv/bin/python slurm/stage_l2arctic.py "$L2ARCTIC_ARCHIVE" "$L2ARCTIC_ROOT"
fi

PYTHONUNBUFFERED=1 .venv/bin/python doc/run_prosody_sweep.py
