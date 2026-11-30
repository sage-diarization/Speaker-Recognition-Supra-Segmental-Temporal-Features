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
nvidia-smi --query-gpu=name,memory.total --format=csv || true

SCRATCH="/scratch/${SLURM_JOB_ID:-$$}"
export OUTPUT_DIR="$SCRATCH/output"
RESULTS="$HOME/orx-results/${ORX_EXPERIMENT:-prosody-sweep}/${ORX_RUN_ID:-$$}"
mkdir -p "$OUTPUT_DIR"
trap 'mkdir -p "$RESULTS"; cp -r "$OUTPUT_DIR"/. "$RESULTS"/ 2>/dev/null; echo "outputs in $RESULTS"; rm -rf "$SCRATCH"' EXIT

L2ARCTIC_ARCHIVE="${L2ARCTIC_ARCHIVE:-$HOME/datasets/l2arctic_release_v5.0.zip}"
if [ -f "$L2ARCTIC_ARCHIVE" ]; then
    report '{"phase":"stage"}'
    export L2ARCTIC_ROOT="$SCRATCH/l2_arctic"
    uv run --frozen python slurm/stage_l2arctic.py "$L2ARCTIC_ARCHIVE" "$L2ARCTIC_ROOT"
fi

PYTHONUNBUFFERED=1 uv run --frozen python doc/run_prosody_sweep.py
