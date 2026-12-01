#!/bin/bash
# Runs the prosody-transplant sweep (doc/prosody-transplant-poc.ipynb, via
# doc/run_prosody_sweep.py) on a cluster node and copies its tables and figures
# to ~/orx-results/<experiment>/<run>. CMU ARCTIC is downloaded once into
# ~/.cache/datasets/cmu_arctic by the notebook itself.
# Usage: bash slurm/run-prosody-sweep.sh <model: resnet34|w2vbert>
# The given model is the primary one; ResNet34 is scored on the same signals too. L2-ARCTIC is
# pooled in when its archive is on the cluster ($L2ARCTIC_ARCHIVE): it is unpacked to /scratch.
# This experiment runs on ALLSSTAR (PROSODY_CORPUS=allsstar): its prepared 16 kHz utterances
# (slurm/prepare_allsstar.py) are unpacked from $ALLSSTAR_ARCHIVE to /scratch.
set -eo pipefail
export PROSODY_MODEL="$1"
export PROSODY_CORPUS="${PROSODY_CORPUS:-allsstar}"
export PROSODY_EXTRA_MODELS="${PROSODY_EXTRA_MODELS:-resnet34}"
# Dense design: 10 donors per target, all 18 long shared sentences, split into PROSODY_SHARDS jobs.
export PROSODY_N_DONORS="${PROSODY_N_DONORS:-10}" PROSODY_N_SENT="${PROSODY_N_SENT:-18}"
PROSODY_SHARDS="${PROSODY_SHARDS:-8}"
report() { printf '::orx:: %s\n' "$1"; }

# Each run of this experiment claims the first shard nobody has claimed (mkdir is atomic on the
# shared home), so concurrent runs with the same command split the sweep. A run that fails gives its
# shard back; a finished one marks it done.
# PROSODY_HELP="<shard>:<fwd|rev>" (passed with sbatch --export) instead helps with a claimed shard:
# it takes the shard's targets in that order, skipping those already saved or taken by another helper.
CLAIMS="$HOME/orx-results/${ORX_EXPERIMENT:-prosody-sweep}/shards"
mkdir -p "$CLAIMS"
if [ -n "$PROSODY_HELP" ]; then
    SHARD="${PROSODY_HELP%%:*}"; export PROSODY_ORDER="${PROSODY_HELP##*:}"
    CLAIMS="$CLAIMS/helpers"; mkdir -p "$CLAIMS/$SHARD"   # keeps finish() off the real claim
else
    for i in $(seq 0 $((PROSODY_SHARDS - 1))); do
        if mkdir "$CLAIMS/$i" 2>/dev/null; then SHARD=$i; break; fi
    done
    [ -n "$SHARD" ] || { echo "all $PROSODY_SHARDS shards are claimed or done"; exit 1; }
    echo "${ORX_RUN_ID:-$$}" > "$CLAIMS/$SHARD/run"
    trap 'rm -rf "$CLAIMS/$SHARD"' EXIT   # replaced by finish() below once outputs exist
fi
export PROSODY_SHARD="$SHARD/$PROSODY_SHARDS"
# Finished target speakers are saved here, so a relaunch after a time limit skips them.
export PROSODY_PARTIAL_DIR="$HOME/orx-results/${ORX_EXPERIMENT:-prosody-sweep}/partial"
echo "shard $PROSODY_SHARD"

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
# then runs from the environment directly: `uv run` would sync it back to the lock. The cluster's
# uv module puts the environment in $UV_PROJECT_ENVIRONMENT (on /scratch), not in .venv.
PY="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d .)
if [ -n "$CAP" ] && [ "$CAP" -lt 80 ]; then
    TORCH=$($PY -c "import importlib.metadata as m; print(m.version('torch').split('+')[0])")
    AUDIO=$($PY -c "import importlib.metadata as m; print(m.version('torchaudio').split('+')[0])")
    uv pip install --python $PY --index-strategy unsafe-best-match \
        --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple \
        "torch==${TORCH}+cu126" "torchaudio==${AUDIO}+cu126"
fi
$PY -c "import torch; x = torch.ones(8, device='cuda'); print('torch', torch.__version__, 'runs on', torch.cuda.get_device_name(), float(x.sum()))"

SCRATCH="/scratch/${SLURM_JOB_ID:-$$}"
export OUTPUT_DIR="$SCRATCH/output"
RESULTS="$HOME/orx-results/${ORX_EXPERIMENT:-prosody-sweep}/${ORX_RUN_ID:-$$}"
mkdir -p "$OUTPUT_DIR"
finish() {
    status=$?
    mkdir -p "$RESULTS"; cp -r "$OUTPUT_DIR"/. "$RESULTS"/ 2>/dev/null; echo "outputs in $RESULTS"; rm -rf "$SCRATCH"
    if [ "$status" -eq 0 ]; then echo "$RESULTS" > "$CLAIMS/$SHARD/done"; else rm -rf "$CLAIMS/$SHARD"; fi
}
trap finish EXIT

ALLSSTAR_ARCHIVE="${ALLSSTAR_ARCHIVE:-$HOME/datasets/allsstar_16k.zip}"
if [ "$PROSODY_CORPUS" = allsstar ]; then
    report '{"phase":"stage"}'
    export ALLSSTAR_ROOT="$SCRATCH/allsstar_16k"
    unzip -q "$ALLSSTAR_ARCHIVE" -d "$SCRATCH"
    [ -f "$ALLSSTAR_ROOT/manifest.csv" ] || { echo "ALLSSTAR staging failed"; exit 1; }
fi

L2ARCTIC_ARCHIVE="${L2ARCTIC_ARCHIVE:-$HOME/datasets/l2arctic_a_16k.zip}"
if [ "$PROSODY_CORPUS" = arctic+l2 ] && [ -f "$L2ARCTIC_ARCHIVE" ]; then
    report '{"phase":"stage"}'
    export L2ARCTIC_ROOT="$SCRATCH/l2_arctic"
    $PY slurm/stage_l2arctic.py "$L2ARCTIC_ARCHIVE" "$L2ARCTIC_ROOT"
fi

PYTHONUNBUFFERED=1 $PY doc/run_prosody_sweep.py
