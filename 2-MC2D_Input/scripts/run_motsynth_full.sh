#!/usr/bin/env bash
# Run under WSL from this checkout. A rerun keeps converted videos and checkpoints.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
mkdir -p .runtime
exec 9>.runtime/full_pipeline.lock
flock -n 9 || { echo "Full RGB queue is already active" >&2; exit 1; }
exec >>.runtime/full_pipeline.log 2>&1
status() {
    printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee .runtime/full_pipeline.status
}
trap 'rc=$?; if ((rc)); then status "failed (exit $rc)"; fi' EXIT
source ../wsl_env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
base="$HOME/datasets/MC2D/2-MC2D_Input/dataset/motsynth_full/672x384/stride20"
mkdir -p "$base"
status "waiting for any active conversion"
flock "$base/.prepare.lock" true
if [[ ! -s "$base/rgb/manifest.json" ]]; then
    status "preparing remaining videos"
    python -u scripts/prepare_motsynth_full.py --rgb-only --workers 5 >>.runtime/full_prepare.log 2>&1
fi
status "verifying 764 videos"
python -u scripts/prepare_motsynth_full.py --rgb-only --verify --workers 4 >.runtime/full_verify.log 2>&1
tail -4 .runtime/full_verify.log
models=("$@")
if (( ${#models[@]} == 0 )); then models=(yolo26n yolo26s yolo26m); fi
status "training RGB seed 0 (${models[*]})"
python -u scripts/train_all.py --datasets motsynth_full --models "${models[@]}" \
    --size 672x384 --formats rgb --seeds 0 --workers 6 --device cuda:0 --batch 32
status "completed selected models"
