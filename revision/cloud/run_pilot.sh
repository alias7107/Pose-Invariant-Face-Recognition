#!/usr/bin/env bash
# Three-epoch fusion_mtl pilot on the complete training and validation sets.
# Run this on the Linux GPU instance. It is not started by setup or preflight.
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "run_pilot.sh is for the Linux GPU instance and was not run." >&2
  exit 1
fi

ROOT="/workspace/Pose-Invariant-Face-Recognition"
VENV="${ROOT}/revision/.venv-cloud"
export KERAS_HOME="/workspace/cache/keras"
export PYTHONUNBUFFERED=1

if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "Cloud virtual environment is missing. Run revision/cloud/setup_environment.sh first." >&2
  exit 1
fi

mkdir -p "${KERAS_HOME}" /workspace/experiments
cd "${ROOT}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

exec python revision/train.py \
  --config revision/configs/fusion_mtl.json \
  --dataset-root /workspace/pifr_data/originals \
  --augmentation-root /workspace/pifr_data/augmentation \
  --train-manifest /workspace/pifr_data/manifests/augmented_train.csv \
  --validation-manifest /workspace/pifr_data/manifests/validation.csv \
  --class-mapping /workspace/pifr_data/manifests/class_mapping.json \
  --output-dir /workspace/experiments/pilot_fusion_mtl \
  --experiment-name pilot_fusion_mtl \
  --epochs 3 \
  --batch-size 32 \
  --seed 42 \
  --no-mixed-precision
