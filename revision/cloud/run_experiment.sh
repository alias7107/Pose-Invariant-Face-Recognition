#!/usr/bin/env bash
# Train one scientific variant with the settings in its config file.
# Usage: run_experiment.sh <recognition_only|independent_mtl|fusion_mtl|fusion_no_landmark_supervision>
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "run_experiment.sh is for the Linux GPU instance and was not run." >&2
  exit 1
fi

VARIANT="${1:-}"
case "${VARIANT}" in
  recognition_only|independent_mtl|fusion_mtl|fusion_no_landmark_supervision)
    ;;
  *)
    echo "Usage: run_experiment.sh <recognition_only|independent_mtl|fusion_mtl|fusion_no_landmark_supervision>" >&2
    exit 1
    ;;
esac

ROOT="/workspace/Pose-Invariant-Face-Recognition"
VENV="${ROOT}/revision/.venv-cloud"
CONFIG="${ROOT}/revision/configs/${VARIANT}.json"
export KERAS_HOME="/workspace/cache/keras"
export PYTHONUNBUFFERED=1

if [[ ! -f "${CONFIG}" ]]; then
  echo "Missing config ${CONFIG}." >&2
  exit 1
fi
if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "Cloud virtual environment is missing. Run revision/cloud/setup_environment.sh first." >&2
  exit 1
fi

mkdir -p "${KERAS_HOME}" "/workspace/experiments/${VARIANT}"
cd "${ROOT}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

exec python revision/train.py \
  --config "revision/configs/${VARIANT}.json" \
  --dataset-root /workspace/pifr_data/originals \
  --augmentation-root /workspace/pifr_data/augmentation \
  --train-manifest /workspace/pifr_data/manifests/augmented_train.csv \
  --validation-manifest /workspace/pifr_data/manifests/validation.csv \
  --class-mapping /workspace/pifr_data/manifests/class_mapping.json \
  --output-dir "/workspace/experiments/${VARIANT}" \
  --experiment-name "${VARIANT}"
