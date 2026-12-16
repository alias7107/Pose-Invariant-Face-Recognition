#!/usr/bin/env bash
# Resume an experiment from last.weights.h5.
# Usage: resume_experiment.sh <variant> <weights|optimizer> [experiment_directory]
# The pilot is resumed with:
#   resume_experiment.sh fusion_mtl optimizer pilot_fusion_mtl
# Continuation restores checkpoints and callback counters. It is not bit-exact:
# the data shuffle and other random state are not restored.
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "resume_experiment.sh is for the Linux GPU instance and was not run." >&2
  exit 1
fi

VARIANT="${1:-}"
MODE="${2:-}"
EXPERIMENT="${3:-${VARIANT}}"

case "${VARIANT}" in
  recognition_only|independent_mtl|fusion_mtl|fusion_no_landmark_supervision)
    ;;
  *)
    echo "Usage: resume_experiment.sh <variant> <weights|optimizer> [experiment_directory]" >&2
    exit 1
    ;;
esac
case "${MODE}" in
  weights|optimizer)
    ;;
  *)
    echo "Resume mode must be weights or optimizer." >&2
    exit 1
    ;;
esac
if [[ "${EXPERIMENT}" == "pilot_fusion_mtl" && "${VARIANT}" != "fusion_mtl" ]]; then
  echo "The pilot directory uses the fusion_mtl config." >&2
  exit 1
fi

ROOT="/workspace/Pose-Invariant-Face-Recognition"
VENV="${ROOT}/revision/.venv-cloud"
OUTPUT="/workspace/experiments/${EXPERIMENT}"
export KERAS_HOME="/workspace/cache/keras"
export PYTHONUNBUFFERED=1

if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "Cloud virtual environment is missing. Run revision/cloud/setup_environment.sh first." >&2
  exit 1
fi
if [[ ! -f "${OUTPUT}/training_state.json" ]]; then
  echo "No training_state.json in ${OUTPUT}. Resume was not started and nothing was deleted." >&2
  exit 1
fi

mkdir -p "${KERAS_HOME}"
cd "${ROOT}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

args=(
  python revision/train.py
  --config "revision/configs/${VARIANT}.json"
  --dataset-root /workspace/pifr_data/originals
  --augmentation-root /workspace/pifr_data/augmentation
  --train-manifest /workspace/pifr_data/manifests/augmented_train.csv
  --validation-manifest /workspace/pifr_data/manifests/validation.csv
  --class-mapping /workspace/pifr_data/manifests/class_mapping.json
  --output-dir "${OUTPUT}"
  --experiment-name "${EXPERIMENT}"
  --resume-mode "${MODE}"
)

if [[ "${EXPERIMENT}" == "pilot_fusion_mtl" ]]; then
  args+=(
    --epochs 3
    --batch-size 32
    --seed 42
    --no-mixed-precision
  )
fi

exec "${args[@]}"
