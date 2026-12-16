#!/usr/bin/env bash
# Create the isolated cloud training environment. Run this on the Linux GPU
# instance after the repository is at /workspace/Pose-Invariant-Face-Recognition.
# It does not modify system Python and it does not start training.
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "setup_environment.sh is for the Linux GPU instance and was not run." >&2
  exit 1
fi

ROOT="/workspace/Pose-Invariant-Face-Recognition"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
VENV="${ROOT}/revision/.venv-cloud"
KERAS_HOME_DIR="/workspace/cache/keras"

if [[ ! -d "${ROOT}/revision" ]]; then
  echo "Repository not found at ${ROOT}." >&2
  exit 1
fi

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python 3.11 is required. ${PYTHON_BIN} was not found." >&2
  exit 1
fi

version="$("${PYTHON_BIN}" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
if [[ "${version}" != "3.11" ]]; then
  echo "Expected Python 3.11 from ${PYTHON_BIN}; it reported ${version}." >&2
  exit 1
fi

"${PYTHON_BIN}" -m venv "${VENV}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r "${ROOT}/revision/requirements-cloud.txt"

mkdir -p "${KERAS_HOME_DIR}" /workspace/pifr_data /workspace/experiments
echo "Virtual environment: ${VENV}"
echo "Activate with: source ${VENV}/bin/activate"
echo "Persistent Keras cache: ${KERAS_HOME_DIR}"
