"""Confirm that TensorFlow can run a computation on an NVIDIA GPU.

Importing this module does not import TensorFlow. Call ``initialize`` before
any other code that imports TensorFlow so GPU memory growth is set first.
This script refuses to run on macOS and refuses to continue on CPU.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys


def require_linux() -> None:
    if sys.platform != "linux":
        raise SystemExit("check_gpu.py is for the Linux NVIDIA instance and was not started.")


def _ready(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(key): _ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_ready(item) for item in value]
    return str(value)


def _fail(message: str, report: dict) -> None:
    report["passed"] = False
    report["error"] = message
    print(json.dumps(report, indent=2), file=sys.stderr)
    raise SystemExit(message)


def _nvidia_smi() -> dict:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "error": str(exc)}
    return {
        "available": completed.returncode == 0,
        "returncode": completed.returncode,
        "output": completed.stdout.strip(),
        "error": completed.stderr.strip(),
    }


def _cuda_flag(build: dict) -> bool:
    value = build.get("is_cuda_build")
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}


def initialize() -> dict:
    """Enable memory growth, require a CUDA GPU, and run one GPU matmul."""

    require_linux()
    import numpy as np
    import tensorflow as tf

    report = {
        "python": sys.version,
        "python_version": platform.python_version(),
        "tensorflow": tf.__version__,
        "passed": False,
    }
    gpus = tf.config.list_physical_devices("GPU")
    report["physical_gpus"] = [device.name for device in gpus]
    if not gpus:
        _fail("TensorFlow did not detect a GPU. Refusing to fall back to CPU.", report)
    setter = getattr(tf.config.experimental, "set_memory_growth", None)
    if setter is None:
        _fail("This TensorFlow build cannot enable GPU memory growth.", report)
    try:
        for device in gpus:
            setter(device, True)
    except RuntimeError as exc:
        _fail(
            "GPU memory growth could not be enabled before GPU initialization: " + str(exc),
            report,
        )
    report["memory_growth"] = True
    try:
        tf.config.set_soft_device_placement(False)
    except Exception as exc:
        report["soft_device_placement_error"] = str(exc)

    import keras

    build = dict(tf.sysconfig.get_build_info())
    report["keras"] = keras.__version__
    report["cuda_build"] = _ready(build)
    report["is_cuda_build"] = _cuda_flag(build)
    if not report["is_cuda_build"]:
        _fail("This TensorFlow build is not a CUDA build. Refusing to fall back to CPU.", report)

    details = []
    for device in gpus:
        item = {"name": device.name}
        try:
            item["details"] = _ready(tf.config.experimental.get_device_details(device))
        except Exception as exc:
            item["details_error"] = str(exc)
        details.append(item)
    report["gpu_details"] = details
    report["logical_gpus"] = [device.name for device in tf.config.list_logical_devices("GPU")]
    report["nvidia_smi"] = _nvidia_smi()

    size = 256
    left = np.random.default_rng(0).standard_normal((size, size)).astype(np.float32)
    right = np.random.default_rng(1).standard_normal((size, size)).astype(np.float32)
    expected = left @ right
    # Ampere and Ada GPUs can use TensorFloat-32 for float32 matmul. That is
    # less precise than the NumPy reference, so this check alone runs in full
    # float32. The original setting is restored before any model is built.
    original_tf32 = bool(tf.config.experimental.tensor_float_32_execution_enabled())
    report["tensor_float_32"] = {"original": original_tf32, "verification": None}
    try:
        tf.config.experimental.enable_tensor_float_32_execution(False)
        verification_tf32 = bool(tf.config.experimental.tensor_float_32_execution_enabled())
        report["tensor_float_32"]["verification"] = verification_tf32
        with tf.device("/GPU:0"):
            product = tf.matmul(tf.constant(left), tf.constant(right))
        value = product.numpy()
        device_name = str(product.device)
    finally:
        tf.config.experimental.enable_tensor_float_32_execution(original_tf32)
    max_abs = float(np.max(np.abs(value - expected)))
    scale = float(max(1.0, np.max(np.abs(expected))))
    matches = bool(np.allclose(value, expected, rtol=1e-3, atol=1e-3))
    report["matmul"] = {
        "shape": [size, size],
        "device": device_name,
        "max_abs_error": max_abs,
        "relative_to_peak": max_abs / scale,
        "matches_numpy": matches,
    }
    if "GPU" not in device_name.upper():
        _fail(f"Matrix multiplication ran on {device_name}. Refusing to fall back to CPU.", report)
    if not matches:
        _fail(
            f"GPU matrix multiplication disagrees with NumPy (max abs error {max_abs}).",
            report,
        )
    try:
        report["memory_info"] = _ready(tf.config.experimental.get_memory_info("GPU:0"))
    except Exception as exc:
        report["memory_info_error"] = str(exc)
    report["passed"] = True
    return report


def main() -> None:
    report = initialize()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
