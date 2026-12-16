#!/usr/bin/env python3
"""Offline landmark-aware augmentation for the training split only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_SIZE = 250
DEFAULT_SEED = 42
DEFAULT_VARIANTS = 3
DEFAULT_MAX_ATTEMPTS = 50
FLIP_PROBABILITY = 0.5
ROTATION_PROBABILITY = 0.5
ROTATION_LIMIT_DEGREES = 15.0
SSR_PROBABILITY = 0.5
SHIFT_LIMIT_FRACTION = 0.05
SCALE_MIN = 0.90
SCALE_MAX = 1.10
SSR_ROTATION_LIMIT_DEGREES = 10.0
PHOTOMETRIC_PROBABILITY = 0.2
PHOTOMETRIC_LIMIT = 0.2
LANDMARK_COUNT = 5
LEFT_EYE = 0
RIGHT_EYE = 1
NOSE = 2
LEFT_MOUTH = 3
RIGHT_MOUTH = 4

MANIFEST_FIELDS = (
    "source_root",
    "image_path",
    "landmark_path",
    "identity",
    "class_id",
    "source_relative_path",
    "source_rgb_sha256",
    "rgb_sha256",
    "augmentation_index",
    "is_augmented",
    "horizontal_flip",
    "affine_matrix",
    "transformation_parameters",
)
FAILURE_FIELDS = (
    "source_relative_path",
    "identity",
    "class_id",
    "variant_index",
    "attempts",
    "reason",
    "attempt_reason_counts",
    "detail",
)
STRATEGY_NAME = "landmark_affine_photometric_v1"
STRATEGY_DESCRIPTION = (
    "Training images only. Each variant draws one deterministic random stream "
    "whose seed is the first 8 bytes of SHA-256(global seed, source RGB "
    "SHA-256, relative path, variant index, attempt), interpreted as a "
    "big-endian integer. Attempt is included so a rejected sample is not "
    "repeated. In order, the stream decides horizontal flip (p=0.5), rotation "
    "within ±15 degrees (p=0.5), shift/scale/rotation (p=0.5; shift within 5% "
    "of each dimension, scale in [0.90, 1.10), rotation within ±10 degrees), "
    "and brightness/contrast within ±20% (p=0.2). Continuous ranges use "
    "Random.uniform, which is half-open. Flip, rotation, scale, the second "
    "rotation, and translation are composed, in that order, into one forward "
    "affine matrix about the pixel-center ((width-1)/2, (height-1)/2). "
    "Horizontal flip uses x' = width-1-x and then swaps eye indices 0/1 and "
    "mouth indices 3/4. Brightness and contrast do not move landmarks. A "
    "candidate is rejected, without clipping landmarks, when a landmark is "
    "non-finite or outside [0, width) x [0, height), when the decoded RGB "
    "hash matches the source, or when that hash matches any original split "
    "image or an already accepted augmentation. Each variant is retried at "
    "most 50 times. A source that cannot supply every requested variant is "
    "omitted from the augmented set and recorded as a failure."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Augment training images and their five-point landmarks."
    )
    parser.add_argument("--dataset", required=True, help="Root directory of the original images.")
    parser.add_argument("--train", required=True, help="Training split CSV.")
    parser.add_argument("--validation", required=True, help="Validation split CSV.")
    parser.add_argument("--test", required=True, help="Test split CSV.")
    parser.add_argument("--output", required=True, help="Directory for augmented files and manifests.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--variants", type=int, default=DEFAULT_VARIANTS)
    parser.add_argument("--max-attempts", type=int, default=DEFAULT_MAX_ATTEMPTS)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Augment only the first N training images in path order.",
    )
    return parser.parse_args(argv)


def json_compact(payload: object) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def derive_seed(
    global_seed: int,
    source_sha256: str,
    relative_path: str,
    variant_index: int,
    attempt: int,
) -> int:
    material = (
        f"{global_seed}\n{source_sha256}\n{relative_path}\n{variant_index}\n{attempt}"
    ).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def pixel_center(width: int, height: int) -> tuple[float, float]:
    return ((width - 1) / 2.0, (height - 1) / 2.0)


def identity_matrix() -> np.ndarray:
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def flip_matrix(width: int) -> np.ndarray:
    return np.array([[-1.0, 0.0, float(width - 1)], [0.0, 1.0, 0.0]], dtype=np.float64)


def translation_matrix(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, float(tx)], [0.0, 1.0, float(ty)]], dtype=np.float64)


def scale_matrix(scale: float, center: tuple[float, float]) -> np.ndarray:
    cx, cy = center
    return np.array(
        [[scale, 0.0, cx - scale * cx], [0.0, scale, cy - scale * cy]],
        dtype=np.float64,
    )


def rotation_matrix(degrees: float, center: tuple[float, float]) -> np.ndarray:
    """Counter-clockwise rotation in image coordinates, matching OpenCV."""
    theta = math.radians(degrees)
    alpha = math.cos(theta)
    beta = math.sin(theta)
    cx, cy = center
    return np.array(
        [
            [alpha, beta, (1.0 - alpha) * cx - beta * cy],
            [-beta, alpha, beta * cx + (1.0 - alpha) * cy],
        ],
        dtype=np.float64,
    )


def compose_affine(matrices: list[np.ndarray]) -> np.ndarray:
    """Compose forward matrices. The first matrix is applied to the point first."""
    combined = np.eye(3, dtype=np.float64)
    for matrix in matrices:
        full = np.eye(3, dtype=np.float64)
        full[:2, :] = np.asarray(matrix, dtype=np.float64)
        combined = full @ combined
    return combined[:2, :].copy()


def apply_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [np.asarray(points, dtype=np.float64), np.ones((len(points), 1), dtype=np.float64)],
        axis=1,
    )
    return (np.asarray(matrix, dtype=np.float64) @ homogeneous.T).T


def swap_symmetric_landmarks(points: np.ndarray) -> np.ndarray:
    swapped = np.array(points, dtype=np.float64, copy=True)
    swapped[[LEFT_EYE, RIGHT_EYE]] = points[[RIGHT_EYE, LEFT_EYE]]
    swapped[[LEFT_MOUTH, RIGHT_MOUTH]] = points[[RIGHT_MOUTH, LEFT_MOUTH]]
    return swapped


def sample_parameters(rng: random.Random, width: int, height: int) -> dict[str, object]:
    horizontal_flip = rng.random() < FLIP_PROBABILITY
    if rng.random() < ROTATION_PROBABILITY:
        rotation_degrees = rng.uniform(-ROTATION_LIMIT_DEGREES, ROTATION_LIMIT_DEGREES)
    else:
        rotation_degrees = 0.0
    if rng.random() < SSR_PROBABILITY:
        shift_x = rng.uniform(-SHIFT_LIMIT_FRACTION, SHIFT_LIMIT_FRACTION) * width
        shift_y = rng.uniform(-SHIFT_LIMIT_FRACTION, SHIFT_LIMIT_FRACTION) * height
        scale = rng.uniform(SCALE_MIN, SCALE_MAX)
        ssr_rotation_degrees = rng.uniform(-SSR_ROTATION_LIMIT_DEGREES, SSR_ROTATION_LIMIT_DEGREES)
    else:
        shift_x = 0.0
        shift_y = 0.0
        scale = 1.0
        ssr_rotation_degrees = 0.0
    if rng.random() < PHOTOMETRIC_PROBABILITY:
        brightness = rng.uniform(-PHOTOMETRIC_LIMIT, PHOTOMETRIC_LIMIT)
        contrast = rng.uniform(-PHOTOMETRIC_LIMIT, PHOTOMETRIC_LIMIT)
    else:
        brightness = 0.0
        contrast = 0.0
    return {
        "brightness": float(brightness),
        "contrast": float(contrast),
        "horizontal_flip": bool(horizontal_flip),
        "rotation_degrees": float(rotation_degrees),
        "scale": float(scale),
        "shift_x": float(shift_x),
        "shift_y": float(shift_y),
        "ssr_rotation_degrees": float(ssr_rotation_degrees),
    }


def geometry_is_identity(parameters: dict[str, object]) -> bool:
    return (
        not parameters["horizontal_flip"]
        and parameters["rotation_degrees"] == 0.0
        and parameters["scale"] == 1.0
        and parameters["shift_x"] == 0.0
        and parameters["shift_y"] == 0.0
        and parameters["ssr_rotation_degrees"] == 0.0
    )


def geometry_matrices(parameters: dict[str, object], width: int, height: int) -> list[np.ndarray]:
    center = pixel_center(width, height)
    matrices: list[np.ndarray] = []
    if parameters["horizontal_flip"]:
        matrices.append(flip_matrix(width))
    if parameters["rotation_degrees"] != 0.0:
        matrices.append(rotation_matrix(float(parameters["rotation_degrees"]), center))
    if parameters["scale"] != 1.0:
        matrices.append(scale_matrix(float(parameters["scale"]), center))
    if parameters["ssr_rotation_degrees"] != 0.0:
        matrices.append(rotation_matrix(float(parameters["ssr_rotation_degrees"]), center))
    if parameters["shift_x"] != 0.0 or parameters["shift_y"] != 0.0:
        matrices.append(
            translation_matrix(float(parameters["shift_x"]), float(parameters["shift_y"]))
        )
    return matrices


def transform_landmarks(
    points: np.ndarray,
    matrix: np.ndarray,
    horizontal_flip: bool,
) -> np.ndarray:
    transformed = apply_points(points, matrix)
    if horizontal_flip:
        return swap_symmetric_landmarks(transformed)
    return transformed


def warp_image(
    image: np.ndarray,
    matrix: np.ndarray,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    height, width = image.shape[:2]
    return cv2.warpAffine(
        image,
        np.asarray(matrix, dtype=np.float64),
        (width, height),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )


def apply_brightness_contrast(
    image: np.ndarray,
    brightness: float,
    contrast: float,
) -> np.ndarray:
    if brightness == 0.0 and contrast == 0.0:
        return np.array(image, copy=True)
    working = image.astype(np.float64)
    working = (working - 127.5) * (1.0 + contrast) + 127.5 + brightness * 255.0
    np.clip(working, 0.0, 255.0, out=working)
    return np.rint(working).astype(np.uint8)


def render_augmentation(
    image: np.ndarray,
    landmarks: np.ndarray,
    parameters: dict[str, object],
    interpolation: int = cv2.INTER_LINEAR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    matrix = compose_affine(geometry_matrices(parameters, width, height))
    if geometry_is_identity(parameters):
        warped = np.array(image, copy=True)
    else:
        warped = warp_image(image, matrix, interpolation)
    augmented = apply_brightness_contrast(
        warped,
        float(parameters["brightness"]),
        float(parameters["contrast"]),
    )
    transformed = transform_landmarks(
        np.asarray(landmarks, dtype=np.float64),
        matrix,
        bool(parameters["horizontal_flip"]),
    )
    return augmented, transformed, matrix


def rgb_sha256(image: np.ndarray) -> str:
    array = np.ascontiguousarray(image, dtype=np.uint8)
    return hashlib.sha256(array.tobytes()).hexdigest()


def landmarks_invalid(points: np.ndarray, width: int, height: int) -> str | None:
    if points.shape != (LANDMARK_COUNT, 2):
        return "invalid_landmark_shape"
    if not np.isfinite(points).all():
        return "non_finite_landmarks"
    if (
        np.any(points[:, 0] < 0)
        or np.any(points[:, 1] < 0)
        or np.any(points[:, 0] >= width)
        or np.any(points[:, 1] >= height)
    ):
        return "landmarks_out_of_bounds"
    return None


def rejection_reason(
    image: np.ndarray,
    landmarks: np.ndarray,
    source_sha256: str,
    forbidden_hashes: set[str],
    width: int,
    height: int,
) -> str | None:
    if image.shape != (height, width, 3) or image.dtype != np.uint8:
        return "invalid_image_shape"
    landmark_reason = landmarks_invalid(landmarks, width, height)
    if landmark_reason is not None:
        return landmark_reason
    digest = rgb_sha256(image)
    if digest == source_sha256:
        return "unchanged_image"
    if digest in forbidden_hashes:
        return "duplicate_hash"
    return None


def load_rgb(path: Path) -> tuple[np.ndarray, str]:
    with Image.open(path) as image:
        image.load()
        rgb = image.convert("RGB")
        array = np.array(rgb, dtype=np.uint8, copy=True)
    return array, rgb_sha256(array)


def load_landmarks(path: Path) -> np.ndarray:
    text = path.read_text(encoding="utf-8-sig")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != LANDMARK_COUNT:
        raise ValueError(f"expected {LANDMARK_COUNT} landmark rows in {path}")
    points = []
    for line in lines:
        parts = line.replace(",", " ").split()
        if len(parts) != 2:
            raise ValueError(f"malformed landmark row in {path}")
        x_coord = float(parts[0])
        y_coord = float(parts[1])
        if not math.isfinite(x_coord) or not math.isfinite(y_coord):
            raise ValueError(f"non-finite landmark in {path}")
        points.append((x_coord, y_coord))
    return np.asarray(points, dtype=np.float64)


def save_landmarks(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{format(float(x_coord), '.17g')} {format(float(y_coord), '.17g')}"
        for x_coord, y_coord in points
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path, format="PNG", compress_level=1)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, write_contents) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            write_contents(handle)
        os.replace(temporary, path)
    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    def write_contents(handle) -> None:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)

    atomic_write(path, write_contents)


def write_json(path: Path, payload: dict[str, object]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write(path, lambda handle: handle.write(text))


def matrix_json(matrix: np.ndarray) -> str:
    rows = [[float(value) for value in row] for row in np.asarray(matrix).tolist()]
    return json.dumps(rows, separators=(",", ":"))


def augmented_paths(source_relative: str, variant_index: int) -> tuple[str, str]:
    source = Path(source_relative)
    parent = "" if str(source.parent) == "." else source.parent.as_posix()
    image_name = f"{source.stem}_aug{variant_index}.png"
    landmark_name = f"{source.stem}_aug{variant_index}.txt"
    if parent:
        return f"images/{parent}/{image_name}", f"landmarks/{parent}/{landmark_name}"
    return f"images/{image_name}", f"landmarks/{landmark_name}"


def contained_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    root_resolved = root.resolve()
    if path != root_resolved and root_resolved not in path.parents:
        raise ValueError(f"path escapes the output directory: {relative}")
    return path


def neutral_record(row: dict[str, str]) -> dict[str, str]:
    return {
        "source_root": "dataset",
        "image_path": row["relative_path"],
        "landmark_path": row["landmark_relative_path"],
        "identity": row["identity"],
        "class_id": row["class_id"],
        "source_relative_path": row["relative_path"],
        "source_rgb_sha256": row["rgb_sha256"],
        "rgb_sha256": row["rgb_sha256"],
        "augmentation_index": "",
        "is_augmented": "false",
        "horizontal_flip": "false",
        "affine_matrix": matrix_json(identity_matrix()),
        "transformation_parameters": json_compact({"type": "original"}),
    }


def ensure_output_safe(dataset: Path, output: Path) -> None:
    dataset_resolved = dataset.resolve()
    output_resolved = output.resolve()
    if output_resolved == dataset_resolved or dataset_resolved in output_resolved.parents:
        raise ValueError("refusing to write augmentation inside the original dataset")
    if output_resolved == dataset_resolved or output_resolved in dataset_resolved.parents:
        raise ValueError("refusing to use a dataset directory as the augmentation output")


def prepare_output(output: Path) -> None:
    for name in ("images", "landmarks"):
        path = output / name
        if path.exists():
            shutil.rmtree(path)
    output.mkdir(parents=True, exist_ok=True)


def validate_settings(seed: int, variants: int, max_attempts: int, limit: int | None) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if variants < 1:
        raise ValueError("variants must be at least 1")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")


def generate_variant(
    image: np.ndarray,
    landmarks: np.ndarray,
    source_relative: str,
    source_sha256: str,
    variant_index: int,
    seed: int,
    max_attempts: int,
    forbidden_hashes: set[str],
    reserved_hashes: set[str],
) -> tuple[dict[str, object] | None, dict[str, int], str | None]:
    height, width = image.shape[:2]
    reasons: Counter[str] = Counter()
    for attempt in range(max_attempts):
        variant_seed = derive_seed(seed, source_sha256, source_relative, variant_index, attempt)
        parameters = sample_parameters(random.Random(variant_seed), width, height)
        augmented, transformed, matrix = render_augmentation(image, landmarks, parameters)
        blocked = set(forbidden_hashes)
        blocked.update(reserved_hashes)
        reason = rejection_reason(augmented, transformed, source_sha256, blocked, width, height)
        if reason is not None:
            reasons[reason] += 1
            continue
        parameters = dict(parameters)
        parameters["attempt"] = attempt
        parameters["seed"] = variant_seed
        parameters["variant_index"] = variant_index
        return (
            {
                "image": augmented,
                "landmarks": transformed,
                "matrix": matrix,
                "parameters": parameters,
                "rgb_sha256": rgb_sha256(augmented),
            },
            dict(reasons),
            None,
        )
    last_reason = reasons.most_common(1)[0][0] if reasons else "no_attempt"
    return None, dict(reasons), last_reason


def build_failure(
    row: dict[str, str],
    variant_index: str,
    attempts: int,
    reason: str,
    reason_counts: dict[str, int],
    detail: str,
) -> dict[str, str]:
    return {
        "source_relative_path": row["relative_path"],
        "identity": row["identity"],
        "class_id": row["class_id"],
        "variant_index": variant_index,
        "attempts": str(attempts),
        "reason": reason,
        "attempt_reason_counts": json_compact(reason_counts),
        "detail": detail,
    }


def augment_source(
    dataset: Path,
    row: dict[str, str],
    variants: int,
    seed: int,
    max_attempts: int,
    forbidden_hashes: set[str],
    held_out_paths: set[str],
) -> tuple[list[dict[str, object]], dict[str, str] | None, int, Counter[str]]:
    relative_path = row["relative_path"]
    if relative_path in held_out_paths:
        return [], build_failure(
            row, "", 0, "split_isolation", {}, "source path is in validation or test"
        ), 0, Counter()
    image_path = dataset / relative_path
    landmark_path = dataset / row["landmark_relative_path"]
    try:
        image, digest = load_rgb(image_path)
    except (OSError, ValueError) as exc:
        return [], build_failure(row, "", 0, "unreadable_image", {}, type(exc).__name__), 0, Counter()
    if digest != row["rgb_sha256"]:
        return [], build_failure(
            row,
            "",
            0,
            "source_hash_mismatch",
            {},
            "decoded RGB hash differs from the split manifest",
        ), 0, Counter()
    height, width = image.shape[:2]
    if image.ndim != 3 or image.shape[2] != 3 or (width, height) != (IMAGE_SIZE, IMAGE_SIZE):
        return [], build_failure(
            row, "", 0, "unexpected_source_dimensions", {}, f"shape={image.shape}"
        ), 0, Counter()
    try:
        landmarks = load_landmarks(landmark_path)
    except (OSError, ValueError) as exc:
        return [], build_failure(row, "", 0, "unreadable_landmarks", {}, str(exc)), 0, Counter()
    source_problem = landmarks_invalid(landmarks, width, height)
    if source_problem is not None:
        return [], build_failure(
            row, "", 0, source_problem, {}, "source landmarks are not usable"
        ), 0, Counter()

    accepted: list[dict[str, object]] = []
    reserved: set[str] = set()
    reason_totals: Counter[str] = Counter()
    for variant_index in range(variants):
        generated, reason_counts, reason = generate_variant(
            image,
            landmarks,
            relative_path,
            row["rgb_sha256"],
            variant_index,
            seed,
            max_attempts,
            forbidden_hashes,
            reserved,
        )
        reason_totals.update(reason_counts)
        if generated is None:
            return [], build_failure(
                row,
                str(variant_index),
                max_attempts,
                reason or "generation_failed",
                dict(reason_totals),
                f"no valid sample for variant {variant_index} after {max_attempts} attempts",
            ), sum(reason_totals.values()), reason_totals
        accepted.append(generated)
        reserved.add(str(generated["rgb_sha256"]))
    return accepted, None, sum(reason_totals.values()), reason_totals


def manifest_row(row: dict[str, str], generated: dict[str, object], variant_index: int) -> dict[str, str]:
    image_relative, landmark_relative = augmented_paths(row["relative_path"], variant_index)
    parameters = generated["parameters"]
    return {
        "source_root": "augmentation",
        "image_path": image_relative,
        "landmark_path": landmark_relative,
        "identity": row["identity"],
        "class_id": row["class_id"],
        "source_relative_path": row["relative_path"],
        "source_rgb_sha256": row["rgb_sha256"],
        "rgb_sha256": str(generated["rgb_sha256"]),
        "augmentation_index": str(variant_index),
        "is_augmented": "true",
        "horizontal_flip": bool_text(bool(parameters["horizontal_flip"])),
        "affine_matrix": matrix_json(generated["matrix"]),
        "transformation_parameters": json_compact(parameters),
    }


def write_generated(output: Path, record: dict[str, str], generated: dict[str, object]) -> None:
    save_png(contained_path(output, record["image_path"]), generated["image"])
    save_landmarks(contained_path(output, record["landmark_path"]), generated["landmarks"])


def parse_matrix(text: str) -> np.ndarray:
    payload = json.loads(text)
    matrix = np.asarray(payload, dtype=np.float64)
    if matrix.shape != (2, 3):
        raise ValueError("affine matrix is not 2x3")
    return matrix


def output_inventory(output: Path, suffix: str) -> set[str]:
    root = output.resolve()
    found = set()
    if not output.exists():
        return found
    for path in output.rglob(f"*{suffix}"):
        if path.is_file():
            found.add(path.resolve().relative_to(root).as_posix())
    return found


def directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


def evaluate_integrity(
    dataset: Path,
    output: Path,
    selected_rows: list[dict[str, str]],
    validation_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    manifest_rows: list[dict[str, str]],
    failure_rows: list[dict[str, str]],
    variants: int,
    split_hashes_before: dict[str, str],
    split_paths: dict[str, Path],
) -> dict[str, object]:
    checks: list[dict[str, object]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"detail": detail, "name": name, "passed": bool(passed)})

    selected = {row["relative_path"]: row for row in selected_rows}
    failures = {row["source_relative_path"] for row in failure_rows}
    originals = [row for row in manifest_rows if row["is_augmented"] == "false"]
    augmented = [row for row in manifest_rows if row["is_augmented"] == "true"]
    by_source: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in augmented:
        by_source[row["source_relative_path"]].append(row)
    successful = set(by_source)
    expected_indices = {str(index) for index in range(variants)}
    index_ok = all(
        {row["augmentation_index"] for row in rows} == expected_indices and len(rows) == variants
        for rows in by_source.values()
    )
    partition_ok = successful.isdisjoint(failures) and successful | failures == set(selected)
    original_paths = [row["source_relative_path"] for row in originals]
    add(
        "exactly_three_variants_per_successful_source",
        partition_ok
        and index_ok
        and original_paths == [row["relative_path"] for row in selected_rows]
        and all(row["is_augmented"] == "false" for row in originals),
        f"successful_sources={len(successful)}, failed_sources={len(failures)}, variants={variants}",
    )

    held_out_paths = {row["relative_path"] for row in validation_rows + test_rows}
    held_out_hashes = {row["rgb_sha256"] for row in validation_rows + test_rows}
    augmented_sources = {row["source_relative_path"] for row in augmented}
    add(
        "no_validation_or_test_samples_augmented",
        augmented_sources.isdisjoint(held_out_paths),
        f"augmented_sources_in_held_out_splits={len(augmented_sources & held_out_paths)}",
    )

    generated_hashes = [row["rgb_sha256"] for row in augmented]
    hash_overlap = len(set(generated_hashes) & held_out_hashes)
    duplicate_generated = sum(count > 1 for count in Counter(generated_hashes).values())
    add(
        "no_generated_hash_overlaps_validation_or_test",
        hash_overlap == 0,
        f"overlapping_hashes={hash_overlap}",
    )
    add(
        "no_duplicate_generated_hashes",
        duplicate_generated == 0,
        f"duplicated_hashes={duplicate_generated}",
    )

    class_mismatch = 0
    trace_errors = 0
    bounds_errors = 0
    affine_errors = 0
    image_errors = 0
    hash_errors = 0
    for row in augmented:
        source = selected.get(row["source_relative_path"])
        if source is None or row["class_id"] != source["class_id"] or row["identity"] != source["identity"]:
            class_mismatch += 1
            trace_errors += 1
            continue
        if row["source_rgb_sha256"] != source["rgb_sha256"] or row["source_root"] != "augmentation":
            trace_errors += 1
        try:
            image_path = contained_path(output, row["image_path"])
            landmark_path = contained_path(output, row["landmark_path"])
        except ValueError:
            trace_errors += 1
            continue
        if not image_path.is_file() or not landmark_path.is_file():
            trace_errors += 1
            image_errors += 1
            continue
        try:
            with Image.open(image_path) as image:
                image.load()
                if image.mode != "RGB" or image.size != (IMAGE_SIZE, IMAGE_SIZE):
                    image_errors += 1
                array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
            if rgb_sha256(array) != row["rgb_sha256"] or array.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
                hash_errors += 1
        except (OSError, ValueError):
            image_errors += 1
            continue
        try:
            saved_points = load_landmarks(landmark_path)
            source_points = load_landmarks(dataset / source["landmark_relative_path"])
            matrix = parse_matrix(row["affine_matrix"])
            expected = transform_landmarks(
                source_points,
                matrix,
                row["horizontal_flip"] == "true",
            )
            if landmarks_invalid(saved_points, IMAGE_SIZE, IMAGE_SIZE) is not None:
                bounds_errors += 1
            if not np.allclose(saved_points, expected, atol=1e-6, rtol=0):
                affine_errors += 1
        except (OSError, ValueError, json.JSONDecodeError):
            affine_errors += 1
            bounds_errors += 1

    add(
        "landmarks_within_boundaries",
        bounds_errors == 0,
        f"out_of_bounds_or_unreadable={bounds_errors}",
    )
    add(
        "landmarks_match_recorded_affine",
        affine_errors == 0,
        f"affine_mismatches={affine_errors}",
    )
    add(
        "outputs_are_250x250_rgb",
        image_errors == 0,
        f"image_errors={image_errors}",
    )
    add(
        "generated_hashes_match_files",
        hash_errors == 0,
        f"hash_mismatches={hash_errors}",
    )
    add(
        "class_ids_unchanged",
        class_mismatch == 0,
        f"class_or_identity_mismatches={class_mismatch}",
    )
    add(
        "every_augmented_sample_traceable_to_source",
        trace_errors == 0 and all(row["source_relative_path"] in selected for row in augmented),
        f"trace_errors={trace_errors}",
    )

    expected_images = {row["image_path"] for row in augmented}
    expected_landmarks = {row["landmark_path"] for row in augmented}
    image_inventory = {path for path in output_inventory(output, ".png") if path.startswith("images/")}
    landmark_inventory = {
        path for path in output_inventory(output, ".txt") if path.startswith("landmarks/")
    }
    add(
        "output_files_match_manifest",
        image_inventory == expected_images and landmark_inventory == expected_landmarks,
        f"images={len(image_inventory)}/{len(expected_images)}, landmarks={len(landmark_inventory)}/{len(expected_landmarks)}",
    )

    split_hashes_after = {name: file_sha256(path) for name, path in split_paths.items()}
    add(
        "original_split_manifests_unchanged",
        split_hashes_after == split_hashes_before,
        "split manifest SHA-256 values are unchanged",
    )
    return {"checks": checks, "passed": all(check["passed"] for check in checks)}


def format_summary(statistics: dict[str, object]) -> str:
    counts = statistics["counts"]
    lines = [
        "Training augmentation",
        f"Dataset: {statistics['dataset']}",
        f"Output: {statistics['output']}",
        f"Seed: {statistics['seed']}",
        f"Strategy: {statistics['strategy']['name']}",
        "",
        f"Original training images selected: {counts['original_training_images']}",
        f"Generated images: {counts['generated_images']}",
        f"Total training samples: {counts['total_training_samples']}",
        f"Rejected attempts: {counts['rejected_attempts']}",
        f"Final source failures: {counts['final_failures']}",
        f"Integrity passed: {statistics['integrity_passed']}",
        f"Output size bytes: {counts['output_bytes']}",
    ]
    reasons = statistics["rejection_reason_counts"]
    if reasons:
        lines.extend(["", "Rejected-attempt reasons"])
        for reason in sorted(reasons):
            lines.append(f"  {reason}: {reasons[reason]}")
    return "\n".join(lines)


def run_augmentation(
    dataset: Path,
    train_manifest: Path,
    validation_manifest: Path,
    test_manifest: Path,
    output: Path,
    seed: int = DEFAULT_SEED,
    variants: int = DEFAULT_VARIANTS,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    limit: int | None = None,
) -> dict[str, object]:
    validate_settings(seed, variants, max_attempts, limit)
    dataset = Path(dataset).expanduser().resolve(strict=False)
    output = Path(output).expanduser().resolve(strict=False)
    split_paths = {
        "train": Path(train_manifest).expanduser().resolve(strict=False),
        "validation": Path(validation_manifest).expanduser().resolve(strict=False),
        "test": Path(test_manifest).expanduser().resolve(strict=False),
    }
    ensure_output_safe(dataset, output)
    if not dataset.is_dir():
        raise ValueError(f"dataset directory does not exist: {dataset}")
    split_hashes_before = {name: file_sha256(path) for name, path in split_paths.items()}
    cv2.setNumThreads(1)

    train_rows = sorted(read_csv(split_paths["train"]), key=lambda row: row["relative_path"])
    validation_rows = read_csv(split_paths["validation"])
    test_rows = read_csv(split_paths["test"])
    required = ("relative_path", "identity", "rgb_sha256", "landmark_relative_path", "class_id")
    for split_name, rows in (
        ("train", train_rows),
        ("validation", validation_rows),
        ("test", test_rows),
    ):
        if rows and any(column not in rows[0] for column in required):
            raise ValueError(f"{split_name} manifest is missing required columns")
    duplicate_paths = [path for path, count in Counter(row["relative_path"] for row in train_rows).items() if count > 1]
    if duplicate_paths:
        raise ValueError("training manifest contains duplicate paths, including " + duplicate_paths[0])

    selected_rows = train_rows[:limit] if limit is not None else list(train_rows)
    forbidden_hashes = {
        row["rgb_sha256"] for row in train_rows + validation_rows + test_rows if row.get("rgb_sha256")
    }
    held_out_paths = {row["relative_path"] for row in validation_rows + test_rows}
    prepare_output(output)

    manifest_rows: list[dict[str, str]] = []
    failure_rows: list[dict[str, str]] = []
    rejection_reasons: Counter[str] = Counter()
    rejected_attempts = 0
    total = len(selected_rows)
    for index, row in enumerate(selected_rows, start=1):
        generated_rows, failure, rejected, reasons = augment_source(
            dataset,
            row,
            variants,
            seed,
            max_attempts,
            forbidden_hashes,
            held_out_paths,
        )
        rejected_attempts += rejected
        rejection_reasons.update(reasons)
        manifest_rows.append(neutral_record(row))
        if failure is not None:
            failure_rows.append(failure)
        else:
            for variant_index, generated in enumerate(generated_rows):
                record = manifest_row(row, generated, variant_index)
                write_generated(output, record, generated)
                forbidden_hashes.add(record["rgb_sha256"])
                manifest_rows.append(record)
        if index == total or index % 100 == 0:
            print(f"processed {index}/{total} training images", file=sys.stderr, flush=True)

    report = evaluate_integrity(
        dataset,
        output,
        selected_rows,
        validation_rows,
        test_rows,
        manifest_rows,
        failure_rows,
        variants,
        split_hashes_before,
        split_paths,
    )
    generated_images = sum(row["is_augmented"] == "true" for row in manifest_rows)
    statistics: dict[str, object] = {
        "schema_version": 1,
        "dataset": str(dataset),
        "output": str(output),
        "seed": seed,
        "strategy": {
            "name": STRATEGY_NAME,
            "description": STRATEGY_DESCRIPTION,
            "variants_per_source": variants,
            "max_attempts_per_variant": max_attempts,
            "limit": limit,
            "pixel_center": "(width - 1) / 2, (height - 1) / 2",
            "landmark_bounds": "0 <= x < width and 0 <= y < height",
            "hash": "sha256 of decoded RGB bytes in row-major order",
        },
        "input_manifest_sha256": split_hashes_before,
        "runtime": {
            "python": ".".join(str(part) for part in sys.version_info[:3]),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "pillow": Image.__version__,
        },
        "counts": {
            "training_images_in_split": len(train_rows),
            "original_training_images": len(selected_rows),
            "generated_images": generated_images,
            "total_training_samples": len(manifest_rows),
            "rejected_attempts": rejected_attempts,
            "final_failures": len(failure_rows),
            "successful_sources": len(selected_rows) - len(failure_rows),
            "output_bytes": directory_size(output),
        },
        "rejection_reason_counts": dict(sorted(rejection_reasons.items())),
        "failure_reasons": dict(sorted(Counter(row["reason"] for row in failure_rows).items())),
        "integrity_passed": report["passed"],
    }
    write_csv(output / "augmented_train.csv", MANIFEST_FIELDS, manifest_rows)
    write_csv(output / "augmentation_failures.csv", FAILURE_FIELDS, failure_rows)
    write_json(output / "augmentation_statistics.json", statistics)
    write_json(output / "augmentation_integrity_report.json", report)
    statistics["counts"]["output_bytes"] = directory_size(output)
    write_json(output / "augmentation_statistics.json", statistics)
    if not report["passed"]:
        failed = [check["name"] for check in report["checks"] if not check["passed"]]
        raise RuntimeError("Augmentation integrity checks failed: " + ", ".join(failed))
    return statistics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        statistics = run_augmentation(
            Path(args.dataset),
            Path(args.train),
            Path(args.validation),
            Path(args.test),
            Path(args.output),
            seed=args.seed,
            variants=args.variants,
            max_attempts=args.max_attempts,
            limit=args.limit,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(format_summary(statistics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
