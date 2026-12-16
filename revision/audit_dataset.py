

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import PIL
from PIL import Image

EXPECTED_WIDTH = 250
EXPECTED_HEIGHT = 250
REQUIRED_LANDMARK_PAIRS = 5
MIN_IMAGES_PER_IDENTITY = 2
LANDMARK_SUFFIX = "_landmarks.txt"
DATASET_ROOT_IDENTITY = "__dataset_root__"

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".gif",
}

VALIDATION_REASONS = (
    "unreadable_image",
    "unexpected_dimensions",
    "missing_annotation",
    "malformed_annotation",
    "invalid_landmark_count",
    "non_finite_coordinates",
    "coordinates_out_of_bounds",
)
POLICY_REASONS = (
    "cross_identity_duplicate",
    "within_identity_duplicate",
    "insufficient_identity_images",
)
REASON_ORDER = VALIDATION_REASONS + POLICY_REASONS
REASON_SEPARATOR = "|"

MANIFEST_FIELDS = (
    "relative_path",
    "identity",
    "readable",
    "width",
    "height",
    "mode",
    "rgb_sha256",
    "landmark_relative_path",
    "annotation_present",
    "landmark_pairs",
    "validation_pass",
    "duplicate_group_size",
    "within_identity_group_size",
    "n_identities_sharing_hash",
    "is_cross_identity_duplicate",
    "is_within_identity_representative",
    "eligible_before_identity_minimum",
    "in_valid_manifest",
    "exclusion_reasons",
    "detail",
)
VALID_FIELDS = (
    "relative_path",
    "identity",
    "rgb_sha256",
    "width",
    "height",
    "mode",
    "landmark_relative_path",
)
INVALID_FIELDS = (
    "relative_path",
    "identity",
    "width",
    "height",
    "mode",
    "landmark_relative_path",
    "annotation_present",
    "landmark_pairs",
    "exclusion_reasons",
    "detail",
)
DUPLICATE_FIELDS = (
    "rgb_sha256",
    "relative_path",
    "identity",
    "width",
    "height",
    "validation_pass",
    "duplicate_group_size",
    "within_identity_group_size",
    "n_identities_sharing_hash",
    "identities_sharing_hash",
    "is_cross_identity_duplicate",
    "is_within_identity_representative",
    "in_valid_manifest",
    "exclusion_reasons",
)
IDENTITY_FIELDS = (
    "identity",
    "n_images",
    "n_readable",
    "n_validation_pass",
    "n_unique_hashes",
    "n_images_in_duplicate_groups",
    "n_cross_identity_images",
    "n_eligible_before_identity_minimum",
    "n_valid_manifest",
    "below_minimum",
)


@dataclass
class Sample:
    relative_path: str
    identity: str
    width: int | None = None
    height: int | None = None
    mode: str = ""
    readable: bool = False
    rgb_sha256: str = ""
    landmark_relative_path: str = ""
    annotation_present: bool = False
    landmark_pairs: int | None = None
    validation_reasons: list[str] = field(default_factory=list)
    detail: str = ""
    duplicate_group_size: int = 0
    within_identity_group_size: int = 0
    n_identities_sharing_hash: int = 0
    identities_sharing_hash: str = ""
    is_cross_identity_duplicate: bool = False
    is_within_identity_representative: bool = False
    within_identity_duplicate_excluded: bool = False
    exclusion_reasons: list[str] = field(default_factory=list)
    eligible_before_identity_minimum: bool = False
    in_valid_manifest: bool = False

    @property
    def validation_pass(self) -> bool:
        return not self.validation_reasons


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit identity folders of face images and five-point landmark "
            "files. Writes manifests and does not modify the dataset."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Root directory containing one subdirectory per identity.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Directory where the audit CSV and JSON files are written.",
    )
    return parser.parse_args(argv)


def ordered_reasons(reasons: set[str] | list[str]) -> list[str]:
    present = set(reasons)
    unknown = present.difference(REASON_ORDER)
    if unknown:
        raise RuntimeError(f"Unknown exclusion reasons: {sorted(unknown)}")
    return [reason for reason in REASON_ORDER if reason in present]


def join_reasons(reasons: list[str]) -> str:
    return REASON_SEPARATOR.join(reasons)


def bool_text(value: bool) -> str:
    return "true" if value else "false"


def blank_int(value: int | None) -> str:
    return "" if value is None else str(value)


def json_number(value: float) -> int | float:
    number = float(value)
    if number.is_integer():
        return int(number)
    return round(number, 6)


def summarize_counts(counts: list[int]) -> dict[str, int | float | None]:
    if not counts:
        return {
            "n_identities": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "total": 0,
        }
    return {
        "n_identities": len(counts),
        "min": min(counts),
        "max": max(counts),
        "mean": json_number(statistics.mean(counts)),
        "median": json_number(statistics.median(counts)),
        "total": int(sum(counts)),
    }


def relative_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def identity_of(relative_path: str) -> str:
    parts = relative_path.split("/")
    if len(parts) < 2:
        return DATASET_ROOT_IDENTITY
    return parts[0]


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def is_landmark(path: Path) -> bool:
    return path.name.endswith(LANDMARK_SUFFIX)


def iter_sorted_files(root: Path) -> list[Path]:
    discovered: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in filenames:
            discovered.append(Path(dirpath) / name)
    return discovered


def decode_image(path: Path) -> tuple[int, int, str, str]:
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        mode = image.mode or ""
        pixel_bytes = image.convert("RGB").tobytes()
    expected_bytes = width * height * 3
    if len(pixel_bytes) != expected_bytes:
        raise ValueError("decoded RGB byte length does not match the image size")
    digest = hashlib.sha256(pixel_bytes).hexdigest()
    return width, height, mode, digest


def parse_annotation(
    path: Path, width: int | None, height: int | None
) -> tuple[list[str], int | None, str]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        return ["malformed_annotation"], None, f"annotation_read_error={type(exc).__name__}"

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    malformed = 0
    non_finite = 0
    out_of_bounds = 0
    for line in lines:
        parts = line.replace(",", " ").split()
        if len(parts) != 2:
            malformed += 1
            continue
        try:
            x_coord = float(parts[0])
            y_coord = float(parts[1])
        except ValueError:
            malformed += 1
            continue
        if not math.isfinite(x_coord) or not math.isfinite(y_coord):
            non_finite += 1
            continue
        if (
            width is not None
            and height is not None
            and (x_coord < 0 or y_coord < 0 or x_coord >= width or y_coord >= height)
        ):
            out_of_bounds += 1

    reasons: list[str] = []
    details: list[str] = []
    if len(lines) != REQUIRED_LANDMARK_PAIRS:
        reasons.append("invalid_landmark_count")
        details.append(f"landmark_lines={len(lines)}")
    if malformed:
        reasons.append("malformed_annotation")
        details.append(f"malformed_lines={malformed}")
    if non_finite:
        reasons.append("non_finite_coordinates")
        details.append(f"non_finite_lines={non_finite}")
    if out_of_bounds:
        reasons.append("coordinates_out_of_bounds")
        details.append(f"out_of_bounds_points={out_of_bounds}")
    return ordered_reasons(reasons), len(lines), ";".join(details)


def inspect_image(path: Path, root: Path) -> Sample:
    relative_path = relative_posix(path, root)
    sample = Sample(relative_path=relative_path, identity=identity_of(relative_path))
    landmark_path = path.with_name(f"{path.stem}{LANDMARK_SUFFIX}")
    sample.landmark_relative_path = relative_posix(landmark_path, root)
    sample.annotation_present = landmark_path.is_file()

    reasons: list[str] = []
    details: list[str] = []
    try:
        width, height, mode, digest = decode_image(path)
    except Exception as exc:
        sample.readable = False
        reasons.append("unreadable_image")
        details.append(f"read_error={type(exc).__name__}")
        width = None
        height = None
    else:
        sample.readable = True
        sample.width = width
        sample.height = height
        sample.mode = mode
        sample.rgb_sha256 = digest
        if (width, height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
            reasons.append("unexpected_dimensions")
            details.append(f"size={width}x{height}")

    if not sample.annotation_present:
        reasons.append("missing_annotation")
    else:
        annotation_reasons, pair_count, annotation_detail = parse_annotation(
            landmark_path, sample.width, sample.height
        )
        sample.landmark_pairs = pair_count
        reasons.extend(annotation_reasons)
        if annotation_detail:
            details.append(annotation_detail)

    sample.validation_reasons = ordered_reasons(reasons)
    sample.detail = ";".join(details)
    return sample


def discover(root: Path) -> tuple[list[Sample], dict[str, int]]:
    image_stems: dict[Path, set[str]] = defaultdict(set)
    image_paths: list[Path] = []
    landmark_paths: list[Path] = []
    other_files = 0

    for path in iter_sorted_files(root):
        if is_image(path):
            image_paths.append(path)
            image_stems[path.parent].add(path.stem)
        elif is_landmark(path):
            landmark_paths.append(path)
        elif path.is_file():
            other_files += 1

    orphans = 0
    for landmark_path in landmark_paths:
        stem = landmark_path.name[: -len(LANDMARK_SUFFIX)]
        if stem not in image_stems[landmark_path.parent]:
            orphans += 1

    samples = [inspect_image(path, root) for path in image_paths]
    samples.sort(key=lambda sample: sample.relative_path)
    inventory = {
        "landmark_files": len(landmark_paths),
        "orphan_landmark_files": orphans,
        "other_non_image_files": other_files,
    }
    return samples, inventory


def identity_names(root: Path, samples: list[Sample]) -> list[str]:
    names: set[str] = set()
    for child in root.iterdir():
        if child.is_symlink() or not child.is_dir():
            continue
        names.add(child.name)
    for sample in samples:
        if sample.identity != DATASET_ROOT_IDENTITY:
            names.add(sample.identity)
    if any(sample.identity == DATASET_ROOT_IDENTITY for sample in samples):
        names.add(DATASET_ROOT_IDENTITY)
    return sorted(names)


def annotate_duplicates(samples: list[Sample]) -> None:
    grouped: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        if sample.rgb_sha256:
            grouped[sample.rgb_sha256].append(sample)

    for group in grouped.values():
        identities = sorted({sample.identity for sample in group})
        identity_label = "|".join(identities)
        cross_identity = len(identities) > 1
        by_identity: dict[str, list[Sample]] = defaultdict(list)
        for sample in group:
            by_identity[sample.identity].append(sample)

        for sample in group:
            sample.duplicate_group_size = len(group)
            sample.within_identity_group_size = len(by_identity[sample.identity])
            sample.n_identities_sharing_hash = len(identities)
            sample.identities_sharing_hash = identity_label
            sample.is_cross_identity_duplicate = cross_identity

        for members in by_identity.values():
            valid_members = sorted(
                (sample for sample in members if sample.validation_pass),
                key=lambda sample: sample.relative_path,
            )
            if len(valid_members) > 1:
                for extra in valid_members[1:]:
                    extra.within_identity_duplicate_excluded = True
            if not cross_identity and len(members) > 1 and valid_members:
                valid_members[0].is_within_identity_representative = True


def apply_exclusions(samples: list[Sample]) -> None:
    for sample in samples:
        reasons = set(sample.validation_reasons)
        if sample.is_cross_identity_duplicate:
            reasons.add("cross_identity_duplicate")
        if sample.within_identity_duplicate_excluded:
            reasons.add("within_identity_duplicate")
        sample.exclusion_reasons = ordered_reasons(reasons)
        sample.eligible_before_identity_minimum = not sample.exclusion_reasons

    eligible_counts = Counter(
        sample.identity for sample in samples if sample.eligible_before_identity_minimum
    )
    for sample in samples:
        sample.in_valid_manifest = False
        if not sample.eligible_before_identity_minimum:
            continue
        if eligible_counts[sample.identity] < MIN_IMAGES_PER_IDENTITY:
            sample.exclusion_reasons = ordered_reasons(
                set(sample.exclusion_reasons) | {"insufficient_identity_images"}
            )
            continue
        sample.in_valid_manifest = True


def build_identity_rows(names: list[str], samples: list[Sample]) -> list[dict[str, str]]:
    grouped: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        grouped[sample.identity].append(sample)

    rows: list[dict[str, str]] = []
    for name in names:
        members = grouped.get(name, [])
        hashes = {sample.rgb_sha256 for sample in members if sample.rgb_sha256}
        n_valid = sum(sample.in_valid_manifest for sample in members)
        rows.append(
            {
                "identity": name,
                "n_images": str(len(members)),
                "n_readable": str(sum(sample.readable for sample in members)),
                "n_validation_pass": str(sum(sample.validation_pass for sample in members)),
                "n_unique_hashes": str(len(hashes)),
                "n_images_in_duplicate_groups": str(
                    sum(sample.duplicate_group_size > 1 for sample in members)
                ),
                "n_cross_identity_images": str(
                    sum(sample.is_cross_identity_duplicate for sample in members)
                ),
                "n_eligible_before_identity_minimum": str(
                    sum(sample.eligible_before_identity_minimum for sample in members)
                ),
                "n_valid_manifest": str(n_valid),
                "below_minimum": bool_text(n_valid < MIN_IMAGES_PER_IDENTITY),
            }
        )
    return rows


def exclusion_stage(sample: Sample) -> str:
    if sample.in_valid_manifest:
        return "included"
    validation = set(sample.validation_reasons)
    if validation:
        return "excluded_for_validation"
    policy = set(sample.exclusion_reasons)
    if policy & {"cross_identity_duplicate", "within_identity_duplicate"}:
        return "excluded_for_duplication"
    if "insufficient_identity_images" in policy:
        return "excluded_for_insufficient_identity"
    raise RuntimeError(f"Sample {sample.relative_path} has no exclusion stage")


def build_statistics(
    dataset: Path,
    output: Path,
    samples: list[Sample],
    identity_rows: list[dict[str, str]],
    inventory: dict[str, int],
) -> dict[str, object]:
    reason_counts = {reason: 0 for reason in REASON_ORDER}
    stage_counts = {
        "included": 0,
        "excluded_for_validation": 0,
        "excluded_for_duplication": 0,
        "excluded_for_insufficient_identity": 0,
    }
    for sample in samples:
        for reason in sample.exclusion_reasons:
            reason_counts[reason] += 1
        stage_counts[exclusion_stage(sample)] += 1

    hash_groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        if sample.rgb_sha256:
            hash_groups[sample.rgb_sha256].append(sample)

    duplicate_groups = 0
    images_in_duplicate_groups = 0
    cross_groups = 0
    images_in_cross_groups = 0
    within_groups = 0
    for group in hash_groups.values():
        if len(group) < 2:
            continue
        duplicate_groups += 1
        images_in_duplicate_groups += len(group)
        identities = {sample.identity for sample in group}
        if len(identities) > 1:
            cross_groups += 1
            images_in_cross_groups += len(group)
        by_identity: dict[str, int] = Counter(sample.identity for sample in group)
        within_groups += sum(count > 1 for count in by_identity.values())

    image_counts = [int(row["n_images"]) for row in identity_rows]
    before_counts = [count for count in image_counts if count > 0]
    after_counts = [
        int(row["n_valid_manifest"])
        for row in identity_rows
        if int(row["n_valid_manifest"]) > 0
    ]
    identities_with_images = len(before_counts)
    identities_without_images = sum(count == 0 for count in image_counts)
    identities_after = len(after_counts)
    identities_removed_by_minimum = sum(
        0 < int(row["n_eligible_before_identity_minimum"]) < MIN_IMAGES_PER_IDENTITY
        for row in identity_rows
    )

    if sum(stage_counts.values()) != len(samples):
        raise RuntimeError("Exclusion stages do not partition the discovered images")
    if sum(before_counts) != len(samples):
        raise RuntimeError("Per-identity image counts do not sum to the discovered images")
    if sum(after_counts) != stage_counts["included"]:
        raise RuntimeError("Per-identity valid counts do not sum to the valid manifest")
    images_removed_by_minimum = sum(
        int(row["n_eligible_before_identity_minimum"])
        for row in identity_rows
        if 0 < int(row["n_eligible_before_identity_minimum"]) < MIN_IMAGES_PER_IDENTITY
    )
    if images_removed_by_minimum != stage_counts["excluded_for_insufficient_identity"]:
        raise RuntimeError("Identity-minimum image count does not match the exclusion stage")

    return {
        "schema_version": 1,
        "dataset_path": str(dataset),
        "output_path": str(output),
        "audit_rules": {
            "expected_width": EXPECTED_WIDTH,
            "expected_height": EXPECTED_HEIGHT,
            "landmark_pairs_required": REQUIRED_LANDMARK_PAIRS,
            "landmark_file_suffix": LANDMARK_SUFFIX,
            "min_distinct_valid_images_per_identity": MIN_IMAGES_PER_IDENTITY,
            "coordinate_frame": "x increases right and y increases down",
            "coordinate_in_bounds": "0 <= x < width and 0 <= y < height, using the decoded image size",
            "duplicate_hash": "sha256 of decoded RGB pixels in row-major byte order",
            "cross_identity_policy": (
                "exclude every readable image whose RGB hash appears under more than one identity"
            ),
            "representative_policy": (
                "for a hash that stays inside one identity, keep the lexicographically "
                "smallest valid relative path"
            ),
            "paths": "manifest paths are relative to the dataset root and use forward slashes",
            "traversal": "directory and file names are sorted; symbolic links are not followed",
            "dataset_files": "read only; nothing in the dataset is deleted or rewritten",
        },
        "runtime": {
            "python": ".".join(str(part) for part in sys.version_info[:3]),
            "pillow": PIL.__version__,
        },
        "counts": {
            "images_before_filtering": len(samples),
            "images_after_filtering": stage_counts["included"],
            "identities_before_filtering": identities_with_images,
            "identities_after_filtering": identities_after,
            "identity_directories": len(identity_rows),
            "identity_directories_without_images": identities_without_images,
            "images_readable": sum(sample.readable for sample in samples),
            "images_unreadable": sum(not sample.readable for sample in samples),
            "images_validation_pass": sum(sample.validation_pass for sample in samples),
            "images_validation_fail": sum(not sample.validation_pass for sample in samples),
            "duplicate_groups": duplicate_groups,
            "images_in_duplicate_groups": images_in_duplicate_groups,
            "cross_identity_duplicate_groups": cross_groups,
            "images_in_cross_identity_groups": images_in_cross_groups,
            "within_identity_duplicate_groups": within_groups,
            "identities_removed_by_minimum": identities_removed_by_minimum,
            "landmark_files": inventory["landmark_files"],
            "orphan_landmark_files": inventory["orphan_landmark_files"],
            "other_non_image_files": inventory["other_non_image_files"],
        },
        "exclusion_stage_counts": stage_counts,
        "exclusion_reason_counts": reason_counts,
        "images_per_identity_before_filtering": summarize_counts(before_counts),
        "images_per_identity_after_filtering": summarize_counts(after_counts),
    }


def assert_invariants(samples: list[Sample], identity_rows: list[dict[str, str]]) -> None:
    paths = [sample.relative_path for sample in samples]
    if paths != sorted(paths):
        raise RuntimeError("Discovered images are not sorted by relative path")
    if len(paths) != len(set(paths)):
        raise RuntimeError("Duplicate relative paths were discovered")

    valid = [sample for sample in samples if sample.in_valid_manifest]
    if [sample.relative_path for sample in valid] != sorted(sample.relative_path for sample in valid):
        raise RuntimeError("Valid manifest is not sorted")

    by_identity: dict[str, list[Sample]] = defaultdict(list)
    by_hash: dict[str, set[str]] = defaultdict(set)
    for sample in valid:
        if sample.exclusion_reasons or not sample.validation_pass:
            raise RuntimeError(f"Included sample has exclusion reasons: {sample.relative_path}")
        if sample.is_cross_identity_duplicate:
            raise RuntimeError(f"Cross-identity duplicate was included: {sample.relative_path}")
        if sample.relative_path.startswith("/") or Path(sample.relative_path).is_absolute():
            raise RuntimeError(f"Manifest path is not relative: {sample.relative_path}")
        by_identity[sample.identity].append(sample)
        by_hash[sample.rgb_sha256].add(sample.identity)

    for identity, members in by_identity.items():
        if len(members) < MIN_IMAGES_PER_IDENTITY:
            raise RuntimeError(f"Identity {identity} has fewer than two valid images")
        hashes = [sample.rgb_sha256 for sample in members]
        if len(hashes) != len(set(hashes)):
            raise RuntimeError(f"Identity {identity} retains duplicate RGB images")

    for digest, identities in by_hash.items():
        if len(identities) > 1:
            raise RuntimeError(f"Hash {digest} remains under multiple identities")

    reported = {row["identity"]: int(row["n_valid_manifest"]) for row in identity_rows}
    counted = Counter(sample.identity for sample in valid)
    for identity in counted:
        if identity not in reported:
            raise RuntimeError(f"Valid identity missing from distribution: {identity}")
    for row in identity_rows:
        identity = row["identity"]
        n_valid = int(row["n_valid_manifest"])
        if counted.get(identity, 0) != n_valid:
            raise RuntimeError(f"Identity distribution mismatch for {identity}")
        below_minimum = row["below_minimum"] == "true"
        if below_minimum != (n_valid < MIN_IMAGES_PER_IDENTITY):
            raise RuntimeError(f"Below-minimum flag mismatch for {identity}")


def sample_manifest_row(sample: Sample) -> dict[str, str]:
    return {
        "relative_path": sample.relative_path,
        "identity": sample.identity,
        "readable": bool_text(sample.readable),
        "width": blank_int(sample.width),
        "height": blank_int(sample.height),
        "mode": sample.mode,
        "rgb_sha256": sample.rgb_sha256,
        "landmark_relative_path": sample.landmark_relative_path,
        "annotation_present": bool_text(sample.annotation_present),
        "landmark_pairs": blank_int(sample.landmark_pairs),
        "validation_pass": bool_text(sample.validation_pass),
        "duplicate_group_size": str(sample.duplicate_group_size),
        "within_identity_group_size": str(sample.within_identity_group_size),
        "n_identities_sharing_hash": str(sample.n_identities_sharing_hash),
        "is_cross_identity_duplicate": bool_text(sample.is_cross_identity_duplicate),
        "is_within_identity_representative": bool_text(sample.is_within_identity_representative),
        "eligible_before_identity_minimum": bool_text(sample.eligible_before_identity_minimum),
        "in_valid_manifest": bool_text(sample.in_valid_manifest),
        "exclusion_reasons": join_reasons(sample.exclusion_reasons),
        "detail": sample.detail,
    }


def atomic_writer(path: Path, write_contents) -> None:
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
            lineterminator="\n",
            extrasaction="raise",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    atomic_writer(path, write_contents)


def write_json(path: Path, payload: dict[str, object]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    def write_contents(handle) -> None:
        handle.write(text)

    atomic_writer(path, write_contents)


def write_reports(
    output: Path,
    samples: list[Sample],
    identity_rows: list[dict[str, str]],
    stats: dict[str, object],
) -> None:
    manifest_rows = [sample_manifest_row(sample) for sample in samples]
    valid_rows = [
        {
            "relative_path": sample.relative_path,
            "identity": sample.identity,
            "rgb_sha256": sample.rgb_sha256,
            "width": blank_int(sample.width),
            "height": blank_int(sample.height),
            "mode": sample.mode,
            "landmark_relative_path": sample.landmark_relative_path,
        }
        for sample in samples
        if sample.in_valid_manifest
    ]
    invalid_rows = [
        {
            "relative_path": sample.relative_path,
            "identity": sample.identity,
            "width": blank_int(sample.width),
            "height": blank_int(sample.height),
            "mode": sample.mode,
            "landmark_relative_path": sample.landmark_relative_path,
            "annotation_present": bool_text(sample.annotation_present),
            "landmark_pairs": blank_int(sample.landmark_pairs),
            "exclusion_reasons": join_reasons(sample.exclusion_reasons),
            "detail": sample.detail,
        }
        for sample in samples
        if sample.validation_reasons
    ]
    duplicate_rows = [
        {
            "rgb_sha256": sample.rgb_sha256,
            "relative_path": sample.relative_path,
            "identity": sample.identity,
            "width": blank_int(sample.width),
            "height": blank_int(sample.height),
            "validation_pass": bool_text(sample.validation_pass),
            "duplicate_group_size": str(sample.duplicate_group_size),
            "within_identity_group_size": str(sample.within_identity_group_size),
            "n_identities_sharing_hash": str(sample.n_identities_sharing_hash),
            "identities_sharing_hash": sample.identities_sharing_hash,
            "is_cross_identity_duplicate": bool_text(sample.is_cross_identity_duplicate),
            "is_within_identity_representative": bool_text(sample.is_within_identity_representative),
            "in_valid_manifest": bool_text(sample.in_valid_manifest),
            "exclusion_reasons": join_reasons(sample.exclusion_reasons),
        }
        for sample in sorted(
            (sample for sample in samples if sample.duplicate_group_size > 1),
            key=lambda sample: (sample.rgb_sha256, sample.relative_path),
        )
    ]
    write_csv(output / "dataset_manifest.csv", MANIFEST_FIELDS, manifest_rows)
    write_csv(output / "valid_dataset_manifest.csv", VALID_FIELDS, valid_rows)
    write_csv(output / "invalid_samples.csv", INVALID_FIELDS, invalid_rows)
    write_csv(output / "duplicate_samples.csv", DUPLICATE_FIELDS, duplicate_rows)
    write_csv(output / "identity_distribution.csv", IDENTITY_FIELDS, identity_rows)
    write_json(output / "dataset_statistics.json", stats)


def format_summary(stats: dict[str, object]) -> str:
    counts = stats["counts"]
    stages = stats["exclusion_stage_counts"]
    reasons = stats["exclusion_reason_counts"]
    before = stats["images_per_identity_before_filtering"]
    after = stats["images_per_identity_after_filtering"]
    reason_lines = "\n".join(
        f"  {reason}: {reasons[reason]}" for reason in REASON_ORDER
    )
    return "\n".join(
        [
            "Dataset audit",
            f"Dataset: {stats['dataset_path']}",
            f"Output: {stats['output_path']}",
            "",
            "Before filtering",
            f"  Images: {counts['images_before_filtering']}",
            f"  Identities with images: {counts['identities_before_filtering']}",
            f"  Identity directories: {counts['identity_directories']}",
            f"  Identity directories without images: {counts['identity_directories_without_images']}",
            "",
            "After filtering",
            f"  Images: {counts['images_after_filtering']}",
            f"  Identities: {counts['identities_after_filtering']}",
            "",
            "Validation",
            f"  Readable: {counts['images_readable']}",
            f"  Unreadable: {counts['images_unreadable']}",
            f"  Validation pass: {counts['images_validation_pass']}",
            f"  Validation fail: {counts['images_validation_fail']}",
            "",
            "Duplicates",
            f"  Duplicate groups: {counts['duplicate_groups']}",
            f"  Images in duplicate groups: {counts['images_in_duplicate_groups']}",
            f"  Cross-identity groups: {counts['cross_identity_duplicate_groups']}",
            f"  Images in cross-identity groups: {counts['images_in_cross_identity_groups']}",
            f"  Within-identity duplicate groups: {counts['within_identity_duplicate_groups']}",
            "",
            "Exclusion stages",
            f"  Included: {stages['included']}",
            f"  Excluded for validation: {stages['excluded_for_validation']}",
            f"  Excluded for duplication: {stages['excluded_for_duplication']}",
            f"  Excluded for fewer than 2 remaining images: {stages['excluded_for_insufficient_identity']}",
            f"  Identities removed by that minimum: {counts['identities_removed_by_minimum']}",
            "",
            "Images per identity before filtering",
            f"  min: {before['min']}",
            f"  median: {before['median']}",
            f"  mean: {before['mean']}",
            f"  max: {before['max']}",
            "",
            "Images per identity after filtering",
            f"  min: {after['min']}",
            f"  median: {after['median']}",
            f"  mean: {after['mean']}",
            f"  max: {after['max']}",
            "",
            "Exclusion reasons",
            reason_lines,
            "",
            "Other files",
            f"  Landmark files: {counts['landmark_files']}",
            f"  Orphan landmark files: {counts['orphan_landmark_files']}",
            f"  Other non-image files: {counts['other_non_image_files']}",
        ]
    )


def ensure_paths(dataset_arg: str, output_arg: str) -> tuple[Path, Path]:
    dataset = Path(dataset_arg).expanduser().resolve(strict=False)
    output = Path(output_arg).expanduser().resolve(strict=False)
    if not dataset.is_dir():
        raise SystemExit(f"Dataset directory does not exist: {dataset}")
    if output == dataset or dataset in output.parents:
        raise SystemExit(f"Refusing to write outputs inside the dataset directory: {output}")
    return dataset, output


def run_audit(dataset: Path, output: Path) -> dict[str, object]:
    samples, inventory = discover(dataset)
    annotate_duplicates(samples)
    apply_exclusions(samples)
    names = identity_names(dataset, samples)
    identity_rows = build_identity_rows(names, samples)
    assert_invariants(samples, identity_rows)
    stats = build_statistics(dataset, output, samples, identity_rows, inventory)
    write_reports(output, samples, identity_rows, stats)
    return stats


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset, output = ensure_paths(args.dataset, args.output)
    stats = run_audit(dataset, output)
    print(format_summary(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
