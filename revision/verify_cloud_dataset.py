"""Verify the portable training archive and load it with the training data pipeline.

The temporary extraction directory is removed when verification finishes. The
archive itself is left in place. This script does not open ``test.csv``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tarfile
import tempfile
from pathlib import Path

from prepare_cloud_dataset import (
    ARCHIVE_ROOT,
    CHUNK,
    portable_relative,
    refuse_test_manifest,
    repository_root,
    sha256_file,
)

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def parse_args(argv=None):
    root = repository_root()
    parser = argparse.ArgumentParser(description="Verify the portable training/validation archive.")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument(
        "--augmentation-root",
        type=Path,
        default=root / "revision/outputs/augmentation",
    )
    parser.add_argument(
        "--train-manifest",
        type=Path,
        default=root / "revision/outputs/augmentation/augmented_train.csv",
    )
    parser.add_argument(
        "--validation-manifest",
        type=Path,
        default=root / "revision/outputs/splits/validation.csv",
    )
    parser.add_argument(
        "--class-mapping",
        type=Path,
        default=root / "revision/outputs/splits/class_mapping.json",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=root / "revision/outputs/cloud/pifr_training_data.tar.gz",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=root / "revision/outputs/cloud/cloud_dataset_report.json",
    )
    return parser.parse_args(argv)


def parse_checksums(payload: bytes) -> dict:
    entries = {}
    text = payload.decode("utf-8")
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        if "  " not in line:
            raise ValueError(f"checksums.sha256 line {line_number} is malformed")
        digest, relative = line.split("  ", 1)
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"checksums.sha256 line {line_number} has a bad digest")
        portable_relative(relative, "checksum path")
        if relative in entries:
            raise ValueError(f"duplicate checksum entry {relative}")
        entries[relative] = digest
    if not entries:
        raise ValueError("checksums.sha256 is empty")
    return entries


def safe_target(dest: Path, name: str) -> Path:
    if name.startswith("/") or "\\" in name:
        raise ValueError(f"archive member is not portable: {name}")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or "." in relative.parts:
        raise ValueError(f"archive member is not portable: {name}")
    dest_root = dest.resolve()
    target = dest_root.joinpath(*relative.parts)
    if target != dest_root and dest_root not in target.parents:
        raise ValueError(f"archive member escapes the extraction directory: {name}")
    return target


def extract_archive(archive: Path, dest: Path):
    computed = {}
    checksum_bytes = None
    seen = set()
    with tarfile.open(os.fspath(archive), "r|gz") as tar:
        for member in tar:
            name = member.name.replace("\\", "/")
            while name.startswith("./"):
                name = name[2:]
            if name in seen:
                raise ValueError(f"duplicate archive member {name}")
            seen.add(name)
            if member.issym() or member.islnk():
                raise ValueError(f"refusing link member {name}")
            if not member.isfile():
                raise ValueError(f"refusing non-regular archive member {name}")
            if not name.startswith(ARCHIVE_ROOT + "/"):
                raise ValueError(f"archive member is outside {ARCHIVE_ROOT}/: {name}")
            relative = name[len(ARCHIVE_ROOT) + 1 :]
            portable_relative(relative, "archive member")
            if Path(relative).name == "test.csv" or relative.endswith("/test.csv"):
                raise ValueError("Refusing to extract a test manifest.")
            target = safe_target(dest, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                raise ValueError(f"archive member has no data: {name}")
            digest = hashlib.sha256()
            with target.open("wb") as handle:
                for chunk in iter(lambda: source.read(CHUNK), b""):
                    digest.update(chunk)
                    handle.write(chunk)
            if relative == "checksums.sha256":
                checksum_bytes = target.read_bytes()
            else:
                computed[relative] = digest.hexdigest()
    if checksum_bytes is None:
        raise ValueError("archive is missing checksums.sha256")
    return computed, checksum_bytes


def source_for(relative: str, dataset_root: Path, augmentation_root: Path, manifests: dict):
    if relative.startswith("originals/"):
        return dataset_root / portable_relative(relative[len("originals/") :], "original")
    if relative.startswith("augmentation/"):
        return augmentation_root / portable_relative(relative[len("augmentation/") :], "augmentation")
    if relative.startswith("manifests/"):
        name = relative[len("manifests/") :]
        if name not in manifests:
            raise ValueError(f"unexpected manifest in archive: {relative}")
        return manifests[name]
    if relative == "dataset_info.json":
        return None
    raise ValueError(f"unexpected archive path {relative}")


def manifest_counts(data_root: Path):
    train_path = data_root / "manifests" / "augmented_train.csv"
    validation_path = data_root / "manifests" / "validation.csv"
    refuse_test_manifest(train_path)
    refuse_test_manifest(validation_path)
    original = augmented = 0
    identities = set()
    train_rgb = set()
    train_source_rgb = set()
    train_paths = set()
    referenced = set()
    with train_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("split", "")).strip().lower() == "test":
                raise ValueError("training manifest contains a test-split row")
            source = row["source_root"].strip()
            image = portable_relative(row["image_path"], "image_path").as_posix()
            landmark = portable_relative(row["landmark_path"], "landmark_path").as_posix()
            if source == "dataset":
                original += 1
                prefix = "originals"
                train_paths.add(image)
            elif source == "augmentation":
                augmented += 1
                prefix = "augmentation"
            else:
                raise ValueError(f"unsupported source_root {source!r}")
            referenced.add(f"{prefix}/{image}")
            referenced.add(f"{prefix}/{landmark}")
            identities.add(row["identity"])
            train_rgb.add(row["rgb_sha256"].strip().lower())
            if row.get("source_rgb_sha256"):
                train_source_rgb.add(row["source_rgb_sha256"].strip().lower())
    validation_rgb = set()
    validation_paths = set()
    validation_records = 0
    with validation_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            split = row["split"].strip().lower()
            if split == "test":
                raise ValueError("validation manifest contains a test-split row")
            if split != "validation":
                raise ValueError(f"validation manifest has split {row['split']!r}")
            image = portable_relative(row["relative_path"], "relative_path").as_posix()
            landmark = portable_relative(row["landmark_relative_path"], "landmark_relative_path").as_posix()
            validation_paths.add(image)
            referenced.add(f"originals/{image}")
            referenced.add(f"originals/{landmark}")
            validation_rgb.add(row["rgb_sha256"].strip().lower())
            validation_records += 1
    return {
        "original_training_images": original,
        "augmented_training_images": augmented,
        "training_records": original + augmented,
        "validation_records": validation_records,
        "unique_training_identities": len(identities),
        "train_rgb": train_rgb,
        "train_source_rgb": train_source_rgb,
        "validation_rgb": validation_rgb,
        "train_paths": train_paths,
        "validation_paths": validation_paths,
        "referenced": referenced,
        "identities": identities,
    }


def decoded_batch(records, include_landmarks: bool):
    from data_pipeline import make_dataset

    dataset = make_dataset(
        records,
        batch_size=2,
        include_landmarks=include_landmarks,
        shuffle=False,
        seed=42,
        num_parallel_calls=1,
        prefetch=1,
    )
    image, targets = next(iter(dataset))
    image_shape = [int(value) for value in image.shape]
    if image.dtype.name != "float32":
        raise ValueError(f"decoded image dtype is {image.dtype.name}")
    if image_shape != [2, 250, 250, 3]:
        raise ValueError(f"decoded image shape is {image_shape}")
    import tensorflow as tf

    if not bool(tf.reduce_all(tf.math.is_finite(image))):
        raise ValueError("decoded image is not finite")
    if "face_recognition" not in targets:
        raise ValueError("decoded batch has no class label")
    if include_landmarks and tuple(int(value) for value in targets["landmarks"].shape) != (2, 5, 2):
        raise ValueError("decoded landmarks do not have shape (2, 5, 2)")
    return {"image_shape": image_shape, "finite": True}


def load_with_pipeline(data_root: Path, summary: dict) -> dict:
    from data_pipeline import class_count, load_class_mapping, read_manifest

    mapping_path = data_root / "manifests" / "class_mapping.json"
    mapping = load_class_mapping(mapping_path)
    training = read_manifest(
        data_root / "manifests" / "augmented_train.csv",
        data_root / "originals",
        data_root / "augmentation",
        mapping,
    )
    validation = read_manifest(
        data_root / "manifests" / "validation.csv",
        data_root / "originals",
        data_root / "augmentation",
        mapping,
    )
    if len(training) != summary["training_records"] or len(validation) != summary["validation_records"]:
        raise ValueError("data_pipeline record counts do not match the manifests")
    for record in training + validation:
        if not Path(record.image_path).is_file() or not Path(record.landmark_path).is_file():
            raise ValueError(f"data_pipeline could not resolve {record.image_relative}")
        if record.identity not in mapping or record.class_id != mapping[record.identity]:
            raise ValueError(f"class mapping mismatch for {record.identity}")
    if class_count(mapping) != summary["class_count"]:
        raise ValueError("data_pipeline class count does not match the class mapping")
    training_batch = decoded_batch(training, include_landmarks=True)
    validation_batch = decoded_batch(validation, include_landmarks=True)
    return {
        "training_records": len(training),
        "validation_records": len(validation),
        "class_count": class_count(mapping),
        "training_batch": training_batch,
        "validation_batch": validation_batch,
    }


def verify(args) -> dict:
    for path in (args.train_manifest, args.validation_manifest, args.class_mapping):
        refuse_test_manifest(path)
    archive = Path(args.archive)
    archive_sha = sha256_file(archive)
    sidecar = archive.with_name(archive.name + ".sha256")
    sidecar_sha = ""
    if sidecar.is_file():
        sidecar_sha = sidecar.read_text(encoding="utf-8").split()[0]
    problems = []
    if sidecar_sha != archive_sha:
        problems.append("external SHA-256 sidecar does not match the archive")
    counts = {}
    pipeline = {}
    overlap_count = None
    path_overlap_count = None
    with tempfile.TemporaryDirectory(prefix="pifr-cloud-verify-") as temporary:
        dest = Path(temporary)
        computed, checksum_bytes = extract_archive(archive, dest)
        listed = parse_checksums(checksum_bytes)
        if set(listed) != set(computed):
            problems.append("checksum list does not match the archived files")
        mismatches = [name for name, digest in listed.items() if computed.get(name) != digest]
        if mismatches:
            problems.append(f"{len(mismatches)} archived checksums do not match the file bytes")
        manifests = {
            "augmented_train.csv": Path(args.train_manifest),
            "validation.csv": Path(args.validation_manifest),
            "class_mapping.json": Path(args.class_mapping),
        }
        source_mismatches = 0
        for relative, digest in listed.items():
            source = source_for(
                relative,
                Path(args.dataset_root),
                Path(args.augmentation_root),
                manifests,
            )
            if source is None:
                continue
            if not source.is_file() or source.is_symlink() or sha256_file(source) != digest:
                source_mismatches += 1
        if source_mismatches:
            problems.append(f"{source_mismatches} archived files do not match the source files")
        data_root = dest / ARCHIVE_ROOT
        summary = manifest_counts(data_root)
        info = json.loads((data_root / "dataset_info.json").read_text(encoding="utf-8"))
        counts = {key: summary[key] for key in (
            "original_training_images",
            "augmented_training_images",
            "training_records",
            "validation_records",
            "unique_training_identities",
        )}
        recorded = info.get("counts", {})
        for key, value in counts.items():
            if recorded.get(key) != value:
                problems.append(f"dataset_info {key} is {recorded.get(key)}, recomputed {value}")
        if info.get("test_split_included") is not False:
            problems.append("dataset_info does not say the test split is excluded")
        mapping = json.loads((data_root / "manifests" / "class_mapping.json").read_text(encoding="utf-8"))
        if sorted(mapping.values()) != list(range(len(mapping))):
            problems.append("class mapping ids are not contiguous")
        counts["class_count"] = len(mapping)
        summary["class_count"] = len(mapping)
        if summary["identities"] - set(mapping):
            problems.append("training identities are missing from the class mapping")
        overlap = (summary["train_rgb"] | summary["train_source_rgb"]) & summary["validation_rgb"]
        path_overlap = summary["train_paths"] & summary["validation_paths"]
        overlap_count = len(overlap)
        path_overlap_count = len(path_overlap)
        if overlap_count:
            problems.append(f"{overlap_count} training and validation RGB hashes overlap")
        if path_overlap_count:
            problems.append(f"{path_overlap_count} validation paths are also original training images")
        present = set()
        for path in data_root.rglob("*"):
            if path.is_symlink():
                problems.append(f"extracted symbolic link {path}")
                continue
            if path.is_file():
                present.add(path.relative_to(data_root).as_posix())
        expected = set(listed) | {"checksums.sha256"}
        unexpected = sorted(present - expected)
        missing = sorted(expected - present)
        if unexpected:
            problems.append(f"{len(unexpected)} unexpected archive files, including {unexpected[:5]}")
        if missing:
            problems.append(f"{len(missing)} checksummed files are missing from the extraction")
        unreferenced = sorted(path for path in present if (
            path.startswith("originals/") or path.startswith("augmentation/")
        ) and path not in summary["referenced"])
        if unreferenced:
            problems.append(f"{len(unreferenced)} image or annotation files are not referenced by the manifests")
        absent = sorted(summary["referenced"] - present)
        if absent:
            problems.append(f"{len(absent)} referenced image or annotation files are absent")
        if (data_root / "manifests" / "test.csv").exists() or any(path.name == "test.csv" for path in data_root.rglob("*")):
            problems.append("a test manifest is present in the archive")
        if not problems:
            pipeline = load_with_pipeline(data_root, summary)
    report = {
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": archive_sha,
        "external_checksum_file": str(sidecar),
        "external_checksum_matches": sidecar_sha == archive_sha,
        "counts": counts,
        "rgb_hash_overlap": overlap_count,
        "path_overlap": path_overlap_count,
        "data_pipeline": pipeline,
        "problems": problems,
        "passed": not problems,
        "test_manifest_included": False,
    }
    return report


def main(argv=None) -> None:
    args = parse_args(argv)
    report = None
    try:
        report = verify(args)
    except Exception as exc:
        report = {
            "archive": str(args.archive),
            "passed": False,
            "problems": [f"{type(exc).__name__}: {exc}"],
        }
        if Path(args.archive).is_file():
            report["archive_bytes"] = Path(args.archive).stat().st_size
            report["archive_sha256"] = sha256_file(args.archive)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"report {args.report}")
    print(f"passed {report['passed']}")
    if report.get("archive_sha256"):
        print(f"sha256 {report['archive_sha256']}")
    if report.get("archive_bytes") is not None:
        print(f"bytes {report['archive_bytes']}")
    if not report["passed"]:
        for problem in report["problems"]:
            print(problem)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
