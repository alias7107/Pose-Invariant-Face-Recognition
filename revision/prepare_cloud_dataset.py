"""Build a portable training/validation archive for the cloud GPU.

The archive contains only files referenced by the training and validation
manifests. It does not read ``test.csv`` and it does not rewrite the source
manifests or image bytes.

Archive members are paths under ``pifr_data/``. ``checksums.sha256`` uses paths
relative to ``pifr_data/`` so it can be checked from the extracted directory.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

ARCHIVE_ROOT = "pifr_data"
CHUNK = 1024 * 1024


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def refuse_test_manifest(path: Path) -> None:
    if Path(path).name == "test.csv":
        raise ValueError("Refusing to open test.csv.")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def portable_relative(value: str, field: str) -> Path:
    text = str(value).strip()
    path = Path(text)
    if not text or path.is_absolute() or "\\" in text or ".." in path.parts or "." in path.parts:
        raise ValueError(f"{field} is not a portable relative path: {value!r}")
    return path


def load_class_mapping(path: Path) -> dict:
    refuse_test_manifest(path)
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("mapping"), dict):
        payload = payload["mapping"]
    if not isinstance(payload, dict) or not payload:
        raise ValueError("class mapping must be a non-empty object")
    mapping = {}
    for identity, class_id in payload.items():
        if isinstance(class_id, bool) or not isinstance(class_id, int):
            raise ValueError(f"class id for {identity} must be an integer")
        mapping[str(identity)] = class_id
    if sorted(mapping.values()) != list(range(len(mapping))):
        raise ValueError("class ids must be the contiguous range 0 .. N-1")
    return mapping


def regular_file(root: Path, relative: Path, field: str) -> Path:
    root = Path(root)
    candidate = root.joinpath(*relative.parts)
    current = candidate
    while True:
        if current.is_symlink():
            raise ValueError(f"refusing symbolic link for {field}: {relative.as_posix()}")
        if current == root or current == current.parent:
            break
        current = current.parent
    if not candidate.is_file():
        raise FileNotFoundError(f"missing {field}: {relative.as_posix()}")
    resolved_root = root.resolve()
    resolved = candidate.resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError(f"{field} escapes its root: {relative.as_posix()}")
    return candidate


def member_name(relative: str) -> str:
    path = portable_relative(relative, "archive member")
    return ARCHIVE_ROOT + "/" + path.as_posix()


def _tarinfo(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = int(size)
    info.mtime = 0
    info.mode = 0o644
    info.type = tarfile.REGTYPE
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


class _HashReader:
    def __init__(self, handle):
        self.handle = handle
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        chunk = self.handle.read(size)
        if chunk:
            self.digest.update(chunk)
        return chunk


def add_file(tar: tarfile.TarFile, arcname: str, source: Path) -> str:
    reader = _HashReader(source.open("rb"))
    try:
        tar.addfile(_tarinfo(arcname, source.stat().st_size), reader)
    finally:
        reader.handle.close()
    return reader.digest.hexdigest()


def add_bytes(tar: tarfile.TarFile, arcname: str, payload: bytes) -> str:
    tar.addfile(_tarinfo(arcname, len(payload)), io.BytesIO(payload))
    return hashlib.sha256(payload).hexdigest()


def _row_class(row: dict, mapping: dict) -> None:
    identity = row["identity"]
    if identity not in mapping:
        raise ValueError(f"{identity} is not in the class mapping")
    class_id = int(row["class_id"])
    if class_id != mapping[identity]:
        raise ValueError(
            f"{identity} has class_id {class_id}, but the class mapping says {mapping[identity]}"
        )


def collect_entries(dataset_root: Path, augmentation_root: Path, train_manifest: Path, validation_manifest: Path, class_mapping: Path):
    refuse_test_manifest(train_manifest)
    refuse_test_manifest(validation_manifest)
    refuse_test_manifest(class_mapping)
    mapping = load_class_mapping(class_mapping)
    entries = {}
    counts = {
        "original_training_images": 0,
        "augmented_training_images": 0,
        "training_records": 0,
        "validation_records": 0,
    }
    identities = set()
    train_rgb = set()
    train_source_rgb = set()
    validation_rgb = set()
    train_original_paths = set()
    validation_paths = set()

    def add_entry(root: Path, source_relative: Path, archive_relative: Path, field: str) -> None:
        source = regular_file(root, source_relative, field)
        archive_key = archive_relative.as_posix()
        previous = entries.get(archive_key)
        if previous is None:
            entries[archive_key] = source
        elif previous.resolve() != source.resolve():
            raise ValueError(f"archive path {archive_key} refers to two different files")

    with train_manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {"source_root", "image_path", "landmark_path", "identity", "class_id", "rgb_sha256"}
        missing = sorted(required - fields)
        if missing:
            raise ValueError(f"training manifest is missing columns {missing}")
        for row in reader:
            if str(row.get("split", "")).strip().lower() == "test":
                raise ValueError("Refusing to archive a test-split training row.")
            _row_class(row, mapping)
            source_root = row["source_root"].strip()
            image_relative = portable_relative(row["image_path"], "image_path")
            landmark_relative = portable_relative(row["landmark_path"], "landmark_path")
            if source_root == "dataset":
                root = dataset_root
                prefix = "originals"
                counts["original_training_images"] += 1
                train_original_paths.add(image_relative.as_posix())
            elif source_root == "augmentation":
                root = augmentation_root
                prefix = "augmentation"
                counts["augmented_training_images"] += 1
            else:
                raise ValueError(f"unsupported source_root {source_root!r}")
            add_entry(root, image_relative, Path(prefix) / image_relative, "training image")
            add_entry(root, landmark_relative, Path(prefix) / landmark_relative, "training landmark")
            identities.add(row["identity"])
            train_rgb.add(row["rgb_sha256"].strip().lower())
            if row.get("source_rgb_sha256"):
                train_source_rgb.add(row["source_rgb_sha256"].strip().lower())
            counts["training_records"] += 1

    with validation_manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {
            "relative_path",
            "landmark_relative_path",
            "identity",
            "class_id",
            "rgb_sha256",
            "split",
        }
        missing = sorted(required - fields)
        if missing:
            raise ValueError(f"validation manifest is missing columns {missing}")
        for row in reader:
            split = row["split"].strip().lower()
            if split == "test":
                raise ValueError("Refusing to archive a test-split validation row.")
            if split != "validation":
                raise ValueError(f"validation manifest has split {row['split']!r}")
            _row_class(row, mapping)
            image_relative = portable_relative(row["relative_path"], "relative_path")
            landmark_relative = portable_relative(row["landmark_relative_path"], "landmark_relative_path")
            validation_paths.add(image_relative.as_posix())
            add_entry(dataset_root, image_relative, Path("originals") / image_relative, "validation image")
            add_entry(
                dataset_root,
                landmark_relative,
                Path("originals") / landmark_relative,
                "validation landmark",
            )
            validation_rgb.add(row["rgb_sha256"].strip().lower())
            counts["validation_records"] += 1

    if counts["training_records"] == 0 or counts["validation_records"] == 0:
        raise ValueError("training and validation manifests must both contain records")
    overlap = (train_rgb | train_source_rgb) & validation_rgb
    if overlap:
        raise ValueError(f"training and validation RGB hashes overlap for {len(overlap)} values")
    leaked = train_original_paths & validation_paths
    if leaked:
        raise ValueError(f"{len(leaked)} validation image paths are also original training images")
    counts["unique_training_identities"] = len(identities)
    counts["class_count"] = len(mapping)
    return entries, counts, mapping


def checksum_text(digests: dict) -> bytes:
    lines = [f"{digest}  {name}\n" for name, digest in sorted(digests.items())]
    return "".join(lines).encode("utf-8")


def write_archive(output: Path, entries: dict, counts: dict, manifests: dict) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    if partial.exists():
        partial.unlink()
    digests = {}
    try:
        with open(partial, "wb") as raw, gzip.GzipFile(
            fileobj=raw,
            mode="wb",
            compresslevel=1,
            mtime=0,
        ) as compressed, tarfile.open(fileobj=compressed, mode="w|") as tar:
            for index, relative in enumerate(sorted(entries), start=1):
                digest = add_file(tar, member_name(relative), entries[relative])
                digests[relative] = digest
                if index % 2000 == 0:
                    print(f"archived {index} files", flush=True)
            info = {
                "format": "pifr_training_data/1",
                "description": (
                    "Training and validation files referenced by the supplied manifests. "
                    "The test split is not included."
                ),
                "compression": "gzip level 1",
                "test_split_included": False,
                "counts": counts,
                "layout": {
                    "originals": (
                        "Original images and landmark files for training rows with "
                        "source_root=dataset and for every validation row. "
                        "Paths are relative to this directory."
                    ),
                    "augmentation": (
                        "Generated training images and landmarks. Relative paths match "
                        "image_path and landmark_path in augmented_train.csv."
                    ),
                    "manifests": "Byte-for-byte copies of the source manifests.",
                    "checksums": (
                        "SHA-256 of every archived file except checksums.sha256. "
                        "Paths are relative to pifr_data/."
                    ),
                },
                "cloud_paths": {
                    "dataset_root": "pifr_data/originals",
                    "augmentation_root": "pifr_data/augmentation",
                    "train_manifest": "pifr_data/manifests/augmented_train.csv",
                    "validation_manifest": "pifr_data/manifests/validation.csv",
                    "class_mapping": "pifr_data/manifests/class_mapping.json",
                },
                "manifest_sha256": {name: sha256_file(path) for name, path in sorted(manifests.items())},
            }
            payload = (json.dumps(info, indent=2) + "\n").encode("utf-8")
            digests["dataset_info.json"] = add_bytes(tar, member_name("dataset_info.json"), payload)
            for name, path in manifests.items():
                digest = add_bytes(tar, member_name("manifests/" + name), Path(path).read_bytes())
                digests["manifests/" + name] = digest
            checksum_payload = checksum_text(digests)
            add_bytes(tar, member_name("checksums.sha256"), checksum_payload)
        os.replace(partial, output)
    except Exception:
        if partial.exists():
            partial.unlink()
        raise
    return sha256_file(output)


def parse_args(argv=None):
    root = repository_root()
    parser = argparse.ArgumentParser(description="Create the portable training/validation archive.")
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
        "--output",
        type=Path,
        default=root / "revision/outputs/cloud/pifr_training_data.tar.gz",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    entries, counts, _mapping = collect_entries(
        args.dataset_root,
        args.augmentation_root,
        args.train_manifest,
        args.validation_manifest,
        args.class_mapping,
    )
    manifests = {
        "augmented_train.csv": args.train_manifest,
        "validation.csv": args.validation_manifest,
        "class_mapping.json": args.class_mapping,
    }
    digest = write_archive(args.output, entries, counts, manifests)
    sidecar = args.output.with_name(args.output.name + ".sha256")
    sidecar.write_text(f"{digest}  {args.output.name}\n", encoding="utf-8")
    print(f"archive {args.output}")
    print(f"bytes {args.output.stat().st_size}")
    print(f"sha256 {digest}")
    print(
        "counts "
        f"original_training_images={counts['original_training_images']} "
        f"augmented_training_images={counts['augmented_training_images']} "
        f"training_records={counts['training_records']} "
        f"validation_records={counts['validation_records']} "
        f"unique_training_identities={counts['unique_training_identities']}"
    )


if __name__ == "__main__":
    main()
