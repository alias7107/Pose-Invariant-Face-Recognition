#!/usr/bin/env python3
"""Split the audited manifest into a closed-set identification protocol.

The input is the valid-image manifest produced by the dataset audit. This
script does not read, move, or modify images, landmark files, or the manifest.

"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED_COLUMNS = ("relative_path", "identity", "rgb_sha256")
ADDED_COLUMNS = ("class_id", "split")
SPLIT_NAMES = ("train", "validation", "test")
STRATEGY_NAME = "closed_set_holdout_stratified_by_image_count"
STRATEGY_DESCRIPTION = (
    "Closed-set face identification split. Identities are processed in Unicode "
    "code-point order. Within each identity, records are sorted by relative_path "
    "and rgb_sha256, then shuffled with an explicit Fisher-Yates shuffle driven "
    "by random.Random(seed) and randrange. The first shuffled image is held out "
    "and every remaining image is assigned to training. An identity with fewer "
    "than two images is rejected. Held-out images are stratified by the identity's "
    "original image count. Strata are processed from the smallest count to the "
    "largest. Within a stratum, held-out records are sorted by identity, "
    "relative_path, and rgb_sha256, then shuffled with the same random stream. "
    "Validation receives round(stratum_size * validation_fraction) images, using "
    "Python 3 round-half-to-even, and the remaining held-out images go to test. "
    "Class IDs are the alphabetical ranks of the training identities, starting at "
    "0, and are shared by every split. CSV rows are sorted by relative_path."
)

OUTPUT_FILES = (
    "train.csv",
    "validation.csv",
    "test.csv",
    "class_mapping.json",
    "split_statistics.json",
    "split_integrity_report.json",
)


class IntegrityError(RuntimeError):
    def __init__(self, report: dict[str, object]) -> None:
        self.report = report
        failed = [check["name"] for check in report["checks"] if not check["passed"]]
        super().__init__("Split integrity checks failed: " + ", ".join(failed))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a reproducible closed-set train, validation, and test split "
            "from a valid image manifest."
        )
    )
    parser.add_argument("--manifest", required=True, help="CSV manifest to split.")
    parser.add_argument("--output", required=True, help="Directory for split files.")
    parser.add_argument("--seed", type=int, default=42, help="Integer random seed.")
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="Fraction of each held-out stratum assigned to validation.",
    )
    return parser.parse_args(argv)


def json_number(value: float) -> int | float:
    number = float(value)
    if number.is_integer():
        return int(number)
    return round(number, 6)


def percentage(count: int, total: int) -> int | float:
    if total <= 0:
        raise ValueError("cannot compute a percentage of an empty split")
    return json_number(100.0 * count / total)


def validate_parameters(seed: object, validation_fraction: object) -> float:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(validation_fraction, bool) or not isinstance(validation_fraction, (int, float)):
        raise ValueError("validation_fraction must be a real number from 0 through 1")
    fraction = float(validation_fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("validation_fraction must be between 0 and 1 inclusive")
    return fraction


def fisher_yates(items: list, rng: random.Random) -> list:
    """Return a new permutation. The input list is left unchanged."""
    shuffled = list(items)
    for index in range(len(shuffled) - 1, 0, -1):
        swap_index = rng.randrange(index + 1)
        shuffled[index], shuffled[swap_index] = shuffled[swap_index], shuffled[index]
    return shuffled


def record_key(row: dict[str, str]) -> tuple[str, str, str]:
    return (row["identity"], row["relative_path"], row["rgb_sha256"])


def parse_class_id(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return None


def duplicate_values(values: list[str]) -> list[str]:
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if count > 1)


def load_manifest(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]], str]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read manifest: {exc}") from exc
    digest = hashlib.sha256(payload).hexdigest()
    try:
        text = payload.decode("utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("manifest is not valid UTF-8") from exc

    reader = csv.DictReader(io.StringIO(text))
    fieldnames = tuple(reader.fieldnames or ())
    if not fieldnames:
        raise ValueError("manifest has no header")
    if any(name is None or name == "" for name in fieldnames):
        raise ValueError("manifest contains an empty column name")
    if len(fieldnames) != len(set(fieldnames)):
        raise ValueError("manifest contains duplicate column names")
    missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
    if missing:
        raise ValueError("manifest is missing required columns: " + ", ".join(missing))
    reserved = [name for name in ADDED_COLUMNS if name in fieldnames]
    if reserved:
        raise ValueError("manifest already contains column(s): " + ", ".join(reserved))

    rows: list[dict[str, str]] = []
    for line_number, row in enumerate(reader, start=2):
        if row is None or any(row.get(name) is None for name in fieldnames):
            raise ValueError(f"manifest row {line_number} does not match the header")
        cleaned = {name: row[name] for name in fieldnames}
        rows.append(cleaned)

    if not rows:
        raise ValueError("manifest contains no records")
    for column in REQUIRED_COLUMNS:
        blanks = [row["relative_path"] or f"line with blank {column}" for row in rows if row[column].strip() == ""]
        if blanks:
            raise ValueError(f"manifest contains a blank {column}")

    duplicate_paths = duplicate_values([row["relative_path"] for row in rows])
    if duplicate_paths:
        raise ValueError("manifest contains duplicate relative_path values, including " + duplicate_paths[0])
    duplicate_hashes = duplicate_values([row["rgb_sha256"] for row in rows])
    if duplicate_hashes:
        raise ValueError("manifest contains duplicate rgb_sha256 values, including " + duplicate_hashes[0])
    return fieldnames, rows, digest


def group_by_identity(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["identity"]].append(row)
    short = sorted(identity for identity, members in grouped.items() if len(members) < 2)
    if short:
        preview = ", ".join(short[:5])
        raise ValueError(
            f"{len(short)} identities have fewer than 2 images, including {preview}"
        )
    return grouped


def split_records(
    rows: list[dict[str, str]],
    seed: int,
    validation_fraction: float,
) -> tuple[list[dict[str, object]], dict[str, int]]:
    grouped = group_by_identity(rows)
    rng = random.Random(seed)
    training_rows: list[dict[str, str]] = []
    held_out: dict[str, dict[str, str]] = {}

    for identity in sorted(grouped):
        ordered = sorted(grouped[identity], key=lambda row: (row["relative_path"], row["rgb_sha256"]))
        shuffled = fisher_yates(ordered, rng)
        held_out[identity] = shuffled[0]
        training_rows.extend(shuffled[1:])

    strata: dict[int, list[dict[str, str]]] = defaultdict(list)
    for identity in sorted(held_out):
        strata[len(grouped[identity])].append(held_out[identity])

    validation_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []
    for size in sorted(strata):
        ordered = sorted(strata[size], key=record_key)
        shuffled = fisher_yates(ordered, rng)
        validation_count = round(len(shuffled) * validation_fraction)
        if not isinstance(validation_count, int) or not 0 <= validation_count <= len(shuffled):
            raise ValueError(
                f"validation count {validation_count} is outside 0..{len(shuffled)} "
                f"for identities with {size} images"
            )
        validation_rows.extend(shuffled[:validation_count])
        test_rows.extend(shuffled[validation_count:])

    training_identities = sorted({row["identity"] for row in training_rows})
    if training_identities != sorted(grouped):
        raise ValueError("every identity must retain at least one training image")
    class_mapping = {identity: index for index, identity in enumerate(training_identities)}

    assignments = (
        (training_rows, "train"),
        (validation_rows, "validation"),
        (test_rows, "test"),
    )
    annotated: list[dict[str, object]] = []
    for split_rows, split_name in assignments:
        for row in split_rows:
            annotated.append(
                {
                    **row,
                    "class_id": class_mapping[row["identity"]],
                    "split": split_name,
                }
            )
    annotated.sort(key=lambda row: str(row["relative_path"]))
    return annotated, class_mapping


def rows_by_split(rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
    grouped = {name: [] for name in SPLIT_NAMES}
    for row in rows:
        split_name = str(row["split"])
        if split_name in grouped:
            grouped[split_name].append(row)
    return grouped


def stratum_report(
    input_rows: list[dict[str, str]],
    output_rows: list[dict[str, object]],
    validation_fraction: float,
) -> list[dict[str, int]]:
    original_counts = Counter(row["identity"] for row in input_rows)
    grouped = rows_by_split(output_rows)
    validation_identities = {str(row["identity"]) for row in grouped["validation"]}
    test_identities = {str(row["identity"]) for row in grouped["test"]}
    report: list[dict[str, int]] = []
    sizes = sorted(set(original_counts.values()))
    for size in sizes:
        identities = sorted(
            identity for identity, count in original_counts.items() if count == size
        )
        validation_images = sum(identity in validation_identities for identity in identities)
        test_images = sum(identity in test_identities for identity in identities)
        report.append(
            {
                "original_images_per_identity": size,
                "identities": len(identities),
                "validation_images": validation_images,
                "test_images": test_images,
                "expected_validation_images": round(len(identities) * validation_fraction),
            }
        )
    return report


def summarize_distribution(counts: list[int]) -> dict[str, object]:
    if not counts:
        return {
            "n_identities": 0,
            "min": None,
            "max": None,
            "mean": None,
            "median": None,
            "total_images": 0,
            "histogram": [],
        }
    histogram_counts = Counter(counts)
    return {
        "n_identities": len(counts),
        "min": min(counts),
        "max": max(counts),
        "mean": json_number(statistics.mean(counts)),
        "median": json_number(statistics.median(counts)),
        "total_images": int(sum(counts)),
        "histogram": [
            {"identities": histogram_counts[images], "images": images}
            for images in sorted(histogram_counts)
        ],
    }


def value_sets(rows: list[dict[str, object]], key: str) -> dict[str, set[str]]:
    grouped = {name: set() for name in SPLIT_NAMES}
    for row in rows:
        split_name = str(row["split"])
        if split_name in grouped:
            grouped[split_name].add(str(row[key]))
    return grouped


def pairwise_overlap(grouped: dict[str, set[str]]) -> dict[str, int]:
    return {
        "train_validation": len(grouped["train"] & grouped["validation"]),
        "train_test": len(grouped["train"] & grouped["test"]),
        "validation_test": len(grouped["validation"] & grouped["test"]),
    }


def values_in_multiple_splits(rows: list[dict[str, object]], key: str) -> int:
    membership: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        membership[str(row[key])].add(str(row["split"]))
    return sum(len(splits) > 1 for splits in membership.values())


def repeated_value_count(values: list[str]) -> int:
    return sum(count > 1 for count in Counter(values).values())


def evaluate_integrity(
    input_rows: list[dict[str, str]],
    fieldnames: tuple[str, ...],
    output_rows: list[dict[str, object]],
    class_mapping: dict[str, int],
    validation_fraction: float,
) -> dict[str, object]:
    checks: list[dict[str, object]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"detail": detail, "name": name, "passed": bool(passed)})

    grouped = rows_by_split(output_rows)
    unexpected_splits = sorted(
        {str(row["split"]) for row in output_rows if str(row["split"]) not in SPLIT_NAMES}
    )
    path_sets = value_sets(output_rows, "relative_path")
    hash_sets = value_sets(output_rows, "rgb_sha256")
    path_overlaps = pairwise_overlap(path_sets)
    hash_overlaps = pairwise_overlap(hash_sets)
    output_paths = [str(row["relative_path"]) for row in output_rows]
    input_paths = [row["relative_path"] for row in input_rows]
    path_overlap_text = (
        f"train/validation={path_overlaps['train_validation']}, "
        f"train/test={path_overlaps['train_test']}, "
        f"validation/test={path_overlaps['validation_test']}"
    )
    hash_overlap_text = (
        f"train/validation={hash_overlaps['train_validation']}, "
        f"train/test={hash_overlaps['train_test']}, "
        f"validation/test={hash_overlaps['validation_test']}"
    )
    add(
        "no_overlapping_image_paths",
        not unexpected_splits and all(count == 0 for count in path_overlaps.values()),
        path_overlap_text,
    )
    add(
        "no_overlapping_rgb_sha256",
        not unexpected_splits
        and all(count == 0 for count in hash_overlaps.values())
        and repeated_value_count([str(row["rgb_sha256"]) for row in output_rows]) == 0,
        hash_overlap_text,
    )
    add(
        "every_included_original_image_appears_exactly_once",
        len(output_paths) == len(input_paths)
        and len(output_paths) == len(set(output_paths))
        and set(output_paths) == set(input_paths),
        f"input={len(input_paths)}, output={len(output_paths)}, unique_output={len(set(output_paths))}",
    )

    train_identities = {str(row["identity"]) for row in grouped["train"]}
    validation_identities = {str(row["identity"]) for row in grouped["validation"]}
    test_identities = {str(row["identity"]) for row in grouped["test"]}
    input_identities = {row["identity"] for row in input_rows}
    missing_validation = len(validation_identities - train_identities)
    missing_test = len(test_identities - train_identities)
    add(
        "validation_and_test_identities_exist_in_training",
        missing_validation == 0 and missing_test == 0,
        f"validation_missing={missing_validation}, test_missing={missing_test}",
    )
    add(
        "validation_and_test_identities_are_mutually_exclusive",
        validation_identities.isdisjoint(test_identities),
        f"shared_identities={len(validation_identities & test_identities)}",
    )

    train_counts = Counter(str(row["identity"]) for row in grouped["train"])
    add(
        "every_training_identity_has_at_least_one_image",
        set(train_counts) == input_identities and all(count >= 1 for count in train_counts.values()),
        f"training_identities={len(train_counts)}, manifest_identities={len(input_identities)}",
    )

    held_out_counts = Counter(
        str(row["identity"]) for row in output_rows if str(row["split"]) != "train"
    )
    held_out_splits_known = all(str(row["split"]) in ("validation", "test") for row in output_rows if str(row["split"]) != "train")
    add(
        "exactly_one_held_out_image_per_identity",
        held_out_splits_known
        and set(held_out_counts) == input_identities
        and all(count == 1 for count in held_out_counts.values()),
        f"identities_with_a_held_out_image={len(held_out_counts)}",
    )

    parsed_ids: dict[str, set[int | None]] = defaultdict(set)
    parsed_ok = True
    for row in output_rows:
        parsed = parse_class_id(row["class_id"])
        if parsed is None:
            parsed_ok = False
        parsed_ids[str(row["identity"])].add(parsed)
    expected_mapping = {identity: index for index, identity in enumerate(sorted(train_identities))}
    rows_match_mapping = parsed_ok and all(
        len(values) == 1 and next(iter(values)) == expected_mapping.get(identity)
        for identity, values in parsed_ids.items()
    )
    contiguous = list(expected_mapping.values()) == list(range(len(expected_mapping)))
    add(
        "class_ids_are_consistent_and_contiguous",
        rows_match_mapping and contiguous and class_mapping == expected_mapping and set(class_mapping) == input_identities,
        f"classes={len(expected_mapping)}",
    )

    def original_record(row: dict[str, object]) -> tuple[str, ...]:
        return tuple(str(row[name]) for name in fieldnames)

    input_records = sorted(original_record(row) for row in input_rows)
    output_records = sorted(original_record(row) for row in output_rows)
    add(
        "no_missing_or_duplicated_manifest_records",
        input_records == output_records and len(output_paths) == len(set(output_paths)),
        f"input_records={len(input_records)}, output_records={len(output_records)}",
    )

    strata = stratum_report(input_rows, output_rows, validation_fraction)
    strata_match = all(
        item["validation_images"] == item["expected_validation_images"]
        and item["validation_images"] + item["test_images"] == item["identities"]
        for item in strata
    )
    stratum_detail = "; ".join(
        f"{item['original_images_per_identity']} images: "
        f"validation={item['validation_images']}/{item['identities']}"
        for item in strata
    )
    add("stratified_validation_counts", strata_match, stratum_detail or "no strata")

    return {"checks": checks, "passed": all(check["passed"] for check in checks)}


def build_statistics(
    manifest: Path,
    manifest_sha256: str,
    input_rows: list[dict[str, str]],
    output_rows: list[dict[str, object]],
    seed: int,
    validation_fraction: float,
) -> dict[str, object]:
    grouped = rows_by_split(output_rows)
    sample_counts = {name: len(grouped[name]) for name in SPLIT_NAMES}
    total_samples = len(output_rows)
    if sum(sample_counts.values()) != total_samples:
        raise RuntimeError("split sample counts do not partition the manifest")

    identity_sets = value_sets(output_rows, "identity")
    hash_sets = value_sets(output_rows, "rgb_sha256")
    path_sets = value_sets(output_rows, "relative_path")
    identity_overlaps = pairwise_overlap(identity_sets)
    identity_overlaps["validation_missing_from_training"] = len(
        identity_sets["validation"] - identity_sets["train"]
    )
    identity_overlaps["test_missing_from_training"] = len(identity_sets["test"] - identity_sets["train"])

    distributions = {}
    for name in SPLIT_NAMES:
        counts = list(Counter(str(row["identity"]) for row in grouped[name]).values())
        distribution = summarize_distribution(counts)
        if distribution["total_images"] != sample_counts[name]:
            raise RuntimeError(f"{name} image distribution does not match its sample count")
        distributions[name] = distribution

    return {
        "schema_version": 1,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "splitting_strategy": {
            "name": STRATEGY_NAME,
            "description": STRATEGY_DESCRIPTION,
            "random_generator": "random.Random seeded with an integer",
            "shuffle": "Fisher-Yates using randrange, independent of random.shuffle",
            "holdout_per_identity": 1,
            "stratification": "original image count per identity",
            "validation_count": "round(stratum_size * validation_fraction), Python round-half-to-even",
            "class_ids": "contiguous ranks of alphabetically sorted training identities",
        },
        "input_manifest": str(manifest),
        "input_manifest_sha256": manifest_sha256,
        "runtime": {"python": ".".join(str(part) for part in sys.version_info[:3])},
        "sample_counts": {
            "total": total_samples,
            "train": sample_counts["train"],
            "validation": sample_counts["validation"],
            "test": sample_counts["test"],
            "percentages": {
                name: percentage(sample_counts[name], total_samples) for name in SPLIT_NAMES
            },
        },
        "identity_counts": {
            "total": len({row["identity"] for row in input_rows}),
            "train": len(identity_sets["train"]),
            "validation": len(identity_sets["validation"]),
            "test": len(identity_sets["test"]),
        },
        "images_per_identity": distributions,
        "overlaps": {
            "identities": identity_overlaps,
            "rgb_sha256": {
                **pairwise_overlap(hash_sets),
                "appearing_in_multiple_splits": values_in_multiple_splits(output_rows, "rgb_sha256"),
            },
            "relative_path": {
                **pairwise_overlap(path_sets),
                "appearing_in_multiple_splits": values_in_multiple_splits(output_rows, "relative_path"),
            },
        },
        "duplicate_values": {
            "relative_path": repeated_value_count([str(row["relative_path"]) for row in output_rows]),
            "rgb_sha256": repeated_value_count([str(row["rgb_sha256"]) for row in output_rows]),
        },
        "strata": stratum_report(input_rows, output_rows, validation_fraction),
    }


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


def write_json(path: Path, payload: dict[str, object]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write(path, lambda handle: handle.write(text))


def write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    def write_contents(handle) -> None:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in fieldnames})

    atomic_write(path, write_contents)


def ensure_output_directory(manifest: Path, output: Path) -> None:
    manifest_directory = manifest.resolve(strict=False).parent
    output_directory = output.resolve(strict=False)
    if output_directory == manifest_directory:
        raise ValueError("refusing to write split files into the manifest directory")
    for name in OUTPUT_FILES:
        if (output_directory / name) == manifest.resolve(strict=False):
            raise ValueError("refusing to overwrite the input manifest")


def read_csv(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = tuple(reader.fieldnames or ())
        rows = [{name: row[name] for name in fieldnames} for row in reader]
    return fieldnames, rows


def write_outputs(
    output: Path,
    fieldnames: tuple[str, ...],
    output_rows: list[dict[str, object]],
    class_mapping: dict[str, int],
    statistics: dict[str, object],
    report: dict[str, object],
) -> None:
    output_fields = tuple(fieldnames) + ADDED_COLUMNS
    grouped = rows_by_split(output_rows)
    for split_name in SPLIT_NAMES:
        write_csv(output / f"{split_name}.csv", output_fields, grouped[split_name])
    write_json(output / "class_mapping.json", class_mapping)
    write_json(output / "split_statistics.json", statistics)
    write_json(output / "split_integrity_report.json", report)


def reload_outputs(output: Path, fieldnames: tuple[str, ...]) -> tuple[list[dict[str, str]], dict[str, int]]:
    expected_fields = tuple(fieldnames) + ADDED_COLUMNS
    reloaded: list[dict[str, str]] = []
    for split_name in SPLIT_NAMES:
        found_fields, rows = read_csv(output / f"{split_name}.csv")
        if found_fields != expected_fields:
            raise IntegrityError(
                {
                    "checks": [
                        {
                            "detail": f"{split_name}.csv columns differ from the manifest",
                            "name": "output_schema",
                            "passed": False,
                        }
                    ],
                    "passed": False,
                }
            )
        for row in rows:
            if row["split"] != split_name:
                raise IntegrityError(
                    {
                        "checks": [
                            {
                                "detail": f"{row['relative_path']} is filed under {split_name}",
                                "name": "split_file_membership",
                                "passed": False,
                            }
                        ],
                        "passed": False,
                    }
                )
        reloaded.extend(rows)
    mapping_payload = json.loads((output / "class_mapping.json").read_text(encoding="utf-8"))
    if not isinstance(mapping_payload, dict):
        raise ValueError("class_mapping.json must be an object")
    class_mapping = {str(identity): parse_class_id(class_id) for identity, class_id in mapping_payload.items()}
    if any(class_id is None for class_id in class_mapping.values()):
        raise ValueError("class_mapping.json contains a non-integer class id")
    return reloaded, {identity: int(class_id) for identity, class_id in class_mapping.items()}


def format_summary(statistics: dict[str, object]) -> str:
    samples = statistics["sample_counts"]
    identities = statistics["identity_counts"]
    overlaps = statistics["overlaps"]
    percentages = samples["percentages"]
    lines = [
        "Dataset split",
        f"Manifest: {statistics['input_manifest']}",
        f"Manifest SHA-256: {statistics['input_manifest_sha256']}",
        f"Seed: {statistics['seed']}",
        f"Validation fraction: {statistics['validation_fraction']}",
        f"Strategy: {statistics['splitting_strategy']['name']}",
        "",
        "Samples",
        f"  total: {samples['total']}",
        f"  train: {samples['train']} ({percentages['train']}%)",
        f"  validation: {samples['validation']} ({percentages['validation']}%)",
        f"  test: {samples['test']} ({percentages['test']}%)",
        "",
        "Identities",
        f"  total: {identities['total']}",
        f"  train: {identities['train']}",
        f"  validation: {identities['validation']}",
        f"  test: {identities['test']}",
        "",
        "Overlaps",
        f"  validation/test identities: {overlaps['identities']['validation_test']}",
        f"  validation identities also in training: {overlaps['identities']['train_validation']}",
        f"  test identities also in training: {overlaps['identities']['train_test']}",
        f"  RGB hashes in multiple splits: {overlaps['rgb_sha256']['appearing_in_multiple_splits']}",
        f"  paths in multiple splits: {overlaps['relative_path']['appearing_in_multiple_splits']}",
        "",
        "Strata",
    ]
    for item in statistics["strata"]:
        lines.append(
            "  "
            f"{item['original_images_per_identity']} original images: "
            f"{item['identities']} identities, "
            f"validation={item['validation_images']}, test={item['test_images']}"
        )
    lines.extend(["", "Images per identity"])
    for name in SPLIT_NAMES:
        distribution = statistics["images_per_identity"][name]
        lines.append(
            f"  {name}: min={distribution['min']}, median={distribution['median']}, "
            f"mean={distribution['mean']}, max={distribution['max']}"
        )
    return "\n".join(lines)


def run_split(manifest: Path, output: Path, seed: int = 42, validation_fraction: float = 0.2) -> dict[str, object]:
    fraction = validate_parameters(seed, validation_fraction)
    manifest = Path(manifest).expanduser().resolve(strict=False)
    output = Path(output).expanduser().resolve(strict=False)
    ensure_output_directory(manifest, output)
    fieldnames, rows, digest = load_manifest(manifest)
    output_rows, class_mapping = split_records(rows, seed, fraction)
    report = evaluate_integrity(rows, fieldnames, output_rows, class_mapping, fraction)
    if not report["passed"]:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "split_integrity_report.json", report)
        raise IntegrityError(report)

    statistics = build_statistics(manifest, digest, rows, output_rows, seed, fraction)
    write_outputs(output, fieldnames, output_rows, class_mapping, statistics, report)
    reloaded_rows, reloaded_mapping = reload_outputs(output, fieldnames)
    reloaded_report = evaluate_integrity(rows, fieldnames, reloaded_rows, reloaded_mapping, fraction)
    if not reloaded_report["passed"] or reloaded_mapping != class_mapping:
        write_json(output / "split_integrity_report.json", reloaded_report)
        raise IntegrityError(reloaded_report)
    return statistics


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        statistics = run_split(
            Path(args.manifest),
            Path(args.output),
            seed=args.seed,
            validation_fraction=args.validation_fraction,
        )
    except (IntegrityError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(format_summary(statistics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
