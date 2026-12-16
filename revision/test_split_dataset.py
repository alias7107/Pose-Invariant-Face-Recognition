#!/usr/bin/env python3
"""Synthetic tests for the closed-set manifest split."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import split_dataset


FIELDNAMES = (
    "relative_path",
    "identity",
    "rgb_sha256",
    "width",
    "height",
    "mode",
    "landmark_relative_path",
    "note",
)


def build_rows(spec: list[tuple[str, int]], note: str = "see, note") -> list[dict[str, str]]:
    rows = []
    for identity, count in spec:
        for index in range(count):
            stem = f"img_{index}"
            rows.append(
                {
                    "relative_path": f"{identity}/{stem}.jpg",
                    "identity": identity,
                    "rgb_sha256": f"hash-{identity}-{index}",
                    "width": "250",
                    "height": "250",
                    "mode": "RGB",
                    "landmark_relative_path": f"{identity}/{stem}_landmarks.txt",
                    "note": note,
                }
            )
    return rows


def write_manifest(directory: Path, rows: list[dict[str, str]], name: str = "manifest.csv") -> Path:
    path = directory / name
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def holdout_paths(output: Path) -> set[str]:
    paths = set()
    for name in ("validation.csv", "test.csv"):
        with (output / name).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                paths.add(row["relative_path"])
    return paths


def file_hashes(output: Path) -> dict[str, str]:
    return {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in split_dataset.OUTPUT_FILES
    }


class SplitDatasetTest(unittest.TestCase):
    def test_fisher_yates_is_deterministic_and_leaves_input_unchanged(self) -> None:
        items = ["a", "b", "c", "d"]
        expected = items.copy()
        reference = random.Random(42)
        for index in range(len(expected) - 1, 0, -1):
            swap_index = reference.randrange(index + 1)
            expected[index], expected[swap_index] = expected[swap_index], expected[index]

        self.assertEqual(split_dataset.fisher_yates(items, random.Random(42)), expected)
        self.assertEqual(split_dataset.fisher_yates(items, random.Random(42)), expected)
        self.assertEqual(items, ["a", "b", "c", "d"])

    def test_closed_set_protocol_and_stratified_rounding(self) -> None:
        spec = [
            ("zeta", 2),
            ("alpha", 2),
            ("gamma", 2),
            ("beta", 2),
            ("delta", 2),
            ("kappa", 4),
            ("lambda", 4),
            ("mu", 4),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = write_manifest(root, build_rows(spec))
            output = root / "splits"
            statistics = split_dataset.run_split(manifest, output, seed=42, validation_fraction=0.2)
            report = json.loads((output / "split_integrity_report.json").read_text(encoding="utf-8"))
            mapping = json.loads((output / "class_mapping.json").read_text(encoding="utf-8"))

        self.assertTrue(report["passed"])
        self.assertEqual(
            [check["name"] for check in report["checks"] if not check["passed"]],
            [],
        )
        self.assertEqual(
            [identity for identity, _ in sorted(mapping.items(), key=lambda item: item[1])],
            sorted(identity for identity, _ in spec),
        )
        self.assertEqual(list(mapping.values()), list(range(len(spec))))
        self.assertEqual(mapping["alpha"], 0)

        samples = statistics["sample_counts"]
        self.assertEqual(samples["total"], 5 * 2 + 3 * 4)
        self.assertEqual(samples["train"] + samples["validation"] + samples["test"], samples["total"])
        self.assertEqual(statistics["identity_counts"]["train"], len(spec))
        self.assertEqual(statistics["overlaps"]["identities"]["validation_test"], 0)
        self.assertEqual(statistics["overlaps"]["rgb_sha256"]["appearing_in_multiple_splits"], 0)
        self.assertEqual(statistics["overlaps"]["relative_path"]["appearing_in_multiple_splits"], 0)
        self.assertEqual(
            statistics["overlaps"]["identities"]["train_validation"],
            statistics["identity_counts"]["validation"],
        )
        self.assertEqual(
            statistics["overlaps"]["identities"]["train_test"],
            statistics["identity_counts"]["test"],
        )

        by_size = {item["original_images_per_identity"]: item for item in statistics["strata"]}
        self.assertEqual(by_size[2]["identities"], 5)
        self.assertEqual(by_size[2]["validation_images"], round(5 * 0.2))
        self.assertEqual(by_size[4]["identities"], 3)
        self.assertEqual(by_size[4]["validation_images"], round(3 * 0.2))
        self.assertEqual(by_size[2]["validation_images"] + by_size[2]["test_images"], 5)
        self.assertEqual(by_size[4]["validation_images"] + by_size[4]["test_images"], 3)

        half = [("id_%02d" % index, 2) for index in range(5)]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = write_manifest(root, build_rows(half))
            statistics = split_dataset.run_split(
                manifest, root / "splits", seed=7, validation_fraction=0.5
            )
        stratum = statistics["strata"][0]
        self.assertEqual(round(2.5), 2)
        self.assertEqual(stratum["identities"], 5)
        self.assertEqual(stratum["validation_images"], round(5 * 0.5))
        self.assertEqual(stratum["validation_images"], 2)
        self.assertEqual(stratum["test_images"], 3)

    def test_reordered_inputs_and_repeated_runs_match(self) -> None:
        rows = build_rows([("id_%02d" % index, 3) for index in range(12)])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            forward = write_manifest(root, rows, "forward.csv")
            reversed_rows = list(reversed(rows))
            backward = write_manifest(root, reversed_rows, "backward.csv")
            first = root / "first"
            second = root / "second"
            third = root / "third"
            split_dataset.run_split(forward, first, seed=42, validation_fraction=0.2)
            split_dataset.run_split(forward, second, seed=42, validation_fraction=0.2)
            split_dataset.run_split(backward, third, seed=42, validation_fraction=0.2)
            self.assertEqual(file_hashes(first), file_hashes(second))
            split_files = ("train.csv", "validation.csv", "test.csv", "class_mapping.json")
            for name in split_files:
                self.assertEqual(
                    (first / name).read_bytes(),
                    (third / name).read_bytes(),
                    name,
                )
            manifest_hash = hashlib.sha256(forward.read_bytes()).hexdigest()
            statistics = json.loads((first / "split_statistics.json").read_text(encoding="utf-8"))
            self.assertEqual(statistics["input_manifest_sha256"], manifest_hash)
            self.assertEqual(statistics["seed"], 42)

            with (first / "train.csv").open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertEqual(tuple(reader.fieldnames), FIELDNAMES + ("class_id", "split"))
                train_rows = list(reader)
            self.assertTrue(train_rows)
            self.assertEqual(train_rows[0]["note"], "see, note")
            self.assertEqual(train_rows[0]["split"], "train")
            paths = [row["relative_path"] for row in train_rows]
            self.assertEqual(paths, sorted(paths))

    def test_different_seed_changes_the_holdout(self) -> None:
        rows = build_rows([("id_%02d" % index, 3) for index in range(30)])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = write_manifest(root, rows)
            first = root / "first"
            second = root / "second"
            split_dataset.run_split(manifest, first, seed=42, validation_fraction=0.2)
            split_dataset.run_split(manifest, second, seed=99, validation_fraction=0.2)
            self.assertNotEqual(holdout_paths(first), holdout_paths(second))

            positions = []
            held = holdout_paths(first)
            for identity_index in range(30):
                identity = "id_%02d" % identity_index
                ordered = [f"{identity}/img_{image_index}.jpg" for image_index in range(3)]
                held_for_identity = [path for path in ordered if path in held]
                self.assertEqual(len(held_for_identity), 1)
                positions.append(ordered.index(held_for_identity[0]))
            self.assertGreater(len(set(positions)), 1)

    def test_rejects_invalid_manifests_and_fractions(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "out"
            short = write_manifest(root, build_rows([("solo", 1), ("pair", 2)]), "short.csv")
            with self.assertRaises(ValueError):
                split_dataset.run_split(short, output, seed=42, validation_fraction=0.2)
            self.assertFalse((output / "train.csv").exists())

            duplicated_path = build_rows([("pair", 2)])
            duplicated_path.append(dict(duplicated_path[0]))
            duplicated_path[-1]["rgb_sha256"] = "hash-other"
            path_manifest = write_manifest(root, duplicated_path, "paths.csv")
            with self.assertRaises(ValueError):
                split_dataset.run_split(path_manifest, output)

            duplicated_hash = build_rows([("pair", 2), ("other", 2)])
            duplicated_hash[-1]["rgb_sha256"] = duplicated_hash[0]["rgb_sha256"]
            hash_manifest = write_manifest(root, duplicated_hash, "hashes.csv")
            with self.assertRaises(ValueError):
                split_dataset.run_split(hash_manifest, output)

            for fraction in (1.1, -0.01, float("nan")):
                with self.subTest(fraction=fraction):
                    with self.assertRaises(ValueError):
                        split_dataset.validate_parameters(42, fraction)

    def test_integrity_check_detects_a_shared_hash(self) -> None:
        rows = build_rows([("alpha", 2), ("beta", 2), ("gamma", 3)])
        fieldnames = tuple(FIELDNAMES)
        output_rows, mapping = split_dataset.split_records(rows, seed=42, validation_fraction=0.2)
        clean = split_dataset.evaluate_integrity(rows, fieldnames, output_rows, mapping, 0.2)
        self.assertTrue(clean["passed"])

        corrupted = [dict(row) for row in output_rows]
        train_row = next(row for row in corrupted if row["split"] == "train")
        held_row = next(row for row in corrupted if row["split"] != "train")
        train_row["rgb_sha256"] = held_row["rgb_sha256"]
        detected = split_dataset.evaluate_integrity(rows, fieldnames, corrupted, mapping, 0.2)
        self.assertFalse(detected["passed"])
        by_name = {check["name"]: check["passed"] for check in detected["checks"]}
        self.assertFalse(by_name["no_overlapping_rgb_sha256"])

    def test_cli_defaults_match_the_explicit_seed_and_fraction(self) -> None:
        rows = build_rows([("alpha", 2), ("beta", 3), ("gamma", 2)])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = write_manifest(root, rows)
            implied = root / "implied"
            explicit = root / "explicit"
            with contextlib.redirect_stdout(io.StringIO()):
                implied_code = split_dataset.main(["--manifest", str(manifest), "--output", str(implied)])
                explicit_code = split_dataset.main(
                    [
                        "--manifest",
                        str(manifest),
                        "--output",
                        str(explicit),
                        "--seed",
                        "42",
                        "--validation-fraction",
                        "0.2",
                    ]
                )
            self.assertEqual(implied_code, 0)
            self.assertEqual(explicit_code, 0)
            self.assertEqual(file_hashes(implied), file_hashes(explicit))

    def test_refuses_to_write_into_the_manifest_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = write_manifest(root, build_rows([("alpha", 2), ("beta", 2)]))
            with self.assertRaises(ValueError):
                split_dataset.run_split(manifest, root, seed=42, validation_fraction=0.2)
            self.assertFalse((root / "train.csv").exists())


if __name__ == "__main__":
    unittest.main()
