#!/usr/bin/env python3
"""Tests for landmark-aware training augmentation."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import augment_dataset


def neutral_parameters(**overrides):
    parameters = {
        "brightness": 0.0,
        "contrast": 0.0,
        "horizontal_flip": False,
        "rotation_degrees": 0.0,
        "scale": 1.0,
        "shift_x": 0.0,
        "shift_y": 0.0,
        "ssr_rotation_degrees": 0.0,
    }
    parameters.update(overrides)
    return parameters


def structured_image() -> np.ndarray:
    image = np.zeros((250, 250, 3), dtype=np.uint8)
    image[:, :, 0] = np.linspace(0, 255, 250, dtype=np.uint8)[None, :]
    image[:, :, 1] = np.linspace(0, 255, 250, dtype=np.uint8)[:, None]
    image[30:90, 20:70] = (12, 80, 200)
    image[140:200, 150:220] = (220, 30, 40)
    return image


def central_landmarks() -> np.ndarray:
    return np.array(
        [
            [100.0, 110.0],
            [150.0, 112.0],
            [125.0, 140.0],
            [108.0, 165.0],
            [142.0, 166.0],
        ],
        dtype=np.float64,
    )


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "relative_path",
        "identity",
        "rgb_sha256",
        "width",
        "height",
        "mode",
        "landmark_relative_path",
        "class_id",
        "split",
    ]
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = __import__("csv").DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class AugmentDatasetTest(unittest.TestCase):
    def test_identity_transformation_keeps_image_and_landmarks(self) -> None:
        image = structured_image()
        points = central_landmarks()
        augmented, transformed, matrix = augment_dataset.render_augmentation(
            image, points, neutral_parameters()
        )
        np.testing.assert_allclose(matrix, augment_dataset.identity_matrix())
        np.testing.assert_allclose(transformed, points)
        self.assertTrue(np.array_equal(augmented, image))

    def test_horizontal_flip_uses_pixel_center_and_swaps_pairs(self) -> None:
        points = np.array(
            [
                [10.0, 20.0],
                [40.0, 22.0],
                [25.0, 30.0],
                [12.0, 50.0],
                [38.0, 51.0],
            ],
            dtype=np.float64,
        )
        augmented, transformed, matrix = augment_dataset.render_augmentation(
            structured_image(),
            points,
            neutral_parameters(horizontal_flip=True),
            interpolation=__import__("cv2").INTER_NEAREST,
        )
        reflected = np.column_stack((249.0 - points[:, 0], points[:, 1]))
        expected = reflected.copy()
        expected[[0, 1]] = reflected[[1, 0]]
        expected[[3, 4]] = reflected[[4, 3]]
        np.testing.assert_allclose(matrix, augment_dataset.flip_matrix(250))
        np.testing.assert_allclose(transformed, expected)
        np.testing.assert_allclose(transformed[2], [249.0 - 25.0, 30.0])
        self.assertLess(transformed[0, 0], transformed[1, 0])
        self.assertLess(transformed[3, 0], transformed[4, 0])
        self.assertFalse(np.array_equal(augmented, structured_image()))

    def test_double_flip_restores_landmarks_and_pixels(self) -> None:
        image = structured_image()
        points = central_landmarks()
        parameters = neutral_parameters(horizontal_flip=True)
        interpolation = __import__("cv2").INTER_NEAREST
        once_image, once_points, _ = augment_dataset.render_augmentation(
            image, points, parameters, interpolation
        )
        twice_image, twice_points, _ = augment_dataset.render_augmentation(
            once_image, once_points, parameters, interpolation
        )
        np.testing.assert_allclose(twice_points, points)
        self.assertTrue(np.array_equal(twice_image, image))

    def test_rotation_around_the_pixel_center(self) -> None:
        center = 124.5
        points = np.array(
            [
                [center + 30.0, center],
                [center, center],
                [center, center - 20.0],
                [center - 10.0, center + 15.0],
                [center + 12.0, center + 16.0],
            ],
            dtype=np.float64,
        )
        _, transformed, _ = augment_dataset.render_augmentation(
            structured_image(),
            points,
            neutral_parameters(rotation_degrees=90.0),
        )
        np.testing.assert_allclose(transformed[0], [center, center - 30.0])
        np.testing.assert_allclose(transformed[1], [center, center])
        for angle in (-15.0, -10.0, 10.0, 15.0):
            _, rotated, _ = augment_dataset.render_augmentation(
                structured_image(),
                points,
                neutral_parameters(rotation_degrees=angle),
            )
            np.testing.assert_allclose(rotated[1], [center, center])

    def test_translation_and_scaling_use_the_pixel_center(self) -> None:
        center = 124.5
        points = np.array(
            [
                [center + 10.0, center],
                [center, center + 8.0],
                [center, center],
                [center - 6.0, center + 4.0],
                [center + 6.0, center + 4.0],
            ],
            dtype=np.float64,
        )
        _, transformed, _ = augment_dataset.render_augmentation(
            structured_image(),
            points,
            neutral_parameters(scale=2.0, shift_x=3.0, shift_y=-4.0),
        )
        np.testing.assert_allclose(transformed[0], [center + 23.0, center - 4.0])
        np.testing.assert_allclose(transformed[1], [center + 3.0, center + 12.0])
        np.testing.assert_allclose(transformed[2], [center + 3.0, center - 4.0])

    def test_brightness_changes_pixels_without_moving_landmarks(self) -> None:
        image = np.full((250, 250, 3), 100, dtype=np.uint8)
        points = central_landmarks()
        augmented, transformed, matrix = augment_dataset.render_augmentation(
            image,
            points,
            neutral_parameters(brightness=0.2, contrast=0.0),
        )
        np.testing.assert_allclose(transformed, points)
        np.testing.assert_allclose(matrix, augment_dataset.identity_matrix())
        self.assertTrue(np.all(augmented == 151))

    def test_out_of_bounds_landmarks_are_rejected_without_clipping(self) -> None:
        image = structured_image()
        points = central_landmarks()
        points = points.copy()
        points[0] = (10.0, 120.0)
        augmented, transformed, _ = augment_dataset.render_augmentation(
            image,
            points,
            neutral_parameters(shift_x=-80.0),
        )
        self.assertLess(transformed[0, 0], 0.0)
        np.testing.assert_allclose(transformed[0], [-70.0, 120.0])
        reason = augment_dataset.rejection_reason(
            augmented,
            transformed,
            augment_dataset.rgb_sha256(image),
            set(),
            250,
            250,
        )
        self.assertEqual(reason, "landmarks_out_of_bounds")

    def test_seed_reproducibility(self) -> None:
        image = structured_image()
        points = central_landmarks()
        first_seed = augment_dataset.derive_seed(42, "abc123", "person/a.jpg", 1, 0)
        repeated_seed = augment_dataset.derive_seed(42, "abc123", "person/a.jpg", 1, 0)
        other_variant = augment_dataset.derive_seed(42, "abc123", "person/a.jpg", 2, 0)
        self.assertEqual(first_seed, repeated_seed)
        self.assertNotEqual(first_seed, other_variant)
        first = augment_dataset.sample_parameters(__import__("random").Random(first_seed), 250, 250)
        second = augment_dataset.sample_parameters(__import__("random").Random(repeated_seed), 250, 250)
        self.assertEqual(first, second)
        first_image, first_points, first_matrix = augment_dataset.render_augmentation(image, points, first)
        second_image, second_points, second_matrix = augment_dataset.render_augmentation(image, points, second)
        self.assertTrue(np.array_equal(first_image, second_image))
        np.testing.assert_allclose(first_points, second_points)
        np.testing.assert_allclose(first_matrix, second_matrix)

    def test_visible_marker_moves_with_its_landmark(self) -> None:
        cv2 = __import__("cv2")
        image = np.zeros((250, 250, 3), dtype=np.uint8)
        image[60, 40] = (255, 0, 0)
        points = central_landmarks()
        points[2] = (40.0, 60.0)
        flipped, flipped_points, _ = augment_dataset.render_augmentation(
            image,
            points,
            neutral_parameters(horizontal_flip=True),
            interpolation=cv2.INTER_NEAREST,
        )
        self.assertEqual(self.marker_locations(flipped, (255, 0, 0)), [(209, 60)])
        np.testing.assert_allclose(flipped_points[2], [209.0, 60.0])

        shifted, shifted_points, _ = augment_dataset.render_augmentation(
            image,
            points,
            neutral_parameters(shift_x=10.0, shift_y=-5.0),
            interpolation=cv2.INTER_NEAREST,
        )
        self.assertEqual(self.marker_locations(shifted, (255, 0, 0)), [(50, 55)])
        np.testing.assert_allclose(shifted_points[2], [50.0, 55.0])

        rotated_image = np.zeros((250, 250, 3), dtype=np.uint8)
        rotated_image[124, 154] = (0, 255, 0)
        rotated_points = central_landmarks()
        rotated_points[2] = (154.0, 124.0)
        rotated, rotated_landmarks, _ = augment_dataset.render_augmentation(
            rotated_image,
            rotated_points,
            neutral_parameters(rotation_degrees=90.0),
            interpolation=cv2.INTER_NEAREST,
        )
        np.testing.assert_allclose(rotated_landmarks[2], [124.0, 95.0])
        peak = self.brightest_pixel(rotated[:, :, 1])
        self.assertLess(abs(peak[0] - 124.0) + abs(peak[1] - 95.0), 1.5)

    def test_split_isolation_and_repeatable_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "images"
            dataset.mkdir()
            rows = {}
            for split, color in (("train", (20, 40, 60)), ("validation", (80, 10, 10)), ("test", (10, 80, 10))):
                identity = f"id_{split}"
                relative = f"{identity}/{split}.png"
                landmark_relative = f"{identity}/{split}_landmarks.txt"
                image = structured_image()
                image[0, 0] = color
                image_path = dataset / relative
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(image_path, format="PNG")
                augment_dataset.save_landmarks(dataset / landmark_relative, central_landmarks())
                array, digest = augment_dataset.load_rgb(image_path)
                self.assertEqual(digest, augment_dataset.rgb_sha256(array))
                rows[split] = {
                    "relative_path": relative,
                    "identity": identity,
                    "rgb_sha256": digest,
                    "width": "250",
                    "height": "250",
                    "mode": "RGB",
                    "landmark_relative_path": landmark_relative,
                    "class_id": "3",
                    "split": split,
                }
            manifests = {}
            hashes = {}
            for split in ("train", "validation", "test"):
                path = root / f"{split}.csv"
                write_manifest(path, [rows[split]])
                manifests[split] = path
                hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
            first = root / "out1"
            second = root / "out2"
            statistics = augment_dataset.run_augmentation(
                dataset,
                manifests["train"],
                manifests["validation"],
                manifests["test"],
                first,
                seed=42,
            )
            augment_dataset.run_augmentation(
                dataset,
                manifests["train"],
                manifests["validation"],
                manifests["test"],
                second,
                seed=42,
            )
            for split in ("train", "validation", "test"):
                self.assertEqual(hashlib.sha256(manifests[split].read_bytes()).hexdigest(), hashes[split])
            report = json.loads((first / "augmentation_integrity_report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["passed"], report)
            self.assertEqual(statistics["counts"]["original_training_images"], 1)
            self.assertEqual(statistics["counts"]["generated_images"], 3)
            self.assertEqual(statistics["counts"]["total_training_samples"], 4)
            self.assertEqual(statistics["counts"]["final_failures"], 0)
            with (first / "augmented_train.csv").open(encoding="utf-8") as manifest_handle:
                manifest = list(__import__("csv").DictReader(manifest_handle))
            augmented = [row for row in manifest if row["is_augmented"] == "true"]
            self.assertEqual([row["augmentation_index"] for row in augmented], ["0", "1", "2"])
            self.assertTrue(all(row["source_relative_path"] == rows["train"]["relative_path"] for row in augmented))
            self.assertTrue(all(row["class_id"] == "3" for row in manifest))
            generated_hashes = {row["rgb_sha256"] for row in augmented}
            self.assertEqual(len(generated_hashes), 3)
            self.assertNotIn(rows["validation"]["rgb_sha256"], generated_hashes)
            self.assertNotIn(rows["test"]["rgb_sha256"], generated_hashes)
            for name in (
                "augmented_train.csv",
                "augmentation_failures.csv",
                "augmentation_integrity_report.json",
            ):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
            first_stats = json.loads((first / "augmentation_statistics.json").read_text(encoding="utf-8"))
            second_stats = json.loads((second / "augmentation_statistics.json").read_text(encoding="utf-8"))
            for payload in (first_stats, second_stats):
                payload.pop("dataset")
                payload.pop("output")
                payload["counts"].pop("output_bytes")
            self.assertEqual(first_stats, second_stats)
            for index in range(3):
                relative = rows["train"]["relative_path"].replace(".png", f"_aug{index}.png")
                self.assertEqual(
                    (first / "images" / relative).read_bytes(),
                    (second / "images" / relative).read_bytes(),
                )
                self.assertEqual(
                    (first / "landmarks" / "id_train" / f"train_aug{index}.txt").read_bytes(),
                    (second / "landmarks" / "id_train" / f"train_aug{index}.txt").read_bytes(),
                )

    @staticmethod
    def marker_locations(image: np.ndarray, color: tuple[int, int, int]) -> list[tuple[int, int]]:
        matches = np.where(np.all(image == np.array(color, dtype=np.uint8), axis=2))
        return sorted((int(x_coord), int(y_coord)) for y_coord, x_coord in zip(matches[0], matches[1]))

    @staticmethod
    def brightest_pixel(channel: np.ndarray) -> tuple[int, int]:
        index = int(np.argmax(channel))
        y_coord, x_coord = np.unravel_index(index, channel.shape)
        return int(x_coord), int(y_coord)


if __name__ == "__main__":
    unittest.main()
