#!/usr/bin/env python3
"""Publication figures for training faces and their landmark-aware augmentations.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

import augment_dataset

SCALE = 4
DPI = 600
GAP = 8
HEADER_HEIGHT = 128
FONT_SIZE = 72
LANDMARK_EXAMPLES = 6
AUGMENTATION_EXAMPLES = 3
COLUMN_HEADINGS = ("Original", "Augmentation 1", "Augmentation 2", "Augmentation 3")
MARKER_COLORS = (
    (0, 114, 178),
    (230, 159, 0),
    (0, 158, 115),
    (213, 94, 0),
    (204, 121, 167),
)
FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render dataset and augmentation figures.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--train", required=True)
    parser.add_argument("--augmented-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--selection", required=True)
    return parser.parse_args(argv)


def load_font(size: int) -> ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return ImageFont.truetype(str(path), size=size)
    raise RuntimeError("no readable font found for figure headings")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def yaw_ratio(points: np.ndarray) -> float:
    left_eye, right_eye, nose = points[0], points[1], points[2]
    span = float(right_eye[0] - left_eye[0])
    if abs(span) < 1.0:
        return 0.0
    midpoint = 0.5 * (float(left_eye[0]) + float(right_eye[0]))
    return (float(nose[0]) - midpoint) / span


def select_spread(records: list[dict[str, object]], count: int) -> list[dict[str, object]]:
    ordered = sorted(records, key=lambda item: (float(item["yaw"]), str(item["path"])))
    if len(ordered) < count:
        raise ValueError(f"need {count} figure examples, found {len(ordered)}")
    if count == 1:
        targets = [0]
    else:
        targets = [
            int(round(index * (len(ordered) - 1) / (count - 1)))
            for index in range(count)
        ]
    chosen: list[dict[str, object]] = []
    used_paths: set[str] = set()
    used_identities: set[str] = set()
    for target in targets:
        pick = None
        for offset in range(len(ordered)):
            for candidate_index in (target + offset, target - offset):
                if candidate_index < 0 or candidate_index >= len(ordered):
                    continue
                candidate = ordered[candidate_index]
                path = str(candidate["path"])
                identity = str(candidate["identity"])
                if path in used_paths or identity in used_identities:
                    continue
                pick = candidate
                break
            if pick is not None:
                break
        if pick is None:
            for candidate in ordered:
                if str(candidate["path"]) not in used_paths:
                    pick = candidate
                    break
        if pick is None:
            raise ValueError("could not select enough distinct training images")
        chosen.append(pick)
        used_paths.add(str(pick["path"]))
        used_identities.add(str(pick["identity"]))
    return chosen


def load_selection(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        return {"augmentation_examples": [], "landmark_examples": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "landmark_examples": [str(item) for item in payload.get("landmark_examples", [])],
        "augmentation_examples": [str(item) for item in payload.get("augmentation_examples", [])],
    }


def training_records(dataset: Path, rows: list[dict[str, str]]) -> list[dict[str, object]]:
    records = []
    for row in rows:
        if row.get("split") not in (None, "", "train"):
            continue
        points = augment_dataset.load_landmarks(dataset / row["landmark_relative_path"])
        records.append(
            {
                "path": row["relative_path"],
                "identity": row["identity"],
                "landmark_path": row["landmark_relative_path"],
                "yaw": yaw_ratio(points),
                "row": row,
            }
        )
    return records


def choose_records(
    records: list[dict[str, object]],
    requested: list[str],
    count: int,
) -> tuple[list[dict[str, object]], str]:
    by_path = {str(record["path"]): record for record in records}
    if not requested:
        return select_spread(records, count), "automatic"
    if len(requested) != count:
        raise ValueError(f"figure selection must list {count} training paths or be empty")
    missing = [path for path in requested if path not in by_path]
    if missing:
        raise ValueError("figure selection is not in the training split: " + ", ".join(missing))
    return [by_path[path] for path in requested], "configured"


def upscale(image: np.ndarray, scale: int) -> np.ndarray:
    return cv2.resize(
        image,
        (image.shape[1] * scale, image.shape[0] * scale),
        interpolation=cv2.INTER_NEAREST,
    )


def draw_markers(image: np.ndarray, points: np.ndarray, scale: int) -> np.ndarray:
    canvas = upscale(image, scale)
    radius = max(4, int(round(scale * 2)))
    for point, color in zip(points, MARKER_COLORS):
        center = (
            int(round(float(point[0]) * scale + (scale - 1) / 2.0)),
            int(round(float(point[1]) * scale + (scale - 1) / 2.0)),
        )
        cv2.circle(canvas, center, radius + 3, (255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, center, radius, color, thickness=-1, lineType=cv2.LINE_AA)
    return canvas


def plain_tile(image: np.ndarray, scale: int) -> np.ndarray:
    return upscale(image, scale)


def compose(tiles: list[np.ndarray], columns: int, headings: tuple[str, ...] | None) -> np.ndarray:
    tile_height, tile_width = tiles[0].shape[:2]
    rows = len(tiles) // columns
    header = HEADER_HEIGHT if headings else 0
    height = header + rows * tile_height + max(rows - 1, 0) * GAP
    width = columns * tile_width + max(columns - 1, 0) * GAP
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)
    if headings:
        font = load_font(FONT_SIZE)
        preview = Image.fromarray(canvas)
        draw = ImageDraw.Draw(preview)
        for column, heading in enumerate(headings):
            bbox = draw.textbbox((0, 0), heading, font=font)
            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]
            origin_x = column * (tile_width + GAP) + (tile_width - text_width) / 2.0
            origin_y = (header - text_height) / 2.0 - bbox[1]
            draw.text((origin_x, origin_y), heading, fill=(0, 0, 0), font=font)
        canvas = np.array(preview, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row = index // columns
        column = index % columns
        y_coord = header + row * (tile_height + GAP)
        x_coord = column * (tile_width + GAP)
        canvas[y_coord : y_coord + tile_height, x_coord : x_coord + tile_width] = tile
    return canvas


def save_figure(canvas: np.ndarray, output: Path, stem: str) -> None:
    image = Image.fromarray(np.ascontiguousarray(canvas))
    png_path = output / f"{stem}.png"
    pdf_path = output / f"{stem}.pdf"
    image.save(png_path, format="PNG", dpi=(DPI, DPI), compress_level=3)
    image.save(pdf_path, format="PDF", resolution=float(DPI))
    with Image.open(png_path) as saved:
        if saved.size != (canvas.shape[1], canvas.shape[0]):
            raise RuntimeError(f"{png_path.name} was resampled while saving")


def load_source_image(dataset: Path, record: dict[str, object]) -> tuple[np.ndarray, np.ndarray]:
    image, _ = augment_dataset.load_rgb(dataset / str(record["path"]))
    points = augment_dataset.load_landmarks(dataset / str(record["landmark_path"]))
    return image, points


def augmentation_tiles(
    dataset: Path,
    augmentation_root: Path,
    grouped: dict[str, list[dict[str, str]]],
    record: dict[str, object],
    scale: int,
    with_landmarks: bool,
) -> list[np.ndarray]:
    source = str(record["path"])
    variants = {row["augmentation_index"]: row for row in grouped.get(source, [])}
    expected = {str(index) for index in range(3)}
    if set(variants) != expected:
        raise ValueError(f"training image does not have three augmentations: {source}")
    original_image, original_points = load_source_image(dataset, record)
    tiles = []
    panels = [(original_image, original_points)]
    for index in range(3):
        row = variants[str(index)]
        image, _ = augment_dataset.load_rgb(augmentation_root / row["image_path"])
        points = augment_dataset.load_landmarks(augmentation_root / row["landmark_path"])
        panels.append((image, points))
    for image, points in panels:
        if image.shape != (augment_dataset.IMAGE_SIZE, augment_dataset.IMAGE_SIZE, 3):
            raise ValueError(f"figure panel is not {augment_dataset.IMAGE_SIZE} square: {source}")
        tiles.append(draw_markers(image, points, scale) if with_landmarks else plain_tile(image, scale))
    return tiles


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    dataset = Path(args.dataset).expanduser().resolve(strict=False)
    train_rows = read_csv(Path(args.train).expanduser().resolve(strict=False))
    augmented_path = Path(args.augmented_manifest).expanduser().resolve(strict=False)
    augmented_rows = read_csv(augmented_path)
    output = Path(args.output).expanduser().resolve(strict=False)
    output.mkdir(parents=True, exist_ok=True)
    selection = load_selection(Path(args.selection).expanduser().resolve(strict=False))
    records = training_records(dataset, train_rows)
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in augmented_rows:
        if row.get("is_augmented") == "true":
            grouped.setdefault(row["source_relative_path"], []).append(row)
    augmented_records = [record for record in records if str(record["path"]) in grouped]

    landmark_records, landmark_mode = choose_records(
        records, selection["landmark_examples"], LANDMARK_EXAMPLES
    )
    augmentation_records, augmentation_mode = choose_records(
        augmented_records, selection["augmentation_examples"], AUGMENTATION_EXAMPLES
    )

    landmark_tiles = []
    landmark_clean = []
    for record in landmark_records:
        image, points = load_source_image(dataset, record)
        landmark_tiles.append(draw_markers(image, points, SCALE))
        landmark_clean.append(plain_tile(image, SCALE))
    overview = compose(landmark_tiles, 3, None)
    overview_clean = compose(landmark_clean, 3, None)
    save_figure(overview, output, "dataset_landmark_examples")
    save_figure(overview_clean, output, "dataset_landmark_examples_clean")

    augmentation_tiles_marked = []
    augmentation_tiles_clean = []
    augmentation_root = augmented_path.parent
    for record in augmentation_records:
        augmentation_tiles_marked.extend(
            augmentation_tiles(dataset, augmentation_root, grouped, record, SCALE, True)
        )
        augmentation_tiles_clean.extend(
            augmentation_tiles(dataset, augmentation_root, grouped, record, SCALE, False)
        )
    save_figure(
        compose(augmentation_tiles_marked, 4, COLUMN_HEADINGS),
        output,
        "augmentation_examples",
    )
    save_figure(
        compose(augmentation_tiles_clean, 4, COLUMN_HEADINGS),
        output,
        "augmentation_examples_clean",
    )
    used = {
        "augmentation_examples": [str(record["path"]) for record in augmentation_records],
        "augmentation_selection": augmentation_mode,
        "landmark_examples": [str(record["path"]) for record in landmark_records],
        "landmark_selection": landmark_mode,
    }
    (output / "figure_selection_used.json").write_text(
        json.dumps(used, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Figures written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
