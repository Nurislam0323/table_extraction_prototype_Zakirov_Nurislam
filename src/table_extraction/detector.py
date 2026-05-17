from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class TablePrediction:
    image: str
    table_bbox: list[int]
    rows: int
    cols: int
    cells: list[dict]


def _group_indices(indices: np.ndarray, max_gap: int = 3) -> list[tuple[int, int]]:
    if len(indices) == 0:
        return []
    groups: list[tuple[int, int]] = []
    start = int(indices[0])
    prev = int(indices[0])
    for value in indices[1:]:
        value = int(value)
        if value - prev <= max_gap:
            prev = value
            continue
        groups.append((start, prev))
        start = value
        prev = value
    groups.append((start, prev))
    return groups


def _centers(groups: list[tuple[int, int]]) -> list[int]:
    return [int((start + end) / 2) for start, end in groups]


def _max_dark_runs(rows: np.ndarray) -> np.ndarray:
    runs: list[int] = []
    for row in rows:
        indices = np.flatnonzero(row)
        if len(indices) == 0:
            runs.append(0)
            continue
        splits = np.where(np.diff(indices) > 1)[0]
        starts = np.r_[0, splits + 1]
        ends = np.r_[splits, len(indices) - 1]
        runs.append(int(max(indices[ends] - indices[starts] + 1)))
    return np.asarray(runs)


def _line_centers(
    mask: np.ndarray,
    orientation: str,
    min_count_fraction: float,
    min_run_fraction: float,
    min_count_abs: int,
    min_run_abs: int,
) -> list[int]:
    height, width = mask.shape
    if orientation == "horizontal":
        profiles = mask
        counts = mask.sum(axis=1)
        span = width
    else:
        profiles = mask.T
        counts = mask.sum(axis=0)
        span = height

    runs = _max_dark_runs(profiles)
    candidates = np.where(
        (counts > max(min_count_abs, span * min_count_fraction))
        & (runs > max(min_run_abs, span * min_run_fraction))
    )[0]
    return _centers(_group_indices(candidates, max_gap=5))


def detect_table_structure(image_path: Path, debug_path: Path | None = None) -> TablePrediction:
    image = Image.open(image_path).convert("L")
    arr = np.asarray(image)
    height, width = arr.shape

    threshold = min(185, max(130, int(np.percentile(arr, 20) + 25)))
    dark = arr < threshold

    rough_h_lines = _line_centers(
        dark,
        orientation="horizontal",
        min_count_fraction=0.08,
        min_run_fraction=0.08,
        min_count_abs=70,
        min_run_abs=80,
    )
    if len(rough_h_lines) < 2:
        return TablePrediction(image=image_path.name, table_bbox=[0, 0, 0, 0], rows=0, cols=0, cells=[])

    rough_y1, rough_y2 = min(rough_h_lines), max(rough_h_lines)
    table_band = dark[max(0, rough_y1 - 8) : min(height, rough_y2 + 9), :]
    v_lines = _line_centers(
        table_band,
        orientation="vertical",
        min_count_fraction=0.16,
        min_run_fraction=0.14,
        min_count_abs=45,
        min_run_abs=45,
    )
    if len(v_lines) < 2:
        return TablePrediction(image=image_path.name, table_bbox=[0, 0, 0, 0], rows=0, cols=0, cells=[])

    rough_x1, rough_x2 = min(v_lines), max(v_lines)
    table_crop = dark[:, max(0, rough_x1 - 8) : min(width, rough_x2 + 9)]
    h_lines = _line_centers(
        table_crop,
        orientation="horizontal",
        min_count_fraction=0.32,
        min_run_fraction=0.15,
        min_count_abs=70,
        min_run_abs=55,
    )
    h_lines = [line for line in h_lines if rough_y1 - 25 <= line <= rough_y2 + 25]

    if len(h_lines) < 2 or len(v_lines) < 2:
        return TablePrediction(image=image_path.name, table_bbox=[0, 0, 0, 0], rows=0, cols=0, cells=[])

    x1, x2 = min(v_lines), max(v_lines)
    y1, y2 = min(h_lines), max(h_lines)
    cells: list[dict] = []
    for row in range(len(h_lines) - 1):
        for col in range(len(v_lines) - 1):
            cells.append(
                {
                    "row": row,
                    "col": col,
                    "bbox": [v_lines[col], h_lines[row], v_lines[col + 1], h_lines[row + 1]],
                }
            )

    if debug_path is not None:
        debug_path.parent.mkdir(parents=True, exist_ok=True)
        debug = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(debug)
        for y in h_lines:
            draw.line((0, y, width, y), fill=(220, 20, 60), width=2)
        for x in v_lines:
            draw.line((x, 0, x, height), fill=(46, 139, 87), width=2)
        draw.rectangle([x1, y1, x2, y2], outline=(30, 144, 255), width=4)
        debug.save(debug_path)

    return TablePrediction(
        image=image_path.name,
        table_bbox=[x1, y1, x2, y2],
        rows=max(0, len(h_lines) - 1),
        cols=max(0, len(v_lines) - 1),
        cells=cells,
    )


def prediction_to_dict(prediction: TablePrediction) -> dict:
    return asdict(prediction)
