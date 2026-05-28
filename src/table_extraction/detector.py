from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter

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


def _merge_close(values: list[int], max_gap: int = 10) -> list[int]:
    if not values:
        return []
    values = sorted(int(value) for value in values)
    merged: list[int] = []
    group = [values[0]]
    for value in values[1:]:
        if value - group[-1] <= max_gap:
            group.append(value)
        else:
            merged.append(int(round(sum(group) / len(group))))
            group = [value]
    merged.append(int(round(sum(group) / len(group))))
    return merged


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


def _max_true_run(values: np.ndarray) -> int:
    indices = np.flatnonzero(values)
    if len(indices) == 0:
        return 0
    splits = np.where(np.diff(indices) > 1)[0]
    starts = np.r_[0, splits + 1]
    ends = np.r_[splits, len(indices) - 1]
    return int(max(indices[ends] - indices[starts] + 1))


def _horizontal_stroke_mask(mask: np.ndarray, min_run: int = 18) -> np.ndarray:
    strokes = np.zeros_like(mask, dtype=bool)
    for row_index, row in enumerate(mask):
        indices = np.flatnonzero(row)
        if len(indices) == 0:
            continue
        splits = np.where(np.diff(indices) > 1)[0]
        starts = np.r_[0, splits + 1]
        ends = np.r_[splits, len(indices) - 1]
        for start, end in zip(starts, ends):
            left = int(indices[start])
            right = int(indices[end])
            if right - left + 1 >= min_run:
                strokes[row_index, left : right + 1] = True
    return strokes


def _longest_true_run_bounds(values: np.ndarray) -> tuple[int, int] | None:
    indices = np.flatnonzero(values)
    if len(indices) == 0:
        return None
    splits = np.where(np.diff(indices) > 1)[0]
    starts = np.r_[0, splits + 1]
    ends = np.r_[splits, len(indices) - 1]
    best = max(
        ((int(indices[start]), int(indices[end])) for start, end in zip(starts, ends)),
        key=lambda item: item[1] - item[0],
    )
    return best


def _vertical_projection_centers(
    mask: np.ndarray,
    *,
    y1: int,
    y2: int,
    min_count: int,
    min_run: int,
    window: int = 5,
) -> list[int]:
    height, width = mask.shape
    y1 = max(0, min(height - 1, y1))
    y2 = max(y1 + 1, min(height, y2))
    half = max(0, window // 2)
    candidates: list[int] = []
    for x in range(width):
        band = mask[y1:y2, max(0, x - half) : min(width, x + half + 1)].any(axis=1)
        if int(band.sum()) > min_count and _max_true_run(band) > min_run:
            candidates.append(x)
    return _centers(_group_indices(np.asarray(candidates), max_gap=4))


def _line_coverage_horizontal(
    xs: np.ndarray,
    ys: np.ndarray,
    *,
    slope: float,
    intercept: int,
    tolerance: int,
    bin_width: int,
) -> tuple[int, int, int]:
    near = np.abs(ys - (slope * xs + intercept)) <= tolerance
    if not bool(near.any()):
        return 0, 0, 0
    near_xs = xs[near]
    bins = np.unique((near_xs // bin_width).astype(int))
    return len(bins), int(near.sum()), int(near_xs.max() - near_xs.min())


def _hough_horizontal_candidates(
    mask: np.ndarray,
    *,
    x1: int,
    x2: int,
    y1: int,
    y2: int,
) -> list[tuple[int, int, float]]:
    height, width = mask.shape
    x1 = max(0, min(width - 1, x1))
    x2 = max(x1 + 1, min(width, x2))
    y1 = max(0, min(height - 1, y1))
    y2 = max(y1 + 1, min(height, y2))
    roi = mask[y1:y2, x1:x2]
    local_ys, local_xs = np.nonzero(roi)
    if len(local_xs) == 0:
        return []

    xs = local_xs + x1
    ys = local_ys + y1
    min_peak = max(45, int((x2 - x1) * 0.08))
    min_bins = max(12, int((x2 - x1) / 45))
    min_span = max(120, int((x2 - x1) * 0.55))
    candidates: list[tuple[int, int, float]] = []

    for slope in np.linspace(-0.08, 0.04, 49):
        intercepts = np.rint(ys - slope * xs).astype(int)
        min_intercept = int(intercepts.min())
        histogram = np.bincount(intercepts - min_intercept)
        for index, value in enumerate(histogram):
            if value < min_peak:
                continue
            if index > 0 and value < histogram[index - 1]:
                continue
            if index < len(histogram) - 1 and value < histogram[index + 1]:
                continue
            intercept = int(index + min_intercept)
            bins, support, span = _line_coverage_horizontal(
                xs,
                ys,
                slope=float(slope),
                intercept=intercept,
                tolerance=2,
                bin_width=20,
            )
            if bins >= min_bins and span >= min_span:
                y_at_center = int(round(slope * ((x1 + x2) / 2) + intercept))
                if y1 - 5 <= y_at_center <= y2 + 5:
                    candidates.append((y_at_center, support + bins * 20, float(slope)))

    candidates.sort(key=lambda item: item[1], reverse=True)
    kept: list[tuple[int, int, float]] = []
    for y, score, slope in candidates:
        if all(abs(y - existing_y) > 6 for existing_y, _, _ in kept):
            kept.append((y, score, slope))
    return sorted(kept)


def _select_regular_lines(candidates: list[tuple[int, int, float]], *, y1: int, y2: int) -> list[int]:
    positions = sorted({int(position) for position, _, _ in candidates if y1 - 5 <= position <= y2 + 8})
    if len(positions) < 3:
        return positions

    adjacent_distances = [
        positions[index + 1] - positions[index]
        for index in range(len(positions) - 1)
        if 10 <= positions[index + 1] - positions[index] <= 32
    ]
    if adjacent_distances:
        period = int(round(float(np.median(np.asarray(adjacent_distances)))))
    else:
        distances: Counter[int] = Counter()
        for index, start in enumerate(positions):
            for end in positions[index + 1 :]:
                distance = end - start
                if 10 <= distance <= 32:
                    distances[distance] += 1
        if not distances:
            return positions
        period = distances.most_common(1)[0][0]
    tolerance = max(5, int(round(period * 0.35)))
    score_by_position = {position: score for position, score, _ in candidates}
    best_lines: list[int] = []
    best_score = -1

    for start in positions[: min(8, len(positions))]:
        expected = start
        matched: list[int] = []
        sequence_score = 0
        while expected <= y2 + tolerance:
            nearest = min(positions, key=lambda value: abs(value - expected))
            if abs(nearest - expected) <= tolerance and (not matched or nearest != matched[-1]):
                matched.append(nearest)
                sequence_score += 1000 + int(score_by_position.get(nearest, 0))
            expected += period
        if len(matched) >= 3 and sequence_score > best_score:
            best_lines = matched
            best_score = sequence_score

    return best_lines if len(best_lines) >= 3 else positions


def _estimate_horizontal_slope(candidates: list[tuple[int, int, float]], h_lines: list[int]) -> float:
    slopes: list[float] = []
    for line in h_lines:
        nearby = [(score, slope) for y, score, slope in candidates if abs(y - line) <= 6]
        if nearby:
            nearby.sort(reverse=True)
            slopes.append(nearby[0][1])
    if not slopes:
        return 0.0
    return float(np.median(np.asarray(slopes)))


def _draw_debug(
    image_path: Path,
    debug_path: Path,
    *,
    h_lines: list[int],
    v_lines: list[int],
    table_bbox: list[int],
    horizontal_slope: float = 0.0,
) -> None:
    debug_path.parent.mkdir(parents=True, exist_ok=True)
    debug = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(debug)
    x1, y1, x2, y2 = table_bbox
    center_x = (x1 + x2) / 2
    for y in h_lines:
        left_y = int(round(y + horizontal_slope * (x1 - center_x)))
        right_y = int(round(y + horizontal_slope * (x2 - center_x)))
        draw.line((x1, left_y, x2, right_y), fill=(220, 20, 60), width=2)
    for x in v_lines:
        draw.line((x, y1, x, y2), fill=(46, 139, 87), width=2)
    draw.rectangle([x1, y1, x2, y2], outline=(30, 144, 255), width=4)
    debug.save(debug_path)


def _prediction_from_lines(
    image_path: Path,
    h_lines: list[int],
    v_lines: list[int],
    debug_path: Path | None,
    *,
    horizontal_slope: float = 0.0,
) -> TablePrediction:
    h_lines = sorted(h_lines)
    v_lines = sorted(v_lines)
    if len(h_lines) < 2 or len(v_lines) < 2:
        return TablePrediction(image=image_path.name, table_bbox=[0, 0, 0, 0], rows=0, cols=0, cells=[])

    x1, x2 = min(v_lines), max(v_lines)
    y1, y2 = min(h_lines), max(h_lines)
    center_x = (x1 + x2) / 2
    cells: list[dict] = []
    for row in range(len(h_lines) - 1):
        for col in range(len(v_lines) - 1):
            left_x = v_lines[col]
            right_x = v_lines[col + 1]
            top_y_left = int(round(h_lines[row] + horizontal_slope * (left_x - center_x)))
            top_y_right = int(round(h_lines[row] + horizontal_slope * (right_x - center_x)))
            bottom_y_right = int(round(h_lines[row + 1] + horizontal_slope * (right_x - center_x)))
            bottom_y_left = int(round(h_lines[row + 1] + horizontal_slope * (left_x - center_x)))
            cells.append(
                {
                    "row": row,
                    "col": col,
                    "bbox": [
                        min(left_x, right_x),
                        min(top_y_left, top_y_right, bottom_y_left, bottom_y_right),
                        max(left_x, right_x),
                        max(top_y_left, top_y_right, bottom_y_left, bottom_y_right),
                    ],
                    "quad": [
                        [left_x, top_y_left],
                        [right_x, top_y_right],
                        [right_x, bottom_y_right],
                        [left_x, bottom_y_left],
                    ],
                }
            )

    if debug_path is not None:
        _draw_debug(
            image_path,
            debug_path,
            h_lines=h_lines,
            v_lines=v_lines,
            table_bbox=[x1, y1, x2, y2],
            horizontal_slope=horizontal_slope,
        )

    return TablePrediction(
        image=image_path.name,
        table_bbox=[x1, y1, x2, y2],
        rows=max(0, len(h_lines) - 1),
        cols=max(0, len(v_lines) - 1),
        cells=cells,
    )


def _detect_photo_table_structure(image_path: Path, arr: np.ndarray, debug_path: Path | None) -> TablePrediction:
    height, width = arr.shape
    threshold = min(130, max(90, int(np.percentile(arr, 10) + 10)))
    dark = arr < threshold

    initial_v = _vertical_projection_centers(
        dark,
        y1=0,
        y2=height,
        min_count=max(55, int(height * 0.16)),
        min_run=max(45, int(height * 0.11)),
    )
    if len(initial_v) < 2:
        return TablePrediction(image=image_path.name, table_bbox=[0, 0, 0, 0], rows=0, cols=0, cells=[])

    strong_v = [x for x in initial_v if x > width * 0.45]
    if len(strong_v) < 2:
        strong_v = initial_v[-min(6, len(initial_v)) :]

    y_starts: list[int] = []
    y_ends: list[int] = []
    for x in strong_v[-min(6, len(strong_v)) :]:
        col_band = dark[:, max(0, x - 3) : min(width, x + 4)].any(axis=1)
        bounds = _longest_true_run_bounds(col_band)
        if bounds is not None:
            y_starts.append(bounds[0])
            y_ends.append(bounds[1])
    if not y_starts or not y_ends:
        return TablePrediction(image=image_path.name, table_bbox=[0, 0, 0, 0], rows=0, cols=0, cells=[])

    y1 = max(0, min(y_starts) - 6)
    y2 = min(height - 1, max(y_ends) + 6)
    band_height = max(1, y2 - y1)
    v_lines = _vertical_projection_centers(
        dark,
        y1=y1,
        y2=y2,
        min_count=max(45, int(band_height * 0.24)),
        min_run=max(30, int(band_height * 0.16)),
    )

    band_ys, band_xs = np.nonzero(dark[y1:y2, :])
    if len(band_xs) > 0:
        left_edge = int(np.percentile(band_xs, 0.1))
        right_edge = int(np.percentile(band_xs, 99))
        if not v_lines or min(v_lines) - left_edge > 18:
            v_lines.append(left_edge)
        if not v_lines or right_edge - max(v_lines) > 18:
            v_lines.append(right_edge)
    v_lines = [value for value in _merge_close(v_lines, max_gap=9) if 0 <= value < width]

    if len(v_lines) < 2:
        return TablePrediction(image=image_path.name, table_bbox=[0, 0, 0, 0], rows=0, cols=0, cells=[])

    x1, x2 = min(v_lines), max(v_lines)
    horizontal_strokes = _horizontal_stroke_mask(dark, min_run=max(14, int((x2 - x1) * 0.018)))
    h_candidates = _hough_horizontal_candidates(horizontal_strokes, x1=x1, x2=x2, y1=y1, y2=y2)
    h_lines = _select_regular_lines(h_candidates, y1=y1, y2=y2)
    horizontal_slope = _estimate_horizontal_slope(h_candidates, h_lines)

    return _prediction_from_lines(image_path, h_lines, v_lines, debug_path, horizontal_slope=horizontal_slope)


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
        return _detect_photo_table_structure(image_path, arr, debug_path)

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
        return _detect_photo_table_structure(image_path, arr, debug_path)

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
        return _detect_photo_table_structure(image_path, arr, debug_path)

    return _prediction_from_lines(image_path, h_lines, v_lines, debug_path)


def prediction_to_dict(prediction: TablePrediction) -> dict:
    return asdict(prediction)
