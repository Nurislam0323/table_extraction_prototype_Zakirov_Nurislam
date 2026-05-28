from __future__ import annotations

import re


def iou(box_a: list[int], box_b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def match_boxes(predicted: list[list[int]], expected: list[list[int]], threshold: float = 0.8) -> tuple[int, int, int]:
    used_expected: set[int] = set()
    matches = 0
    for pred in predicted:
        best_index = None
        best_score = 0.0
        for idx, gt in enumerate(expected):
            if idx in used_expected:
                continue
            score = iou(pred, gt)
            if score > best_score:
                best_index = idx
                best_score = score
        if best_index is not None and best_score >= threshold:
            used_expected.add(best_index)
            matches += 1
    false_positive = len(predicted) - matches
    false_negative = len(expected) - matches
    return matches, false_positive, false_negative


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_document(annotation: dict, prediction: dict) -> dict:
    gt_cells = [cell["bbox"] for cell in annotation["cells"]]
    pred_cells = [cell["bbox"] for cell in prediction["cells"]]
    tp, fp, fn = match_boxes(pred_cells, gt_cells)
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    return {
        "image": annotation["image"],
        "subset": annotation["subset"],
        "gt_rows": annotation["rows"],
        "gt_cols": annotation["cols"],
        "pred_rows": prediction["rows"],
        "pred_cols": prediction["cols"],
        "gt_cells": len(gt_cells),
        "pred_cells": len(pred_cells),
        "table_iou": iou(annotation["table_bbox"], prediction["table_bbox"]),
        "cell_tp": tp,
        "cell_fp": fp,
        "cell_fn": fn,
        "cell_precision": precision,
        "cell_recall": recall,
        "cell_f1": f1,
        "row_count_ok": int(annotation["rows"] == prediction["rows"]),
        "col_count_ok": int(annotation["cols"] == prediction["cols"]),
    }


def normalize_text(value: str) -> str:
    value = value.lower().replace("ё", "е")
    value = re.sub(r"\s+", "", value)
    value = re.sub(r"[^\w\d]+", "", value, flags=re.UNICODE)
    return value


def evaluate_ocr_text(annotation: dict, prediction: dict) -> dict:
    expected = {
        (int(cell["row"]), int(cell["col"])): normalize_text(str(cell.get("text", "")))
        for cell in annotation.get("cells", [])
    }
    if not expected:
        return {"ocr_text_accuracy": None, "ocr_text_matches": 0, "ocr_text_total": 0}

    matches = 0
    for cell in prediction.get("cells", []):
        key = (int(cell.get("row", -1)), int(cell.get("col", -1)))
        if key not in expected:
            continue
        predicted = normalize_text(str(cell.get("text", "")))
        if predicted and predicted == expected[key]:
            matches += 1
    return {
        "ocr_text_accuracy": matches / len(expected),
        "ocr_text_matches": matches,
        "ocr_text_total": len(expected),
    }
