from __future__ import annotations

import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .detector import detect_table_structure, prediction_to_dict
from .export import export_prediction_json, export_prediction_tables, prediction_to_grid
from .ocr import OcrStatus, add_ocr_to_prediction, ocr_summary


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def iter_input_images(input_dir: Path, *, recursive: bool = False) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(path for path in input_dir.glob(pattern) if is_supported_image(path))


def _safe_stem(path: Path) -> str:
    return "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in path.stem)


def _mark_ocr_unavailable(prediction: dict[str, Any], status: OcrStatus) -> None:
    prediction["ocr_status"] = asdict(status)
    for cell in prediction.get("cells") or []:
        cell["text"] = ""
        cell["ocr_confidence"] = None
        cell["ocr_engine"] = status.engine
        cell["ocr_error"] = status.message


def process_image(
    image_path: Path,
    output_root: Path,
    *,
    ocr_status: OcrStatus,
    ocr_psm: int = 6,
    export_xlsx: bool = True,
    copy_original: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    stem = _safe_stem(image_path)
    image_output_dir = output_root / stem
    image_output_dir.mkdir(parents=True, exist_ok=True)

    debug_path = image_output_dir / f"{stem}_debug.png"
    prediction = detect_table_structure(image_path, debug_path=debug_path)
    prediction_dict = prediction_to_dict(prediction)
    prediction_dict["source_image"] = str(image_path)

    steps: list[dict[str, Any]] = [
        {
            "name": "structure_detection",
            "status": "ok" if prediction.rows > 0 and prediction.cols > 0 else "failed",
            "rows": prediction.rows,
            "cols": prediction.cols,
            "cells": len(prediction.cells),
        },
        {
            "name": "cell_segmentation",
            "status": "ok" if prediction.cells else "failed",
            "cells": len(prediction.cells),
        },
    ]

    if ocr_status.available:
        prediction_dict = add_ocr_to_prediction(
            image_path,
            prediction_dict,
            status=ocr_status,
            psm=ocr_psm,
        )
        steps.append({"name": "ocr", "status": "ok", **ocr_summary(prediction_dict)})
    else:
        _mark_ocr_unavailable(prediction_dict, ocr_status)
        steps.append({"name": "ocr", "status": "skipped", "message": ocr_status.message})

    prediction_dict["table"] = prediction_to_grid(prediction_dict)

    exports = export_prediction_tables(
        prediction_dict,
        image_output_dir,
        stem,
        xlsx=export_xlsx,
        json_export=False,
    )
    result_json = export_prediction_json(prediction_dict, image_output_dir / f"{stem}_result.json")
    exports["table_json"] = str(result_json)
    exports["debug_image"] = str(debug_path)

    if copy_original:
        original_path = image_output_dir / f"{stem}_original{image_path.suffix.lower()}"
        shutil.copy2(image_path, original_path)
        exports["original_image"] = str(original_path)

    prediction_dict["exports"] = exports
    prediction_dict["pipeline"] = {
        "steps": steps,
        "processing_ms": (time.perf_counter() - started) * 1000,
        "output_dir": str(image_output_dir),
    }

    export_prediction_json(prediction_dict, image_output_dir / f"{stem}_result.json")
    return prediction_dict


def write_run_summary(results: list[dict[str, Any]], output_root: Path, status: OcrStatus) -> Path:
    summary = {
        "images": len(results),
        "tables_found": sum(1 for item in results if int(item.get("rows") or 0) > 0 and int(item.get("cols") or 0) > 0),
        "cells_total": sum(len(item.get("cells") or []) for item in results),
        "ocr": asdict(status),
        "results": [
            {
                "image": item.get("image"),
                "rows": item.get("rows"),
                "cols": item.get("cols"),
                "cells": len(item.get("cells") or []),
                "output_dir": item.get("pipeline", {}).get("output_dir"),
                "exports": item.get("exports", {}),
            }
            for item in results
        ],
    }
    path = output_root / "run_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
