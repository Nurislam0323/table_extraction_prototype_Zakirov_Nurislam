from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def prediction_to_grid(prediction: dict[str, Any]) -> list[list[str]]:
    rows = int(prediction.get("rows") or 0)
    cols = int(prediction.get("cols") or 0)
    grid = [["" for _ in range(cols)] for _ in range(rows)]
    for cell in prediction.get("cells") or []:
        row = int(cell.get("row", -1))
        col = int(cell.get("col", -1))
        if 0 <= row < rows and 0 <= col < cols:
            grid[row][col] = str(cell.get("text", "") or "")
    return grid


def prediction_to_json_payload(prediction: dict[str, Any]) -> dict[str, Any]:
    payload = dict(prediction)
    payload["table"] = prediction_to_grid(prediction)
    return payload


def export_prediction_json(prediction: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(prediction_to_json_payload(prediction), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def export_table_csv(prediction: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerows(prediction_to_grid(prediction))
    return path


def export_cells_csv(prediction: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["row", "col", "x1", "y1", "x2", "y2", "text", "ocr_confidence"],
        )
        writer.writeheader()
        for cell in prediction.get("cells") or []:
            x1, y1, x2, y2 = cell.get("bbox", [0, 0, 0, 0])
            writer.writerow(
                {
                    "row": cell.get("row", ""),
                    "col": cell.get("col", ""),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "text": cell.get("text", "") or "",
                    "ocr_confidence": cell.get("ocr_confidence", ""),
                }
            )
    return path


def export_table_xlsx(prediction: dict[str, Any], path: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    path.parent.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "extracted_table"
    grid = prediction_to_grid(prediction)

    for row_index, row in enumerate(grid, start=1):
        for col_index, value in enumerate(row, start=1):
            cell = ws.cell(row=row_index, column=col_index, value=value)
            cell.alignment = Alignment(wrap_text=True, vertical="center")
            if row_index == 1:
                cell.font = Font(bold=True)
                cell.fill = PatternFill("solid", fgColor="D9EAF7")

    for col_index in range(1, max(1, int(prediction.get("cols") or 0)) + 1):
        ws.column_dimensions[get_column_letter(col_index)].width = 18

    metadata = wb.create_sheet("cell_coordinates")
    metadata.append(["row", "col", "x1", "y1", "x2", "y2", "text", "ocr_confidence"])
    for cell in prediction.get("cells") or []:
        x1, y1, x2, y2 = cell.get("bbox", [0, 0, 0, 0])
        metadata.append(
            [
                cell.get("row", ""),
                cell.get("col", ""),
                x1,
                y1,
                x2,
                y2,
                cell.get("text", "") or "",
                cell.get("ocr_confidence", ""),
            ]
        )
    wb.save(path)
    return path


def _next_available_path(path: Path) -> Path:
    for index in range(1, 1000):
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise PermissionError(f"Cannot find available output path near {path}")


def export_prediction_tables(
    prediction: dict[str, Any],
    output_dir: Path,
    stem: str,
    *,
    xlsx: bool = False,
    json_export: bool = False,
) -> dict[str, str]:
    safe_stem = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in stem)
    paths: dict[str, str] = {
        "table_csv": str(export_table_csv(prediction, output_dir / f"{safe_stem}_table.csv")),
        "cells_csv": str(export_cells_csv(prediction, output_dir / f"{safe_stem}_cells.csv")),
    }
    if json_export:
        paths["table_json"] = str(export_prediction_json(prediction, output_dir / f"{safe_stem}_result.json"))
    if xlsx:
        xlsx_path = output_dir / f"{safe_stem}_table.xlsx"
        try:
            paths["table_xlsx"] = str(export_table_xlsx(prediction, xlsx_path))
        except PermissionError:
            fallback_path = _next_available_path(xlsx_path)
            paths["table_xlsx"] = str(export_table_xlsx(prediction, fallback_path))
            paths["table_xlsx_note"] = f"Primary XLSX file is locked: {xlsx_path}"
    return paths
