from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYDEPS = ROOT / "pydeps"
if PYDEPS.exists():
    sys.path.insert(0, str(PYDEPS))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from table_extraction.detector import detect_table_structure, prediction_to_dict
from table_extraction.export import export_prediction_tables
from table_extraction.ocr import add_ocr_to_prediction, get_ocr_status, ocr_summary


def _font(size: int = 18, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def draw_preview(rows: list[dict], output_dir: Path, out: Path, max_items: int = 18) -> None:
    selected = rows[:max_items]
    if not selected:
        return
    thumb_w, thumb_h = 400, 250
    pad = 26
    label_h = 64
    cols = 3
    sheet_rows = (len(selected) + cols - 1) // cols
    sheet = Image.new(
        "RGB",
        (cols * (thumb_w + pad) + pad, sheet_rows * (thumb_h + label_h + pad) + pad),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    title_font = _font(20, True)
    small = _font(16)
    debug_dir = output_dir / "debug"

    for index, row in enumerate(selected):
        debug_path = debug_dir / row["image"]
        if not debug_path.exists():
            continue
        image = Image.open(debug_path).convert("RGB")
        image.thumbnail((thumb_w, thumb_h), Image.LANCZOS)
        x = pad + (index % cols) * (thumb_w + pad)
        y = pad + (index // cols) * (thumb_h + label_h + pad)
        box = Image.new("RGB", (thumb_w, thumb_h), (246, 246, 246))
        box.paste(image, ((thumb_w - image.width) // 2, (thumb_h - image.height) // 2))
        sheet.paste(box, (x, y))
        draw.rectangle((x, y, x + thumb_w, y + thumb_h), outline=(180, 180, 180), width=1)
        status = "OK" if row["structure_ok"] else "check"
        draw.text((x, y + thumb_h + 7), f"{row['sample_id']} | {status}", fill=(20, 30, 45), font=title_font)
        draw.text(
            (x, y + thumb_h + 34),
            f"gt {row['gt_rows']}x{row['gt_cols']} -> pred {row['pred_rows']}x{row['pred_cols']}",
            fill=(70, 70, 70),
            font=small,
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "real" / "pulsebench_ru" / "manifest.json")
    parser.add_argument("--limit", type=int, default=0, help="0 means all rows from manifest")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "real" / "pulsebench_ru")
    parser.add_argument("--ocr", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--ocr-lang", default="rus+eng")
    parser.add_argument("--tesseract-cmd", type=Path, default=None)
    parser.add_argument("--ocr-psm", type=int, default=6)
    parser.add_argument("--ocr-doc-limit", type=int, default=0, help="0 means OCR is applied to every document")
    parser.add_argument("--export-xlsx", action="store_true")
    parser.add_argument("--no-table-export", action="store_true")
    args = parser.parse_args()

    ocr_status = get_ocr_status(args.ocr, language=args.ocr_lang, tesseract_cmd=args.tesseract_cmd)
    if args.ocr == "on" and not ocr_status.available:
        raise SystemExit(ocr_status.message)
    if args.ocr == "auto" and not ocr_status.available:
        print(f"OCR skipped: {ocr_status.message}")

    manifest_path = args.manifest
    dataset_dir = manifest_path.parent
    output_dir = args.output
    debug_dir = output_dir / "debug"
    metrics_dir = output_dir / "metrics"
    predictions_dir = output_dir / "predictions"
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    for path in [debug_dir, metrics_dir, predictions_dir, figures_dir, tables_dir]:
        path.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if args.limit > 0:
        manifest = manifest[: args.limit]

    predictions = []
    rows = []
    ocr_documents = 0
    for item in manifest:
        image_path = dataset_dir / item["image_file"]
        debug_path = debug_dir / Path(item["image_file"]).name
        started = time.perf_counter()
        prediction = detect_table_structure(image_path, debug_path=debug_path)
        elapsed_ms = (time.perf_counter() - started) * 1000
        prediction_dict = prediction_to_dict(prediction)
        prediction_dict["sample_id"] = item["sample_id"]
        run_ocr = (
            ocr_status.available
            and bool(prediction.cells)
            and (args.ocr_doc_limit <= 0 or ocr_documents < args.ocr_doc_limit)
        )
        if run_ocr:
            prediction_dict = add_ocr_to_prediction(
                image_path,
                prediction_dict,
                status=ocr_status,
                psm=args.ocr_psm,
            )
            ocr_documents += 1
        else:
            prediction_dict["ocr_status"] = asdict(ocr_status)
            for cell in prediction_dict["cells"]:
                cell["text"] = ""
                cell["ocr_confidence"] = None
                cell["ocr_engine"] = ocr_status.engine
                if ocr_status.available:
                    cell["ocr_error"] = "OCR skipped by --ocr-doc-limit."

        if not args.no_table_export and prediction_dict["cells"]:
            prediction_dict["exports"] = export_prediction_tables(
                prediction_dict,
                tables_dir,
                item["sample_id"],
                xlsx=args.export_xlsx,
            )
        predictions.append(prediction_dict)

        stats = item.get("table_stats") or {}
        gt_rows = int(stats.get("rows", 0) or 0)
        gt_cols = int(stats.get("cols", 0) or 0)
        gt_cells = int(stats.get("cells", 0) or 0)
        row_ok = int(gt_rows == prediction.rows)
        col_ok = int(gt_cols == prediction.cols)
        row = {
            "sample_id": item["sample_id"],
            "image": Path(item["image_file"]).name,
            "width": item.get("width"),
            "height": item.get("height"),
            "gt_rows": gt_rows,
            "gt_cols": gt_cols,
            "gt_cells": gt_cells,
            "span_cells": int(stats.get("span_cells", 0) or 0),
            "pred_rows": prediction.rows,
            "pred_cols": prediction.cols,
            "pred_cells": len(prediction.cells),
            "table_found": int(prediction.rows > 0 and prediction.cols > 0),
            "row_count_ok": row_ok,
            "col_count_ok": col_ok,
            "structure_ok": int(row_ok and col_ok),
            "row_abs_error": abs(gt_rows - prediction.rows),
            "col_abs_error": abs(gt_cols - prediction.cols),
            "processing_ms": elapsed_ms,
            "ocr_ran": int(run_ocr),
        }
        if run_ocr:
            row.update(ocr_summary(prediction_dict))
        else:
            row.update(
                {
                    "ocr_cells": len(prediction_dict["cells"]),
                    "ocr_cells_with_text": float("nan"),
                    "ocr_text_fill_rate": float("nan"),
                    "ocr_mean_confidence": float("nan"),
                }
            )
        rows.append(row)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(metrics_dir / "real_document_metrics.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(
        [
            {
                "documents": len(metrics),
                "ocr_documents": int(metrics["ocr_ran"].sum()) if len(metrics) else 0,
                "table_found_rate": metrics["table_found"].mean() if len(metrics) else 0,
                "row_accuracy": metrics["row_count_ok"].mean() if len(metrics) else 0,
                "col_accuracy": metrics["col_count_ok"].mean() if len(metrics) else 0,
                "structure_accuracy": metrics["structure_ok"].mean() if len(metrics) else 0,
                "avg_row_abs_error": metrics["row_abs_error"].mean() if len(metrics) else 0,
                "avg_col_abs_error": metrics["col_abs_error"].mean() if len(metrics) else 0,
                "processing_ms": metrics["processing_ms"].mean() if len(metrics) else 0,
                "ocr_text_fill_rate": metrics["ocr_text_fill_rate"].mean() if len(metrics) else 0,
                "ocr_mean_confidence": metrics["ocr_mean_confidence"].mean() if len(metrics) else 0,
            }
        ]
    )
    summary.to_csv(metrics_dir / "real_summary.csv", index=False, encoding="utf-8-sig")
    (metrics_dir / "real_run_info.json").write_text(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "limit": args.limit,
                "ocr_doc_limit": args.ocr_doc_limit,
                "ocr_documents": ocr_documents,
                "ocr": asdict(ocr_status),
                "exports": {
                    "csv": not args.no_table_export,
                    "xlsx": args.export_xlsx,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (predictions_dir / "real_predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    preview_rows = sorted(rows, key=lambda item: (not item["structure_ok"], item["sample_id"]))
    draw_preview(preview_rows, output_dir, figures_dir / "real_pulsebench_ru_debug_preview.jpg")

    print("Real inference completed")
    print(ocr_status.message)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
