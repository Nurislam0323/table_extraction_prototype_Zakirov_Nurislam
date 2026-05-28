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

from table_extraction.charts import draw_f1_by_document, draw_metrics_by_subset
from table_extraction.detector import detect_table_structure, prediction_to_dict
from table_extraction.export import export_prediction_tables
from table_extraction.metrics import evaluate_document, evaluate_ocr_text
from table_extraction.ocr import add_ocr_to_prediction, get_ocr_status, ocr_summary
from table_extraction.synthetic import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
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

    annotations = generate_dataset(ROOT, samples=args.samples, seed=args.seed)
    images_dir = ROOT / "data" / "synthetic" / "images"
    debug_dir = ROOT / "outputs" / "debug"
    predictions_dir = ROOT / "outputs" / "predictions"
    metrics_dir = ROOT / "outputs" / "metrics"
    figures_dir = ROOT / "outputs" / "figures"
    tables_dir = ROOT / "outputs" / "tables"
    for path in [debug_dir, predictions_dir, metrics_dir, figures_dir, tables_dir]:
        path.mkdir(parents=True, exist_ok=True)

    predictions = []
    rows = []
    ocr_documents = 0
    for annotation in annotations:
        started = time.perf_counter()
        image_path = images_dir / annotation.image
        debug_path = debug_dir / annotation.image
        prediction = detect_table_structure(image_path, debug_path=debug_path)
        elapsed_ms = (time.perf_counter() - started) * 1000
        prediction_dict = prediction_to_dict(prediction)
        run_ocr = ocr_status.available and (args.ocr_doc_limit <= 0 or ocr_documents < args.ocr_doc_limit)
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
                Path(annotation.image).stem,
                xlsx=args.export_xlsx,
            )
        predictions.append(prediction_dict)

        result = evaluate_document(asdict(annotation), prediction_dict)
        result["processing_ms"] = elapsed_ms
        result["ocr_ran"] = int(run_ocr)
        if run_ocr:
            result.update(ocr_summary(prediction_dict))
            result.update(evaluate_ocr_text(asdict(annotation), prediction_dict))
        else:
            result.update(
                {
                    "ocr_cells": len(prediction_dict["cells"]),
                    "ocr_cells_with_text": float("nan"),
                    "ocr_text_fill_rate": float("nan"),
                    "ocr_mean_confidence": float("nan"),
                    "ocr_text_accuracy": float("nan"),
                    "ocr_text_matches": 0,
                    "ocr_text_total": len(asdict(annotation).get("cells", [])),
                }
            )
        rows.append(result)

    (predictions_dir / "predictions.json").write_text(
        json.dumps(predictions, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(metrics_dir / "per_document_metrics.csv", index=False, encoding="utf-8-sig")

    summary = (
        metrics.groupby("subset", as_index=False)
        .agg(
            documents=("image", "count"),
            table_iou=("table_iou", "mean"),
            cell_precision=("cell_precision", "mean"),
            cell_recall=("cell_recall", "mean"),
            cell_f1=("cell_f1", "mean"),
            row_accuracy=("row_count_ok", "mean"),
            col_accuracy=("col_count_ok", "mean"),
            processing_ms=("processing_ms", "mean"),
            ocr_text_fill_rate=("ocr_text_fill_rate", "mean"),
            ocr_text_accuracy=("ocr_text_accuracy", "mean"),
            ocr_mean_confidence=("ocr_mean_confidence", "mean"),
        )
        .sort_values("subset")
    )
    overall = pd.DataFrame(
        [
            {
                "subset": "overall",
                "documents": len(metrics),
                "table_iou": metrics["table_iou"].mean(),
                "cell_precision": metrics["cell_precision"].mean(),
                "cell_recall": metrics["cell_recall"].mean(),
                "cell_f1": metrics["cell_f1"].mean(),
                "row_accuracy": metrics["row_count_ok"].mean(),
                "col_accuracy": metrics["col_count_ok"].mean(),
                "processing_ms": metrics["processing_ms"].mean(),
                "ocr_text_fill_rate": metrics["ocr_text_fill_rate"].mean(),
                "ocr_text_accuracy": metrics["ocr_text_accuracy"].mean(),
                "ocr_mean_confidence": metrics["ocr_mean_confidence"].mean(),
            }
        ]
    )
    summary = pd.concat([summary, overall], ignore_index=True)
    summary.to_csv(metrics_dir / "summary_by_subset.csv", index=False, encoding="utf-8-sig")
    (metrics_dir / "experiment_info.json").write_text(
        json.dumps(
            {
                "samples": args.samples,
                "seed": args.seed,
                "subsets": sorted(metrics["subset"].unique()),
                "ocr_doc_limit": args.ocr_doc_limit,
                "ocr_documents": ocr_documents,
                "metrics": [
                    "table_iou",
                    "cell_precision",
                    "cell_recall",
                    "cell_f1",
                    "row_accuracy",
                    "col_accuracy",
                    "processing_ms",
                    "ocr_text_fill_rate",
                    "ocr_text_accuracy",
                    "ocr_mean_confidence",
                ],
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

    draw_metrics_by_subset(summary, figures_dir / "metrics_by_subset.png")
    draw_f1_by_document(metrics, figures_dir / "f1_by_document.png")

    print("Experiment completed")
    print(ocr_status.message)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
