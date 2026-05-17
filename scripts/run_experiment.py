from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from table_extraction.charts import draw_f1_by_document, draw_metrics_by_subset
from table_extraction.detector import detect_table_structure, prediction_to_dict
from table_extraction.metrics import evaluate_document
from table_extraction.synthetic import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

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
    for annotation in annotations:
        started = time.perf_counter()
        image_path = images_dir / annotation.image
        debug_path = debug_dir / annotation.image
        prediction = detect_table_structure(image_path, debug_path=debug_path)
        elapsed_ms = (time.perf_counter() - started) * 1000
        prediction_dict = prediction_to_dict(prediction)
        predictions.append(prediction_dict)

        result = evaluate_document(asdict(annotation), prediction_dict)
        result["processing_ms"] = elapsed_ms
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
                "metrics": [
                    "table_iou",
                    "cell_precision",
                    "cell_recall",
                    "cell_f1",
                    "row_accuracy",
                    "col_accuracy",
                    "processing_ms",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    draw_metrics_by_subset(summary, figures_dir / "metrics_by_subset.png")
    draw_f1_by_document(metrics, figures_dir / "f1_by_document.png")

    first = predictions[0]
    exported_rows = []
    for cell in first["cells"]:
        exported_rows.append({"row": cell["row"], "col": cell["col"], "bbox": cell["bbox"], "text": ""})
    pd.DataFrame(exported_rows).to_csv(tables_dir / "sample_001_cells.csv", index=False, encoding="utf-8-sig")

    print("Experiment completed")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
