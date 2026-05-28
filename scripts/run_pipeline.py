from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYDEPS = ROOT / "pydeps"
if PYDEPS.exists():
    sys.path.insert(0, str(PYDEPS))
sys.path.insert(0, str(ROOT / "src"))

from table_extraction.ocr import get_ocr_status
from table_extraction.pipeline import iter_input_images, process_image, write_run_summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the full table extraction pipeline: image -> structure -> cells -> OCR -> JSON/CSV/XLSX."
    )
    parser.add_argument("--input", type=Path, default=ROOT / "input")
    parser.add_argument("--output", type=Path, default=ROOT / "output")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--ocr", choices=["on", "auto", "off"], default="on")
    parser.add_argument("--ocr-lang", default="rus+eng")
    parser.add_argument("--tesseract-cmd", type=Path, default=None)
    parser.add_argument("--ocr-psm", type=int, default=6)
    parser.add_argument("--no-xlsx", action="store_true")
    args = parser.parse_args()

    args.input.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    status = get_ocr_status(args.ocr, language=args.ocr_lang, tesseract_cmd=args.tesseract_cmd)
    if args.ocr == "on" and not status.available:
        raise SystemExit(
            status.message
            + "\nFull OCR mode requires pytesseract, Tesseract OCR executable, and rus/eng language data."
        )
    if args.ocr == "auto" and not status.available:
        print(f"OCR skipped: {status.message}")

    images = iter_input_images(args.input, recursive=args.recursive)
    if not images:
        raise SystemExit(f"No supported images found in input folder: {args.input}")

    results = []
    for image_path in images:
        result = process_image(
            image_path,
            args.output,
            ocr_status=status,
            ocr_psm=args.ocr_psm,
            export_xlsx=not args.no_xlsx,
        )
        results.append(result)
        print(
            f"Processed {image_path.name}: "
            f"{result.get('rows')}x{result.get('cols')}, cells={len(result.get('cells') or [])}"
        )

    summary_path = write_run_summary(results, args.output, status)
    print(f"Pipeline completed. Summary: {summary_path}")


if __name__ == "__main__":
    main()
