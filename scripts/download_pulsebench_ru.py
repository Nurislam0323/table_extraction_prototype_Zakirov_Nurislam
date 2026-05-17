from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
DATASET_URL = "https://huggingface.co/datasets/pulse-ai/PulseBench-Tab"
ROWS_API = "https://datasets-server.huggingface.co/rows"


def read_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 table-extraction-prototype"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=90) as response:
                return json.loads(response.read().decode("utf-8"))
        except (HTTPError, URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def iter_russian_rows() -> list[dict]:
    rows: list[dict] = []
    offset = 0
    length = 100
    base_params = {"dataset": "pulse-ai/PulseBench-Tab", "config": "default", "split": "train"}
    while True:
        params = dict(base_params)
        params.update({"offset": offset, "length": length})
        page = read_json(ROWS_API + "?" + urlencode(params))
        page_rows = page.get("rows", [])
        if not page_rows:
            break
        for item in page_rows:
            row = item.get("row", {})
            sample_id = str(row.get("sample_id", ""))
            if str(row.get("language", "")).lower() in {"russian", "ru"} and sample_id.startswith("russian_"):
                rows.append({"row_idx": item.get("row_idx"), **row})
        offset += length
        if len(page_rows) < length:
            break
        time.sleep(0.1)
    return rows


def download_file(url: str, path: Path, refresh: bool) -> None:
    if path.exists() and not refresh:
        return
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 table-extraction-prototype"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=120) as response:
                path.write_bytes(response.read())
            return
        except (HTTPError, URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "real" / "pulsebench_ru")
    parser.add_argument("--limit", type=int, default=0, help="0 means all Russian samples")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    output_dir = args.output
    images_dir = output_dir / "images"
    html_dir = output_dir / "ground_truth_html"
    images_dir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    rows = iter_russian_rows()
    if args.limit > 0:
        rows = rows[: args.limit]

    manifest = []
    for index, row in enumerate(rows, 1):
        sample_id = row["sample_id"]
        image_info = row.get("image") or {}
        src = image_info.get("src")
        if not src:
            continue

        image_name = f"{sample_id}.jpg"
        html_name = f"{sample_id}.html"
        image_path = images_dir / image_name
        html_path = html_dir / html_name
        download_file(src, image_path, args.refresh)
        html_path.write_text(row.get("ground_truth_html", ""), encoding="utf-8")

        stats_raw = row.get("table_stats", "")
        try:
            stats = json.loads(stats_raw) if isinstance(stats_raw, str) else stats_raw
        except json.JSONDecodeError:
            stats = {"raw": stats_raw}

        manifest.append(
            {
                "sample_id": sample_id,
                "row_idx": row.get("row_idx"),
                "language": row.get("language"),
                "image_file": f"images/{image_name}",
                "html_file": f"ground_truth_html/{html_name}",
                "width": image_info.get("width"),
                "height": image_info.get("height"),
                "table_stats": stats,
                "source": DATASET_URL,
                "license": "CC BY-NC-ND 4.0",
            }
        )
        if index % 25 == 0 or index == len(rows):
            print(f"Downloaded/checked {index}/{len(rows)}")

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Russian samples: {len(manifest)}")
    print(f"Output: {output_dir}")


if __name__ == "__main__":
    main()
