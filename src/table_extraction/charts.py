from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont


def _font(size: int = 22, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def draw_metrics_by_subset(summary: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1200, 760), "white")
    draw = ImageDraw.Draw(img)
    title_font = _font(34, True)
    font = _font(23)
    small = _font(19)
    draw.text((70, 42), "Средние метрики извлечения ячеек по подвыборкам", fill=(20, 30, 45), font=title_font)

    plot = (105, 130, 1060, 620)
    x0, y0, x1, y1 = plot
    draw.line((x0, y1, x1, y1), fill=(80, 80, 80), width=2)
    draw.line((x0, y0, x0, y1), fill=(80, 80, 80), width=2)
    for tick in range(0, 11):
        value = tick / 10
        y = y1 - int((y1 - y0) * value)
        draw.line((x0 - 6, y, x0, y), fill=(80, 80, 80), width=1)
        draw.text((42, y - 11), f"{value:.1f}", fill=(60, 60, 60), font=small)
        if tick:
            draw.line((x0, y, x1, y), fill=(230, 230, 230), width=1)

    colors = {
        "cell_precision": (52, 120, 246),
        "cell_recall": (31, 168, 111),
        "cell_f1": (238, 143, 45),
    }
    labels = ["точность", "полнота", "F1"]
    columns = ["cell_precision", "cell_recall", "cell_f1"]
    subsets = list(summary["subset"])
    group_w = (x1 - x0) / max(1, len(subsets))
    bar_w = 52
    for gi, subset in enumerate(subsets):
        center = x0 + group_w * gi + group_w / 2
        row = summary[summary["subset"] == subset].iloc[0]
        for bi, col in enumerate(columns):
            value = float(row[col])
            bx = int(center - bar_w * 1.7 + bi * (bar_w + 12))
            by = y1 - int((y1 - y0) * value)
            draw.rectangle((bx, by, bx + bar_w, y1), fill=colors[col])
            draw.text((bx + 4, by - 24), f"{value:.2f}", fill=(40, 40, 40), font=small)
        draw.text((int(center - 55), y1 + 18), subset, fill=(40, 40, 40), font=font)

    lx = 690
    for i, col in enumerate(columns):
        draw.rectangle((lx, 665 + i * 28, lx + 22, 685 + i * 28), fill=colors[col])
        draw.text((lx + 32, 660 + i * 28), labels[i], fill=(40, 40, 40), font=small)
    draw.text((105, 96), "значение метрики", fill=(70, 70, 70), font=small)
    img.save(out)


def draw_f1_by_document(metrics: pd.DataFrame, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (1200, 760), "white")
    draw = ImageDraw.Draw(img)
    title_font = _font(34, True)
    font = _font(22)
    small = _font(18)
    draw.text((70, 42), "F1-мера извлечения ячеек по документам", fill=(20, 30, 45), font=title_font)

    plot = (105, 130, 1080, 620)
    x0, y0, x1, y1 = plot
    draw.line((x0, y1, x1, y1), fill=(80, 80, 80), width=2)
    draw.line((x0, y0, x0, y1), fill=(80, 80, 80), width=2)
    for tick in range(0, 11):
        value = tick / 10
        y = y1 - int((y1 - y0) * value)
        draw.line((x0 - 6, y, x0, y), fill=(80, 80, 80), width=1)
        draw.text((42, y - 11), f"{value:.1f}", fill=(60, 60, 60), font=small)
        if tick:
            draw.line((x0, y, x1, y), fill=(230, 230, 230), width=1)

    values = list(metrics["cell_f1"])
    n = len(values)
    points = []
    for i, value in enumerate(values):
        x = x0 + int((x1 - x0) * i / max(1, n - 1))
        y = y1 - int((y1 - y0) * float(value))
        points.append((x, y))
    if len(points) > 1:
        draw.line(points, fill=(52, 120, 246), width=4)
    for x, y in points:
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(52, 120, 246))

    draw.text((520, 675), "номер документа", fill=(70, 70, 70), font=font)
    draw.text((50, 350), "F1", fill=(70, 70, 70), font=font)
    img.save(out)
