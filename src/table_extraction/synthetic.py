from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


@dataclass
class CellAnnotation:
    row: int
    col: int
    bbox: list[int]
    text: str


@dataclass
class DocumentAnnotation:
    image: str
    subset: str
    table_bbox: list[int]
    rows: int
    cols: int
    cells: list[CellAnnotation]


def _font(size: int = 24) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("C:/Windows/Fonts/times.ttf"),
    ]:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def _partition(total: int, parts: int, rng: random.Random, min_size: int) -> list[int]:
    weights = [rng.uniform(0.75, 1.25) for _ in range(parts)]
    raw = [max(min_size, int(total * w / sum(weights))) for w in weights]
    diff = total - sum(raw)
    raw[-1] += diff
    return raw


def _add_noise(img: Image.Image, rng: random.Random, strength: int) -> None:
    pixels = img.load()
    width, height = img.size
    for _ in range(strength):
        x = rng.randrange(0, width)
        y = rng.randrange(0, height)
        shade = rng.randrange(80, 210)
        pixels[x, y] = (shade, shade, shade)


DOCUMENT_TITLES = [
    "Ведомость учета показателей",
    "Акт сверки табличных данных",
    "Отчет о выполнении работ",
    "Реестр документов",
    "Сводная таблица измерений",
]

ROW_LABELS = [
    "Выручка",
    "Расходы",
    "Материалы",
    "Оборудование",
    "Услуги",
    "Итого",
    "Остаток",
    "План",
]

COLUMN_LABELS = [
    "Показатель",
    "2022 г.",
    "2023 г.",
    "2024 г.",
    "Итого",
    "Примечание",
]


def _cell_text(row: int, col: int, rows: int, cols: int, rng: random.Random) -> str:
    if row == 0:
        return COLUMN_LABELS[col % len(COLUMN_LABELS)]
    if col == 0:
        return ROW_LABELS[(row - 1) % len(ROW_LABELS)]
    if col == cols - 1 and cols >= 5:
        return "норма" if row != rows - 1 else "проверено"
    return f"{rng.randint(10, 990):,}".replace(",", " ")


def generate_dataset(root: Path, samples: int = 30, seed: int = 42) -> list[DocumentAnnotation]:
    rng = random.Random(seed)
    images_dir = root / "data" / "synthetic" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    annotations: list[DocumentAnnotation] = []
    subsets = ["clean", "noisy", "low_contrast"]
    font = _font(22)
    title_font = _font(28)

    for index in range(samples):
        subset = subsets[index % len(subsets)]
        width, height = 1000, 1300
        img = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(img)

        rows = rng.randint(4, 7)
        cols = rng.randint(3, 6)
        table_w = rng.randint(620, 790)
        table_h = rng.randint(340, 560)
        x0 = rng.randint(90, width - table_w - 80)
        y0 = rng.randint(230, 420)

        col_widths = _partition(table_w, cols, rng, min_size=80)
        row_heights = _partition(table_h, rows, rng, min_size=46)
        x_lines = [x0]
        y_lines = [y0]
        for value in col_widths:
            x_lines.append(x_lines[-1] + value)
        for value in row_heights:
            y_lines.append(y_lines[-1] + value)

        line_color = (20, 20, 20)
        text_color = (35, 35, 35)
        line_width = 3
        if subset == "low_contrast":
            line_color = (105, 105, 105)
            text_color = (75, 75, 75)
            line_width = 2

        title = DOCUMENT_TITLES[index % len(DOCUMENT_TITLES)]
        draw.text((90, 90), f"{title} № {index + 1:03d}", fill=(30, 30, 30), font=title_font)
        draw.text((90, 145), "Синтетический русскоязычный документ для оценки прототипа", fill=(80, 80, 80), font=font)
        draw.text((90, 183), "Организация: учебный тестовый набор", fill=(95, 95, 95), font=font)

        for y in y_lines:
            draw.line((x_lines[0], y, x_lines[-1], y), fill=line_color, width=line_width)
        for x in x_lines:
            draw.line((x, y_lines[0], x, y_lines[-1]), fill=line_color, width=line_width)

        if subset == "low_contrast":
            if len(x_lines) > 3:
                broken_x = rng.choice(x_lines[1:-1])
                draw.line(
                    (broken_x, y_lines[0] + int(table_h * 0.18), broken_x, y_lines[-1] - int(table_h * 0.18)),
                    fill=(255, 255, 255),
                    width=8,
                )
            if len(y_lines) > 3 and index % 2 == 0:
                broken_y = rng.choice(y_lines[1:-1])
                draw.line(
                    (x_lines[0] + int(table_w * 0.22), broken_y, x_lines[-1] - int(table_w * 0.22), broken_y),
                    fill=(255, 255, 255),
                    width=8,
                )

        cells: list[CellAnnotation] = []
        for row in range(rows):
            for col in range(cols):
                x1, x2 = x_lines[col], x_lines[col + 1]
                y1, y2 = y_lines[row], y_lines[row + 1]
                text = _cell_text(row, col, rows, cols, rng)
                draw.text((x1 + 10, y1 + 10), text, fill=text_color, font=font)
                cells.append(CellAnnotation(row=row, col=col, bbox=[x1, y1, x2, y2], text=text))

        if subset == "noisy":
            _add_noise(img, rng, strength=4200)
            img = img.filter(ImageFilter.GaussianBlur(radius=0.35))
        elif subset == "low_contrast":
            _add_noise(img, rng, strength=1500)

        file_name = f"sample_{index + 1:03d}_{subset}.png"
        img.save(images_dir / file_name)
        annotations.append(
            DocumentAnnotation(
                image=file_name,
                subset=subset,
                table_bbox=[x_lines[0], y_lines[0], x_lines[-1], y_lines[-1]],
                rows=rows,
                cols=cols,
                cells=cells,
            )
        )

    annotations_path = root / "data" / "synthetic" / "annotations.json"
    annotations_path.write_text(
        json.dumps([asdict(item) for item in annotations], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return annotations
