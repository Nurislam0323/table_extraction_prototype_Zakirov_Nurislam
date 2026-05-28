from __future__ import annotations

import os
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter, ImageOps


WINDOWS_TESSERACT_PATHS = [
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
]


@dataclass
class OcrStatus:
    requested: bool
    available: bool
    engine: str
    language: str
    tesseract_cmd: str | None
    tessdata_dir: str | None
    message: str


@dataclass
class OcrResult:
    text: str
    confidence: float | None
    engine: str
    error: str | None = None


def find_tesseract_cmd(explicit: str | Path | None = None) -> str | None:
    if explicit:
        path = Path(explicit)
        return str(path) if path.exists() else None

    env_path = os.environ.get("TESSERACT_CMD")
    if env_path and Path(env_path).exists():
        return env_path

    path_from_shell = shutil.which("tesseract")
    if path_from_shell:
        return path_from_shell

    for candidate in WINDOWS_TESSERACT_PATHS:
        if candidate.exists():
            return str(candidate)
    return None


def find_tessdata_dir(tesseract_cmd: str | Path | None = None) -> str | None:
    env_path = os.environ.get("TESSDATA_PREFIX")
    if env_path:
        path = Path(env_path)
        if path.name.lower() != "tessdata" and (path / "tessdata").exists():
            path = path / "tessdata"
        if path.exists():
            return str(path)

    project_root = Path(__file__).resolve().parents[2]
    for candidate in [
        project_root / "tessdata",
        project_root / "tools" / "tessdata",
        project_root / "tools" / "Tesseract-OCR" / "tessdata",
    ]:
        if candidate.exists():
            return str(candidate)

    if tesseract_cmd:
        candidate = Path(tesseract_cmd).parent / "tessdata"
        if candidate.exists():
            return str(candidate)

    for path in WINDOWS_TESSERACT_PATHS:
        candidate = path.parent / "tessdata"
        if candidate.exists():
            return str(candidate)
    return None


def _missing_language_data(language: str, tessdata_dir: str | None) -> list[str]:
    if not tessdata_dir:
        return []
    path = Path(tessdata_dir)
    missing = []
    for item in language.split("+"):
        name = item.strip()
        if name and not (path / f"{name}.traineddata").exists():
            missing.append(name)
    return missing


def get_ocr_status(mode: str = "auto", language: str = "rus+eng", tesseract_cmd: str | Path | None = None) -> OcrStatus:
    if mode not in {"auto", "on", "off"}:
        raise ValueError("OCR mode must be one of: auto, on, off")
    if mode == "off":
        return OcrStatus(False, False, "tesseract", language, None, None, "OCR отключен параметром --ocr off.")

    try:
        import pytesseract  # noqa: F401
    except ImportError:
        return OcrStatus(
            requested=True,
            available=False,
            engine="tesseract",
            language=language,
            tesseract_cmd=None,
            tessdata_dir=None,
            message="Python-пакет pytesseract не установлен. Установите зависимости из requirements.txt.",
        )

    resolved_cmd = find_tesseract_cmd(tesseract_cmd)
    tessdata_dir = find_tessdata_dir(resolved_cmd)
    if not resolved_cmd:
        return OcrStatus(
            requested=True,
            available=False,
            engine="tesseract",
            language=language,
            tesseract_cmd=None,
            tessdata_dir=tessdata_dir,
            message="Исполняемый файл Tesseract OCR не найден. Укажите путь через --tesseract-cmd или TESSERACT_CMD.",
        )

    missing_languages = _missing_language_data(language, tessdata_dir)
    if missing_languages:
        return OcrStatus(
            requested=True,
            available=False,
            engine="tesseract",
            language=language,
            tesseract_cmd=resolved_cmd,
            tessdata_dir=tessdata_dir,
            message=f"Не найдены языковые данные Tesseract: {', '.join(missing_languages)}.",
        )

    return OcrStatus(
        requested=True,
        available=True,
        engine="tesseract",
        language=language,
        tesseract_cmd=resolved_cmd,
        tessdata_dir=tessdata_dir,
        message="OCR доступен.",
    )


def _clean_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def crop_cell_inner(image: Image.Image, bbox: list[int], padding: int = 7) -> Image.Image:
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    if width < 45:
        pad_x = 1
    else:
        pad_x = min(max(2, padding), max(2, width // 12))

    if height < 16:
        pad_y = 0
    elif height < 26:
        pad_y = 1
    else:
        pad_y = min(max(2, padding), max(2, height // 10))

    left = min(max(0, x1 + pad_x), image.width - 1)
    top = min(max(0, y1 + pad_y), image.height - 1)
    right = max(left + 1, min(image.width, x2 - pad_x))
    bottom = max(top + 1, min(image.height, y2 - pad_y))
    return image.crop((left, top, right, bottom))


def _point_distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return ((first[0] - second[0]) ** 2 + (first[1] - second[1]) ** 2) ** 0.5


def _perspective_coefficients(
    source_quad: list[tuple[float, float]],
    width: int,
    height: int,
) -> list[float]:
    # PIL expects coefficients that map output rectangle coordinates back to source image coordinates.
    target_quad = [(0.0, 0.0), (float(width), 0.0), (float(width), float(height)), (0.0, float(height))]
    matrix: list[list[float]] = []
    vector: list[float] = []
    for (x, y), (source_x, source_y) in zip(target_quad, source_quad):
        matrix.append([x, y, 1.0, 0.0, 0.0, 0.0, -source_x * x, -source_x * y])
        matrix.append([0.0, 0.0, 0.0, x, y, 1.0, -source_y * x, -source_y * y])
        vector.extend([source_x, source_y])
    return np.linalg.solve(np.asarray(matrix), np.asarray(vector)).tolist()


def crop_cell_for_ocr(image: Image.Image, cell: dict[str, Any], padding: int = 7) -> Image.Image:
    quad = cell.get("quad")
    if isinstance(quad, list) and len(quad) == 4:
        try:
            points = [(float(point[0]), float(point[1])) for point in quad]
            width = int(round(max(_point_distance(points[0], points[1]), _point_distance(points[3], points[2]))))
            height = int(round(max(_point_distance(points[0], points[3]), _point_distance(points[1], points[2]))))
            if width > 1 and height > 1:
                rectified = image.transform(
                    (width, height),
                    Image.Transform.PERSPECTIVE,
                    _perspective_coefficients(points, width, height),
                    Image.Resampling.BICUBIC,
                )
                return crop_cell_inner(rectified, [0, 0, width, height], padding=padding)
        except (TypeError, ValueError, np.linalg.LinAlgError):
            pass

    return crop_cell_inner(image, cell["bbox"], padding=padding)


def preprocess_cell_for_ocr(crop: Image.Image, scale: int = 3, *, binary: bool = False) -> Image.Image:
    gray = ImageOps.grayscale(crop)
    gray = ImageOps.autocontrast(gray)
    if gray.height < 18:
        scale = max(scale, 9)
    elif gray.height < 28:
        scale = max(scale, 7)

    if scale > 1:
        gray = gray.resize((gray.width * scale, gray.height * scale), Image.Resampling.LANCZOS)
    gray = gray.filter(ImageFilter.SHARPEN)

    if not binary:
        return ImageOps.expand(gray, border=max(14, scale * 2), fill=255)

    arr = np.asarray(gray)
    threshold = int(min(220, max(135, arr.mean() - 0.25 * arr.std())))
    binary = gray.point(lambda value: 0 if value < threshold else 255, mode="1").convert("L")
    return ImageOps.expand(binary, border=max(14, scale * 2), fill=255)


def _ocr_score(result: OcrResult) -> float:
    if result.error:
        return -1_000_000.0
    text = result.text.strip()
    if not text:
        return -1.0

    compact = [char for char in text if not char.isspace()]
    allowed_chars = set('.,:;/-+()%№"\'')
    useful = sum(char.isalnum() or char in allowed_chars for char in compact)
    useful_ratio = useful / len(compact) if compact else 0.0
    noise = sum(text.count(char) for char in "_—|~^`{}[]<>")
    confidence = result.confidence if result.confidence is not None else 0.0
    return confidence + useful_ratio * 20.0 - noise * 3.0 - max(0, len(text) - 90) * 0.15


def _count_digits(text: str) -> int:
    return sum(char.isdigit() for char in text)


def _normalize_numeric_text(text: str, col: int) -> str:
    text = text.replace(" ", "").replace(".", ",")
    text = re.sub(r"[^0-9,\-]", "", text)
    if col in {0, 1}:
        return re.sub(r"\D", "", text)
    if text.count("-") > 1:
        text = text.replace("-", "")
    if "-" in text and not text.startswith("-"):
        text = text.replace("-", "")
    if text.count(",") > 1:
        first = text.find(",")
        text = text[: first + 1] + text[first + 1 :].replace(",", "")
    return text


def _numeric_whitelist(cell: dict[str, Any]) -> str | None:
    row = int(cell.get("row", -1))
    col = int(cell.get("col", -1))
    if row < 2:
        return None
    if col in {0, 1}:
        return "0123456789"
    if col in {4, 5, 6}:
        return "0123456789,.-"
    return None


def _is_blank_crop(crop: Image.Image) -> bool:
    gray = ImageOps.grayscale(crop)
    arr = np.asarray(gray)
    if arr.size == 0:
        return True
    dark_ratio = float((arr < 210).mean())
    return dark_ratio < 0.003 and float(arr.std()) < 8.0


def _prefer_numeric_result(general: OcrResult, numeric: OcrResult, col: int) -> OcrResult:
    normalized_general = _normalize_numeric_text(general.text, col)
    normalized_numeric = _normalize_numeric_text(numeric.text, col)
    general_digits = _count_digits(normalized_general)
    numeric_digits = _count_digits(normalized_numeric)

    if numeric_digits == 0 and general_digits == 0:
        return general
    if numeric_digits >= general_digits + 2 or general_digits == 0:
        numeric.text = normalized_numeric
        return numeric
    general.text = normalized_general
    return general


def recognize_cell(
    crop: Image.Image,
    *,
    status: OcrStatus,
    psm: int = 6,
    scale: int = 3,
    binary: bool = False,
    language: str | None = None,
    char_whitelist: str | None = None,
) -> OcrResult:
    if not status.available:
        return OcrResult(text="", confidence=None, engine=status.engine, error=status.message)

    import pytesseract

    if status.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = status.tesseract_cmd
    if status.tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = status.tessdata_dir

    prepared = preprocess_cell_for_ocr(crop, scale=scale, binary=binary)
    config_parts = [f"--oem 3 --psm {psm}", "-c preserve_interword_spaces=1"]
    if char_whitelist:
        config_parts.append(f"-c tessedit_char_whitelist={char_whitelist}")
    config = " ".join(config_parts)
    try:
        data = pytesseract.image_to_data(
            prepared,
            lang=language or status.language,
            config=config,
            output_type=pytesseract.Output.DICT,
            timeout=8,
        )
    except Exception as exc:  # TesseractError may also report missing language packs.
        return OcrResult(text="", confidence=None, engine=status.engine, error=str(exc))

    pieces: list[str] = []
    confidences: list[float] = []
    for text, conf in zip(data.get("text", []), data.get("conf", [])):
        cleaned = _clean_text(str(text))
        if not cleaned:
            continue
        try:
            confidence = float(conf)
        except (TypeError, ValueError):
            confidence = -1
        if confidence >= 0:
            confidences.append(confidence)
        pieces.append(cleaned)

    mean_confidence = sum(confidences) / len(confidences) if confidences else None
    return OcrResult(text=_clean_text(" ".join(pieces)), confidence=mean_confidence, engine=status.engine)


def recognize_cell_best(
    crop: Image.Image,
    *,
    status: OcrStatus,
    psm_order: list[int],
    scale: int,
    language: str | None = None,
    char_whitelist: str | None = None,
) -> OcrResult:
    if _is_blank_crop(crop):
        return OcrResult(text="", confidence=None, engine=status.engine)

    best_result = OcrResult(text="", confidence=None, engine=status.engine)
    best_score = _ocr_score(best_result)

    primary_psms = psm_order[:2] if not char_whitelist else psm_order[:1]
    for current_psm in primary_psms:
        result = recognize_cell(
            crop,
            status=status,
            psm=current_psm,
            scale=scale,
            binary=False,
            language=language,
            char_whitelist=char_whitelist,
        )
        score = _ocr_score(result)
        if score > best_score:
            best_result = result
            best_score = score

    if best_result.text:
        return best_result

    for current_psm in primary_psms[:1]:
        result = recognize_cell(
            crop,
            status=status,
            psm=current_psm,
            scale=scale,
            binary=True,
            language=language,
            char_whitelist=char_whitelist,
        )
        score = _ocr_score(result)
        if score > best_score:
            best_result = result
            best_score = score
    return best_result


def add_ocr_to_prediction(
    image_path: Path,
    prediction: dict[str, Any],
    *,
    status: OcrStatus,
    psm: int = 6,
    padding: int = 7,
    scale: int = 5,
) -> dict[str, Any]:
    prediction["ocr_status"] = asdict(status)
    if not prediction.get("cells"):
        return prediction

    image = Image.open(image_path).convert("RGB")
    psm_order = [psm, 7]
    psm_order = list(dict.fromkeys(psm_order))
    for cell in prediction["cells"]:
        crop = crop_cell_for_ocr(image, cell, padding=padding)
        result = recognize_cell_best(crop, status=status, psm_order=psm_order, scale=scale)
        whitelist = _numeric_whitelist(cell)
        if whitelist:
            numeric_result = recognize_cell_best(
                crop,
                status=status,
                psm_order=[7],
                scale=max(scale, 7),
                language="eng",
                char_whitelist=whitelist,
            )
            result = _prefer_numeric_result(result, numeric_result, int(cell.get("col", -1)))
        cell["text"] = result.text
        cell["ocr_confidence"] = result.confidence
        cell["ocr_engine"] = result.engine
        if result.error:
            cell["ocr_error"] = result.error
    return prediction


def ocr_summary(prediction: dict[str, Any]) -> dict[str, float | int | None]:
    cells = prediction.get("cells") or []
    text_cells = [cell for cell in cells if str(cell.get("text", "")).strip()]
    confidences = [
        float(cell["ocr_confidence"])
        for cell in cells
        if cell.get("ocr_confidence") is not None
    ]
    return {
        "ocr_cells": len(cells),
        "ocr_cells_with_text": len(text_cells),
        "ocr_text_fill_rate": len(text_cells) / len(cells) if cells else None,
        "ocr_mean_confidence": sum(confidences) / len(confidences) if confidences else None,
    }
