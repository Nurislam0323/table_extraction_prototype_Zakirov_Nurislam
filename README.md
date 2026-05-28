# Прототип извлечения табличных данных из сканов

Рабочий прототип для этапов 5П-6П НИР по теме:

> Разработка программного модуля для автоматического извлечения табличных данных из растровых изображений сканированных документов с использованием методов компьютерного зрения и оптического распознавания символов (OCR).

## Назначение

Прототип реализует основной конвейер будущего программного модуля: обнаружение табличной сетки на растровом изображении, восстановление координат строк, столбцов и ячеек, OCR-распознавание текста внутри найденных ячеек и экспорт результата в JSON/CSV/XLSX. Текущая версия ориентирована на таблицы с видимыми границами; для OCR используется Tesseract через `pytesseract`.

## Что реализовано

1. Генерация русскоязычного синтетического набора документов.
2. Загрузка русскоязычных реальных таблиц из PulseBench-Tab.
3. Детектирование горизонтальных и вертикальных линий таблицы.
4. Восстановление координат табличной области, строк, столбцов и ячеек.
5. OCR-распознавание текста внутри ячеек через Tesseract OCR.
6. Экспорт извлеченных таблиц в JSON, CSV и XLSX.
7. Сохранение предсказаний в JSON и выгрузка координат ячеек.
8. Расчет метрик для синтетических данных: IoU, precision, recall, F1, точность OCR-текста при доступном OCR.
9. Расчет проверочных метрик для реальных данных: найденность таблицы, совпадение числа строк и столбцов.
10. Построение графиков и debug-визуализаций.

## Быстрый запуск

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Для OCR установлен Tesseract OCR 5.4.0. Прототип автоматически ищет `tesseract.exe` в `C:\Program Files\Tesseract-OCR` и использует локальную папку `tessdata` с языками `rus`, `eng`, `osd`. Python-пакет `pytesseract` установлен локально в `pydeps`, поэтому скрипты добавляют эту папку в `sys.path` автоматически. Если `tesseract.exe` не находится автоматически, путь можно указать явно:

```powershell
python .\scripts\run_experiment.py --ocr on --tesseract-cmd "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

Синтетический эксперимент на 100 русскоязычных документах:

```powershell
python .\scripts\run_experiment.py --samples 100 --seed 42 --ocr auto --export-xlsx
```

Сквозной запуск прототипа по пользовательским изображениям из папки `input`:

```powershell
python .\scripts\run_pipeline.py
```

Этот режим выполняет полный конвейер: распознает структуру таблицы, разбивает ее на ячейки, запускает OCR внутри ячеек и сохраняет результат в `output`. По каждому изображению создаются `*_result.json`, `*_table.csv`, `*_cells.csv`, `*_table.xlsx`, копия исходного изображения и debug-изображение с найденной сеткой. По умолчанию OCR включен строго; если Tesseract OCR или `pytesseract` не установлены, команда остановится с диагностикой. Для проверки остальных этапов без OCR можно временно использовать:

```powershell
python .\scripts\run_pipeline.py --ocr auto
```

Для фотографий документов с небольшим перспективным искажением используется резервный режим поиска сетки: он включается автоматически, если базовый детектор ровных сканов не нашел таблицу.

Скачивание русскоязычной части PulseBench-Tab:

```powershell
python .\scripts\download_pulsebench_ru.py
```

Запуск по полной реальной русскоязычной выборке:

```powershell
python .\scripts\run_real_inference.py --ocr auto --export-xlsx
```

Запуск по поддерживаемой подвыборке реальных таблиц с видимой сеткой:

```powershell
python .\scripts\run_real_inference.py --manifest .\data\real\pulsebench_ru\manifest_supported_grid.json --output .\outputs\real\pulsebench_ru_supported --ocr auto --export-xlsx
```

## Структура проекта

```text
data/
  synthetic/
    annotations.json
    images/
  real/
    pulsebench_ru/
      images/
      ground_truth_html/
      manifest.json
      manifest_supported_grid.json
input/
  README.md
outputs/
  debug/
  figures/
  metrics/
  predictions/
  tables/
  real/
    pulsebench_ru/
    pulsebench_ru_supported/
output/
  run_summary.json
  <image_name>/
scripts/
  download_pulsebench_ru.py
  run_pipeline.py
  run_experiment.py
  run_real_inference.py
src/table_extraction/
  synthetic.py
  detector.py
  pipeline.py
  ocr.py
  export.py
  metrics.py
  charts.py
```

## Основные выходные файлы

Синтетический эксперимент:

- `outputs/metrics/per_document_metrics.csv`;
- `outputs/metrics/summary_by_subset.csv`;
- `outputs/figures/metrics_by_subset.png`;
- `outputs/figures/f1_by_document.png`;
- `outputs/debug/*.png`.
- `outputs/tables/*_table.csv`;
- `outputs/tables/*_cells.csv`;
- `outputs/tables/*_table.xlsx` при запуске с `--export-xlsx`.

Реальная выборка:

- `outputs/real/pulsebench_ru/metrics/real_summary.csv`;
- `outputs/real/pulsebench_ru/metrics/real_document_metrics.csv`;
- `outputs/real/pulsebench_ru/metrics/real_run_info.json`;
- `outputs/real/pulsebench_ru/predictions/real_predictions.json`;
- `outputs/real/pulsebench_ru/tables/*`;
- `outputs/real/pulsebench_ru/figures/real_pulsebench_ru_debug_preview.jpg`.

Поддерживаемая подвыборка:

- `outputs/real/pulsebench_ru_supported/metrics/real_summary.csv`;
- `outputs/real/pulsebench_ru_supported/metrics/real_document_metrics.csv`;
- `outputs/real/pulsebench_ru_supported/metrics/real_run_info.json`;
- `outputs/real/pulsebench_ru_supported/tables/*`;
- `outputs/real/pulsebench_ru_supported/figures/real_pulsebench_ru_debug_preview.jpg`.

## Используемые данные

Синтетический набор создается локально и имитирует русскоязычные документы: ведомости, акты, отчеты, реестры и сводные таблицы.

Реальные таблицы загружаются из датасета PulseBench-Tab:

- источник: <https://huggingface.co/datasets/pulse-ai/PulseBench-Tab>;
- лицензия: CC BY-NC-ND 4.0;
- использованная часть: русскоязычные образцы с `sample_id`, начинающимся на `russian_`.

## Текущие результаты

На синтетическом наборе из 100 русскоязычных изображений прототип корректно восстановил структуру таблиц во всех трех подвыборках: `clean`, `noisy`, `low_contrast`. Итоговая структурная точность составила F1 = 1.000, средняя заполненность OCR-текста - 0.964, средняя точность OCR-текста - 0.638.

На полной реальной русскоязычной выборке PulseBench-Tab из 163 изображений прототип находит таблицу не во всех случаях: table_found_rate = 0.239, structure_accuracy = 0.086. Это ожидаемо: в датасете много безлинейных финансовых таблиц, таблиц с объединенными ячейками, фрагментов с графиками и сложной версткой.

На поддерживаемой подвыборке из 14 реальных таблиц с видимой сеткой прототип корректно восстановил число строк и столбцов во всех примерах: table_found_rate = 1.000, row_accuracy = 1.000, col_accuracy = 1.000, structure_accuracy = 1.000. Эта подвыборка показывает текущую рабочую область baseline-подхода.

OCR-слой реализован и включается параметром `--ocr auto` или `--ocr on`. В проверочном окружении Tesseract OCR доступен, используются языки `rus+eng`, а OCR-метрики сохраняются в CSV/JSON вместе со структурными метриками.

## Ограничения

- OCR требует установленного Tesseract OCR, пакета `pytesseract` и языковых данных `rus`/`eng`.
- Безлинейные таблицы и сложные финансовые отчеты требуют отдельного алгоритма.
- Объединенные ячейки распознаются только косвенно через геометрию сетки.
- Фотографии с небольшим перспективным искажением поддерживаются резервным режимом поиска сетки; сильные искажения требуют отдельной коррекции страницы.
- Текущая версия лучше всего подходит для таблиц с видимыми горизонтальными и вертикальными границами.

## План доработки

1. Реализовать отдельную ветку обработки безлинейных таблиц.
2. Добавить ручную разметку нескольких реальных сканов для оценки IoU ячеек.
3. Сравнить baseline с PP-Structure или CascadeTabNet.
4. Улучшить OCR-предобработку для сложных ячеек и многострочного текста.
5. Добавить обработку объединенных ячеек в экспортируемой XLSX-таблице.
