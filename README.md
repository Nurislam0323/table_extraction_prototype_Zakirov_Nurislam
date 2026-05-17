# Прототип извлечения табличной структуры из сканов

Рабочий прототип для этапа 5П НИР по теме:

> Разработка программного модуля для автоматического извлечения табличных данных из растровых изображений сканированных документов с использованием методов компьютерного зрения и оптического распознавания символов (OCR).

## Назначение

Прототип проверяет ключевую часть будущего программного модуля: обнаружение табличной сетки на растровом изображении и восстановление координат строк, столбцов и ячеек. Текущая версия ориентирована на таблицы с видимыми границами. OCR-слой выделен как следующий этап развития, чтобы не привязывать базовый запуск к установленному Tesseract OCR.

## Что реализовано

1. Генерация русскоязычного синтетического набора документов.
2. Загрузка русскоязычных реальных таблиц из PulseBench-Tab.
3. Детектирование горизонтальных и вертикальных линий таблицы.
4. Восстановление координат табличной области, строк, столбцов и ячеек.
5. Сохранение предсказаний в JSON и пример CSV-выгрузки.
6. Расчет метрик для синтетических данных: IoU, precision, recall, F1.
7. Расчет проверочных метрик для реальных данных: найденность таблицы, совпадение числа строк и столбцов.
8. Построение графиков и debug-визуализаций.

## Быстрый запуск

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Синтетический эксперимент на 100 русскоязычных документах:

```powershell
python .\scripts\run_experiment.py --samples 100 --seed 42
```

Скачивание русскоязычной части PulseBench-Tab:

```powershell
python .\scripts\download_pulsebench_ru.py
```

Запуск по полной реальной русскоязычной выборке:

```powershell
python .\scripts\run_real_inference.py
```

Запуск по поддерживаемой подвыборке реальных таблиц с видимой сеткой:

```powershell
python .\scripts\run_real_inference.py --manifest .\data\real\pulsebench_ru\manifest_supported_grid.json --output .\outputs\real\pulsebench_ru_supported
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
outputs/
  debug/
  figures/
  metrics/
  predictions/
  real/
    pulsebench_ru/
    pulsebench_ru_supported/
scripts/
  download_pulsebench_ru.py
  run_experiment.py
  run_real_inference.py
src/table_extraction/
  synthetic.py
  detector.py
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

Реальная выборка:

- `outputs/real/pulsebench_ru/metrics/real_summary.csv`;
- `outputs/real/pulsebench_ru/metrics/real_document_metrics.csv`;
- `outputs/real/pulsebench_ru/predictions/real_predictions.json`;
- `outputs/real/pulsebench_ru/figures/real_pulsebench_ru_debug_preview.jpg`.

Поддерживаемая подвыборка:

- `outputs/real/pulsebench_ru_supported/metrics/real_summary.csv`;
- `outputs/real/pulsebench_ru_supported/metrics/real_document_metrics.csv`;
- `outputs/real/pulsebench_ru_supported/figures/real_pulsebench_ru_debug_preview.jpg`.

## Используемые данные

Синтетический набор создается локально и имитирует русскоязычные документы: ведомости, акты, отчеты, реестры и сводные таблицы.

Реальные таблицы загружаются из датасета PulseBench-Tab:

- источник: <https://huggingface.co/datasets/pulse-ai/PulseBench-Tab>;
- лицензия: CC BY-NC-ND 4.0;
- использованная часть: русскоязычные образцы с `sample_id`, начинающимся на `russian_`.

## Текущие результаты

На синтетическом наборе из 100 русскоязычных изображений прототип корректно восстановил структуру таблиц во всех трех подвыборках: `clean`, `noisy`, `low_contrast`.

На полной реальной русскоязычной выборке PulseBench-Tab из 163 изображений прототип находит таблицу не во всех случаях. Это ожидаемо: в датасете много безлинейных финансовых таблиц, таблиц с объединенными ячейками, фрагментов с графиками и сложной версткой.

На поддерживаемой подвыборке из 14 реальных таблиц с видимой сеткой прототип корректно восстановил число строк и столбцов во всех примерах. Эта подвыборка показывает текущую рабочую область baseline-подхода.

## Ограничения

- OCR текста внутри ячеек пока не подключен.
- Безлинейные таблицы и сложные финансовые отчеты требуют отдельного алгоритма.
- Объединенные ячейки распознаются только косвенно через геометрию сетки.
- Перспективные искажения страницы не обрабатываются.
- Текущая версия лучше всего подходит для таблиц с видимыми горизонтальными и вертикальными границами.

## План доработки

1. Подключить OCR-модуль для распознавания текста внутри найденных ячеек.
2. Добавить экспорт результата в XLSX.
3. Реализовать отдельную ветку обработки безлинейных таблиц.
4. Добавить ручную разметку нескольких реальных сканов для оценки IoU ячеек.
5. Сравнить baseline с PP-Structure или CascadeTabNet.
