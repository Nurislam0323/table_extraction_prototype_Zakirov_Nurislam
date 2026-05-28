# Промежуточные результаты экспериментов

В текущей версии прототип проверялся в трех режимах:

1. русскоязычный синтетический набор документов;
2. полная русскоязычная часть PulseBench-Tab;
3. поддерживаемая подвыборка реальных таблиц с видимой сеткой.

## 1. Синтетический русскоязычный набор

Команда запуска:

```powershell
python .\scripts\run_experiment.py --samples 100 --seed 42 --ocr on --ocr-doc-limit 12 --export-xlsx
```

| Подвыборка | Документы | IoU таблицы | Precision | Recall | F1 | Точность строк | Точность столбцов | Заполненность OCR | Точность OCR | Уверенность OCR | Среднее время, мс |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clean | 34 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.838 | 88.654 | 252.3 |
| low_contrast | 33 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.986 | 0.525 | 61.937 | 328.3 |
| noisy | 33 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.905 | 0.552 | 47.192 | 358.7 |
| overall | 100 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.964 | 0.638 | 65.928 | 312.5 |

OCR-слой проверен через Tesseract OCR с языками `rus+eng`. В синтетическом прогоне OCR запускался на первых 12 документах, что позволяет подтвердить заполнение ячеек текстом, расчет `ocr_text_accuracy` и выгрузку распознанной таблицы в CSV/XLSX.

Полные файлы:

- `outputs/metrics/summary_by_subset.csv`;
- `outputs/metrics/per_document_metrics.csv`;
- `outputs/figures/metrics_by_subset.png`;
- `outputs/figures/f1_by_document.png`.
- `outputs/tables/*_table.csv`;
- `outputs/tables/*_cells.csv`;
- `outputs/tables/*_table.xlsx`.

## 2. Полная реальная русскоязычная выборка PulseBench-Tab

Команды запуска:

```powershell
python .\scripts\download_pulsebench_ru.py
python .\scripts\run_real_inference.py --ocr on --ocr-doc-limit 4 --export-xlsx
```

| Документы | OCR-документы | Найдена таблица | Совпадение строк | Совпадение столбцов | Совпадение структуры | Средняя ошибка строк | Средняя ошибка столбцов | Заполненность OCR | Уверенность OCR | Среднее время, мс |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 163 | 4 | 0.239 | 0.086 | 0.160 | 0.086 | 10.40 | 4.69 | 0.957 | 80.632 | 190.9 |

Интерпретация: полный набор является стресс-тестом. В нем много таблиц без видимой сетки, таблиц с объединенными ячейками, сложной финансовой версткой и графическими элементами. Текущий baseline основан на поиске линий, поэтому на таких документах ожидаемо показывает ограниченное качество. Этот результат полезен, потому что фиксирует реальную границу применимости текущей версии.

Полные файлы:

- `outputs/real/pulsebench_ru/metrics/real_summary.csv`;
- `outputs/real/pulsebench_ru/metrics/real_document_metrics.csv`;
- `outputs/real/pulsebench_ru/metrics/real_run_info.json`;
- `outputs/real/pulsebench_ru/tables/*`;
- `outputs/real/pulsebench_ru/figures/real_pulsebench_ru_debug_preview.jpg`.

## 3. Поддерживаемая подвыборка реальных таблиц с видимой сеткой

Команда запуска:

```powershell
python .\scripts\run_real_inference.py --manifest .\data\real\pulsebench_ru\manifest_supported_grid.json --output .\outputs\real\pulsebench_ru_supported --ocr on --ocr-doc-limit 4 --export-xlsx
```

| Документы | OCR-документы | Найдена таблица | Совпадение строк | Совпадение столбцов | Совпадение структуры | Средняя ошибка строк | Средняя ошибка столбцов | Заполненность OCR | Уверенность OCR | Среднее время, мс |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 14 | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 0.00 | 0.00 | 0.947 | 70.501 | 241.8 |

Эта подвыборка показывает текущую рабочую область прототипа: русскоязычные табличные фрагменты с выраженными горизонтальными и вертикальными линиями. На таких документах алгоритм корректно восстанавливает число строк и столбцов и формирует debug-визуализацию найденной сетки.

Полные файлы:

- `data/real/pulsebench_ru/manifest_supported_grid.json`;
- `outputs/real/pulsebench_ru_supported/metrics/real_summary.csv`;
- `outputs/real/pulsebench_ru_supported/metrics/real_document_metrics.csv`;
- `outputs/real/pulsebench_ru_supported/metrics/real_run_info.json`;
- `outputs/real/pulsebench_ru_supported/tables/*`;
- `outputs/real/pulsebench_ru_supported/figures/real_pulsebench_ru_debug_preview.jpg`.

## Вывод

Промежуточные результаты подтверждают работоспособность baseline-подхода для таблиц с видимыми границами. На синтетических русскоязычных документах и на поддерживаемой реальной подвыборке структура таблиц восстанавливается корректно. Прототип дополнен OCR-слоем, JSON/CSV/XLSX-экспортом и сквозным режимом обработки папки `input`. Полный реальный benchmark показывает, что для перехода к более универсальному решению необходимо добавить отдельную обработку безлинейных таблиц и объединенных ячеек.
