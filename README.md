# Предсказание цены авокадо нейронной сетью

Учебный проект по курсу «Искусственные нейронные сети». Модель решает задачу временного прогнозирования средней цены авокадо (`AveragePrice`) по истории цен, дате, региону, типу продукта и данным об объёмах продаж.

[![Открыть в Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YONKanzer/avocado-price-prediction/blob/main/avocado_price_prediction_colab.ipynb)

## Что сделано

- автоматическая загрузка исходного набора [Avocado Prices](https://www.kaggle.com/datasets/neuromusic/avocado-prices);
- очистка признаков и инженерия календарных характеристик;
- построение лагов цены и скользящих статистик исключительно по прошлым неделям;
- логарифмирование сильно скошенных признаков объёма;
- кодирование категорий `region` и `type` без утечки данных;
- временное разбиение: обучение — 2015–30.09.2017, валидация — 01.10.2017–31.12.2017, тест — 2018 год;
- полносвязная нейронная сеть на PyTorch с early stopping;
- сравнение с медианным прогнозом и переносом цены прошлой недели;
- расчёт MAE, RMSE и R², анализ остатков и сохранение предсказаний;
- сохранение весов модели и объекта предобработки для повторного использования.

## Структура

```text
.
├── avocado_price_prediction_colab.ipynb
├── artifacts/
│   ├── avocado_mlp_weights.pt
│   ├── preprocessor.joblib
│   ├── model_config.json
│   ├── metrics.json
│   ├── training_history.csv
│   ├── test_predictions.csv
│   └── *.png
├── reports/
│   └── report.md
├── train.py
└── requirements.txt
```

## Запуск

Рекомендуемый способ — открыть ноутбук по кнопке Colab выше и выбрать GPU T4. Локальный запуск:

```bash
python -m pip install -r requirements.txt
python train.py --epochs 300 --output-dir artifacts
```

Скрипт самостоятельно скачивает архив с Kaggle и фиксирует случайные seed. Все преобразования обучаются только на тренировочной части.

## Воспроизводимость

Используется seed `42`. Конкретные показатели качества, сведения о GPU и версия PyTorch сохраняются в `artifacts/metrics.json`. Итоговый отчёт после запуска находится в `reports/report.md`.
