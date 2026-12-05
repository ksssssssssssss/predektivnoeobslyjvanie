# predektivnoeobslyjvanie
itogovayia atestacia
Результат

Random Forest при пороге 0,31827. Отложенная выборка — 1 995 наблюдений, включая 66 отказов.

| Показатель | Значение |
|---|---:|
| Recall | 89,39 % (59 / 66) |
| FPR | 0,57 % (11 / 1 929) |
| Precision | 84,29 % |
| Average Precision | 0,936 |
| ROC-AUC | 0,987 |
| p95 вызова модели, исходный эксперимент | 10,8 мс |

Все семь пропущенных отказов связаны с износом инструмента. 95%-й интервал Уилсона для Recall — 79,7–94,8 %. Сохранённый p95 относится к 300 вызовам `predict_proba` для одного объекта.

Материалы и структура

```text
pm/
├── README.md
├── requirements.txt
├── .gitignore
├── .env.example
├── data/
│   ├── raw/
│   ├── processed/
│   └── samples/
├── sql/
│   ├── schema.sql
│   ├── layers.sql
│   └── queries.sql
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_baseline_model.ipynb
│   ├── 03_model_experiments.ipynb
│   └── 04_final_model.ipynb
├── src/
│   ├── data/
│   ├── models/
│   │   └── artifacts/
│   ├── utils/
│   └── etl_pipeline.py
├── api/
├── streaming/
├── tests/
├── deployment/
│   ├── Dockerfile
│   └── docker-compose.yml
└── docs/
    ├── architecture.png
    ├── report.pdf
    └── presentation.pptx
```

Служебные настройки CI и контекста сборки находятся в `.github/` и `.dockerignore`.

- [Отчёт](docs/report.pdf), [актуальные слайды PowerPoint с заметками докладчика](docs/presentation.pptx).
- [Схема архитектуры](docs/architecture.png), [сравнение моделей](data/processed/results.json), [статистики EDA](data/processed/eda.json).
- `sql/` и `src/etl_pipeline.py` — слои PostgreSQL, отклонённые записи, SQL backfill.
- `src/data/` — материализация признаков в Redis и веб-импорт справочника датчиков UCI.
- `src/models/train.py` — стратифицированное разделение, обучение и сравнение моделей, рабочие пороги.
- `src/models/artifacts/` — сохранённая модель и JSON с набором признаков и порогом.
- [Пример исходных данных](data/samples/predictive_maintenance_sample.csv) — шесть строк AI4I для знакомства с форматом. Для обучения используется полный CSV из `data/raw/`.
- `api/`, `streaming/` — FastAPI и Kafka replay.
- `tests/`, `deployment/`, `.github/workflows/` — тесты, сквозной сценарий и конфигурация CI.

Запуск стенда

Требуется Docker Engine и Docker Compose. Compose использует `.env.example` с адресами внутренних сервисов. Загрузчик ждёт готовности PostgreSQL и Redis. Producer и consumer запускаются после завершения загрузчика и проверки готовности Kafka. HTTP-порт доступен локально.

```bash
docker compose -f deployment/docker-compose.yml config -q
docker compose -f deployment/docker-compose.yml up --build -d
docker compose -f deployment/docker-compose.yml ps -a
docker compose -f deployment/docker-compose.yml run --rm --no-deps api python deployment/smoke.py
docker compose -f deployment/docker-compose.yml run --rm --no-deps api python -m pytest -q --cov=src --cov=api --cov=streaming --cov-fail-under=61
```

Сквозной сценарий проверяет ответы API, пять контрольных счётчиков PostgreSQL, чтение признаков из Redis и наличие сохранённых результатов Kafka replay. Он также отдельно измеряет p95 100 HTTP-запросов. Consumer подтверждает конкретное смещение Kafka после транзакции PostgreSQL. При повторной доставке выполняется UPSERT по UDI. Для демонстрации UDI обозначает запись CSV.

Пример запроса к `POST http://localhost:8000/predict` с заголовком `Content-Type: application/json`:

```json
{"type":"L","air_temp_k":298,"process_temp_k":308,"rot_speed_rpm":1300,"torque_nm":68,"tool_wear_min":230}
```

`GET /health` показывает загруженную модель и порог. `POST /predict/batch` принимает массив из 1–1000 объектов той же формы. OpenAPI доступен на `http://localhost:8000/docs`.

Справочник датчиков

На запущенном стенде:

```bash
docker compose -f deployment/docker-compose.yml run --rm --no-deps api python -m src.data.sensor_catalog
docker compose -f deployment/docker-compose.yml exec postgres psql -U postgres -d pm -c "SELECT * FROM enriched.sensor_readings_with_units WHERE udi = 1"
```

Скрипт извлекает единицы и типы пяти показаний с официальной страницы UCI и записывает их в PostgreSQL. Параметр `--html` принимает сохранённую официальную страницу при отсутствии доступа к сети. SQL-представление объединяет значения измерений с метаданными. Каталог дополняет описание показаний и не участвует в обучении.

Повторное обучение и проверка сохранённых результатов

Для локального запуска используется Python 3.13 с версиями из `requirements.txt`. Укажите адреса доступных PostgreSQL и Redis в `PG_DSN` и `REDIS_URL`. Для новой базы выполните `python -m src.etl_pipeline`, затем `python -m src.data.feature_store`.

```bash
python -m pip install -r requirements.txt
python deployment/verify_artifacts.py
python -m unittest tests.test_sensor_catalog -v
python -m src.models.train
python -m src.utils.plots
```

Обучение перезаписывает `src/models/artifacts/model.joblib`, `src/models/artifacts/meta.json` и результаты в `data/processed/`. Отчёт и презентация фиксируют результаты исходного запуска. В актуальном коде повторная CV для H1–H2 выполняется на обучающей части. Числа H1–H2 в отчёте относятся к ранее выполненной разведочной оценке по всему набору.

Источник данных — [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C), UCI Machine Learning Repository, CC BY 4.0. Автор использовал версию CSV с одним полем типа отказа.
