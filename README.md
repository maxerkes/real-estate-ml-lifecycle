# Прогнозирование стоимости жилой недвижимости в Мадриде

Итоговый проект по дисциплине «Жизненный цикл ML и LLM моделей». Вариант В — классический ML. Версия сервиса: 1.1.0.

## Задача

Сервис оценивает цену объявления о продаже жилой недвижимости по 36 характеристикам объекта и его расположения. Целевой пользователь — аналитик рынка недвижимости или разработчик системы предварительной оценки. Прогноз выражен в евро и относится к рынку Мадрида 2018 года, а не к текущим ценам или фактическим сделкам.

## Архитектура

```mermaid
flowchart TD
    D[idealista18: Madrid Sale] --> P[Prepare]
    subgraph A[Airflow / ML pipeline]
      P --> T[Train] --> R[Register] --> E[Evaluate] --> V{Quality Gate}
      V -->|Passed| U[Publish]
      V -->|Failed| F[Release blocked]
    end
    T --> M[MLflow Tracking]
    E --> M
    R --> G[MLflow Registry]
    U --> G
    G --> S[FastAPI in Docker]
    C[API client] --> S
    S --> L[Structured logs and monitoring]
    P --> H[Offline PSI monitoring]
    L --> B[Manual rollback]
    B --> G
    B -->|Restart| S
    CI[GitHub Actions] --> Q[Pytest]
    Q --> I[Docker build]
```

## Данные

Источник: idealista18, поднабор `Madrid_Sale`. Описание датасета: https://journals.sagepub.com/doi/10.1177/23998083241242844. Данные распространяются по условиям ODbL; цены и координаты подвергнуты маскированию. Исходные данные и веса моделей не включены в Git.

После удаления одной географической аномалии осталось 94 814 из 94 815 записей. Разделение по ASSETID с seed 42 предотвращает попадание одного объекта в разные выборки.

| Выборка | Строки | Уникальные объекты |
|---|---:|---:|
| Train | 66 254 | 53 062 |
| Validation | 14 253 | 11 370 |
| Test | 14 307 | 11 371 |

Целевая переменная — PRICE. UNITPRICE исключён как источник утечки; ASSETID используется только для группировки. Также исключены PERIOD, geometry и CONSTRUCTIONYEAR. Пропуски и категориальные признаки обрабатываются внутри sklearn Pipeline. Версии данных и хеши — `artifacts/data_manifest.json`, состав признаков — `artifacts/data_report.json`.

## Результаты

Выбор модели по MAE на validation:

| Модель | MAE, EUR | RMSE, EUR | MAPE, % | R² |
|---|---:|---:|---:|---:|
| Random Forest Log | 49 687 | 114 877 | 13.19 | 0.928 |
| Random Forest | 50 223 | 111 950 | 13.79 | 0.931 |
| CatBoost Log | 55 673 | 121 747 | 14.38 | 0.919 |
| CatBoost | 56 769 | 118 266 | 15.81 | 0.924 |
| Ridge | 101 471 | 179 928 | 33.41 | 0.823 |
| Dummy median | 235 067 | 447 993 | 63.11 | -0.097 |

Приведены результаты первоначального validation-эксперимента; актуальные результаты повторного обучения находятся в `artifacts/model_comparison.csv`.

Финальное сравнение на test (14 307 записей):

| Модель | MAE, EUR | RMSE, EUR | MAPE, % | R² |
|---|---:|---:|---:|---:|
| Dummy median | 237 604.81 | 450 249.32 | 62.48 | -0.1020 |
| Random Forest Log, v5 | 48 955.83 | 105 547.94 | 12.86 | 0.9394 |

Снижение MAE — 79.40%. Параметры Random Forest: 100 деревьев, max_depth=20, min_samples_leaf=2, seed=42; целевая переменная преобразуется через log1p/expm1. Quality Gate: MAE ≤ 60 000 EUR, RMSE ≤ 140 000 EUR, MAPE ≤ 18%, R² ≥ 0.90, отсутствие некорректных прогнозов. Пороги выбраны по validation до финальной оценки.

## Структура репозитория

```text
app/                    FastAPI, схемы, модель, middleware
src/data/               подготовка данных
src/features/           preprocessing
src/models/             обучение, Registry, публикация, rollback
src/evaluation/         метрики, оценка и Quality Gate
pipeline/               последовательный запуск этапов
dags/                   Airflow DAG
airflow/                Dockerfile и зависимости Airflow
scripts/                конвертация данных, eval, мониторинг
notebooks/              EDA и эксперименты
eval/                   компактный набор проверочных случаев
tests/                  автотесты и smoke-test
artifacts/              отчёты и метаданные
.github/workflows/      CI
Dockerfile              образ API
docker-compose.airflow.yml
project_passport.md     паспорт проекта
```

## Установка

Проверенное окружение: Windows, Python 3.14.5, Docker 29.2.1, Docker Compose 5.0.2. GPU и платные API не нужны. Для конвертации исходного RDA необходим R. При ограниченной памяти Airflow и API можно запускать последовательно; эксперимент проводился с доступными Docker примерно 15 GiB RAM.

Команды ниже предназначены для PowerShell из корня репозитория.

```powershell
git clone https://github.com/maxerkes/real-estate-ml-lifecycle.git
cd real-estate-ml-lifecycle
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-api.txt -r requirements-dev.txt
Copy-Item .env.example .env
```

Заполните локальные значения AIRFLOW_POSTGRES_PASSWORD и AIRFLOW_JWT_SECRET в `.env`. Секреты не коммитить. Для JWT можно сгенерировать значение командой `python -c "import secrets; print(secrets.token_hex(32))"`.

### Получение данных

Получите исходный архив idealista18 по ссылкам на данные в статье и разместите `Madrid_Sale.rda` по пути `data/raw/idealista18-source/data/Madrid_Sale.rda`. Точный URL исходного архива необходимо уточнить по использованному источнику перед сдачей.

```powershell
Rscript scripts/convert_data.R
Get-FileHash data/raw/madrid_sale.csv -Algorithm SHA256
python -m src.data.prepare
```

Сравните хеши с manifest. Parquet-хеши могут различаться между версиями библиотек и платформами даже при одинаковом содержимом.

## MLflow и pipeline

В отдельном терминале с активным окружением:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 0.0.0.0 --port 5000 --workers 1 --allowed-hosts "localhost:5000,127.0.0.1:5000,host.docker.internal:5000"
```

UI: http://127.0.0.1:5000. Сервер предназначен только для доверенной локальной сети; ограничьте входящие подключения брандмауэром.

В другом терминале:

```powershell
python -m pipeline.run
```

Этапы: prepare → train → register → evaluate → validate → publish. При ошибке выполнение прекращается. MLflow experiment: `madrid-real-estate`; Registry: `madrid-price-predictor`. Исторический выпуск v5 связан с run `9ba5d68d0df54b1ebe709283226e5103`. При чистом запуске номера версий и run ID будут другими.

Для отдельной оценки зарегистрированного кандидата:

```powershell
python -m src.evaluation.evaluate
python -m src.evaluation.validate
```

Отчёты: `artifacts/test_metrics.json`, `artifacts/quality_gate.json`. Не запускайте несколько pipeline параллельно: они используют общие алиасы и пути отчётов. Повторное обучение создаёт новые runs; текущие отчёты могут перезаписываться.

## Airflow

При работающем MLflow:

```powershell
docker build -f airflow/Dockerfile -t madrid-airflow:local .
docker compose -f docker-compose.airflow.yml up -d
```

Откройте http://127.0.0.1:8080, войдите как admin (пароль — в логах API server или сгенерированном файле SimpleAuthManager). DAG `madrid_ml_pipeline` запускается вручную. Обычный запуск: `strict_quality_gate=false`. Для демонстрации блокировки установите `strict_quality_gate=true`: порог MAE станет 1000 EUR, validate завершится ошибкой, publish не выполнится. После демонстрации верните обычный режим. При сетевом сбое MLflow восстановите сервер и повторите неуспешный этап и downstream tasks.

```powershell
docker compose -f docker-compose.airflow.yml down
```

Не используйте `down -v`, если необходимо сохранить историю Airflow.

## API и Docker

После успешной публикации модели:

```powershell
docker build -t madrid-price-api:1.1.0 .
docker run -d --name madrid-price-api -p 127.0.0.1:8000:8000 -e MLFLOW_TRACKING_URI=http://host.docker.internal:5000 madrid-price-api:1.1.0
docker ps --filter "name=madrid-price-api"
```

Дождитесь `healthy`. Swagger: http://127.0.0.1:8000/docs.

| Метод | Маршрут | Назначение |
|---|---|---|
| GET | /health | Проверка готовности |
| GET | /version | Версии модели и сервиса |
| POST | /predict | Прогноз цены в EUR |

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/version
$case = Get-Content eval/madrid_eval_v1.jsonl -TotalCount 1 | ConvertFrom-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType 'application/json' -Body ($case.input | ConvertTo-Json -Depth 10)
```

Ответ содержит prediction, currency, model_version, request_id. Некорректные входы возвращают HTTP 422. Модель загружается по champion при старте и остаётся закреплённой за конкретной версией до перезапуска.

## Тестирование и CI

```powershell
python -m pytest --cov=app --cov=src.evaluation --cov=src.models.rollback --cov=scripts.check_drift --cov-report=term-missing
python -m tests.smoke_test
python -m scripts.run_eval
```

Последние две команды требуют работающего API. Компактный eval `madrid-eval-v1` содержит 12 случаев: 4 обычных, 2 пограничных, 2 проблемных и 4 невалидных. Проверяет HTTP-статус и положительность прогноза; качество регрессии измеряется отдельно на полном test. SHA256: `4775AD1BD9C4B1CDB0DD38FAB9FD89D3BA2A1A02128F7E0D419C5B9C1750C1E3`.

GitHub Actions запускается при push/PR в main и вручную. Jobs: automated tests → Docker build. CI #4, commit `4b67cc2`, завершился успешно за 2m 1s. CI не загружает реальную модель из локального Registry; это проверяется локальным smoke-test.

## Мониторинг

```powershell
python -m scripts.benchmark_api --requests 200 --concurrency 1
python -m scripts.benchmark_api --requests 200 --concurrency 5
python -m scripts.benchmark_api --requests 200 --concurrency 10
docker stats --no-stream madrid-price-api
docker logs madrid-price-api 2>&1 | Out-File -Encoding utf8 artifacts/monitoring/api_logs.txt
python -m scripts.analyze_logs
python -m scripts.check_monitoring
python -m scripts.check_drift
```

| Concurrency | RPS | P95, ms | P99, ms | Ошибки |
|---:|---:|---:|---:|---:|
| 1 | 21.82 | 59.59 | 66.68 | 0% |
| 5 | 26.62 | 213.26 | 218.22 | 0% |
| 10 | 25.67 | 481.24 | 528.50 | 0% |

Структурированные логи содержат request_id, timestamp, method, path, status_code, latency_ms, model_version. Пороги warning/critical: P95 500/1000 ms, P99 750/1500 ms, 5xx 1/5%, 4xx 5/15%. При превышении порогов проверить логи, ресурсы, версию модели и качество на размеченных данных. PSI рассчитывается offline: warning ≥ 0.10, critical ≥ 0.25. В baseline все 36 признаков в норме; искусственный сдвиг выявил три изменённых признака. PSI не измеряет точность прогнозов.

## Rollback

```powershell
python -m src.models.rollback
# Или явно указать проверенную версию:
# python -m src.models.rollback --version 2
docker restart madrid-price-api
```

После статуса healthy выполните `python -m tests.smoke_test` и проверьте `/version`. В историческом эксперименте выполнены переключения 5 → 2 → 5. Версии failed/pending запрещены. При новом Registry выбирайте фактические версии со статусом passed, а не исторические номера. Rollback ручной, требует перезапуска и не является атомарным с изменением обоих алиасов.

## Безопасность, стоимость и ограничения

API работает от непривилегированного пользователя, входы валидируются, неизвестные поля запрещены, тела запросов не записываются middleware. Секреты хранятся вне Git. MLflow не имеет полноценной аутентификации в текущей конфигурации; cloudpickle-модели загружать только из доверенного Registry. API не имеет собственной авторизации и rate limiting. Результат аудита зависимостей пока не подтверждён.

Платные API и облачные ресурсы не использовались. Один замер Docker показал 533.3 MiB RAM и 122.30% CPU; это не средние или пиковые значения. Электроэнергия и амортизация оборудования не оценивались.

Модель ограничена Мадридом и данными 2018 года; не является профессиональной оценкой недвижимости. Наблюдаются переоценка дешёвых и недооценка дорогих объектов. Групповое разделение не является временной проверкой. Offline PSI и локальные тесты не заменяют мониторинг реального потока.

## Диагностика

| Проблема | Действие |
|---|---|
| MLflow WinError 10022 | Запускать сервер с `--workers 1` |
| Airflow не видит MLflow | Проверить сервер, host.docker.internal:5000, firewall и allowed-hosts |
| Quality Gate failed | Проверить отчёт; не публиковать модель принудительно |
| API недоступен сразу после старта | Дождаться healthy, проверить docker logs |
| Ошибка 422 | Сверить поля и типы со Swagger и eval-набором |
| Ошибка загрузки модели | Проверить champion, доступность артефактов и совместимость библиотек |
| Rollback запрещён | Выбрать версию с validation_status=passed |

Подробные результаты и lineage приведены в [паспорте проекта](project_passport.md). Перед сдачей необходимо проверить инструкции после чистого клонирования.
