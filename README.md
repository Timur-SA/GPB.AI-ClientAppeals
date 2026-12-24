# GPB.AI Client Appeals

Ассистент обработки клиентских обращений: FastAPI-API с графом обработки (safety-фильтры, mock-CRM, классификация, маршрутизация, RAG-поиск по базе знаний, тикеты и трейсы) и Streamlit-интерфейс эксперта.

[Живая демонстрация — три сценария, запасные вопросы и проверка перед показом](docs/demo.md)

## Быстрый старт

Для запуска облегчённого API добавьте в локальный `.env` в корне репозитория:

```dotenv
AGENT_PROFILE=development
AGENT_SAFETY_MODE=rules_only
```

Из корня репозитория:

```sh
docker compose up --build --wait
```

- API: http://127.0.0.1:8000 (Swagger — `/docs`, health — `/healthz`)
- UI эксперта: http://127.0.0.1:8501

После запуска проверьте API, трейс, пакетную подачу CSV/JSONL и доступность UI.
Команда использует только стандартную библиотеку Python и синтетические обращения.

```sh
python scripts/smoke_api.py --ui-url http://127.0.0.1:8501
```

Для проверки одного API запустите команду без `--ui-url`. Если поменяли
`API_PORT`, передайте новый адрес через `--api-url`.

## Зависимости

- **Docker + Docker Compose** — для запуска всего стека.
- **Python 3.14** — локально и для разработки.
- **uv** (рекомендуется, версии зафиксированы в `uv.lock`).
- **Лёгкий API:** `requirements-api.txt` (FastAPI, pydantic, uvicorn).
- **UI:** `requirements-frontend.txt` (Streamlit, requests).
- **ML и RAG:** зависимости из `pyproject.toml` (scikit-learn, numpy, pandas, torch, transformers, datasets, matplotlib, seaborn).

## Окружение для разработки

```sh
uv sync --locked                      # API, ML-зависимости, pytest/ruff/ty
uv sync --locked --extra frontend     # дополнительно Streamlit-интерфейс
```

Локальный запуск:

```sh
# API
export AGENT_PROFILE=development AGENT_SAFETY_MODE=rules_only
uv run uvicorn pipeline.agent_intake.main:app --host 127.0.0.1 --port 8000

# UI (в отдельном терминале)
uv run --extra frontend streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

В PowerShell задайте переменные перед запуском API:

```powershell
$env:AGENT_PROFILE = "development"
$env:AGENT_SAFETY_MODE = "rules_only"
```

Для локального запуска UI по умолчанию использует
`http://127.0.0.1:8000/v1/messages`. Задайте `AGENT_API_URL`, если API запущен
на другом адресе.

Обученный классификатор сохраняется в `artifacts/classifier.pkl`:

```sh
PYTHONPATH=. python scripts/train_classifier.py
```

Подключается через `CLASSIFIER_ARTIFACT`; без артефакта используется `keyword_stub`.

Проверки перед PR:

```sh
python -m pytest -q
ruff check pipeline tests
ruff format --check pipeline tests
ty check
python -m unittest discover -s frontend/tests -v   # фронтенд
```

ML-бенчмарки: `scripts/run_release_benchmark.py` и `scripts/run_natural_flow_benchmark.py`; подробности — в `docs/release-benchmark.md` и `docs/natural-flow-metrics.md`. Процесс разработки, ветки и оформление PR — в `CONTRIBUTING.md`.

## Деплой

`docker compose up --build --wait` собирает и поднимает два сервиса:

| Сервис | Порт (по умолчанию) | Переменные |
| --- | --- | --- |
| `assistant-api` | `127.0.0.1:8000` | `API_PORT`, `API_BIND_HOST`, `CLASSIFIER_CONFIDENCE_THRESHOLD` (0.5) |
| `assistant-ui` | `127.0.0.1:8501` | `UI_PORT`, `UI_BIND_HOST`, `AGENT_API_URL` (`http://assistant-api:8000/v1/messages`) |

Данные SQLite хранятся в томе `assistant-data` (`/app/data/agent.sqlite3`) и сохраняются после `docker compose down`. UI стартует после healthcheck API. В Docker-образ API входят только лёгкие зависимости (`requirements-api.txt`): для обученного классификатора и RAG нужен локальный запуск с полным окружением. Для мок-CRM и встроенного классификатора ключи не требуются; используйте синтетические обращения в демонстрационной среде.

## API

Базовый адрес — `http://127.0.0.1:8000`; документация — `/docs`, проверка — `GET /healthz`.

| Метод и путь | Назначение |
| --- | --- |
| `POST /v1/messages` | Принять обращение: вернуть `request_id`, `thread_id`, `decision`, `reasons`, тикет и очередь |
| `POST /v1/channels/{channel}/messages` | То же через маршрут канала (`app_chat`, `web_chat`, `email`, `web_form`, `messenger`) |
| `POST /v1/batch` | Пакетная обработка CSV/JSONL, до 500 строк |
| `GET /v1/requests/{request_id}/trace` | Трасса прохождения графа, длительности, вызовы инструментов и источники |
| `PUT /v1/requests/{request_id}/feedback` | Оценка ответа 1–5 |
| `GET /v1/tickets/{request_id}` | Тикет по обращению |
| `POST /v1/tickets`, `POST /v1/tickets/{request_id}/route`, `POST /v1/tickets/{request_id}/escalate` | Идемпотентное создание, маршрутизация и эскалация тикета |
| `GET /v1/crm/{client_id}` | Контекст mock-CRM |

Поля запроса: `text`, `channel`, `client_id`, `attachments_meta`, `timestamp` (с часовым поясом), а также `thread_id`/`request_id` для продолжения диалога. Повтор с тем же `request_id` восстанавливает обработку после перезапуска; изменённое тело с тем же UUID получает HTTP 409. В трейс не записываются текст клиента, содержимое вложений, значения масок и аргументы вызовов.


## FIX-03: контракт живого интерфейса

`POST /v1/messages` возвращает `reply` и `sources`. Интерфейс показывает текст
ответа, название документа, раздел, версию, дату вступления в силу и ссылку.
Дата берётся из уже существующего объекта источника при сериализации API.
Кнопки оценки отправляют `PUT /v1/requests/{request_id}/feedback`.
UUID и timestamp создаются в UI до POST и сохраняются для безопасного повтора.
Семь документов открываются через `GET /v1/documents/{key}?version=1.0` в едином
оформлении Газпромбанка. Для генерации HTML: `requirements-documents.txt` и
`python -m scripts.build_faq_document`; исходные документы не изменяются.

В этом PR отсутствуют изменения датасета, моделей, safety, retrieval, оценочных
скриптов, CI бенчмарка и порогов качества. Соответствующие пункты исходной задачи
FIX-03 требуют работы ответственного за ML и этим PR не закрываются.
