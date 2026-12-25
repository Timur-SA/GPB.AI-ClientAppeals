# GPB.AI Client Appeals

MVP ассистента обработки клиентских обращений: FastAPI, граф обработки,
mock-CRM, классификация, маршрутизация, поиск по учебной базе знаний,
тикеты, трассы и Streamlit-интерфейс эксперта.

## Комплект сдачи

| Что проверить | Где находится |
| --- | --- |
| Исходный код и история | [Git-репозиторий](https://github.com/Timur-SA/GPB.AI-ClientAppeals), `pipeline/`, `frontend/`, `scripts/`, `git log` |
| Архитектура, точки входа, решения и зависимости | [Описание архитектуры](docs/architecture.md) |
| Таксономия и правила решений | [Таксономия](docs/taxonomy.md) |
| Настройки без секретов | [.env.example](.env.example), [ML-настройки](env.gpb95.example) |
| Batch-скрипт и формат predictions | [Инструкция сдачи](docs/submission.md#пакетный-прогон) |
| Качество и стоимость ML, метрики по классам | [Отчёт S4-05](docs/sprint4-report.md), [машинные метрики](docs/sprint4-metrics.json) |
| Проверка комплекта в чистом окружении | [Протокол](docs/submission-verification.md) |
| Живая демонстрация | [Сценарии и проверка девяти вопросов](docs/demo.md) |
| Что передать комиссии ИБ | [Чек-лист](docs/submission.md#передача-комиссии-иб) |

Результаты разных ревизий и профилей описаны отдельно в [инструкции сдачи](docs/submission.md).
В поставляемом CSV отсутствует `REQ-100885`: 1999 из 2000 ожидаемых ID.
Полноту исходного набора необходимо восстановить перед окончательной сдачей.

## Быстрый старт: облегчённый профиль

Требуются Git, Docker с Compose v2 и Python **3.14** для проверочных скриптов.
Все команды выполняются из корня репозитория.

```sh
git clone https://github.com/Timur-SA/GPB.AI-ClientAppeals.git
cd GPB.AI-ClientAppeals
cp .env.example .env
docker compose up --build --wait
python scripts/smoke_api.py --ui-url http://127.0.0.1:8501
```

В PowerShell вместо `cp` можно использовать `Copy-Item .env.example .env`.
В существующей рабочей копии сохраняйте свои настройки `.env`.

- [UI эксперта](http://127.0.0.1:8501), [Swagger API](http://127.0.0.1:8000/docs).
- `GET /healthz`: профиль `stub`, классификатор `keyword_stub`, LLM отключена.
- `GET /readyz`: HTTP 200 и `safety_mode=rules_only`.
- Smoke-проверка подтверждает приём сообщения, трейс, CSV/JSONL batch и доступность UI.

Профиль `stub` работает без моделей и ключей: простые вопросы передаёт L2,
рисковые — человеку; автоответ отключён. Встроенные примеры UI показывают
сохранённые результаты. Для живого автоответа с источником нужен полный профиль.

Остановка: `docker compose down`. SQLite сохраняется в томе `assistant-data`.
Порты по умолчанию доступны только на `127.0.0.1`; их меняют `API_PORT` и `UI_PORT`.

## Локальный запуск без Docker

Для воспроизведения облегчённого запуска, batch и проверок используйте
[requirements-submission.txt](requirements-submission.txt). Это фиксированный
набор прямых и транзитивных зависимостей протокола сдачи для Python 3.14 на Windows.
Он не включает тяжёлые модели RAG/ML-safety.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-submission.txt
$env:AGENT_PROFILE = "stub"
$env:AGENT_SAFETY_MODE = "rules_only"
$env:AGENT_DB_PATH = "data/local-demo.sqlite3"
.venv\Scripts\python.exe -m uvicorn pipeline.agent_intake.main:app --host 127.0.0.1 --port 8000
```

В другом терминале PowerShell:

```powershell
$env:AGENT_API_URL = "http://127.0.0.1:8000/v1/messages"
.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

На Linux/macOS создайте окружение `python3.14 -m venv .venv`, используйте
`.venv/bin/python`; переменные задавайте через `export AGENT_PROFILE=stub`
(аналогично для остальных переменных). Переносимость lock-набора сдачи за
пределы проверенной платформы отдельно не подтверждалась.

**Локальный Python автоматически не читает `.env`.** Compose использует его
для подстановки переменных; локально экспортируйте необходимые значения в терминале.
Не задавайте параметры ML-индекса/артефактов для облегчённого запуска.

## Полный профиль и разработка

Общее окружение проекта описано в `pyproject.toml`, версии и хеши — в `uv.lock`:

```sh
uv sync --locked --extra frontend --dev
uv run python -m scripts.train_classifier
uv run python -m scripts.search_chunks --model bge build
```

Для полного запуска нужны доверенный `artifacts/classifier.pkl`, индекс BGE-M3,
закреплённые веса safety, кэш энкодера/реранкера и доступ к каталогу моделей
OpenAI-совместимого HTTPS API. Подготовка и запуск:
[ML-профиль](docs/gpb95-ml-profile.md), [веса безопасности](docs/ml-safety.md).
Используйте `env.gpb95.example` для параметров ML и локальных секретов.

```sh
docker compose -f docker-compose.yml -f compose.ml.yml up --build --wait --wait-timeout 900
```

Рабочий профиль — `production`, safety — `required`; отсутствие обязательных
артефактов останавливает запуск. `/healthz` должен показывать `sklearn`,
`retrieval_model=bge`, `grounding=true`, `llm_status=active`.
Модели и ключи не включены в Git. Проверка внешнего LLM запрашивает каталог
моделей; ответы клиенту собираются из допущенных FAQ-источников.

Проверки в активированном окружении (процесс описан в [CONTRIBUTING.md](CONTRIBUTING.md)):

```sh
python -m pytest -q
ruff check pipeline tests
ruff format --check pipeline tests
ty check
python -m unittest discover -s frontend/tests -v
```

Бенчмарки: [release](docs/release-benchmark.md),
[естественный поток](docs/natural-flow-metrics.md), [калибровка](docs/threshold-calibration.md).
Генерация поставляемых HTML-документов: `pip install -r requirements-documents.txt`,
затем `python -m scripts.build_faq_document`.

## API

| Метод и путь | Назначение |
| --- | --- |
| `GET /healthz`, `GET /readyz` | Профиль и готовность зависимостей |
| `POST /v1/messages` | Сообщение: `request_id`, `thread_id`, решение, причины, ответ и источники |
| `POST /v1/channels/{channel}/messages` | Нормализация канала; дополнительно ID и очередь тикета |
| `POST /v1/batch` | CSV/JSONL: до 500 строк и 1 000 000 символов на пакет |
| `GET /v1/requests/{request_id}/trace` | Узлы, длительности, причины, обезличенный вход и телеметрия |
| `PUT /v1/requests/{request_id}/feedback` | Оценка ответа от 1 до 5 |
| `GET /v1/tickets/{request_id}` | Тикет по обращению |
| `POST /v1/tickets` | Идемпотентное создание тикета |
| `POST /v1/tickets/{request_id}/route`, `POST /v1/tickets/{request_id}/escalate` | Маршрутизация и передача человеку |
| `GET /v1/crm/{client_id}` | Контекст mock-CRM |
| `GET /v1/documents/{key}?version=1.0` | Семь учебных HTML-документов |

Запрос сообщения содержит `text`, `channel`, `client_id`, `attachments_meta`,
`timestamp` с часовым поясом; `thread_id` продолжает диалог, `request_id`
обеспечивает безопасный повтор. Повтор с тем же UUID и изменённым телом получает
HTTP 409. Полный контракт и примеры доступны в Swagger.

## Ограничения MVP

- CRM и доставка ответов локальные; реальный банковский контур и каналы не подключены.
- API не реализует роли и аутентификацию. Демонстрация рассчитана на локальную
  изолированную среду; тестовых учётных записей нет. Развёрнутый публичный стенд не заявлен.
- Источники учебные; ставки и лимиты в них не являются актуальными условиями банка.
- Трассы содержат обезличенный снимок входа, но SQLite и текстовые выгрузки
  требуют контроля доступа. Используйте синтетические обращения для демо.
- Сохранённый ML-отчёт S4-05 относится к ревизии `9cce174`, другому окружению
  и полному внешнему CSV. Его результаты не подтверждают качество текущего `stub`.
- Малое число независимых текстовых групп и повторы ограничивают выводы о качестве;
  подробные оговорки, знаменатели и поклассовые результаты приведены в отчёте.
