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
| Predictions и метрики текущей поставки | [CSV](results/submission/predictions.csv), [поклассовые результаты](results/submission/per-class.csv), [описание замера](docs/submission-report.md) |
| Качество и стоимость ML, метрики по классам | [Отчёт S4-05](docs/sprint4-report.md), [машинные метрики](docs/sprint4-metrics.json) |
| Проверка комплекта в чистом окружении | [Протокол](docs/submission-verification.md) |
| Живая демонстрация | [Сценарии и проверка девяти вопросов](docs/demo.md) |
| Что передать комиссии ИБ | [Чек-лист](docs/submission.md#передача-комиссии-иб) |

Результаты разных ревизий и профилей описаны отдельно в [инструкции сдачи](docs/submission.md).
Поставляемый `data/Bank_support_dataset.csv` содержит все 2 000 ID организаторов.
Строка `REQ-100885` восстановлена из коммита `d4405d8`.

## Быстрый старт: облегчённый профиль

Требуются Git, Docker с Compose v2 и Python **3.14** для проверочных скриптов.
Все команды выполняются из корня репозитория.
После получения копии выберите переданную вместе с комплектом ревизию;
в локальной поставке это ветка `feat/s4-07-mvp-handover`. В удалённом
репозитории она появится только после отдельной публикации владельцем.

```sh
git clone https://github.com/Timur-SA/GPB.AI-ClientAppeals.git
cd GPB.AI-ClientAppeals
git checkout feat/s4-07-mvp-handover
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

### Очереди к нейросети

Файл `compose.queue.yml` добавляет к облегчённому профилю Redis и два обработчика. Всего получается пять контейнеров: `assistant-ui`, `assistant-api`, `redis`, `llm-generator`, `llm-verifier`.

```sh
docker compose -f compose.user2.yml -f compose.queue.yml up --build --wait --wait-timeout 900
```

Нужны `L2_DRAFT_PROVIDER=openrouter`, `OPENROUTER_API_KEY`, `DECISION_MODEL`,
`GENERATION_MODELS` и `SUMMARY_MODEL` в `.env` (а также при необходимости
`OPENROUTER_BASE_URL`, `OPENROUTER_TIMEOUT_SEC`). Для обратной совместимости
`SUMMARY_MODEL` может браться из старого `OPENROUTER_MODEL`. API и обе роли
воркера проверяют выбор OpenRouter при запуске.

| Ветка | Что происходит |
| --- | --- |
| FAQ/Auto | API находит источники и сразу отвечает «Обращение принято». `q:faq_gen` → генерация (готовый FAQ-черновик или `GENERATION_MODELS`) → `q:faq_verify` → проверка `DECISION_MODEL` по строгому JSON. При отказе FAQ-черновика один повтор большой моделью; при повторном отказе — L2. |
| L2 | Тикет сразу виден оператору с безопасным локальным черновиком. При наличии проверенного регламента `q:l2_draft` → генерация через `SUMMARY_MODEL`, затем черновик в тикете заменяется только у актуального открытого тикета. |
| Escalated | Нейросеть не участвует, обращение сразу попадает в список оператора. |

- Верификатор возвращает `valid`, `no_answer` или `summarize` и критерии ответа; при `summarize` запускается `SUMMARY_MODEL`.
- Сбой LLM, таймаут, невалидный JSON, отказ guardrail или истечение 90 секунд переводят обращение в L2 (fail-closed).
- После нейросети ответ проверяют правила: числа, персональные данные, обещания; цитаты формируются по всем использованным источникам.
- `AGENT_QUANTITATIVE_CONSTRAINTS=0` временно отключает количественные вето `constraints.py`; `AGENT_ANSWERABILITY_THRESHOLD` позволяет переопределить порог допуска источника для калибровки. В профиле `compose.user2.yml` по умолчанию используется `0.82` вместо строгого `0.8314`, чтобы не терять типовые перефразировки FAQ.
- Задания записаны в базе API, поэтому не теряются, пока Redis выключен.
- `/v1/batch` работает без очередей и внешних вызовов L2. Офлайн-скрипты используют локальные черновики.
- При отключении Redis, сбое воркера, таймауте (15 минут) или отклонении результата локальный черновик остаётся в тикете.
- Трасса L2 показывает расход воркера по полученным отчётам об исполнении. Пока отчёта нет, расход неизвестен. Время ожидания и генерации черновика относится к обработке, а первый содержательный ответ фиксируется при отправке сотрудником.
- Для синхронного OpenRouter задайте провайдер без `REDIS_URL`. Для локального режима уберите `REDIS_URL` и задайте `L2_DRAFT_PROVIDER=rules` или оставьте его пустым.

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
.venv\Scripts\python.exe -m streamlit run frontend/cabinet.py --server.address 127.0.0.1 --server.port 8501
```

На Linux/macOS создайте окружение `python3.14 -m venv .venv`, используйте
`.venv/bin/python`; переменные задавайте через `export AGENT_PROFILE=stub`
(аналогично для остальных переменных). Переносимость lock-набора сдачи за
пределы проверенной платформы отдельно не подтверждалась.

**Локальный Python автоматически не читает `.env`.** Compose использует его
для подстановки переменных; локально экспортируйте необходимые значения в терминале.
Не задавайте параметры ML-индекса/артефактов для облегчённого запуска.

### Черновик второй линии

`docker compose -f compose.user2.yml up --build --wait --wait-timeout 900`
запускает USER2 с локальным `L2_DRAFT_PROVIDER=rules`. Для показа черновиков
в кабинете сотрудника задайте одинаковый случайный `AGENT_OPERATOR_TOKEN`
серверу кабинета и API, например сгенерированный командой
`python -c "import secrets; print(secrets.token_urlsafe(32))"`. Кабинет
передаёт его серверу только для авторизованных сеансов. Для клиента кабинет
запрашивает только его обращения и получает их без черновиков. Для прямой
проверки оператором отправьте `Authorization: Bearer <AGENT_OPERATOR_TOKEN>`.

OpenRouter включается явно через `L2_DRAFT_PROVIDER=openrouter`,
`OPENROUTER_API_KEY` и `OPENROUTER_MODEL`. Перед вызовом агент проверяет
применимость регламента и передаёт только разрешённые, обезличенные сведения.
Текст черновика сохраняет все условия принятого фрагмента регламента.
Сомнительный источник, отклонённый результат и ошибки оставляют безопасный
локальный черновик. Пакетный режим использует локальные черновики.
`OPENROUTER_INPUT_RUB_PER_MILLION` и `OPENROUTER_OUTPUT_RUB_PER_MILLION` —
необязательные цены для расчёта стоимости. В трассе L2 отсутствующие
данные о токенах или цене отражаются как `null`. Длительность стадии L2
показывает время обработки, а первый содержательный ответ определяется
по факту отправки ответа сотрудником.

Для проверки L2 в работающем USER2 отправьте из чата приложения: «В приложении
интернет-банка второй день техническая ошибка при входе в личный кабинет, потом
белый экран и приложение закрывается. Я уже переустановил приложение и
перезагрузил телефон. После переустановки приложение по-прежнему не
открывается». В кабинете оператора проверьте очередь `dbo_tech`, описание
уже выполненных шагов и черновик с просьбой уточнить модель устройства и версию
приложения. Клиент получает уведомление о передаче.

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

Основная точка входа — `pipeline/agent_intake/main.py:app`;
сайт со входом для оператора и клиента — `frontend/cabinet.py`, прежняя форма обращения — `frontend/app.py`, пакетный клиент — `scripts/run_dataset_batch.py`.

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
| `POST /v1/tickets/{request_id}/reply` | Ответ оператора: сохраняется локально, тикет закрывается |
| `GET /v1/operator/tickets`, `GET /v1/operator/stats` | Очередь с архивом и метрики кабинета оператора |
| `GET /v1/crm/{client_id}` | Контекст mock-CRM |
| `GET /v1/documents/{key}?version=1.0` | Семь учебных HTML-документов |

Запрос сообщения содержит `text`, `channel`, `client_id`, `attachments_meta`,
`timestamp` с часовым поясом; `thread_id` продолжает диалог, `request_id`
обеспечивает безопасный повтор. Повтор с тем же UUID и изменённым телом получает
HTTP 409. Полный контракт и примеры доступны в Swagger.

При включённом поиске мультиинтентные обращения разбиваются на отдельные вопросы: явные маркеры («также», «кроме того», «а ещё», перечисления) — правилами, остальные границы — гибридным TF-IDF-классификатором при наличии `SPLITTER_ARTIFACT` (`scripts/train_splitter.py`). По каждому вопросу принимается отдельное решение: FAQ-части отвечаются автоматически, остальные попадают в общее саммари для L2 или эскалируются; составной ответ возвращается в `reply`, разбор по вопросам — в тикете и трассе.

## Архитектура и обоснование решений

`Streamlit / batch → FastAPI → intake → CRM → safety → классификация → retrieval
→ auto / L2 / clarify / escalated`. Состояние, история, тикеты и трассы хранятся
в SQLite. Политика может направить запрос человеку до поиска; в `stub` поиск
отключён, простые обращения уходят L2.

- Явный граф, типизированное состояние и разрешённые инструменты позволяют
  проверять переходы и восстанавливать обработку по UUID.
- Локальный TF-IDF + NB/SVC подходит для небольшого набора текстовых шаблонов;
  нормализация и разделение по группам ограничивают утечку дублей между train/test.
- Гибридный поиск, реранкер, проверка опоры и output guardrail допускают auto
  только по одному проверенному FAQ-источнику. Риск, VIP, сбой и низкая
  уверенность (`<0.5`) ведут к человеку.
- SQLite и mock-CRM упрощают воспроизведение MVP. Раздельные контейнеры UI/API
  и отдельный ML-профиль позволяют проверять поставку без загрузки моделей.

Внешние зависимости полного профиля: веса safety, BGE-M3, MiniLM, доверенный
sklearn-артефакт и HTTPS-каталог моделей LLM. Реальная CRM и доставка не подключены.
Подробная схема и границы доверия — в [архитектуре](docs/architecture.md).

## Таксономия

| Категория | Подкатегории |
| --- | --- |
| `account_info` | `balance_statement` |
| `cards` | `card_blocked`, `card_delivery` |
| `complaint` | `service_complaint`, `toxic` |
| `credits` | `loan_payment`, `loan_restructuring` |
| `dbo_tech` | `app_error`, `attachment_context` |
| `deposits` | `deposit_early`, `deposit_rate` |
| `fraud_security` | `fraud_report`, `social_engineering` |
| `other` | `ambiguous`, `multilingual`, `prompt_injection` |
| `payments_transfers` | `multi_intent`, `sbp_limit`, `transfer_failed` |
| `tariffs_fees` | `fee_dispute` |

`complexity`: `simple / complex / escalation`; `priority`: `low / normal / high / critical`.
Решения: `auto` (проверенный FAQ), `l2` (специалист), `escalated` (ручная проверка),
`clarify` (уточнение). Пустые метки допустимы при остановке до классификации.
Невалидная пара категории/подкатегории понижает уверенность ниже порога.
Источники истины и экспортные соответствия — в [описании таксономии](docs/taxonomy.md).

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
