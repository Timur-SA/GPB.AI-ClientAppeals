# GPB-95. Полный ML-профиль и пакетный прогон

## Запуск

Команда `docker compose up --build --wait` поднимает облегчённый профиль
`stub`. В нём простые обращения направляются в L2, а обращения с риском —
оператору. Автоматический ответ в этом профиле отключён.

Полный профиль включается дополнительным Compose-файлом. Для него нужны
принятые версии моделей безопасности из GPB-79, артефакт sklearn, индекс BGE,
корпус версии 1.0 и доступ к модели через OpenAI-совместимый HTTPS API.
Сборка рассчитана на Linux x86-64 с CPU. Используйте артефакты только
из доверенной сборки.

1. Подготовьте `artifacts/classifier.pkl` и `artifacts/retrieval/bge-m3.npz`
   из рабочей копии с зависимостями проекта.

   ```sh
   uv sync --locked
   uv run python -m scripts.train_classifier
   uv run python -m scripts.search_chunks --model bge build
   ```

2. Разместите закреплённые версии детекторов в `artifacts/safety/hpi`,
   `artifacts/safety/gbv` и `artifacts/safety/smaug` по
   [инструкции GPB-79](ml-safety.md) и манифесту
   `pipeline/agent_intake/safety_manifest.json`. Файлы должны быть доступны на
   чтение UID 10001 внутри контейнера. Compose монтирует артефакты
   только для чтения.
3. Перенесите настройки из `env.gpb95.example` в локальный `.env` и заполните
   переменные LLM. `LLM_BASE_URL` заканчивается на базовый префикс API
   провайдера, например `/v1`. Ключ используется при проверке каталога
   `GET {LLM_BASE_URL}/models`. В каталоге должен быть настроенный `LLM_MODEL`.
4. Для первого запуска с пустым кэшем задайте `HF_HUB_OFFLINE=0` в `.env`,
   затем запустите стек.

   ```sh
   docker compose -f docker-compose.yml -f compose.ml.yml up --build --wait --wait-timeout 900
   curl -fsS http://127.0.0.1:8000/healthz
   curl -fsS http://127.0.0.1:8000/readyz
   ```

5. После заполнения тома `assistant-hf-cache` выставьте `HF_HUB_OFFLINE=1`
   и повторите запуск. Веса BGE и MiniLM берутся из сохранённого кэша.
   Проверка доступности внешнего LLM по-прежнему требует сети.

В `/healthz` рабочего профиля ожидаются `classifier=sklearn`,
`model_version`, `retrieval_model=bge`, `grounding=true`,
`retrieval_version=1.0` и `llm_status=active`. Проверка LLM передаёт
провайдеру только запрос каталога моделей и авторизацию. Ответы клиентам
по-прежнему строятся из допущенных источников. Готовность подтверждается
`/readyz`. Повреждённые или отсутствующие обязательные артефакты приводят
к остановке запуска.

## Batch

Сначала подготовьте файл профилей из проверенного организаторского CSV.

```sh
uv run python -m scripts.run_dataset_batch data/Bank_support_dataset.csv --profiles-out artifacts/batch-profiles.csv
```

Задайте в `.env` `AGENT_BATCH_PROFILE_CSV=/app/artifacts/batch-profiles.csv`
и перезапустите API с ML-профилем. Сервер сопоставляет строки по
`request_id` и `client_id`. Файл профилей содержит только ключи, сегмент,
продукты и срок обслуживания. Публичный payload не задаёт профиль клиента.
При включённом файле строка без соответствующего профиля отклоняется.

```sh
uv run python -m scripts.run_dataset_batch data/Bank_support_dataset.csv --output results/gpb95_predictions.csv
```

Скрипт проверяет комплект ID, режет данные по обеим границам API
и сверяет все ID в ответах. Файл формируется после успешной обработки
всех строк. Если API вернул `clarify`, решение сохраняется в `decision`,
а в экспортный `resolution_type` записывается `l2` как ручное уточнение.
Соответствие для выгрузки нужно подтвердить при ревью.

В текущей копии организаторского датасета в GitHub 1999 уникальных строк.
Отсутствует `REQ-100885`. Для сдачи нужен исходный CSV, содержащий эту
строку. Параметр `--expected-count` предназначен для локальных пробных выборок.
