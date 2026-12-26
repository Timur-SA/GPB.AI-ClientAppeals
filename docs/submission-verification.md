# Проверка чистого окружения · S4-07

Проверка выполнена 25.12.2026 из отдельного локального клона ревизии `e85b837`
ветки `feat/s4-07-mvp-handover`. В клоне отсутствовали `.env`, `artifacts/`,
пользовательские SQLite и неотслеживаемые файлы основной рабочей копии.
Новое виртуальное окружение создано Python **3.14.10**, Windows AMD64.
Зависимости установлены только из `requirements-submission.txt`;
`pip check` не обнаружил конфликтов. Системный Python 3.12 не использовался.

## Проверки кода и интерфейса

В активированном чистом окружении:

| Команда | Результат |
| --- | --- |
| `python -m pip install -r requirements-submission.txt` | Установка прошла |
| `python -m pip check` | Конфликтов нет |
| `python -m pytest -o addopts=--tb=short -q` | **952 passed, 4 skipped**, 185,70 с |
| `ruff check pipeline tests scripts/build_submission.py` | Пройдено |
| `ruff format --check pipeline tests scripts/build_submission.py` | 114 файлов соответствуют формату |
| `ty check --python <путь-к-чистому-python>` | Пройдено |
| `python -m unittest discover -s frontend/tests -v` | **34 теста**, OK |
| `uv lock --check` | `pyproject.toml` и `uv.lock` согласованы, 108 пакетов |
| `docker compose --env-file .env.example config --quiet` | Конфигурация корректна |

Четыре пропуска: два варианта проверки генератора HTML без необязательного
`markdown_it` из `requirements-documents.txt` и два теста без PyTorch.
Веса моделей, генерация исходных HTML и production-инференс этим набором
проверок не подтверждаются. Pytest также сообщил о предупреждениях устаревания
OpenTelemetry и будущего значения по умолчанию в sklearn; падений нет.

`ty` запускался с явным путём к чистому интерпретатору: без активации окружения
инструмент может выбрать системный Python с другим набором пакетов.
Для данных с зафиксированной SHA-256 важны окончания строк: правила LF
из `.gitattributes` должны соблюдаться. В исходной старой рабочей копии
CRLF вызывал несовпадение контрольной суммы safety-датасета; чистый клон
содержит ожидаемые байты без изменения датасета в Git.

## Реальный запуск API и Streamlit

В чистом клоне запущены два отдельных процесса на свободных локальных портах:

```sh
AGENT_PROFILE=stub AGENT_SAFETY_MODE=rules_only AGENT_DB_PATH=<временная-база> \
python -m uvicorn pipeline.agent_intake.main:app --host 127.0.0.1 --port <API_PORT>
AGENT_API_URL=http://127.0.0.1:<API_PORT>/v1/messages \
python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port <UI_PORT> --server.headless true --browser.gatherUsageStats false
python scripts/smoke_api.py --api-url http://127.0.0.1:<API_PORT> --ui-url http://127.0.0.1:<UI_PORT>
```

В PowerShell эти переменные задаются через `$env:ИМЯ = "значение"`,
а строки запуска выполняются в разных терминалах, как в README.
Обе проверки smoke завершились успешно: сообщение, соответствующий трейс,
CSV/JSONL batch и health Streamlit. Дополнительно FAQ-документ вернул HTTP 200.

Проверенные значения `/healthz`: `status=ok`, `profile=stub`,
`classifier=keyword_stub`, `grounding=false`, `llm_status=disabled`.
`/readyz`: HTTP 200, `status=ok`, `safety_mode=rules_only`.
После проверки процессы остановлены, временная база удалена.

## Границы проверки

Docker daemon на машине недоступен. Сборка образов и `docker compose up`
не выполнялись; проверены Compose-конфигурация и реальный локальный запуск
API/UI с фиксированными зависимостями.

Production-запуск, BGE/MiniLM, веса ML-safety и внешний каталог LLM не проверены
в этом чистом окружении. Для этого нужны отдельно поставляемые артефакты и ключ;
процедура описана в [ML-профиле](gpb95-ml-profile.md).
Сохранённый отчёт S4-05 относится к собственному замеру ревизии `9cce174`.

Состав, повторяемые команды batch и оставшиеся условия окончательной сдачи:
[submission.md](submission.md).

## Проверочный batch из чистого клона 25.12.2026

`python -m scripts.build_submission --allow-incomplete` выполнен в том же чистом клоне.
Код сборщика и приложения — `e85b837`; 1999 уникальных ID обработаны через HTTP batch.
Профиль development, sklearn, доверенные CRM-профили, rules-only, без RAG/LLM.
SHA-256 predictions, поклассового CSV, исходного CSV, train-файлов и сборщика сверены.
В чистом Windows-клоне train-файлы и сборщик имели CRLF; summary сохраняет их фактические хеши.
Содержимое после преобразования CRLF → LF совпало с Git и итоговой рабочей копией.
Оба набора хешей сохранены в `results/submission/source-checksums.json`; `.gitattributes` фиксирует окончания строк.
В этом историческом запуске `complete=false`: в CSV отсутствовал `REQ-100885`.
После восстановления строки выполнен отдельный прогон на всех 2 000 ID.
[Отчёт повторного прогона](submission-report.md).
