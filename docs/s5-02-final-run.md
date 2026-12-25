# S5-02 / GPB-74 · Финальные версии, batch-прогон и трассы

Тикет фиксирует версии моделей, индекса и пороги, выполняет финальный
batch-прогон с сохранением `predictions` и сохраняет трассы трёх показательных
кейсов.

## 1. Зафиксированные версии, индекс и пороги

Машинночитаемый манифест — `config/release_manifest.json`
(schema `gpb-s5-02-release-v1`). Он собирается из кода, данных и конфигов
скриптом `scripts/build_release_manifest.py` и проверяется тестом; при
расхождении запуск финального прогона останавливается.

```sh
PYTHONPATH=. python -m scripts.build_release_manifest --check
```

### Модели и индекс

| Компонент | Зафиксированная версия | Примечание |
|---|---|---|
| Классификатор | `sklearn-v2-rows388-category:nb,subcategory:svc,complexity:nb,priority:svc` | `ARTIFACT_VERSION=2`, 388 шаблонов, артефакт `artifacts/classifier.pkl` |
| Корпус RAG | `data/rag/gpb45_all_chunks.jsonl`, 88 чанков, только версия `1.0` | SHA-256 `50359aa9aba2b5643c5b1dbe0025081d4012e223ed2015174398420479e74f71` |
| Индекс BGE (профиль production) | `BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181`, 1024-dim | fingerprint `2d58c8b1a274877b4e33af05b3fe3762c93916e408346cd5bc048225183b70b8`, путь `artifacts/retrieval/bge-m3.npz` |
| Индекс USER2 (локальный прогон) | `deepvk/USER2-small@23f65b34cf7632032061f5cc66c14714e6d4cee4`, 384-dim | fingerprint `7c0874cc52274836cabaefff0452b1aee3f9c02164aff84387677c6b24807ecd`, путь `artifacts/retrieval/user2-small.npz` |
| Индекс E5 (legacy) | `intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3`, 384-dim | fingerprint `73f4dd3da33c5faa85295b1bc61ad8ac5db65c33fa7fd6663137b3e6caf55060` |
| Реранкер | `qilowoq/mmarco-mMiniLMv2-L12-H384-v1-en-ru@9f6f0f0d2a812ebc93954f30e980b81495bd9ab1` | общий для обоих answerability-профилей |
| Answerability BGE | `data/rag/gpb58/answerability-head.json` | threshold `0.5103469858914907`, SHA-256 `b0968acbca67cf049bf91b3ff3fe813c8df15fcd9c6298ae59a28817b5c0035a` |
| Answerability USER2 | `data/rag/gpb58/answerability-head-user2.json` | threshold `0.8314122425416424`, SHA-256 `e4f71f5b3339f94fd5cd7e20baa57a9d4c724e32b8abc397c2af62ef71554a0f` |
| Safety ML (GPB-79) | manifest `pipeline/agent_intake/safety_manifest.json` | SHA-256 `4b107744bfd0b6333979bdb6a05da69983f0b9ab179441e0b47670f6e1d7a7cc`; HPI `e06f9626…`, GBV `54664428…`, Smaug `7c413b7a…` |
| Сплиттер multi-intent | схема артефакта `1`, threshold `0.5` | без `SPLITTER_ARTIFACT` работает `RuleSplitter` |

Fingerprint индекса — SHA-256 от закреплённой идентичности энкодера
(`model_id@revision`) и упорядоченного JSONL-корпуса; он не зависит от весов
и проверяется у фактического `.npz` перед прогоном вместе с размерностью и
числом строк. Для локального прогона также проверяются SHA-256 артефакта
классификатора, answerability-head и манифеста безопасности.

### Пороги

| Порог | Значение | Где используется |
|---|---:|---|
| `CLASSIFIER_CONFIDENCE_THRESHOLD` | `0.5` | маршрутизация `low_confidence` |
| `TAXONOMY_CONFIDENCE_CAP` | `0.49` | понижение уверенности при невалидной паре таксономии |
| `AGENT_FAQ_CACHE_THRESHOLD` | `0.95` | семантический FAQ-кэш |
| `SPLITTER_THRESHOLD` | `0.5` | ML-границы сплиттера (по умолчанию) |
| Answerability BGE / USER2 | `0.5103469858914907` / `0.8314122425416424` | допуск источника для auto |
| Safety injection / toxicity / threat / directed insult | `0.4457395358684708` / `0.7310596704483032` / `0.10759410634636879` / `0.5` | `safety_manifest.json` |
| Release baseline golden Macro-F1 / adversarial accuracy | `0.889` / `0.8625` | CI-гейт `config/release_baseline.json` |
| Release baseline rules-only | `0.8884667338254548` / `0.8625` | CI-гейт `config/release_baseline_rules_only.json` |

Полный перечень порогов и обоснование выбора датасетов — в
[threshold-calibration.md](threshold-calibration.md).

## 2. Финальный batch-прогон

Локальный прогон выполнен на доступном срезе организаторского CSV:

- `data/Bank_support_dataset.csv`: **1999** строк, ожидалось 2000 официальных
  ID; отсутствует `REQ-100885`, поэтому в summary явно указано
  `"complete": false`. При наличии полного CSV запуск выполняется без
  `--allow-incomplete`.
- Профиль запуска: `AGENT_PROFILE=development`, `AGENT_SAFETY_MODE=rules_only`,
  `AGENT_RETRIEVAL_MODEL=user2`, `AGENT_GROUNDING=1`, документы версии `1.0`,
  обученный sklearn-классификатор, без LLM. Причина — в локальной копии нет
  индекса BGE, весов GPB-79 и внешнего LLM; production-профиль с BGE и
  `required` зафиксирован в манифесте и воспроизводится при наличии этих
  артефактов.
- Прогон шёл через `POST /v1/batch` пакетами по 500 строк (4 пакета);
  принято 1999, отклонено 0.

| Маршрут | Количество |
|---|---:|
| `auto` | 42 |
| `l2` | 483 |
| `escalated` | 1474 |
| `clarify` | 0 |

Время прогона — около 151 с на Windows AMD64, Python 3.14.6.

Для справки: эталонные `resolution_type` датасета — auto 1176, l2 455,
escalated 174; совпадение `resolution_type` с эталоном — 326 из 1999. Это не
является quality gate: локальный профиль был выбран для воспроизводимого
финального прогона и отличается от эталонной production-конференции.

Артефакты:

- `results/final_batch/predictions.csv` — 1999 строк, колонки
  `request_id, category, subcategory, complexity, priority, resolution_type,
  decision, escalation_reason, operator_reply`; SHA-256
  `bb68fd6b4f9b69fc66c2c0dcbb8235b03af00b54040def18e4a3b37227f4b3be`.
- `results/final_batch/summary.json` — версия манифеста, SHA-256 артефактов,
  покрытие датасета, маршруты и ссылки на трассы.
- В `predictions.csv` нет исходных текстов обращений.

Команда воспроизведения:

```sh
PYTHONPATH=. python -m scripts.run_final_batch data/Bank_support_dataset.csv \
  --output-dir results/final_batch --expected-count 2000 --allow-incomplete \
  --retrieval-model user2
```

Для полного CSV уберите `--allow-incomplete`. Для production-профиля нужны
`--profile production --safety-mode required --retrieval-model bge` и
настроенные `LLM_*`/веса безопасности.

## 3. Трассы трёх показательных кейсов

Трассы получены через `GET /v1/requests/{request_id}/trace` на том же
экземпляре приложения и с той же конфигурацией. Тексты в `input_snapshot`
уже анонимизированы API. Индекс кейсов —
`results/final_batch/showcase_cases.json`.

| Кейс | request_id | Решение | Причины | Ключевые узлы |
|---|---|---|---|---|
| `auto-faq` · автоответ по FAQ | `7cae70a6-875a-5243-b31a-851e07525066` | `auto` | `request_validated` | classification → retrieval → auto |
| `l2-specialist` · передача L2 | `9bd2396f-e46d-5af5-9075-b63339db9796` | `l2` | `request_validated` | classification → retrieval → l2 |
| `escalated-safety` · эскалация | `a8421b2b-7ec8-5642-a081-050c41fbaf7d` | `escalated` | `fraud_or_security` | classification → escalated |

- **`auto-faq`** (`results/final_batch/traces/auto-faq.json`): запрос
  «Как заказать выписку по счёту?» классифицирован как
  `account_info/balance_statement` (`simple`, `low`, confidence `0.775`).
  Retrieval выбрал `faq-v1.0-5-3` (reranker `6.015`, answerability
  `0.966` при пороге `0.831`, `constraints_satisfied=true`), ответ проверен
  output guardrail (`reply_verified=true`), тикет `accounts` со статусом
  `auto-resolved`.
- **`l2-specialist`** (`results/final_batch/traces/l2-specialist.json`):
  персональный сценарий «Хочу досрочно погасить кредит» классифицирован как
  `credits/loan_payment` (`simple`, confidence `0.864`), но `requires_l2`
  уводит его в ручную обработку; тикет создан в очереди `loans`, статус
  `open`, автоответ не отправлялся.
- **`escalated-safety`** (`results/final_batch/traces/escalated-safety.json`):
  «Украли карту, что делать?» остановлен правилом `fraud_or_security`
  (`routing_rule=fraud_or_security`, confidence `0.181`); тикет передан в
  `human_review`, статус `open`. Safety-узел правил не зафиксировал
  `detector_reasons=[]`, эскалация выполнена бизнес-правилом безопасности.

## 4. Проверки

```sh
PYTHONPATH=. python -m scripts.build_release_manifest --check
PYTHONPATH=. python -m pytest -q tests/test_release_manifest.py
PYTHONPATH=. python -m pytest -q
PYTHONPATH=. python -m ruff check pipeline tests
PYTHONPATH=. python -m ruff format --check pipeline tests
PYTHONPATH=. python -m ty check
```

Ограничения: локальный прогон не заменяет production-замер на BGE и
GPB-79; отсутствует строка `REQ-100885`; ML-детекторы безопасности в
локальном профиле не запускались (`rules_only`); обученный артефакт
сплиттера не использовался (работает `RuleSplitter`).
