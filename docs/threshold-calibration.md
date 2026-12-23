# Калибровка порогов на grouped val (S4-01 / GPB-66)

Документ фиксирует аудит всех порогов пайплайна и выбранные для калибровки датасеты.
Основной val для порогов классификатора/RAG — `data/template_val_unique.csv`
из `pipeline.evaluation.load_holdout_split()`: 70 строк, 6 нормализованных
шаблонов (`normalize_text`), без пересечения шаблонов и клиентов с train/test.
Сырые и `*_full` файлы не используются для выбора порогов: в них повторяются
одни и те же шаблоны. `data/grouped_val_unique.csv` (группировка по точному
тексту) тоже исключён: он ещё содержит пересечения нормализованных шаблонов с
train/test (21/24/21), то есть не защищён от утечки повторов.

## Аудит порогов

| Порог | Где задан | Текущее значение | Датасет калибровки | Статус и обоснование |
|---|---|---|---|---|
| `CLASSIFIER_CONFIDENCE_THRESHOLD` | `pipeline/classification/config.py` | `0.5` | `data/template_val_unique.csv` (`load_holdout_split().val`) | Основной классификатор: выбран по grouped val. `TAXONOMY_CONFIDENCE_CAP = threshold - 0.01` (`pipeline/classification/taxonomy.py`) производный и пересчитывается вместе с ним. |
| `answerability-head.json` BGE-M3 threshold | `data/rag/gpb58/answerability-head.json` | `0.5103469858914907` | GPB-58 calibration split (`data/rag/gpb58/answerability_*`, 25 положительных / 62 отрицательных) | **Grouped val не применим:** в нём нет gold-чанка/разметки источника ответа, есть только метки классификатора. Специальная разметка GPB-58 содержит train/calibration/test/final; порог выбран только на calibration (максимум покрытия при 0 неверных источниках и ≤5% ложных допусков), test/final отложены. Обосновано протоколом `data/rag/gpb58/README.md`. |
| `answerability-head-user2.json` threshold | `data/rag/gpb58/answerability-head-user2.json` | `0.8314122425416424` | GPB-58 calibration split, retrieval USER2-small | Та же специальная разметка и тот же протокол выбора; grouped val не содержит gold-источников. Голова калибровалась после поиска/реранкера USER2; Test/Final использованы отдельно. Качество ниже BGE-M3 (Test: 38/102 правильных, 1/90 ложных, 2 неверных; Final: 16/30, 0/30, 0). |
| `MANIFEST["injection"]["threshold"]` | `pipeline/agent_intake/safety_manifest.json` | `0.4457395358684708` | `data/safety_benchmark.jsonl`, split `calibration` (84 примера, 42 безопасных контроля) | **Grouped val не применим:** в нём нет разметки угроз PI/токсичности. Специальная разметка безопасности с парами и семьями; порог выбран `scripts/compare_safety.py` при бюджете ≤5% новых ложных срабатываний; test (140) был отложен, доменные и внешние данные исключены из выбора. |
| `MANIFEST["toxicity"]["threshold"]` | `pipeline/agent_intake/safety_manifest.json` | `0.7310596704483032` | то же | То же, выбирается совместно с injection на calibration split. |
| `MANIFEST["toxicity"]["threat_threshold"]` | `pipeline/agent_intake/safety_manifest.json` | `0.10759410634636879` | то же | Порог сигнала threat для Smaug на той же калибровке. |
| `MANIFEST["toxicity"]["directed_insult_threshold"]` | `pipeline/agent_intake/safety_manifest.json` | `0.5` | не калибровался | **Открытый вопрос:** фиксированный консервативный порог направленного оскорбления, не выбирается `compare_safety.py`; для калибровки нужна отдельная разметка направленных оскорблений, grouped val её не содержит. Зафиксировано без изменения, чтобы не менять safety-поведение без отдельного прогона. |
| `AGENT_FAQ_CACHE_THRESHOLD` (`DEFAULT_SIMILARITY_THRESHOLD`) | `pipeline/retrieval/faq_cache.py` | `0.95` | не калибровался | **Открытый вопрос:** grouped val состоит из уникальных запросов и не содержит пар «похожий запрос → тот же проверенный FAQ-ответ»; поэтому 0.95 — эвристический консервативный порог из тестового сценария кэша. Нужна отдельная парная разметка FAQ-перефраз для калибровки. |
| `LARGE_AMOUNT_THRESHOLD` | `pipeline/orchestrator/entities.py` | `100000` RUB | не калибруется | Детерминированное бизнес-правило маршрутизации (крупная сумма), не статистический порог. |
| Keyword fallback confidences | `pipeline/orchestrator/classification.py` | `0.9 / 0.6 / 0.2` | не калибруется | Заглушка `keyword_stub` при отсутствии ML-артефакта; рабочий режим требует `SklearnClassifier`. |
| `MAX_BATCH_RECORDS`, `MAX_ENTRIES`, CRM retry/failure limits, spam/status limits | `pipeline/agent_intake/*`, `pipeline/retrieval/faq_cache.py` | `500`, `1024`, `3`, и т.п. | не калибруются | Инженерные лимиты и операционные предохранители, не пороги качества модели. |
| `golden_macro_f1`, `adversarial_decision_accuracy` | `config/release_baseline*.json` | `0.889` / `0.8625` (rules-only: `0.8884667338254548`) | `data/synthetic_test.csv`, `data/adversarial_test.csv` | CI-гейты релизного бенчмарка, а не runtime-порог классификатора/RAG; описаны в `docs/release-benchmark.md` и не переносятся на grouped val. |
| `score_scale` голов answerability | `data/rag/gpb58/answerability-head*.json` | `5.0` | обучающий split головы | Масштаб признака логистической головы, а не решающий порог; фиксируется при обучении. |

## Калибровка classifier threshold на grouped val

Скрипт: `scripts/calibrate_thresholds.py`. Он запускает локальный граф
(`IntakeService`, обученный `artifacts/classifier.pkl`, `AGENT_SAFETY_MODE=rules_only`,
без RAG и без внешней LLM) на `template_val_unique.csv` и считает:
macro-F1 (среднее по `category`, `subcategory`, `complexity`, `priority`),
долю эскалаций, долю L2 (прокси для будущего вызова тяжёлой LLM), долю
фактических вызовов тяжёлой LLM, стоимость и latency.

```sh
PYTHONPATH=. python -m scripts.calibrate_thresholds \
  --output results/grouped_val_threshold_calibration.json
```

Результат на grouped val (70 строк, 6 шаблонов; все 70 дошли до классификации):

| threshold | macro-F1 (classified) | macro-F1 (non-escalated) | escalation share | L2 route share | heavy LLM share | cost RUB | latency p50 / p95 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.819 | 0.865 | 0.900 | 0.100 | 0 | 0 | 24.8 / 27.2 ms |
| 0.40 | 0.819 | 1.000 | 0.914 | 0.086 | 0 | 0 | 23.9 / 27.9 ms |
| **0.50** | **0.819** | **1.000** | **0.914** | **0.086** | **0** | **0** | **24.6 / 27.0 ms** |
| 0.60 | 0.819 | 1.000 | 0.914 | 0.086 | 0 | 0 | 24.3 / 26.9 ms |
| 0.70 | 0.819 | 1.000 | 0.914 | 0.086 | 0 | 0 | 24.8 / 28.7 ms |
| 0.80 | 0.819 | 1.000 | 0.914 | 0.086 | 0 | 0 | 24.0 / 27.6 ms |
| 0.90 | 0.819 | 1.000 | 0.914 | 0.086 | 0 | 0 | 24.2 / 27.1 ms |
| 0.98 | 0.819 | 0.000 | 1.000 | 0.000 | 0 | 0 | 24.8 / 28.4 ms |

Порог `0.5` лежит в устойчивом плато `0.4–0.9`: на val решения и macro-F1
совпадают. Сохранён рабочий дефолт `0.5`; `0.98` уже отправляет все запросы в
эскалацию. Val маленький и смещённый по классам (54 из 70 — `fraud_security`),
поэтому выводы ограничены; это явно отражено в отчёте.

### Однократная финальная оценка на test

`data/template_test_unique.csv` при выбранном пороге `0.5` прогнан один раз
после фиксации порога на val: 88 строк, 73 дошли до классификатора, 68
эскалаций (77.3%), 20 L2 (22.7%), 0 AUTO; 15 строк отсеяны правилами
безопасности до классификации. macro-F1 на 73 классифицированных строках —
`1.0` по всем четырём целям; тяжёлая LLM не вызывалась (0%, cost 0₽), latency
локального графа p50 ≈ 24.7 мс / p95 ≈ 28.7 мс. Повторно использовать test для
подбора порога нельзя.

## Что не калибруется на grouped val

- **RAG answerability**: нужна разметка правильного чанка/источника; используется
  отдельный GPB-58 набор `data/rag/gpb58/answerability_*` с calibration split и
  отложенными test/final. Обоснование: в grouped val есть только метки
  классификатора; без gold-источника нельзя посчитать ложные допуски источников.
- **Safety**: нужна разметка угроз PI/токсичности; используется
  `data/safety_benchmark.jsonl` split `calibration` (84), `safety_original_annotations.csv`
  (41 шаблон) — только диагностика и исключён из выбора порогов; внешние наборы
  также исключены из выбора.
- **FAQ cache**: нужна парная разметка перефразированных запросов с одним
  проверенным FAQ-ответом; в grouped val её нет. `0.95` оставлен как
  консервативный дефолт и отмечен как требующий отдельной калибровки.
- **Детерминированные правила и лимиты**: бизнес-порог крупной суммы, лимиты
  batch/кэша/CRM/спама не являются статистическими порогами качества.

## Находки для тикета

1. Classifier threshold проверен на grouped val; `0.5` подтверждён как точка в
   устойчивом плато, test использован один раз.
2. RAG и safety-пороги калибруются на специальных размеченных датасетах;
   grouped val для них неприменим, причины и протоколы зафиксированы выше.
3. `AGENT_FAQ_CACHE_THRESHOLD=0.95` и
   `directed_insult_threshold=0.5` не имеют подтверждённой калибровки — это
   открытые пункты, требующие отдельных размеченных наборов.
