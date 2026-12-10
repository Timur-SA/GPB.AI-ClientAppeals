# Бейзлайн NLP-классификатора

- Режим замера: `presentation` (основная метрика — шаблоны; cleaned/raw — только для презентации).
- Протокол: `cv` (детальные отчёты — `cv`, на уровне шаблонов).
- Обучение: `both`, синтетика 359 строк, seed = 42.
- Дедупликация обучения: включена.
- Очищенный исходный датасет: 844 строк, 41 шаблонов.
- Нормализация PII: включена.
- Признаки: только текст, без CRM-контекста.
- Кросс-валидация: 5 фолдов по шаблонам, OOF на всех строках.
- Презентация: `cleaned` — 844 строк, `raw` — 1805 строк. Интервал на этих уровнях фиктивно узкий: это те же предсказания шаблонов, размноженные по частоте копий.

## Сводка по моделям

| model | target | eval_set | unit | n | macro_f1 | macro_f1_std | accuracy |
|---|---|---|---|---|---|---|---|
| svc | category | cv | templates | 41 | 0.9031 | 0.1408 | 0.9024 |
| svc | category | cleaned | rows | 844 | 0.9138 | — | 0.8863 |
| svc | category | raw | rows | 1805 | 0.9143 | — | 0.9319 |
| logreg | category | cv | templates | 41 | 0.8849 | 0.1486 | 0.8780 |
| logreg | category | cleaned | rows | 844 | 0.8839 | — | 0.8223 |
| logreg | category | raw | rows | 1805 | 0.8870 | — | 0.8942 |
| nb | category | cv | templates | 41 | 0.9035 | 0.1096 | 0.9024 |
| nb | category | cleaned | rows | 844 | 0.9043 | — | 0.8626 |
| nb | category | raw | rows | 1805 | 0.9064 | — | 0.9130 |
| dummy | category | cv | templates | 41 | 0.0189 | 0.0236 | 0.0488 |
| dummy | category | cleaned | rows | 844 | 0.0123 | — | 0.0296 |
| dummy | category | raw | rows | 1805 | 0.0183 | — | 0.0388 |
| svc | subcategory | cv | templates | 41 | 0.7967 | 0.1449 | 0.8293 |
| svc | subcategory | cleaned | rows | 844 | 0.7940 | — | 0.7666 |
| svc | subcategory | raw | rows | 1805 | 0.7782 | — | 0.8416 |
| logreg | subcategory | cv | templates | 41 | 0.7817 | 0.1096 | 0.8049 |
| logreg | subcategory | cleaned | rows | 844 | 0.7936 | — | 0.7654 |
| logreg | subcategory | raw | rows | 1805 | 0.7651 | — | 0.8166 |
| nb | subcategory | cv | templates | 41 | 0.7636 | 0.1394 | 0.8293 |
| nb | subcategory | cleaned | rows | 844 | 0.7759 | — | 0.8649 |
| nb | subcategory | raw | rows | 1805 | 0.7516 | — | 0.8526 |
| dummy | subcategory | cv | templates | 41 | 0.0000 | 0.0000 | 0.0000 |
| dummy | subcategory | cleaned | rows | 844 | 0.0000 | — | 0.0000 |
| dummy | subcategory | raw | rows | 1805 | 0.0000 | — | 0.0000 |
| svc | complexity | cv | templates | 41 | 0.9085 | 0.0653 | 0.9024 |
| svc | complexity | cleaned | rows | 844 | 0.9306 | — | 0.9360 |
| svc | complexity | raw | rows | 1805 | 0.8698 | — | 0.8803 |
| logreg | complexity | cv | templates | 41 | 0.8885 | 0.0634 | 0.8780 |
| logreg | complexity | cleaned | rows | 844 | 0.9156 | — | 0.9206 |
| logreg | complexity | raw | rows | 1805 | 0.8438 | — | 0.8460 |
| nb | complexity | cv | templates | 41 | 0.9285 | 0.0649 | 0.9268 |
| nb | complexity | cleaned | rows | 844 | 0.9317 | — | 0.9372 |
| nb | complexity | raw | rows | 1805 | 0.8867 | — | 0.9019 |
| dummy | complexity | cv | templates | 41 | 0.1697 | 0.0610 | 0.3415 |
| dummy | complexity | cleaned | rows | 844 | 0.1338 | — | 0.2512 |
| dummy | complexity | raw | rows | 1805 | 0.1387 | — | 0.2626 |
| svc | priority | cv | templates | 41 | 0.9373 | 0.0736 | 0.9268 |
| svc | priority | cleaned | rows | 844 | 0.9428 | — | 0.9467 |
| svc | priority | raw | rows | 1805 | 0.9497 | — | 0.9452 |
| logreg | priority | cv | templates | 41 | 0.9189 | 0.0797 | 0.9024 |
| logreg | priority | cleaned | rows | 844 | 0.9284 | — | 0.9313 |
| logreg | priority | raw | rows | 1805 | 0.9185 | — | 0.9108 |
| nb | priority | cv | templates | 41 | 0.8911 | 0.0974 | 0.8780 |
| nb | priority | cleaned | rows | 844 | 0.9227 | — | 0.9301 |
| nb | priority | raw | rows | 1805 | 0.9049 | — | 0.9003 |
| dummy | priority | cv | templates | 41 | 0.1583 | 0.1573 | 0.4634 |
| dummy | priority | cleaned | rows | 844 | 0.1495 | — | 0.4265 |
| dummy | priority | raw | rows | 1805 | 0.1738 | — | 0.5330 |

## Модель для детальных отчётов

- category: `nb`
- subcategory: `svc`
- complexity: `nb`
- priority: `svc`

Модель выбрана по `macro_f1` на шаблонах, протокол `cv`.
`unit` = `templates` — основная оценка (один представитель шаблона);
`unit` = `rows` — замер для презентации, взвешен по частоте копий.
