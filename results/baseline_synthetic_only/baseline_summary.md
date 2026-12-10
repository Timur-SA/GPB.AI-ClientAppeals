# Бейзлайн NLP-классификатора

- Режим замера: `core` (только уникальные шаблоны).
- Протокол: `cv` (детальные отчёты — `cv`, на уровне шаблонов).
- Обучение: `synthetic`, синтетика 359 строк, seed = 42.
- Дедупликация обучения: включена.
- Очищенный исходный датасет: 844 строк, 41 шаблонов.
- Нормализация PII: включена.
- Признаки: только текст, без CRM-контекста.
- Кросс-валидация: 5 фолдов по шаблонам, OOF на всех строках.

## Сводка по моделям

| model | target | eval_set | unit | n | macro_f1 | macro_f1_std | accuracy |
|---|---|---|---|---|---|---|---|
| svc | category | cv | templates | 41 | 0.9090 | 0.1408 | 0.9024 |
| logreg | category | cv | templates | 41 | 0.9090 | 0.1408 | 0.9024 |
| nb | category | cv | templates | 41 | 0.9035 | 0.1096 | 0.9024 |
| dummy | category | cv | templates | 41 | 0.0136 | 0.0360 | 0.0732 |
| svc | subcategory | cv | templates | 41 | 0.8383 | 0.0779 | 0.8780 |
| logreg | subcategory | cv | templates | 41 | 0.8467 | 0.0813 | 0.8780 |
| nb | subcategory | cv | templates | 41 | 0.7867 | 0.1273 | 0.8293 |
| dummy | subcategory | cv | templates | 41 | 0.0024 | 0.0166 | 0.0244 |
| svc | complexity | cv | templates | 41 | 0.8426 | 0.1241 | 0.8049 |
| logreg | complexity | cv | templates | 41 | 0.8426 | 0.1241 | 0.8049 |
| nb | complexity | cv | templates | 41 | 0.9213 | 0.0878 | 0.9024 |
| dummy | complexity | cv | templates | 41 | 0.1697 | 0.0610 | 0.3415 |
| svc | priority | cv | templates | 41 | 0.9028 | 0.0947 | 0.9024 |
| logreg | priority | cv | templates | 41 | 0.9373 | 0.0736 | 0.9268 |
| nb | priority | cv | templates | 41 | 0.9127 | 0.1112 | 0.9024 |
| dummy | priority | cv | templates | 41 | 0.1583 | 0.1573 | 0.4634 |

## Модель для детальных отчётов

- category: `logreg`
- subcategory: `logreg`
- complexity: `nb`
- priority: `logreg`

Модель выбрана по `macro_f1` на шаблонах, протокол `cv`.
`unit` = `templates` — основная оценка (один представитель шаблона);
`unit` = `rows` — замер для презентации, взвешен по частоте копий.
