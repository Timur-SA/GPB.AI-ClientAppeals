# Проверочный batch комплекта S4-07

`predictions.csv` получен через реальный HTTP `POST /v1/batch` из чистого клона.
Профиль: development, обученный sklearn-классификатор, доверенные профили CRM,
rules-only safety, без RAG, grounding и LLM. Это проверка текущей поставки;
итоговый исторический ML-замер S4-05 находится в `docs/sprint4-report.md`.

- `predictions.csv` — по одной строке на каждый из 1999 поставляемых ID.
- `per-class.csv` — precision, recall, F1 и support для всех четырёх меток.
- `summary.json` — ревизия, настройки, окружение, контрольные суммы и знаменатели.
- `source-checksums.json` — фактические CRLF-хеши исходников проверенного клона
  и соответствующие хеши LF-файлов в итоговой поставке.

Набор неполный: отсутствует `REQ-100885`; в summary указано `complete=false`.
Пустые классификационные поля после остановки safety остаются ошибками оценки.
Повторы и группы, встречавшиеся в обучении, не являются независимым test-набором.

Воспроизведение из корня проекта в Python 3.14-окружении с зависимостями
`requirements-submission.txt`:

```sh
python -m scripts.build_submission --allow-incomplete --output-dir results/submission-recheck
```

Человекочитаемый [отчёт](../../docs/submission-report.md),
[процедура сдачи](../../docs/submission.md) и
[протокол проверок](../../docs/submission-verification.md).
