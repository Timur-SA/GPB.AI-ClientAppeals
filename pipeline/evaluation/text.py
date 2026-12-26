"""Нормализация текста обращения для признаков NLP-моделей.

Маски PII в датасете уже обезличивают, но записывают по-разному
(«**** 3047», «40817***1234», суммы, даты). Для признаков все варианты
сводятся к одному нейтральному токену: номер карты не должен быть сигналом
класса, а один и тот же шаблон текста должен давать один вектор.

Это не слой маскирования агента (``pipeline.agent_intake.tools.MASK_CONTACTS``):
там сохраняется ``mask_map`` для восстановления текста, здесь значение
отбрасывается намеренно.
"""

from __future__ import annotations

import re
from unicodedata import normalize

# Порядок важен: счёт (40817***1234) проверяется раньше карты (**** 1234),
# иначе он частично совпадёт с шаблоном карты.
PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b\d{2}[./]\d{2}[./]\d{4}\b"), " <date> "),
    (re.compile(r"\b\d{5}\*+\d{4}\b"), " <account> "),
    (re.compile(r"\*{2,}\s*\d{4}\b"), " <card> "),
    (re.compile(r"(?:\+7|8)[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}\b"), " <phone> "),
    (re.compile(r"[\w.+-]+@[\w.-]+\.\w+"), " <email> "),
    (re.compile(r"\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?\s*(?:₽|руб\.?)"), " <sum> "),
    (re.compile(r"\b\d{4,}\b"), " <num> "),
)

WHITESPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Возвращает текст в нижнем регистре с обезличенными масками и пробелами.

    Результат устойчив к замене номера карты, суммы, даты и телефона: два
    обращения с одинаковой формулировкой и разными реквизитами дают одну
    строку. Это позволяет группировать тексты по шаблонам, не смешивая
    разные формулировки, и строить разбиение без утечки.
    """
    # Preserve ё in the learned classifier vocabulary.
    result = normalize("NFKC", str(text)).lower()
    for pattern, replacement in PII_PATTERNS:
        result = pattern.sub(replacement, result)
    return WHITESPACE.sub(" ", result).strip()
