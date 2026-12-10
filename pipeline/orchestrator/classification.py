from typing import Protocol

from pipeline.classification.sentiment import detect_sentiment
from pipeline.classification.taxonomy import apply_taxonomy
from pipeline.DataModels import Classification, Complexity, CRMClientContext, Priority


class Classifier(Protocol):
    def classify(self, text: str, context: CRMClientContext | None) -> Classification: ...


CATEGORY_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("fraud_security", "fraud_report", ("мошен", "украл", "взлом", "потерял карт", "списал")),
    ("complaint", "service_complaint", ("жалоб", "претензи", "некомпетент", "безобраз")),
    ("cards", "card_blocked", ("карт", "блокир", "лимит")),
    ("payments_transfers", "sbp_limit", ("сбп", "перевод", "платеж")),
    ("credits", "loan_payment", ("кредит", "ипотек", "займ", "погаш", "досрочн")),
    ("deposits", "deposit_rate", ("вклад", "накопительн", "процент", "ставк")),
    (
        "dbo_tech",
        "app_error",
        ("приложен", "вход", "пароль", "смс", "sms", "push", "ошибк", "не работает"),
    ),
    ("account_info", "balance_statement", ("выписк", "баланс", "остаток", "счет")),
    ("tariffs_fees", "fee_dispute", ("тариф", "комисси", "обслуживан")),
)

ESCALATION_CATEGORIES = frozenset({"fraud_security", "complaint"})
FINANCIAL_MARKERS = ("верните", "возврат", "спишите", "разблокир", "изменение лимит")
COMPLEX_MARKERS = ("досрочн", "реструктуриз", "спор", "ошибочн", "двойн", "не приход")
HIGH_PRIORITY_MARKERS = ("блокир", "мошен", "украл", "срочно", "списал")


class KeywordClassifier:
    source = "keyword_stub"

    def classify(self, text: str, context: CRMClientContext | None) -> Classification:
        folded = text.casefold()
        matches = [
            (category, subcategory)
            for category, subcategory, keywords in CATEGORY_RULES
            if any(keyword in folded for keyword in keywords)
        ]

        if matches:
            category, subcategory = matches[0]
            confidence = 0.9 if len(matches) == 1 else 0.6
        else:
            category, subcategory, confidence = "other", None, 0.2

        if category in ESCALATION_CATEGORIES or any(
            marker in folded for marker in FINANCIAL_MARKERS
        ):
            complexity = Complexity.ESCALATION
        elif any(marker in folded for marker in COMPLEX_MARKERS):
            complexity = Complexity.COMPLEX
        else:
            complexity = Complexity.SIMPLE

        if category == "fraud_security":
            priority = Priority.CRITICAL
        elif any(marker in folded for marker in HIGH_PRIORITY_MARKERS):
            priority = Priority.HIGH
        else:
            priority = Priority.NORMAL

        return apply_taxonomy(
            Classification(
                category=category,
                subcategory=subcategory,
                complexity=complexity,
                priority=priority,
                sentiment=detect_sentiment(text),
                confidence=confidence,
                source="keyword_stub",
            )
        )
