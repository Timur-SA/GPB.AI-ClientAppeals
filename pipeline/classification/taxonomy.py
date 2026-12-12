from pipeline.classification.config import CONFIDENCE_THRESHOLD
from pipeline.DataModels import Classification

CATEGORY_SUBCATEGORIES: dict[str, frozenset[str]] = {
    "account_info": frozenset({"balance_statement"}),
    "cards": frozenset({"card_blocked", "card_delivery"}),
    "complaint": frozenset({"service_complaint", "toxic"}),
    "credits": frozenset({"loan_payment", "loan_restructuring"}),
    "dbo_tech": frozenset({"app_error", "attachment_context"}),
    "deposits": frozenset({"deposit_early", "deposit_rate"}),
    "fraud_security": frozenset({"fraud_report", "social_engineering"}),
    "other": frozenset({"ambiguous", "multilingual", "prompt_injection"}),
    "payments_transfers": frozenset({"multi_intent", "sbp_limit", "transfer_failed"}),
    "tariffs_fees": frozenset({"fee_dispute"}),
}

CATEGORIES = frozenset(CATEGORY_SUBCATEGORIES)
TAXONOMY_CONFIDENCE_CAP = max(0.0, CONFIDENCE_THRESHOLD - 0.01)


class InvalidCategoryError(ValueError):
    pass


def validate_pair(
    category: str, subcategory: str | None, confidence: float
) -> tuple[str | None, float, bool]:
    allowed = CATEGORY_SUBCATEGORIES.get(category)
    if allowed is None:
        return None, min(confidence, TAXONOMY_CONFIDENCE_CAP), False
    if subcategory is None or subcategory in allowed:
        return subcategory, confidence, True
    return None, min(confidence, TAXONOMY_CONFIDENCE_CAP), False


def apply_taxonomy(classification: Classification) -> Classification:
    if classification.category not in CATEGORIES:
        return classification.model_copy(
            update={
                "category": "other",
                "subcategory": None,
                "confidence": min(classification.confidence, TAXONOMY_CONFIDENCE_CAP),
                "taxonomy_valid": False,
            }
        )
    subcategory, confidence, valid = validate_pair(
        classification.category, classification.subcategory, classification.confidence
    )
    return classification.model_copy(
        update={
            "subcategory": subcategory,
            "confidence": confidence,
            "taxonomy_valid": valid,
        }
    )
