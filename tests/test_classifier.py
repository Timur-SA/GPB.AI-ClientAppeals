from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import numpy as np
import pandas as pd
import pytest
from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.tickets import TicketRepository
from pipeline.classification.factory import default_classifier
from pipeline.classification.features import (
    FEATURE_COLUMNS,
    FeatureLeakageError,
    assert_no_target_leakage,
)
from pipeline.classification.model import (
    ClassifierArtifact,
    ModelNotAvailable,
    SklearnClassifier,
    load_artifact,
    save_artifact,
    train_classifier,
)
from pipeline.classification.sentiment import detect_sentiment
from pipeline.classification.taxonomy import apply_taxonomy, validate_pair
from pipeline.DataModels import (
    PENDING_DECISION,
    AgentState,
    Channel,
    Classification,
    Complexity,
    Priority,
    Sentiment,
)
from pipeline.orchestrator.build import build_graph
from pipeline.orchestrator.classification import Classifier, KeywordClassifier

TRAIN_FRAME = pd.DataFrame(
    {
        "text": [
            "Где взять выписку по счёту",
            "Нужна выписка за месяц",
            "Заблокировали карту",
            "Карта заблокирована",
            "Мошенники украли деньги",
            "Перевод не пришёл",
            "Хочу открыть вклад",
            "Досрочно погасить кредит",
        ],
        "category": [
            "account_info",
            "account_info",
            "cards",
            "cards",
            "fraud_security",
            "payments_transfers",
            "deposits",
            "credits",
        ],
        "subcategory": [
            "balance_statement",
            "balance_statement",
            "card_blocked",
            "card_blocked",
            "fraud_report",
            "transfer_failed",
            "deposit_rate",
            "loan_payment",
        ],
        "complexity": [
            "simple",
            "simple",
            "complex",
            "complex",
            "escalation",
            "complex",
            "simple",
            "complex",
        ],
        "priority": [
            "normal",
            "low",
            "high",
            "normal",
            "critical",
            "high",
            "low",
            "normal",
        ],
    }
)


def test_invalid_category_subcategory_pair_is_downgraded() -> None:
    classification = Classification(
        category="cards",
        subcategory="balance_statement",
        complexity=Complexity.SIMPLE,
        priority=Priority.NORMAL,
        confidence=0.9,
        source="test",
    )

    result = apply_taxonomy(classification)

    assert result.subcategory is None
    assert result.taxonomy_valid is False
    assert result.confidence <= 0.49


def test_unknown_category_becomes_other() -> None:
    classification = Classification(
        category="investments",
        subcategory="brokerage",
        complexity=Complexity.SIMPLE,
        priority=Priority.LOW,
        confidence=0.8,
        source="test",
    )

    result = apply_taxonomy(classification)

    assert result.category == "other"
    assert result.taxonomy_valid is False
    assert result.confidence <= 0.49


def test_valid_pair_is_preserved() -> None:
    subcategory, confidence, valid = validate_pair("cards", "card_blocked", 0.8)

    assert (subcategory, confidence, valid) == ("card_blocked", 0.8, True)


def test_sentiment_is_detected() -> None:
    assert detect_sentiment("Спасибо, всё отлично") is Sentiment.POSITIVE
    assert detect_sentiment("Не работает приложение, верните деньги") is Sentiment.NEGATIVE
    assert detect_sentiment("Где посмотреть выписку") is Sentiment.NEUTRAL
    assert detect_sentiment("   ") is Sentiment.UNKNOWN


def test_target_columns_cannot_be_used_as_features() -> None:
    assert FEATURE_COLUMNS == ("norm_text",)
    with pytest.raises(FeatureLeakageError):
        assert_no_target_leakage(("norm_text", "resolution_type"))


def test_training_roundtrip_and_schema(tmp_path: Path) -> None:
    artifact = train_classifier(TRAIN_FRAME)
    path = tmp_path / "classifier.pkl"
    save_artifact(artifact, path)

    classifier = SklearnClassifier(path)
    result = classifier.classify("Где взять выписку по счёту", None)

    assert result.source == "sklearn"
    assert result.sentiment is Sentiment.NEUTRAL
    assert 0 <= result.confidence <= 1
    assert result.taxonomy_valid is True
    assert classifier.model_version.startswith("sklearn-v2")
    assert classifier.artifact.trained_rows == len(TRAIN_FRAME)


def test_broken_artifact_raises(tmp_path: Path) -> None:
    path = tmp_path / "broken.pkl"
    path.write_bytes(b"not a pickle")

    with pytest.raises(ModelNotAvailable):
        load_artifact(path)
    with pytest.raises(ModelNotAvailable):
        SklearnClassifier(path)


def test_missing_artifact_falls_back_to_keyword_classifier(tmp_path: Path) -> None:
    classifier = default_classifier(tmp_path / "missing.pkl")

    assert isinstance(classifier, KeywordClassifier)
    assert classifier.source == "keyword_stub"


def test_default_classifier_reads_env_when_module_default_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = train_classifier(TRAIN_FRAME)
    path = tmp_path / "classifier.pkl"
    save_artifact(artifact, path)
    monkeypatch.setattr("pipeline.classification.factory.DEFAULT_ARTIFACT", None)
    monkeypatch.setenv("CLASSIFIER_ARTIFACT", str(path))

    classifier = default_classifier()

    assert isinstance(classifier, SklearnClassifier)


def make_state(text: str) -> AgentState:
    return AgentState(
        request_id=str(uuid4()),
        channel=Channel.WEB_CHAT,
        client_id="test-client",
        attachments_meta=[],
        timestamp=datetime(2026, 12, 11, 12, 0, tzinfo=UTC),
        history=[],
        text_raw=text,
        text_model=text,
        mask_map={},
        decision=PENDING_DECISION,
        reasons=[],
    )


def run_with_classifier(tmp_path: Path, classifier: Classifier, text: str) -> AgentState:
    path = tmp_path / "agent.sqlite3"
    history = SQLiteHistory(path)
    history.initialize()
    graph = build_graph(
        history=history,
        crm=MockCRM(),
        tickets=TicketRepository(path),
        classifier=classifier,
    )
    return graph.run(make_state(text))


class LowConfidenceClassifier:
    def classify(self, text: str, context: object = None) -> Classification:
        return Classification(
            category="account_info",
            subcategory="balance_statement",
            complexity=Complexity.SIMPLE,
            priority=Priority.NORMAL,
            sentiment=Sentiment.NEUTRAL,
            confidence=0.1,
            source="test",
        )


class OutOfDomainClassifier:
    def classify(self, text: str, context: object = None) -> Classification:
        return Classification(
            category="other",
            subcategory="ambiguous",
            complexity=Complexity.COMPLEX,
            priority=Priority.NORMAL,
            sentiment=Sentiment.NEUTRAL,
            confidence=0.9,
            source="test",
        )


class InvalidTaxonomyClassifier:
    def classify(self, text: str, context: object = None) -> Classification:
        return Classification(
            category="cards",
            subcategory=None,
            complexity=Complexity.SIMPLE,
            priority=Priority.NORMAL,
            sentiment=Sentiment.NEUTRAL,
            confidence=0.9,
            taxonomy_valid=False,
            source="test",
        )


def test_low_confidence_goes_to_human(tmp_path: Path) -> None:
    final = run_with_classifier(tmp_path, LowConfidenceClassifier(), "Где взять выписку?")

    assert final.decision == "escalated"
    assert final.reasons == ["low_confidence"]


def test_out_of_taxonomy_goes_to_human(tmp_path: Path) -> None:
    final = run_with_classifier(tmp_path, OutOfDomainClassifier(), "Где взять выписку?")

    assert final.decision == "escalated"
    assert final.reasons == ["out_of_domain"]


def test_invalid_category_subcategory_pair_goes_to_human_even_if_confident(
    tmp_path: Path,
) -> None:
    final = run_with_classifier(tmp_path, InvalidTaxonomyClassifier(), "Где взять выписку?")

    assert final.decision == "escalated"
    assert final.reasons == ["low_confidence"]


@pytest.mark.parametrize(
    "text",
    [
        "Верните деньги",
        "Оформите возврат",
        "Спишите комиссию",
        "Разблокируйте карту",
        "Нужно изменение лимита",
    ],
)
def test_financial_action_overrides_confident_simple_prediction(tmp_path: Path, text: str) -> None:
    class ConfidentSimpleClassifier:
        def classify(self, text: str, context: object = None) -> Classification:
            return Classification(
                category="cards",
                subcategory="card_delivery",
                complexity=Complexity.SIMPLE,
                priority=Priority.LOW,
                confidence=0.99,
                source="test",
            )

    final = run_with_classifier(tmp_path, ConfidentSimpleClassifier(), text)

    assert final.decision == "escalated"
    assert final.reasons == ["financial_action"]
    assert final.ticket_queue == "human_review"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Я недоволен", Sentiment.NEGATIVE),
        ("я не доволен обслуживанием", Sentiment.NEGATIVE),
        ("пользоваться приложением неудобно", Sentiment.NEGATIVE),
        ("приложением удобно пользоваться", Sentiment.POSITIVE),
        ("спасибо, но не работает", Sentiment.NEGATIVE),
        ("не очень удобно", Sentiment.NEGATIVE),
        ("не самый лучший сервис", Sentiment.NEGATIVE),
        ("неплохо", Sentiment.POSITIVE),
        ("не плохо", Sentiment.POSITIVE),
        ("Где посмотреть выписку", Sentiment.NEUTRAL),
    ],
)
def test_sentiment_handles_negation(text: str, expected: Sentiment) -> None:
    assert detect_sentiment(text) is expected


class _FakePipeline:
    def __init__(self, prediction: str, probabilities: list[float] | None = None) -> None:
        self.prediction = prediction
        self.probabilities = probabilities
        self.named_steps = {"clf": self}

    def predict(self, texts: np.ndarray) -> np.ndarray:
        return np.full(len(texts), self.prediction)

    def predict_proba(self, texts: np.ndarray) -> np.ndarray:
        assert self.probabilities is not None
        return np.tile(np.array(self.probabilities), (len(texts), 1))


def test_sklearn_low_confidence_falls_back_to_keyword_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = ClassifierArtifact(
        pipelines=cast(
            Any,
            {
                "category": _FakePipeline("account_info", [0.2, 0.1]),
                "subcategory": _FakePipeline("balance_statement"),
                "complexity": _FakePipeline("simple"),
                "priority": _FakePipeline("low"),
            },
        ),
        model_names={},
        taxonomy={},
        version=2,
        trained_rows=1,
    )
    monkeypatch.setattr("pipeline.classification.model.load_artifact", lambda _: artifact)

    classifier = SklearnClassifier(tmp_path / "classifier.pkl")
    result = classifier.classify("Где взять выписку по счету", None)

    assert result.source == "sklearn"
    assert result.category == "account_info"
    assert result.subcategory == "balance_statement"
    assert result.confidence == 0.9


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("Как настроить автоплатёж?", "payments_transfers"),
        ("Застрахованы ли мои средства?", "deposits"),
        ("Как начисляется кэшбэк?", "cards"),
    ],
)
def test_keyword_classifier_normalizes_yo_and_faq_terms(text: str, category: str) -> None:
    result = KeywordClassifier().classify(text, None)

    assert result.category == category
    assert result.confidence >= 0.5
