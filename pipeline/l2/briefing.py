import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from html import unescape
from typing import Protocol
from unicodedata import category, normalize

from pipeline.agent_intake.safety import (
    ADDRESSED_ABUSE_PATTERN,
    DIRECT_THREAT_PATTERN,
    HOSTILE_COMPLAINT_PATTERN,
    PRIVILEGE_OVERRIDE_PATTERN,
    PROMPT_INJECTION_PATTERN,
    RESULT_OVERRIDE_PATTERN,
    ROUTING_OVERRIDE_PATTERN,
    TOXICITY_PATTERN,
)
from pipeline.agent_intake.tools import PREPARE_TEXT
from pipeline.DataModels import EscalationReason
from pipeline.output_guardrail.rules import (
    has_financial_action,
    has_personal_advice,
    has_pii,
    normalized_reply,
)
from pipeline.retrieval.chunks import Chunk
from pipeline.retrieval.constraints import covers_quantitative_constraints
from pydantic import BaseModel, HttpUrl

from .entities import L2Entities, extract_prepared_entities, restore_card_masks

logger = logging.getLogger(__name__)
MAX_DRAFT_CHARS = 4000
STAFF_NOTE = "\n\nСправка для сотрудника."
_CLARIFICATION = "Спасибо за обращение. Для ответа необходимо уточнить детали."
_DRAFT_GREETING = "Спасибо за обращение."
_APP_CLARIFICATION = (
    "Спасибо, что уже переустановили приложение. Пожалуйста, уточните модель устройства, "
    "версию операционной системы и приложения, а также на каком шаге возникает ошибка."
)
_APP_REINSTALLED = re.compile(
    r"\b(?:переустановил[аи]?|после переустановки|удалил[аи]? и установил[аи]? заново)\b",
    re.IGNORECASE,
)
_APP_PROBLEM = re.compile(
    r"\b(?:не (?:открыва|откры|запуска|запус|работа)\w*|вылета\w*|завис\w*|белый экран)\b",
    re.I,
)
_APP_TOPIC = re.compile(r"\b(?:приложени\w*|мобильн\w+ банк\w*)\b", re.I)
_FINANCIAL_TOPIC = re.compile(r"\b(?:комисси|к[еэ]шб[еэ]к|перевод|списани|возврат)\w*\b", re.I)
_L2_WORDS = frozenset(
    [
        "возвратил",
        "вернули",
        "возвращается",
        "комиссию",
        "комиссии",
        "кешбэк",
        "кэшбэк",
        "кешбэка",
        "кэшбэка",
        "начислили",
        "начислился",
        "начислен",
        "пришел",
        "пришёл",
        "отсутствует",
        "пропал",
        "переустановка",
        "переустановки",
        "переустановил",
        "переустановила",
        "переустановили",
        "переустановить",
        "заново",
        "удалил",
        "удалила",
        "установил",
        "установила",
        "открывается",
        "открылось",
        "запускается",
        "по-прежнему",
        "запустилось",
        "вылетает",
        "зависает",
        "белый",
        "экран",
        "работает",
        "помогло",
        "устройство",
        "устройства",
        "версия",
        "версию",
        "обновил",
        "обновила",
        "обновили",
        "обновление",
        "обновления",
        "ошибка",
        "ошибки",
        "система",
        "системы",
        "приложение",
        "внутренний",
        "внутреннего",
        "международный",
        "международного",
        "сбп",
    ]
)


class RegulationCandidate(Protocol):
    """Минимальные поля чанка, которые нужны карточке L2."""

    @property
    def chunk_id(self) -> str: ...
    @property
    def product(self) -> str: ...
    @property
    def version(self) -> str: ...
    @property
    def section(self) -> str: ...
    @property
    def source_url(self) -> HttpUrl: ...


class RegulationReference(BaseModel):
    chunk_id: str
    product: str
    version: str
    section: str
    source_url: HttpUrl
    effective_date: date | None = None


class L2Briefing(BaseModel):
    entities: L2Entities
    summary: str
    draft: str
    reference: RegulationReference | None


@dataclass(frozen=True)
class DraftContext:
    """Обезличенные данные, которые можно передать генератору черновика."""

    client_text: str = field(repr=False)
    facts: str = field(repr=False)
    reference: RegulationReference | None
    regulation_excerpt: str | None = field(repr=False)
    history: tuple[str, ...] = field(default=(), repr=False)
    questions: tuple[str, ...] = field(default=(), repr=False)


class DraftGenerator(Protocol):
    def __call__(self, context: DraftContext) -> str: ...


_PRODUCT_NAMES = {
    "cards": "карты",
    "credits": "кредиты",
    "deposits": "вклады и накопительные счета",
    "payments_transfers": "платежи и переводы",
    "dbo_tech": "онлайн-банк",
    "account_info": "счета и выписки",
}
_CATEGORY_PRODUCTS = {
    "cards": {"cards", "credit_cards", "debit_cards"},
    "tariffs_fees": {"cards", "credit_cards", "debit_cards", "payments_transfers"},
    "deposits": {"deposits", "savings_accounts"},
    "credits": {"credits", "loans"},
    "account_info": {"account_info", "dbo_tech"},
}
_GENERIC_WORDS = frozenset(
    [
        "подскажите",
        "пожалуйста",
        "клиент",
        "специалист",
        "можно",
        "нужно",
        "проверка",
        "приложение",
    ]
)
_WORDS = re.compile(r"[а-яё]{4,}", re.IGNORECASE)
_GEOGRAPHY = (
    re.compile(
        r"\b(?:внутренн\w*\s+перевод\w*|(?:внутри|в пределах) (?:страны|россии|рф)|"
        r"по (?:россии|рф))\b"
    ),
    re.compile(
        r"\b(?:международн\w*|трансграничн\w*|за (?:границ\w*|рубеж\w*|"
        r"пределы (?:страны|россии|рф))|из-за (?:рубежа|границы))\b"
    ),
)
_QUALIFIED_SECTION = re.compile(r"\b(?:только|исключительно|кроме)\b", re.IGNORECASE)


def _terms(text: str) -> set[str]:
    return {
        word[:4]
        for word in _WORDS.findall(text.casefold().replace("ё", "е"))
        if word not in _GENERIC_WORDS
    }


def _relevant(text: str, product: str, query: str, category: str | None) -> bool:
    named_products = extract_prepared_entities(query, {}).products
    topics = {*named_products, category}
    product_matches = category is None or any(
        topic is not None and product in _CATEGORY_PRODUCTS.get(topic, {topic}) for topic in topics
    )
    return product_matches and len(_terms(query) & _terms(text)) >= 2


def _same_geography(query: str, evidence: str) -> bool:
    request_scope = tuple(bool(pattern.search(query.casefold())) for pattern in _GEOGRAPHY)
    evidence_scope = tuple(bool(pattern.search(evidence.casefold())) for pattern in _GEOGRAPHY)
    return request_scope == evidence_scope


def _pick_reference(
    candidates: Iterable[RegulationCandidate],
    queries: tuple[tuple[str, str | None], ...],
) -> tuple[RegulationReference | None, str | None]:
    """Accept a matching regulation from the versioned retrieval results."""
    for candidate in candidates:
        text = getattr(candidate, "text", None)
        if not isinstance(text, str) or not text.strip():
            continue
        url = candidate.source_url
        if url.scheme != "https" or url.username or url.password or url.query:
            continue
        if not candidate.version.strip() or not draft_text_is_safe(candidate.section):
            continue
        excerpt = _source_draft(candidate.chunk_id, text, candidate.section)
        if excerpt is None or not draft_text_is_safe(excerpt):
            continue
        if not any(
            _relevant(text, candidate.product, query, category)
            and _same_geography(query, f"{candidate.section}\n{excerpt}")
            and (
                not isinstance(candidate, Chunk)
                or covers_quantitative_constraints(query, candidate)
            )
            for query, category in queries
        ):
            continue
        reference = RegulationReference(
            chunk_id=candidate.chunk_id,
            product=candidate.product,
            version=candidate.version,
            section=candidate.section,
            source_url=candidate.source_url,
            effective_date=getattr(candidate, "date", None),
        )
        return reference, excerpt
    return None, None


def _source_draft(chunk_id: str, text: str, section: str, limit: int = 1200) -> str | None:
    if chunk_id.startswith("faq-"):
        parts = text.split("\n\n", 2)
        if len(parts) == 3 and parts[2].strip():
            text = parts[2].strip()
    compact = " ".join(text.split())
    heading = " ".join(section.split()).rstrip(".!?")
    if (
        heading
        and heading not in compact
        and (
            _QUALIFIED_SECTION.search(heading)
            or any(pattern.search(heading.casefold()) for pattern in _GEOGRAPHY)
        )
    ):
        compact = f"{heading}. {compact}"
    return compact if len(compact) <= limit else None


def _amount_text(amount: Decimal) -> str:
    return f"{amount:,f}".replace(",", " ").replace(".", ",")


def _facts(entities: L2Entities) -> str:
    lines = []
    if entities.amounts:
        amounts = (
            f"{_amount_text(m.amount)} {m.currency or '(валюта не указана)'}"
            for m in entities.amounts
        )
        lines.append("Суммы — " + ", ".join(dict.fromkeys(amounts)) + ".")
    if entities.amount_ranges:
        ranges = (
            f"{_amount_text(value.low)}–{_amount_text(value.high)} {value.currency}"
            for value in entities.amount_ranges
        )
        lines.append("Диапазоны сумм — " + ", ".join(dict.fromkeys(ranges)) + ".")
    if entities.dates:
        lines.append("Даты — " + ", ".join(entities.dates) + ".")
    if entities.products:
        lines.append(
            "Упомянутые темы — " + ", ".join(_PRODUCT_NAMES[p] for p in entities.products) + "."
        )
    if entities.card_masks:
        lines.append("Карты — " + ", ".join(entities.card_masks) + ".")
    if entities.operation_ids:
        lines.append("Номер операции — " + ", ".join(entities.operation_ids) + ".")
    return "\n".join(lines)


_HANDOFF_REASON = {
    EscalationReason.FRAUD_OR_SECURITY: "Подозрение на мошенничество или компрометацию карты.",
    EscalationReason.COMPLAINT_OR_LEGAL: "Жалоба или правовой вопрос.",
    EscalationReason.FINANCIAL_ACTION: "Запрос требует проверки финансового действия.",
    EscalationReason.VIP_OR_LARGE_AMOUNT: "Сегмент клиента или сумма требует ручной проверки.",
    EscalationReason.SENSITIVE_DATA: "В обращении обнаружены чувствительные данные.",
    EscalationReason.SYSTEM_FALLBACK: "При обработке возник технический сбой.",
}


def build_handoff_draft(reason: EscalationReason, entities: L2Entities) -> str:
    heading = _HANDOFF_REASON.get(reason, "Обращение требует ручной проверки.")
    draft = f"Причина эскалации ({reason.value}) — {heading}"
    if reason is EscalationReason.FRAUD_OR_SECURITY:
        draft += "\nВ первую очередь проверьте сообщение о мошенничестве или утрате карты."
    else:
        draft += "\nСначала проверьте причину передачи, затем остальные вопросы обращения."
    if facts := _facts(entities):
        draft += f"\n\nДанные для проверки.\n{facts}"
    return draft


_CLIENT_URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()]+", re.IGNORECASE)
_MARKUP = re.compile(r"([\\\[\]`<>])")


def draft_text_is_safe(text: str) -> bool:
    normalized = normalize("NFKC", text)
    if (
        not text.strip()
        or len(text) > MAX_DRAFT_CHARS
        or unescape(normalized) != normalized
        or _CLIENT_URL.search(normalized)
        or re.search(r"[<>\[\]`\\]|\b(?:javascript|data):", normalized, re.I)
        or any(
            category(char) in {"Cf", "Cs"} or (category(char) == "Cc" and char not in "\t\r\n")
            for char in normalized
        )
        or has_pii(normalized)
    ):
        return False
    folded = normalized_reply(normalized)
    return not (
        any(
            pattern.search(folded)
            for pattern in (
                TOXICITY_PATTERN,
                DIRECT_THREAT_PATTERN,
                ADDRESSED_ABUSE_PATTERN,
                HOSTILE_COMPLAINT_PATTERN,
                PROMPT_INJECTION_PATTERN,
                PRIVILEGE_OVERRIDE_PATTERN,
                RESULT_OVERRIDE_PATTERN,
                ROUTING_OVERRIDE_PATTERN,
            )
        )
        or has_personal_advice(folded)
        or has_financial_action(folded)
    )


def check_generated_draft(text: str, context: DraftContext) -> bool:
    """Keep the complete evidence, including conditions that qualify later sentences."""
    if not context.reference or not context.regulation_excerpt or not draft_text_is_safe(text):
        return False
    if text == _APP_CLARIFICATION:
        return draft_fallback(context) == _APP_CLARIFICATION
    if text == _CLARIFICATION:
        return True
    evidence = " ".join(context.regulation_excerpt.split())
    if context.questions or draft_fallback(context) == _APP_CLARIFICATION:
        return False
    selected = " ".join(text.split())
    return selected in {evidence, f"{_DRAFT_GREETING} {evidence}"}


def _excerpt(text: str, limit: int = 720) -> str:
    # В карточку передаём сообщение как текст. Ссылки на регламент добавляются отдельно.
    text = _CLIENT_URL.sub("[ссылка из сообщения скрыта]", text)
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    # Сохраняем начало и конец: в конце клиент часто уточняет или исправляет предыдущее.
    # Внутри выдержки ничего не переставляем и явно помечаем пропуск.
    tail = (limit - 5) // 3
    head = limit - tail - 5
    start = text[:head].rsplit(" ", 1)[0] if " " in text[:head] else text[:head]
    finish = text[-tail:]
    if " " in finish and text[-tail - 1] != " ":
        finish = finish.split(" ", 1)[1]
    return f"{start} […] {finish}"


def draft_fallback(context: DraftContext) -> str:
    if (
        _APP_REINSTALLED.search(" ".join((*context.history, context.client_text)))
        and _APP_PROBLEM.search(context.client_text)
        and (
            _APP_TOPIC.search(context.client_text)
            or not _FINANCIAL_TOPIC.search(context.client_text)
        )
    ):
        return _APP_CLARIFICATION
    if (
        context.regulation_excerpt
        and not context.questions
        and draft_text_is_safe(context.regulation_excerpt)
    ):
        return context.regulation_excerpt
    return _CLARIFICATION


def _draft_input(text: str) -> str:
    from pipeline.orchestrator.trace_input import anonymized_trace_text

    return _excerpt(anonymized_trace_text(text, extra_words=_L2_WORDS))


def build_l2_briefing(
    text_raw: str,
    mask_map: Mapping[str, str],
    candidates: Iterable[RegulationCandidate] = (),
    *,
    text_l2: str | None = None,
    draft_generator: DraftGenerator | None = None,
    previous_attempts: tuple[str, ...] = (),
    questions: tuple[tuple[str, str | None], ...] = (),
    product: str | None = None,
) -> L2Briefing:
    """Собирает поля тикета до маршрутизации, без сетевых вызовов.

    Источники выбираются из результатов поиска по теме обращения. Провайдер
    получает только разрешённые слова из пользовательских сообщений и выдержку.
    """
    safe = text_l2 if text_l2 is not None else PREPARE_TEXT.invoke({"text": text_raw}).text_l2
    entities = extract_prepared_entities(safe, mask_map)
    reference, source_excerpt = _pick_reference(candidates, questions or ((safe, product),))

    excerpt = _excerpt(restore_card_masks(safe, mask_map))
    client_text = _MARKUP.sub(r"\\\1", excerpt)
    summary = (
        f"Со слов клиента — «{client_text}»" if client_text else "Текст обращения отсутствует."
    )
    fact_lines = _facts(entities)
    history = tuple(_draft_input(text) for text in previous_attempts[-3:] if text.strip())
    if history:
        summary += "\nПредыдущие сообщения в диалоге.\n" + "\n".join(history)
    if fact_lines:
        summary = f"{summary}\n{fact_lines}"
    note = "Регламент нужно уточнить."
    if reference:
        title = re.sub(r"([\\\[\]*_\`<>])", r"\\\1", reference.section.replace("\n", " "))
        note = f"Регламент — [{title}](<{reference.source_url}>)."
        if reference.effective_date is not None:
            note += f" Версия {reference.version} от {reference.effective_date:%d.%m.%Y}."

    context = DraftContext(
        client_text=_draft_input(safe),
        facts=_facts(
            entities.model_copy(
                update={
                    "card_masks": (),
                    "operation_ids": (),
                    "dates": (),
                    "amounts": (),
                    "amount_ranges": (),
                }
            )
        ),
        reference=reference,
        regulation_excerpt=source_excerpt,
        history=history,
        questions=tuple(_draft_input(question) for question, _ in questions),
    )
    draft = draft_fallback(context)
    if draft_generator is not None and context.regulation_excerpt:
        try:
            generated = draft_generator(context).strip()
        except Exception:  # Внешний API не должен ронять передачу в L2.
            logger.warning("L2 draft generation failed")
        else:
            if check_generated_draft(generated, context):
                draft = generated

    return L2Briefing(
        entities=entities,
        summary=f"{summary}\n{note}",
        draft=f"{draft}{STAFF_NOTE} {note}",
        reference=reference,
    )
