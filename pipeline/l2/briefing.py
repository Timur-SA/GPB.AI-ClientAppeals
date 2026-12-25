import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from pathlib import Path
from typing import Protocol

from pipeline.agent_intake.tools import PREPARE_TEXT
from pipeline.DataModels import EscalationReason
from pydantic import BaseModel, HttpUrl, TypeAdapter

from .entities import L2Entities, extract_prepared_entities, restore_card_masks

logger = logging.getLogger(__name__)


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


class L2Briefing(BaseModel):
    entities: L2Entities
    summary: str
    draft: str
    reference: RegulationReference | None


@dataclass(frozen=True)
class DraftContext:
    """Обезличенные данные, которые можно передать генератору черновика."""

    client_text: str
    facts: str
    scenario_key: str | None
    scenario_hint: str | None
    reference: RegulationReference | None
    regulation_excerpt: str | None


class DraftGenerator(Protocol):
    def __call__(self, context: DraftContext) -> str: ...


class _ReviewedSection(BaseModel):
    chunk_id: str
    product: str
    version: str
    section: str


@cache
def _catalog() -> dict[str, tuple[_ReviewedSection, ...]]:
    source = Path(__file__).with_name("regulations.json").read_bytes()
    return TypeAdapter(dict[str, tuple[_ReviewedSection, ...]]).validate_json(source)


@dataclass(frozen=True)
class _Scenario:
    key: str
    signal: re.Pattern[str]
    draft: str
    context: re.Pattern[str] | None = None
    correction: re.Pattern[str] | None = None
    negation: re.Pattern[str] | None = None


_SCENARIOS = (
    _Scenario(
        "missing_transfer",
        re.compile(
            r"\bперевод\w*[^.!?\n]{0,80}\bне\s+(?:дош[её]л|приш[её]л|зачислился)"
            r"|\bполучател\w*\s+(?:их|его|ничего)\s+не\s+(?:получил|увидел)[аи]?\b"
            r"|\bполучател\w*[^.!?\n]{0,40}\bне\s+(?:получил|увидел)[аи]?\s+(?:деньги|перевод)\b"
            r"|\bполучател\w*[^.!?\n]{0,30}\bне\s+(?:пришл[ои]|поступил[ои])\b"
            r"(?=\s*(?:$|[.!?,;]|(?:денег|деньги|средства|средств|перевод)\b))"
        ),
        "По вопросу о переводе можно проверить его статус по данным операции.",
        context=re.compile(r"\b(?:перевод\w*|перев[её]л\w*|отправил\w*)\b"),
        correction=re.compile(
            r"\b(?:(?:в итоге|позже|затем|потом|сейчас|теперь|уже)\s+"
            r"(?:(?:перевод|деньги|средства)\s+)?|(?:перевод|деньги|средства)\s+(?:уже\s+)?)"
            r"(?:дош[её]л|дошли|приш[её]л|пришли|поступил[аи]?|зачислил(?:ся|ись)|зачислен[аы]?)"
            r"(?=\s*(?:$|[.!?,;]|но\b|на\b|к\b|получателю\b))"
        ),
    ),
    _Scenario(
        "early_loan_repayment",
        re.compile(
            r"\bдосрочн\w*[^.!?\n]{0,45}\bпога[сш]\w*[^.!?\n]{0,35}\b(?:кредит\w*|за[её]м\w*|займ\w*)"
            r"|\bпога[сш]\w*[^.!?\n]{0,35}\bкредит\w*[^.!?\n]{0,40}\bдосрочн\w*"
        ),
        "Сверить по условиям кредита порядок досрочного погашения.",
    ),
    _Scenario(
        "early_deposit_closure",
        re.compile(
            r"\bдосрочн\w*[^.!?\n]{0,40}\b(?:закры\w*|расторг\w*)[^.!?\n]{0,35}\b(?:вклад\w*|депозит\w*)"
            r"|\bзакры\w*[^.!?\n]{0,25}\b(?:вклад\w*|депозит\w*)[^.!?\n]{0,40}\b(?:досрочн\w*|раньше срока)"
        ),
        "Проверить условия досрочного закрытия вклада и порядок пересчёта процентов.",
        negation=re.compile(
            r"\bне\s+(?:хочу|планирую|буду|собираюсь)\s+(?:закры\w*|расторг\w*)"
            r"|\b(?:закры\w*|расторг\w*)[^.!?\n]{0,40}\bне\s+(?:хочу|планирую|буду|собираюсь)\b"
        ),
    ),
    _Scenario(
        "partial_deposit_withdrawal",
        re.compile(
            r"\b(?:снять|снима\w*)\s+(?:только\s+)?часть\s+(?:суммы|денег|вклада|средств)\b"
            r"|\bчастичн\w*\s+сняти\w*\b"
        ),
        "Проверить, допускает ли вклад частичное снятие, какой действует неснижаемый "
        "остаток и как снятие повлияет на начисленные проценты.",
        context=re.compile(r"\b(?:вклад\w*|депозит\w*)\b"),
    ),
    _Scenario(
        "login_sms",
        re.compile(
            r"\b(?:смс|sms)[^.!?\n]{0,40}\bне\s+приход\w*"
            r"|\bне\s+приход\w*[^.!?\n]{0,35}\b(?:смс|sms)\b"
        ),
        "Подскажите, пожалуйста, на каком этапе входа возникает проблема с SMS.",
        context=re.compile(r"\b(?:вход\w*|войти|зайти|авторизац\w*)\b"),
    ),
    _Scenario(
        "app_start",
        re.compile(r"\bприложени\w*[^.!?\n]{0,35}\b(?:вылета\w*|не запуска\w*|не открыва\w*)"),
        "Для проверки запуска приложения пригодятся модель устройства и версия приложения.",
    ),
    _Scenario(
        "statement_request",
        re.compile(r"\bвыписк\w*"),
        "Выписку по счёту можно заказать в приложении: раздел «Счета» → «Выписки и справки», "
        "затем выберите период и формат.",
    ),
)
_PRODUCT_NAMES = {
    "cards": "карты",
    "credits": "кредиты",
    "deposits": "вклады и накопительные счета",
    "payments_transfers": "платежи и переводы",
    "dbo_tech": "онлайн-банк",
    "account_info": "счета и выписки",
}


def _find_scenario(safe_text: str) -> _Scenario | None:
    text = safe_text.casefold()
    matches = [
        scenario
        for scenario in _SCENARIOS
        if (signal := next(reversed(list(scenario.signal.finditer(text))), None)) is not None
        and (scenario.context is None or scenario.context.search(text))
        and (scenario.negation is None or not scenario.negation.search(text))
        and (scenario.correction is None or not scenario.correction.search(text, signal.end()))
    ]
    return matches[0] if len(matches) == 1 else None


def _reviewed_sections(scenario: _Scenario) -> tuple[_ReviewedSection, ...]:
    return _catalog().get(scenario.key, ())


def has_reviewed_scenario(safe_text: str) -> bool:
    """Whether the request matches a reviewed operator-handoff scenario."""
    return _find_scenario(safe_text) is not None


def regulation_filters(safe_text: str, version: str) -> tuple[frozenset[str], frozenset[str]]:
    """Return reviewed products and chunks for a single recognized L2 scenario."""
    scenario = _find_scenario(safe_text)
    if scenario is None:
        return frozenset(), frozenset()
    sections = [section for section in _reviewed_sections(scenario) if section.version == version]
    return (
        frozenset(section.product for section in sections),
        frozenset(section.chunk_id for section in sections),
    )


def _find_reference_with_text(
    scenario: _Scenario | None, candidates: Iterable[RegulationCandidate]
) -> tuple[RegulationReference | None, str | None]:
    if scenario is None:
        return None, None
    reviewed = {
        (section.chunk_id, section.product, section.version, section.section)
        for section in _reviewed_sections(scenario)
    }
    for candidate in candidates:
        key = (candidate.chunk_id, candidate.product, candidate.version, candidate.section)
        if key in reviewed:
            reference = RegulationReference(
                chunk_id=candidate.chunk_id,
                product=candidate.product,
                version=candidate.version,
                section=candidate.section,
                source_url=candidate.source_url,
            )
            text = getattr(candidate, "text", None)
            return reference, text if isinstance(text, str) and text.strip() else None
    return None, None


def _find_reference(
    scenario: _Scenario | None, candidates: Iterable[RegulationCandidate]
) -> RegulationReference | None:
    reference, _ = _find_reference_with_text(scenario, candidates)
    return reference


def _source_draft(chunk_id: str, text: str, limit: int = 1200) -> str:
    if chunk_id.startswith("faq-"):
        parts = text.split("\n\n", 2)
        if len(parts) == 3 and parts[2].strip():
            text = parts[2].strip()
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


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


def _rules_draft(
    scenario: _Scenario | None,
    reference: RegulationReference | None,
    source_excerpt: str | None,
) -> str:
    if scenario and reference:
        draft = scenario.draft
        if source_excerpt:
            draft = f"{draft}\n\n{source_excerpt}"
        return draft
    return "Спасибо за обращение. Для ответа необходимо уточнить детали."


def build_l2_briefing(
    text_raw: str,
    mask_map: Mapping[str, str],
    candidates: Iterable[RegulationCandidate] = (),
    *,
    text_l2: str | None = None,
    draft_generator: DraftGenerator | None = None,
) -> L2Briefing:
    """Собирает поля тикета до маршрутизации, без сетевых вызовов.

    draft_generator используется для тестовой генерации черновика через внешний
    API; без него черновик собирается по проверенным шаблонам.
    """
    safe = text_l2 if text_l2 is not None else PREPARE_TEXT.invoke({"text": text_raw}).text_l2
    entities = extract_prepared_entities(safe, mask_map)
    scenario = _find_scenario(safe)
    reference, source_text = _find_reference_with_text(scenario, candidates)
    source_excerpt = (
        _source_draft(reference.chunk_id, source_text)
        if reference is not None and source_text
        else None
    )

    excerpt = _excerpt(restore_card_masks(safe, mask_map))
    client_text = _MARKUP.sub(r"\\\1", excerpt)
    summary = (
        f"Со слов клиента — «{client_text}»" if client_text else "Текст обращения отсутствует."
    )
    fact_lines = _facts(entities)
    if fact_lines:
        summary = f"{summary}\n{fact_lines}"
    note = "Регламент нужно уточнить."
    if reference:
        title = re.sub(r"([\\\[\]*_\`<>])", r"\\\1", reference.section.replace("\n", " "))
        note = f"Регламент — [{title}](<{reference.source_url}>)."

    if draft_generator is not None:
        context = DraftContext(
            client_text=excerpt,
            facts=fact_lines,
            scenario_key=scenario.key if scenario else None,
            scenario_hint=scenario.draft if scenario else None,
            reference=reference,
            regulation_excerpt=source_excerpt,
        )
        try:
            generated = draft_generator(context).strip()
        except Exception as error:  # Внешний API не должен ронять передачу в L2.
            logger.warning(
                "L2 draft generation failed (%s: %s); fallback to rules draft",
                type(error).__name__,
                error,
            )
            generated = ""
        draft = generated or _rules_draft(scenario, reference, source_excerpt)
    else:
        draft = _rules_draft(scenario, reference, source_excerpt)

    return L2Briefing(
        entities=entities,
        summary=f"{summary}\n{note}",
        draft=f"{draft}\n\nСправка для сотрудника. {note}",
        reference=reference,
    )
