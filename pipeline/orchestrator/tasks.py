"""Closed-world decomposition of public self-service requests.

Rules consume whole clauses. Every accepted context contributes an obligation
or is a documented non-request (e.g. a failed restart). No keyword fallback.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

from pipeline.DataModels import AgentState, ClientSegment, Complexity
from pipeline.orchestrator.entities import extract_amounts, has_large_amount
from pipeline.retrieval.handbook import Need
from pipeline.retrieval.verified_faq import normalize_question

# Retrieval projections describe the required evidence, never the customer's
# amount, an expected ID, a target phrase or the content of the answer.
ASPECT = {
    Need.LIMIT: "Как управлять лимитами на переводы в приложении?",
    Need.TRANSFER: "Что проверить, если не проходит перевод?",
    Need.DEVICE: "Какие технические требования к приложению проверить при ошибке входа?",
    Need.SUPPORT: "Что сообщить поддержке при ошибке входа в приложение?",
    Need.CHAT: "Где доступен чат поддержки?",
}


class Part(StrEnum):
    SELF_SERVICE = "self_service"
    ATTEMPT = "attempt"
    INPUT_REJECTED = "input_rejected"
    ACCESS = "access"
    ERROR = "error"
    LOGIN_FAILURE = "login_failure"
    PERSISTENT = "persistent"
    WHITE_SCREEN = "white_screen"
    START_FAILURE = "start_failure"
    RESTARTED = "restarted"
    CODE = "code"
    CONSEQUENCE = "consequence"
    HELP = "help"
    CHAT = "chat"
    ALERTS = "alerts"


@dataclass(frozen=True)
class Task:
    topic: str
    category: str
    intents: frozenset[str]
    needs: tuple[Need, ...]
    retail: bool = True


_APP = r"(?:мобильное )?приложение"
_START = r"(?:при (?:входе|запуске)|после (?:последнего )?обновления)"
_PROBLEM = r"(?:не (?:получается|удается|могу|вышло))"
_TROUBLE = r"(?:пишет|выдает|показывает|возникает|появляется)"
_RUB = r"(?:[1-9][0-9]{0,4}|[1-9][0-9]? [0-9]{3}) (?:₽|рублей|рубля|рубль)"
_TRANSFER_LIMIT = r"(?:лимит(?:ы)? (?:на (?:денежные )?переводы|переводов|для переводов|по переводам)|ограничение на переводы)"
_LOCATION = r"в (?:мобильном )?приложении"
_SELF = r"(?:(?:мне|можно|самостоятельно|самому|самой) ){0,2}"
_SETTING = r"(?:увеличить|поднять|повысить|настроить|найти)"
_ACCESS = rf"(?:при (?:входе|авторизации) в (?:{_APP}|мобильный банк)|при попытке (?:зайти|войти) в (?:{_APP}|мобильный банк))"
_FAILURE = r"(?:техническая ошибка|ошибка соединения|технический сбой|ошибка подключения)"
_CODE = r"(?:(?:sms|смс)(?: с кодом)?|код (?:из|по|в) (?:смс|sms)|(?:смс|sms)[ -]код)"
_MISSING = r"не (?:приходит|пришел|пришла|пришло|поступает|поступил|поступило|доходит)"
_LOGIN = r"(?:для (?:входа|авторизации) в интернет-банк|при входе в интернет-банк)"
_RULES = {
    Part.SELF_SERVICE: (
        rf"(?:(?:где|как) {_SELF}(?:{_LOCATION} )?{_SETTING} {_TRANSFER_LIMIT}(?: {_LOCATION})?"
        rf"|где (?:{_LOCATION} )?(?:находятся |найти )?настройки лимитов (?:на |для )?переводов"
        rf"|в каком разделе (?:приложения )?{_SELF}{_SETTING} {_TRANSFER_LIMIT}"
        rf"|как {_SELF}управлять лимитами (?:на переводы|переводов)(?: {_LOCATION})?)"
    ),
    Part.ATTEMPT: rf"(?:{_PROBLEM} (?:сделать перевод|перевести (?:деньги|средства))|не проходит перевод)",
    Part.INPUT_REJECTED: rf"(?:(?:приложение|система) )?не (?:пропускает|принимает) (?:сумму )?{_RUB}",
    Part.ACCESS: rf"{_PROBLEM} (?:войти|зайти|авторизоваться) в (?:{_APP}|мобильный банк)",
    Part.LOGIN_FAILURE: rf"(?:{_ACCESS} (?:{_TROUBLE} )?{_FAILURE}|{_FAILURE} {_ACCESS})",
    Part.ERROR: rf"(?:{_TROUBLE} )?(?:«(?:техническая ошибка|ошибка соединения)(?:, (?:повторите|попробуйте) (?:позже|позднее))?»|техническая ошибка|ошибка соединения)",
    Part.PERSISTENT: r"(?:(?:так|это продолжается) )?(?:уже )?(?:второй день|третий день|несколько дней|со вчерашнего дня|с утра)",
    Part.WHITE_SCREEN: r"(?:(?:при входе|при запуске|в приложении) )?(?:появляется |вижу )?белый экран(?: и (?:оно|приложение) (?:закрывается|вылетает))?",
    Part.START_FAILURE: rf"(?:{_START} )?{_APP} (?:перестало (?:запускаться|открываться)|не открывается|не запускается|вылетает|закрывается при запуске)(?: после обновления)?",
    Part.RESTARTED: r"(?:(?:телефон|устройство) перезагружал[аи]?|перезагружал[аи]? (?:телефон|устройство))(?:,? (?:но )?не помогло)?",
    Part.CODE: (
        rf"(?:{_MISSING} {_CODE} {_LOGIN}|{_CODE} {_LOGIN} {_MISSING}|{_LOGIN} {_MISSING} {_CODE})"
        r"(?:, (?:пробовал[аи]?|запрашивал[аи]?) несколько раз)?"
    ),
    Part.CONSEQUENCE: r"из-за этого не (?:могу|получается) оплатить (?:счета|услуги)",
    Part.HELP: r"(?:что (?:мне )?(?:делать|проверить|предпринять|можно сделать)|как (?:мне )?поступить|как (?:войти|восстановить доступ(?: к (?:своим )?счетам)?)|помогите(?:, пожалуйста,)? разобраться)",
    Part.CHAT: r"(?:где (?:доступен|есть)|когда (?:доступен|работает)|в какое время работает|в каких каналах доступен) чат (?:с банком|поддержки|с поддержкой)",
    Part.ALERTS: r"какие (?:есть|бывают|доступны) уведомления (?:в приложении|об операциях)",
}
_GREETING = re.compile(r"^(?:здравствуйте|добрый (?:день|вечер)|доброе утро)[,.!]? ")
_INTRO = re.compile(
    r"^(?:подскажите|скажите|объясните|расскажите|хочу узнать)(?:,? пожалуйста)?,? "
)


def decompose(text: str) -> Task | None:
    if len(text) > 600 or "\n" in text or "\r" in text:
        return None
    normalized = _GREETING.sub("", normalize_question(text))
    normalized = re.sub(r"^(что (?:мне )?(?:делать|проверить)),? если ", r"\1. ", normalized)
    parts = set()
    for clause in re.split(
        r"(?:[.!?] +| [—–-] |: |, (?=что (?:мне )?(?:делать|проверить)|пишет |выдает ))",
        normalized,
    ):
        clause = _INTRO.sub("", clause)
        matches = [part for part, pattern in _RULES.items() if re.fullmatch(pattern, clause)]
        if len(matches) != 1 or matches[0] in parts:
            return None
        parts.add(matches[0])
    if Part.SELF_SERVICE in parts and parts <= {
        Part.SELF_SERVICE,
        Part.ATTEMPT,
        Part.INPUT_REJECTED,
    }:
        if Part.INPUT_REJECTED in parts and (
            Part.ATTEMPT not in parts or len(extract_amounts(text)) != 1 or has_large_amount(text)
        ):
            return None
        needs = (Need.TRANSFER, Need.LIMIT) if Part.ATTEMPT in parts else (Need.LIMIT,)
        return Task(
            "transfer_settings",
            "payments_transfers",
            frozenset({"sbp_limit", "transfer_failed"}),
            needs,
        )
    common = frozenset({"app_error"})
    if parts == {Part.CHAT} or parts == {Part.ALERTS}:
        key = Need.CHAT if Part.CHAT in parts else Need.ALERTS
        return Task(key.value, "dbo_tech", common, (key,))
    if Part.LOGIN_FAILURE in parts:
        if Part.ACCESS in parts or Part.ERROR in parts:
            return None
        parts.remove(Part.LOGIN_FAILURE)
        parts.update({Part.ACCESS, Part.ERROR})
    if {Part.ACCESS, Part.ERROR} <= parts and parts <= {
        Part.ACCESS,
        Part.ERROR,
        Part.PERSISTENT,
        Part.HELP,
    }:
        # Provide an alternative support channel if the mobile app is unavailable.
        return Task(
            "login_troubleshooting", "dbo_tech", common, (Need.DEVICE, Need.SUPPORT, Need.CHAT)
        )
    if Part.START_FAILURE in parts and parts <= {
        Part.START_FAILURE,
        Part.WHITE_SCREEN,
        Part.RESTARTED,
        Part.HELP,
    }:
        return Task("launch_recovery", "dbo_tech", common, (Need.LAUNCH,), retail=False)
    if Part.CODE in parts and parts <= {Part.CODE, Part.CONSEQUENCE, Part.HELP}:
        return Task("login_code", "dbo_tech", common, (Need.SMS,), retail=False)
    return None


def applicable_task(state: AgentState) -> Task | None:
    task = decompose(state.text_raw)
    label = state.classification
    crm = state.crm_context
    if (
        not task
        or not label
        or not crm
        or not crm.is_enriched
        or crm.client_id != state.client_id
        or crm.client_segment
        not in {ClientSegment.MASS, ClientSegment.MASS_AFFLUENT, ClientSegment.SME}
        or state.safety is None
        or state.safety.blocks
        or state.crm_degraded
        or state.intake_degraded
        or state.history
        or state.is_followup
        or state.resolved_question
        or state.mask_map
        or state.has_sensitive_data
        or state.attachments_meta
        or state.text_model != state.text_raw
        or label.category != task.category
        or label.subcategory not in task.intents
        or label.complexity is not Complexity.SIMPLE
    ):
        return None
    if task.retail and (
        crm.client_segment is ClientSegment.SME
        or any(p.strip().casefold().startswith(("business_", "sme_")) for p in crm.active_products)
    ):
        return None
    return task
