"""Historical rule-based comparison for GPB-58 experiments."""

import re
from dataclasses import dataclass
from math import isfinite

from pipeline.retrieval.chunks import Chunk

# MiniLM EN/RU logit floor calibrated on previously validated excerpts.
MIN_EVIDENCE_RERANK_SCORE = -3.0


@dataclass(frozen=True)
class EvidenceRule:
    product: str
    question: re.Pattern[str]
    evidence: re.Pattern[str]
    caveat: re.Pattern[str] | None = None
    table_row: re.Pattern[str] | None = None


def _card_limit(period: str, phrasing: str) -> EvidenceRule:
    """Bind the time period in the question to the corresponding table row."""
    return EvidenceRule(
        "debit_cards",
        re.compile(
            rf"какой лимит снятия наличных (?:{phrasing}) "
            r"(?:стоит |установлен )?по умолчанию (?:для|по) дебетовой карт[ые]"
            r"|какой лимит снятия наличных (?:стоит |установлен )?"
            rf"по умолчанию (?:для|по) дебетовой карт[ые] (?:{phrasing})"
            rf"|сколько наличных можно снять (?:{phrasing}) "
            r"(?:с|по) дебетовой карт[ые] по умолчанию"
        ),
        re.compile(
            r"(?m)^\|[ \t]*операция[ \t]*\|[ \t]*лимит по умолчанию[ \t]*\|[ \t]*\n"
            r"\|[ \t]*-+[ \t]*\|[ \t]*-+[ \t]*\|[ \t]*\n"
            r"(?:\|[^\n]*(?:\n|$))+",
            re.IGNORECASE,
        ),
        re.compile(r"сняти\w* наличн\w*[^.\n]*(?:только при|если|кроме|не действует)", re.I),
        table_row=re.compile(
            rf"(?m)^\|[ \t]*снятие наличных {period}[ \t]*\|[ \t]*\d[\d \u00a0]*₽[ \t]*\|[ \t]*$",
            re.IGNORECASE,
        ),
    )


_RULES = (
    _card_limit("в сутки", "в сутки|за сутки|в день|за день"),
    _card_limit("в месяц", "в месяц|за месяц"),
    EvidenceRule(
        "payments_transfers",
        re.compile(
            r"что (?:обычно )?(?:значит|означает) (?:статус )?[«\"]?"
            r"отклон[её]н[»\"]? (?:в списке переводов|у перевода|в истории переводов)"
            r"|как понимать статус [«\"]?отклон[её]н[»\"]? у перевода"
        ),
        re.compile(
            r"(?m)^\|[ \t]*отклон[её]н[ \t]*\|[ \t]*перевод не выполнен"
            r"(?:[ \t]*\([^|\n]*\))?[ \t]*\|[ \t]*$",
            re.IGNORECASE,
        ),
    ),
    EvidenceRule(
        "credits",
        re.compile(
            r"(?:если погасить часть кредита раньше срока, можно (?:выбрать )?"
            r"(?:уменьшение|уменьшить) (?:ежемесячн\w* )?(?:плат[её]ж\w*|взнос\w*)"
            r"|можно ли уменьшить (?:ежемесячный )?плат[её]ж при частичном досрочном погашении кредита"
            r"|при частичном досрочном погашении можно (?:выбрать сокращение|сократить) срок кредита"
            r"|можно ли сократить срок кредита при частичном досрочном погашении)"
        ),
        re.compile(
            r"(?:^|(?<=[.!?\n]))[ \t]*при частичном (?:досрочном )?погашении "
            r"(?:клиент выбирает|выберите|можно выбрать) уменьшение (?:суммы )?платежа "
            r"или сокращение срока(?: кредита)?\.",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:нельзя|невозможно|запрещено|не допускается|не предусмотрено|"
            r"только при|при условии|кроме|за исключением)\b[^.\n]*"
            r"(?:уменьш\w*[^.\n]*плат[её]ж|сокра\w*[^.\n]*срок)"
            r"|(?:уменьш\w*[^.\n]*плат[её]ж|сокра\w*[^.\n]*срок)[^.\n]*(?:только при|при условии|кроме|не допускается)",
            re.IGNORECASE,
        ),
    ),
    EvidenceRule(
        "savings_accounts",
        re.compile(
            r"можно ли снять (?:деньги|средства) с (?:бессрочного )?накопительного сч[её]та "
            r"без потери (?:уже )?начисленных процентов"
            r"|сгорают ли (?:уже )?начисленные проценты при снятии с "
            r"(?:бессрочного )?накопительного сч[её]та"
        ),
        re.compile(
            r"(?:^|(?<=[.!?\n]))[ \t]*пополнение и снятие средств доступны в любой момент "
            r"без потери начисленных процентов\.",
            re.IGNORECASE,
        ),
        re.compile(
            r"сняти\w*[^.\n]*(?:только при|при условии|кроме|проценты сгорают|проценты не сохраняются)"
            r"|без потери процентов[^.\n]*(?:только при|при условии|кроме)",
            re.IGNORECASE,
        ),
    ),
    EvidenceRule(
        "deposits",
        re.compile(
            r"при автоматической пролонгации с какой даты берут ставку для продл[её]нного вклада"
            r"|на какую дату берут ставку при автоматическ(?:ом продлении|ой пролонгации) вклада"
            r"|если вклад продлевается автоматически, ставка бер[её]тся на какую дату"
        ),
        re.compile(
            r"(?m)^[ \t]*-[ \t]*если договором предусмотрена автоматическая пролонгация, "
            r"по окончании срока вклад продлевается на тот же срок по ставке, "
            r"действующей на дату пролонгации[.;][ \t]*$",
            re.IGNORECASE,
        ),
        re.compile(
            r"(?:пролонгац\w*|продлени\w*)[^.\n]*(?:кроме|за исключением)"
            r"|(?:кроме|за исключением)[^.\n]*(?:пролонгац\w*|продлени\w*)",
            re.IGNORECASE,
        ),
    ),
    EvidenceRule(
        "credits",
        re.compile(
            r"где в приложении посмотреть остаток долга и дату платежа(?: по кредиту)?"
            r"|где в приложении (?:найти|посмотреть) дату (?:следующего |очередного )?"
            r"платежа и остаток (?:по кредиту|долга)"
            r"|где посмотреть дату очередного платежа по кредиту"
        ),
        re.compile(
            r"(?:^|(?<=[.!?\n]))[ \t]*дата, сумма, остаток и полный график "
            r"доступны в приложении в разделе [«\"]кредиты[»\"]\.",
            re.IGNORECASE,
        ),
    ),
    EvidenceRule(
        "cards",
        re.compile(
            r"(?:можно ли|могу ли я|могу|хочу) (?:оформить|открыть|выпустить) "
            r"(?:цифровую )?карточ?ку (?:из дома без отделения|без визита в отделение|"
            r"в веб-банке без визита(?:, это реально)?|через интернет-банк)"
            r"|карту себе оформить через веб-версию банка получится"
            r"|как (?:оформить|выпустить) цифровую карту (?:онлайн|в интернет-банке)"
        ),
        re.compile(
            r"(?m)^[ \t]*-[ \t]*онлайн в мобильном приложении или интернет-банке "
            r"— выпуск цифровой карты происходит мгновенно, пластиковый носитель доставляется отдельно;",
            re.IGNORECASE,
        ),
    ),
    EvidenceRule(
        "credit_cards",
        re.compile(
            r"(?:если сниму наличку с кредитки, беспроцентный срок сохранится"
            r"|будут ли проценты при переводе с кредитки во время грейса"
            r"|кредитная карта: считается ли перевод покупкой для льготного периода"
            r"|входит ли (?:снятие наличных|перевод) в (?:грейс|льготный период) по кредитной карте"
            r"|распространяется ли льготный период (?:кредитки|кредитной карты) "
            r"на (?:снятие наличных|переводы))"
        ),
        re.compile(
            r"(?:^|(?<=[.!?\n]))[ \t]*(?:-[ \t]+)?льготный период распространяется на операции покупок; снятие наличных и переводы "
            r"в грейс не входят и облагаются процентами и комиссией с даты операции\.",
            re.IGNORECASE,
        ),
    ),
    EvidenceRule(
        "payments_transfers",
        re.compile(
            r"(?:оплата по qr через сбп: где нажать в приложении"
            r"|где отсканировать код на кассе для оплаты через сбп"
            r"|как (?:оплатить покупку|заплатить) (?:по qr-коду|по qr) через сбп"
            r"|как сканировать qr-код продавца для оплаты через сбп)"
        ),
        re.compile(
            r"(?:^|(?<=[.!?\n]))[ \t]*оплата по qr-коду через сбп позволяет оплачивать покупки и услуги без карты: "
            r"клиент сканирует qr-код продавца в приложении и подтверждает плат[её]ж\.",
            re.IGNORECASE,
        ),
    ),
    EvidenceRule(
        "savings_accounts",
        re.compile(
            r"(?:проценты на накопительном сч[её]те начисляются каждый день или раз в месяц"
            r"|начисляют ли деньги на накопительном на ежедневный остаток"
            r"|как часто (?:начисляются|выплачиваются) проценты по накопительному сч[её]ту"
            r"|как часто (?:начисляют|выплачивают) проценты на накопительном сч[её]те)"
        ),
        re.compile(
            r"проценты начисляются на ежедневный остаток и выплачиваются ежемесячно\.", re.I
        ),
    ),
    EvidenceRule(
        "dbo_tech",
        re.compile(
            r"(?:нужна выписка с электронной подписью, где скачать"
            r"|каким разделом выбрать даты и формат выписки по сч[её]ту"
            r"|где в мобильном банке выбрать период для выписки и получить е[её] с подписью"
            r"|где (?:скачать|заказать) выписку по сч[её]ту с электронной подписью)"
        ),
        re.compile(
            r"(?:^|(?<=[.!?\n]))[ \t]*в приложении: раздел [«\"]счета[»\"] → [«\"]выписки и справки[»\"] → выберите период и формат\. "
            r"документ формируется с электронной подписью банка и подходит для предоставления "
            r"в государственные органы\.",
            re.IGNORECASE,
        ),
    ),
)


def _normalize_question(question: str) -> str:
    return " ".join(question.casefold().replace("ё", "е").split()).rstrip("?!. ")


def _matching_rules(question: str) -> tuple[EvidenceRule, ...]:
    query = " ".join(question.casefold().split()).removesuffix("?").strip()
    return tuple(rule for rule in _RULES if rule.question.fullmatch(query))


def evidence_product(question: str) -> str | None:
    """Narrow retrieval for an explicitly recognized general-policy question."""
    products = {rule.product for rule in _matching_rules(question)}
    return next(iter(products)) if len(products) == 1 else None


def evidence_span(question: str, chunk: Chunk, *, version: str) -> str | None:
    if chunk.version != version:
        return None
    # The corpus publishes FAQ entries as heading, question and full answer.
    # Exact question matching retains qualifiers and the complete published answer.
    if chunk.chunk_id.startswith("faq-"):
        parts = chunk.text.split("\n\n", 2)
        if len(parts) == 3:
            heading, faq_question, answer = parts
            if (
                chunk.section == f"{heading} / {faq_question}"
                and faq_question.endswith("?")
                and answer.strip()
                and _normalize_question(question) == _normalize_question(faq_question)
            ):
                return answer.strip()
    for rule in _matching_rules(question):
        if rule.product == chunk.product:
            if rule.caveat and rule.caveat.search(chunk.text):
                return None
            passages = [match.group() for match in rule.evidence.finditer(chunk.text)]
            if rule.table_row:
                passages = [
                    row.group() for passage in passages for row in rule.table_row.finditer(passage)
                ]
            matches = {passage.strip() for passage in passages}
            return next(iter(matches)) if len(matches) == 1 else None
    return None


def supported_excerpt(question: str, chunk: Chunk, score: float, *, version: str) -> str | None:
    """Require both a relevant candidate and evidence from the selected version."""
    if not isfinite(score) or score < MIN_EVIDENCE_RERANK_SCORE:
        return None
    return evidence_span(question, chunk, version=version)
