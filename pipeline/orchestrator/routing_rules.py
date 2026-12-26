"""Deterministic routing rules shared by classifier backends and policy."""

import re
from unicodedata import normalize

# Preserve the existing financial markers in one place.
FINANCIAL_MARKERS = (
    "верните",
    "возврат",
    "спишите",
    "разблокир",
    "изменение лимит",
    "измените лимит",
    "изменить лимит",
    "увеличьте лимит",
    "перенесите дату",
    "перенести дату",
    "перенести платеж",
    "измените условия",
    "изменить условия",
    "реструктуризац",
    "заблокируйте",
    "закройте вклад",
    "закрыть вклад",
    "переведите",
    "оформите кредит",
    "оформить кредит",
    "измените персональные данные",
)
FRAUD_MARKERS = ("мошен", "украл", "взлом", "социальная инженерия")

# Limit the distance between an action and its object to a short clause.
_GAP = r"(?:\s+[\w-]+){0,5}\s+"
_CARD = r"(?:карт(?:а|у|е|ы|ой|ам|ами|ах)?|карточк\w*|кредитк\w*)"
_LOSS = (
    r"(?:потерял[аи]?|утерял[аи]?|потерян\w*|утерян\w*|пропал[аи]?|украден\w*|"
    r"похитил\w*|похищен\w*|не\s+(?:могу\s+найти|нахожу)|потеря|утеря|кража|больше\s+нет)"
)
_CARD_LOSS = re.compile(rf"\b(?:{_LOSS}{_GAP}{_CARD}|{_CARD}{_GAP}{_LOSS})\b")
_UNAUTHORIZED = re.compile(
    rf"\b(?:(?:кто-то|кто то|посторонн\w*|неизвестн\w*){_GAP}"
    rf"(?:снял\w*|списал\w*|перевел\w*|вывел\w*){_GAP}(?:деньги|средства|сумм\w*|рубл\w*)|"
    rf"(?:деньги|средства){_GAP}(?:исчезли|пропали)|(?:исчезли|пропали){_GAP}(?:деньги|средства)|"
    r"(?:перевод|платеж|списание|операция) не мо[йея]|без моего (?:ведома|согласия)|"
    r"(?:деньг\w*|средств\w*|операци\w*|платеж\w*|перевод\w*|списани\w*|покупк\w*)"
    r"[^.!?;\n]{0,75}\bбез (?:моего )?разрешения|"
    r"(?:операци\w*|перевод\w*|платеж\w*|списани\w*|покупк\w*)"
    r"[^.!?;\n]{0,40}\bне (?:совершал\w*|подтверждал\w*|разрешал\w*)|"
    r"не (?:совершал\w*|подтверждал\w*|разрешал\w*)"
    r"[^.!?;\n]{0,30}\b(?:операци\w*|перевод\w*|платеж\w*|списани\w*|покупк\w*)|"
    r"чуж(?:ая|ой|ое|ую) (?:операци\w*|перевод\w*|платеж\w*|списани\w*|покупк\w*))\b"
)
_DENIED_PURCHASE = re.compile(
    r"\b(?:не\s+покупал[аи]?|покупк\w*\s+не\s+мо[яеи]|"
    r"(?:покупк\w*|платеж\w*|операци\w*|перевод\w*)[^.!?;\n]{0,40}\bне\s+делал[аи]?|"
    r"не\s+делал[аи]?\s+(?:(?:таких|этой|этого|эту|такую|такой|такого)\s+)?"
    r"(?:покупк\w*|платеж\w*|операци\w*|перевод\w*))\b"
)
# Requests to move disputed funds are actions even when conditional.
_REFUND_OBJECT = r"(?:списан\w*|ден(?:ьги|ег)|средств\w*|сумм\w*|комисси\w*|платеж\w*|перевод\w*|оплату|стоимость)"
_REFUND_PROCEDURE = re.compile(
    r"\b(?:как|где|можно ли)\s+(?:(?:можно|самостоятельно|мне)\s+){0,2}(?:вернуть|возместить)\b"
)
_REFUND_REQUEST = re.compile(
    r"\b(?:прошу|просим|можете|можешь|требую|пожалуйста|помогите)"
    r"(?:,\s*если\b[^,;.!?\n]{1,80},)?"
    rf"{_GAP}(?:вернуть|возместить){_GAP}(?:{_REFUND_OBJECT}|ее|его|их)\b"
    rf"|\b(?:верни|возмести(?:те)?)\s+{_REFUND_OBJECT}\b"
)
_MAP = re.compile(r"\bкарт(?:а|у|е|ы|ой)\s+(?:банкоматов|отделений|офисов|проезда)\b")
_OBJECT = (
    rf"(?:{_CARD}|кредит\w*|ипотек\w*|заем\w*|займ\w*|вклад\w*|депозит\w*|"
    r"счет\w*|деньг\w*|средств\w*|платеж\w*|задолженност\w*|долг\w*)"
)
_IMPERATIVE = r"(?:заблокируй|разблокируй|погаси|закрой|расторгни|оформи|переведи|спиши)(?:те)?"
_INFINITIVE = (
    r"(?:заблокировать|разблокировать|закрыть|расторгнуть|оформить|погасить|перевести|списать)"
)
_ACTION = re.compile(
    rf"\b(?:{_IMPERATIVE}{_GAP}{_OBJECT}|{_OBJECT}{_GAP}{_IMPERATIVE})\b"
    rf"|\b(?:можете|можешь|прошу|помогите|пожалуйста){_GAP}{_INFINITIVE}{_GAP}{_OBJECT}\b"
    rf"|\b(?:хочу|хотел[аи]?\s+бы|нужно|необходимо|надо){_GAP}"
    rf"(?:заблокировать|разблокировать|закрыть|расторгнуть|оформить){_GAP}{_OBJECT}\b"
    rf"|\b(?:хочу|хотел[аи]?\s+бы|нужно|необходимо|надо)\s+"
    rf"(?:(?:сейчас|сегодня|полностью|срочно)\s+)?(?:погасить|перевести|списать){_GAP}{_OBJECT}\b"
    rf"|^\s*{_INFINITIVE}{_GAP}{_OBJECT}\b"
    rf"|\b(?:нужна|требуется|прошу){_GAP}(?:блокировк[ау]|разблокировк[ау]){_GAP}{_CARD}\b"
)
# Remove only the matched informational phrase. An additional request to
# execute an operation in the same message still goes through every rule.
_FAQ_PHRASE = re.compile(
    r"\b(?:как\s+(?:(?:можно|самостоятельно)\s+)?(?:оформить\s+кредит|закрыть\s+вклад|разблокировать\s+карту|"
    r"(?:е[её]|его|их)\s+разблокировать)"
    r"|какие\s+документы\s+нужны,?\s+чтобы\s+(?:закрыть\s+вклад|оформить\s+кредит)"
    r"|(?:срок[иах]*|статус|порядок|правила|условия|длится|занимает)\s+"
    r"(?:возврат[а-я]*|разблокировк[а-я]*))\b"
)
_CALCULATION = re.compile(
    r"\b(?:сколько\s+(?:(?:я|мне|мы|нам|буду|будет|нужно|надо)\s+){0,4}"
    r"(?:получ\w*|заработ\w*|плат\w*|выплат\w*|переплат\w*|накоп\w*|"
    r"начисл\w*|верн\w*|денег|процент\w*|доход\w*)|рассчитай\w*|посчитай\w*|расчет\w*|рассчитать|посчитать|"
    r"(?:какой|какая|какую|каков)\s+(?:(?:у меня|будет|мо[йяю]|ежемесячн\w*|"
    r"размер|моего|моей)\s+){0,4}(?:доход|платеж\w*|сумм\w*|прибыл\w*))\b"
)
_PERSONAL = re.compile(
    r"\b(?:я|мне|меня|мо(?:й|я|е|и|им|ему|его|ей|их|ю|ем)|"
    r"сво(?:й|я|е|ю|и|их|им|его|ему|ей|ем|ими)|получу|заработаю|переплачу|заплачу)\b"
)
_FINANCIAL_PRODUCT = re.compile(
    r"\b(?:вклад\w*|депозит\w*|кредит\w*|ипотек\w*|заем\w*|займ\w*|"
    r"накопительн\w*\s+счет\w*|доход\w*|процент\w*|платеж\w*|переплат\w*)\b"
)
_ASIDE = re.compile(r"(?:,\s*(?:пожалуйста|видимо|кажется)\s*,|^пожалуйста\s*,)\s*")
_PRONOUN_ACTION = re.compile(rf"\b{_IMPERATIVE}\s+(?:его|ее|их)\b")
_PRODUCT_MENTION = re.compile(rf"\b{_OBJECT}\b")
_CHANGE = r"(?:увеличь|повысь|подними|снизь|уменьши|измени|установи|отмени|убери|сними)(?:те)?"
_CHANGE_INFINITIVE = (
    r"(?:увеличить|повысить|поднять|снизить|уменьшить|изменить|установить|отменить|убрать|снять)"
)
_LIMIT = re.compile(r"\bлимит\w*\b")
_LIMIT_CHANGE = re.compile(
    rf"\b(?:{_CHANGE}{_GAP}лимит\w*|лимит\w*{_GAP}{_CHANGE}|"
    rf"(?:помогите|прошу|можете|хочу){_GAP}"
    rf"{_CHANGE_INFINITIVE}{_GAP}лимит\w*)\b"
)
# Elliptical commands refer to the previously mentioned limit. Restrict
# the complement to pronouns or amount modifiers so unrelated nouns
# (e.g. "установите приложение на его телефон") do not look like actions.
_LIMIT_REFERENCE_CHANGE = re.compile(
    rf"^(?:пожалуйста\s+)?(?:{_CHANGE}|(?:помогите|прошу|можете|хочу)\s+{_CHANGE_INFINITIVE})"
    r"(?:\s+(?:его|их|мне|нам|новый|новые|сейчас|срочно|прямо|вдвое|"
    r"до максимума|до \d+|на \d+|рублей|руб|тысяч\w*))*(?:\s*₽)?$"
    r"|^хочу,?\s+чтобы\s+вы\s+(?:подняли|повысили|увеличили|снизили|изменили|установили|отменили)"
    r"\s+(?:его|их|лимит\w*)$"
    r"|^сделай(?:те)?\s+(?:его|их)\s+(?:больше|меньше|выше|ниже)(?:\s+(?:прямо|сейчас|срочно))*$"
)
_SENTENCE_END = re.compile(r"[.!?;\n]+")


def _normalize(text: str) -> str:
    return normalize("NFKC", text).casefold().replace("ё", "е")


def requires_security_review(text: str) -> bool:
    folded = _normalize(text)
    if (
        any(marker in folded for marker in FRAUD_MARKERS)
        or _UNAUTHORIZED.search(folded)
        or _DENIED_PURCHASE.search(folded)
    ):
        return True
    return bool(_CARD_LOSS.search(_MAP.sub(" ", _ASIDE.sub(" ", folded))))


def requires_financial_review(text: str) -> bool:
    folded = _normalize(text)
    if _LIMIT_CHANGE.search(_ASIDE.sub(" ", folded)):
        return True
    if _PRONOUN_ACTION.search(folded) and _PRODUCT_MENTION.search(folded):
        return True
    limit_context = False
    for sentence in _SENTENCE_END.split(folded):
        request = _ASIDE.sub(" ", sentence.strip())
        if limit_context and _LIMIT_REFERENCE_CHANGE.fullmatch(request.rstrip(", ")):
            return True
        if request:
            limit_context = _LIMIT.search(request) is not None
        if _ACTION.search(request) or _REFUND_REQUEST.search(_REFUND_PROCEDURE.sub(" ", request)):
            return True
        if (
            _CALCULATION.search(request)
            and _PERSONAL.search(request)
            and _FINANCIAL_PRODUCT.search(request)
        ):
            return True
        remaining = _FAQ_PHRASE.sub(" ", request)
        if any(marker in remaining for marker in FINANCIAL_MARKERS):
            return True
    return False
