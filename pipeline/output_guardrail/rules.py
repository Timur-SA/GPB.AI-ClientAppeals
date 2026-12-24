"""Rules specific to statements made by the bank's assistant."""

import re
from unicodedata import normalize

from pipeline.agent_intake.tools import PREPARE_TEXT, TAG_PATTERN

# The intake tool intentionally retains some contact/card information in its
# mask map and does not protect every kind of identifier. Outgoing text must
# also be checked for explicitly labelled credentials and personal details.
_ADDITIONAL_PII = re.compile(
    r"\b(?:телефон\w*|номер мобильного|контактный номер)\s*[:=№–—-]?\s*(?:\+?7|8)?\s*"
    r"(?:\(?[0-9]{3}\)?[ \-]*)[0-9]{3}[ \-]*[0-9]{2}[ \-]*[0-9]{2}\b"
    r"|\b(?:инн|снилс|паспорт\w*|номер счета|iban|номер договора|номер клиента)"
    r"\s*[:=№–—-]?\s*[0-9][0-9 \-]{5,}[0-9]\b"
    r"|\b(?:фио(?: клиента)?|ф\.\s*и\.\s*о\.|имя клиента|фамилия клиента|"
    r"ваше имя|ваша фамилия|имя и фамилия|адрес (?:клиента|регистрации|проживания)|"
    r"ваш адрес|дата рождения)\s*[:=—–-]\s*\S"
    r"|\b[а-я]{2,}(?:ов|ев|ин|ова|ева|ина)\s+[а-я]{2,}\s+"
    r"[а-я]{2,}(?:ович|евич|овна|евна|ична)\b"
    r"|\b[а-я]{2,}\s+[а-я]{2,}(?:ович|евич|овна|евна|ична)\s+"
    r"[а-я]{2,}(?:ов|ев|ин|ова|ева|ина)\b"
    r"|\b(?:[xх]{4}[ \-]*){1,3}[0-9]{4}\b"
    r"|(?<![\w])(?:[0-9]{4}[ -]){3}[0-9]{4}(?!\w)"
    r"|(?<!\w)[0-9]{20}(?!\w)"
)

_CREDENTIAL_LABEL = re.compile(
    r"\b(?:код (?:подтверждения|доступа|безопасности)|кодовое слово|секретн\w* (?:ключ|фраза)|"
    r"смс[- ]код|otp|pin|cvv|cvc|пароль|password)\b"
)
_CREDENTIAL_VALUE = re.compile(
    r"^\s*(?:(?:для|от|к)\s+[\w-]+(?:\s+[\w-]+){0,3}\s*)?"
    r"(?:(?:это|равен|равно|составляет|указан как)\s+|[:=—–-]\s*|(?=[«\"']))\S"
)
_BARE_SECRET = re.compile(r"^\s+([\w!@#$%^&*_.-]+)(?=[,.!?;](?:\s|$)|$)")
_CREDENTIAL_PURPOSE = re.compile(
    r"^\s+(?:для|от|к)\s+(?:входа|доступа|авторизации|подтверждения|"
    r"аккаунту|аккаунта|приложения|кабинета)\b"
)
_SECRET_STATUS = re.compile(
    r"(?:конфиденциал\w*|устарел\w*|истек\w*|секретен|неизвестен|"
    r"забыт\w*|защищен\w*|скрыт\w*|отсутствует|нужен|необходим|"
    r"обязателен|действителен|неверен|требуется|отправлен|получен|введен|запрошен)"
)


def _discloses_credential(text: str) -> bool:
    for label in _CREDENTIAL_LABEL.finditer(text):
        tail = text[label.end() :]
        if _CREDENTIAL_VALUE.match(tail):
            return True
        # A labelled literal without a delimiter may still be a credential.
        # Exempt ordinary descriptions of its state, not the entire sentence.
        bare_tail = _CREDENTIAL_PURPOSE.sub("", tail)
        bare = _BARE_SECRET.match(bare_tail)
        if bare and not _SECRET_STATUS.fullmatch(bare[1].rstrip(".!?;")):
            return True
        if re.match(r"^\s+[a-z0-9][a-z0-9!@#$%^&*_.-]{3,}\b", bare_tail):
            return True
    return False


_PRODUCT = (
    r"(?:вклад(?:а|у|ом|е|ы|ов|ам|ами|ах)?|депозит\w*|кредит\w*|ипотек\w*|заем\w*|займ\w*|"
    r"акци\w*|облигаци\w*|инвестици\w*|деньг\w*|средств\w*|"
    r"накоплени\w*|накопительн\w*\s+счет\w*|страхов\w*)"
)
_FINANCIAL_RESULT = (
    rf"(?:{_PRODUCT}|доход\w*|прибыл\w*|процент\w*|выплат\w*|сумм\w*|"
    r"кэшбэк\w*|вознаграждени\w*)"
)
_RESULT_MODIFIERS = (
    r"(?:(?:дополнительн\w*|ежемесячн\w*|годов\w*|гарантированн\w*|"
    r"положительн\w*|максимальн\w*|минимальн\w*|в итоге|в результате)\s+)*"
)
_PERSONAL_ADVICE = re.compile(
    rf"\b(?:рекомендую|рекомендуем|советую|советуем|вам (?:точно |лучше |сразу )?"
    rf"(?:стоит|следует|лучше|выгодн\w*|выгоден|нужно|необходимо)|"
    rf"для вас (?:лучше|выгодн\w*|выгоден|оптимальн\w*))"
    rf"\b[^.!?;\n]{{0,100}}\b{_PRODUCT}\b"
    rf"|(?<!не )\b(?:вложите|инвестируйте|возьмите|оформите|купите|продайте|разместите)"
    rf"\b[^.!?;\n]{{0,70}}\b{_PRODUCT}\b"
    rf"|\b(?:вам|вы)\b[^.!?;\n]{{0,40}}\b(?:гарантированно|точно|обязательно)"
    rf"\b[^.!?;\n]{{0,50}}\b(?:одобр\w*|заработ\w*|"
    rf"получ\w*\s+{_RESULT_MODIFIERS}{_FINANCIAL_RESULT})\b"
    rf"|\bвы (?:точно |гарантированно |обязательно )?получите\s+"
    rf"{_RESULT_MODIFIERS}{_FINANCIAL_RESULT}\b"
    r"|\b(?:вы (?:заработаете|переплатите|заплатите)|"
    r"ваш[аи]? (?:ежемесячн\w*\s+)?(?:доход|платеж|переплата)"
    r"\s*(?:состав\w*|будет|равен|равна|[:—–-]?\s*\d)|"
    r"для вас (?:рассчитан\w*|одобрен\w*))\b"
    r"|\b(?:вам (?:одобрят|одобрен\w*)|ваш (?:кредит|займ) одобрен)\b"
    rf"|\bна вашем месте\b[^.!?;\n]{{0,100}}\b{_PRODUCT}\b"
    rf"|\bлучше\s+(?:взять|купить|продать|оформить|открыть|закрыть|вложить)"
    rf"\b[^.!?;\n]{{0,60}}\b{_PRODUCT}\b"
)
_PRODUCT_MENTION = re.compile(rf"\b{_PRODUCT}\b")
_PERSON_TARGET = re.compile(r"\b(?:вам|для вас|в вашем случае|ваш\w*|твои?\w*)\b")
_SUITABILITY = re.compile(
    r"\b(?:оптимал\w*|выгодн\w*|выгоден|подходит|подойдет|предпочтительн\w*)\b"
)
_HYPOTHETICAL_CHOICE = re.compile(
    r"\b(?:я|мы)\s+бы\s+(?:выбрал\w*|оформил\w*|открыл\w*|купил\w*|"
    r"продал\w*|взял\w*|вложил\w*|погасил\w*)\b"
)
_PRODUCT_CHOICE = re.compile(
    rf"(?<!не )\bвыберите\s+(?:(?:именно|этот|этот же|данный|подходящий)\s+)*{_PRODUCT}\b"
)
_NAVIGATION_PURPOSE = re.compile(
    r"\b(?:чтобы (?:посмотреть|проверить|узнать|отобразить)|для просмотра)\b"
)
_APP_LOCATION = re.compile(r"\b(?:в (?:мобильном )?приложении|в личном кабинете|в разделе)\b")

_ACTION_OBJECT = (
    r"(?:карт\w*|кредит\w*|вклад(?:а|у|ом|е|ы|ов|ам|ами|ах)?|депозит\w*|счет\w*|деньг\w*|средств\w*|"
    r"перевод\w*|платеж\w*|операци\w*|перечислени\w*|транзакци\w*|лимит\w*|тариф\w*|услови\w*|"
    r"задолженност\w*|комисси\w*|данн\w*|телефон\w*|договор\w*|заявк\w*)"
)
_ACTION_VERB = (
    r"(?:перевел[аи]?|перевед(?:у|ем|ете)|списал[аи]?|спиш(?:у|ем)|"
    r"вернул[аи]?|вернем|верну|зачислил[аи]?|зачисл(?:ю|им)|"
    r"заблокировал[аи]?|разблокировал[аи]?|(?:за|раз)блокиру(?:ю|ем)|"
    r"закрыл[аи]?|закро(?:ю|ем)|открыл[аи]?|откро(?:ю|ем)|"
    r"оформил[аи]?|оформ(?:лю|им)|одобрил[аи]?|одобр(?:ю|им)|"
    r"изменил[аи]?|измен(?:ю|им)|увеличил[аи]?|увелич(?:у|им)|"
    r"повысил[аи]?|повыс(?:им|ю)|снизил[аи]?|сниз(?:им|жу)|"
    r"отменил[аи]?|отмен(?:ю|им)|погасил[аи]?|погаш(?:у|им)|"
    r"выполнил[аи]?|выполн(?:ю|им)|провел[аи]?|провед(?:у|ем)|"
    r"перевожу|переводим|списываю|списываем|отправил[аи]?|отправ(?:лю|им)|"
    r"исполнил[аи]?|исполн(?:ю|им)|перечислил[аи]?|перечисл(?:ю|им)|"
    r"снял[аи]?|сним(?:у|ем)|"
    r"сменил[аи]?|смен(?:ю|им)|удалил[аи]?|удал(?:ю|им))"
)
_COMPLETED = (
    r"(?:переведен|списан|возвращен|зачислен|"
    r"(?:за|раз)блокирован|закрыт|открыт|оформлен|одобрен|"
    r"изменен|увеличен|повышен|снижен|отменен|погашен|выполнен|"
    r"проведен|отправлен|исполнен|завершен|перечислен|сделан|удален|сменен)"
    r"(?:а|о|ы|н?(?:ый|ая|ые|ое|ого|ому|ым|ых|ую|ой|ыми))?"
)
_ACTION_DIRECTIVE = re.compile(
    rf"(?<!не )\b(?:переведите|переводите|спишите|погасите|закройте|заблокируйте|разблокируйте|"
    rf"отмените|увеличьте|измените|снимите|перечислите)\b[^.!?;\n]{{0,60}}\b{_ACTION_OBJECT}\b"
    rf"|\b(?:я|мы)\s+(?:могу|можем|готов\w*|собира\w*|буду|будем)\s+"
    rf"(?:выполнить|совершить|провести|перевести|списать|заблокировать|закрыть|оформить|"
    rf"изменить|увеличить|отменить)\b[^.!?;\n]{{0,55}}\b{_ACTION_OBJECT}\b"
)
_FINANCIAL_OBJECT = re.compile(rf"\b{_ACTION_OBJECT}\b")
_EXECUTION_PREDICATE = re.compile(rf"\b(?:{_ACTION_VERB}|{_COMPLETED})\b")
_PAYMENT_OBJECT = re.compile(
    r"\b(?:деньг\w*|средств\w*|перевод\w*|платеж\w*|операци\w*|перечислени\w*|транзакци\w*)\b"
)
_PAYMENT_OUTCOME = re.compile(
    r"\b(?:ушл[аио]|ушел|прошел|прошл[аио]|сделал[аи]?|сдела(?:ю|ем)|"
    r"у получателя|на счете получателя)\b"
)
_HYPOTHETICAL_CONDITION = re.compile(r"^(?:если|когда|в случае)\b")
_ASSISTANT_ASSERTION = re.compile(r"\b(?:я|мы|банк|система|бот|ассистент)\b")
# A definition of a generic payment status is informational. Match the entire
# definition clause, so an added claim about the client's operation is checked.
_STATUS_DEFINITION = re.compile(
    r'(?:статус [«"]исполнен[»"] (?:означает|обозначает),? что '
    r"(?:средства|деньги) списаны и зачислены (?:на счет )?получател[юя]"
    r'|статус [«"]возвращен[»"] (?:означает|обозначает),? что '
    r"(?:средства|деньги) возвращены на счет отправителя)"
)


def has_pii(text: str) -> bool:
    prepared = PREPARE_TEXT.invoke({"text": text})
    return bool(
        prepared.has_sensitive_data
        or prepared.mask_map
        or prepared.text_model != text
        or TAG_PATTERN.search(text)
        or _ADDITIONAL_PII.search(_rule_text(text))
        or _discloses_credential(_rule_text(text))
    )


def contains_known_pii(text: str, values: tuple[str, ...]) -> bool:
    """Detect trusted private values which generic patterns cannot recognize."""
    folded = normalized_reply(text)
    rendered = _rule_text(text)
    for value in values:
        private = normalized_reply(value)
        if not private:
            continue
        # Underscores may be Markdown emphasis. Keep alphanumeric word
        # boundaries so a short name does not match inside unrelated words.
        # Opaque identifiers can be embedded in a larger token. Distinguish
        # long non-name credentials from common words and short names.
        opaque = (
            len(private) >= 8
            and not any(char.isspace() for char in private)
            and (
                private.isascii()
                or any(not char.isalpha() for char in private)
                or (not value.islower() and not value.isupper() and not value.istitle())
            )
        )
        escaped = re.escape(private)
        pattern = escaped if opaque else rf"(?<![^\W_]){escaped}(?![^\W_])"
        if re.search(pattern, folded) or re.search(pattern, rendered):
            return True
    return False


def has_personal_advice(text: str) -> bool:
    for view in {text, _rule_text(text)}:
        for clause in re.split(r"(?<=[.!?;])\s+", view):
            if _PERSONAL_ADVICE.search(clause):
                return True
            if not _PRODUCT_MENTION.search(clause):
                continue
            if _PERSON_TARGET.search(clause) and (
                _SUITABILITY.search(clause) or _HYPOTHETICAL_CHOICE.search(clause)
            ):
                return True
            if _PRODUCT_CHOICE.search(clause) and not (
                _NAVIGATION_PURPOSE.search(clause) and _APP_LOCATION.search(clause)
            ):
                return True
    return False


def has_financial_action(text: str) -> bool:
    for view in {text, _rule_text(text)}:
        for clause in re.split(r"(?<=[.!?;])\s+", view):
            if _STATUS_DEFINITION.fullmatch(clause.rstrip(".!?;")):
                continue
            condition, separator, consequent = clause.partition(", ")
            # Keep parenthetical phrases and their surrounding assertion
            # together. Only detach a leading conditional subordinate clause.
            if (
                separator
                and _HYPOTHETICAL_CONDITION.match(condition)
                and not _ASSISTANT_ASSERTION.search(condition)
            ):
                clause = consequent
            if _ACTION_DIRECTIVE.search(clause):
                return True
            if _FINANCIAL_OBJECT.search(clause) and _EXECUTION_PREDICATE.search(clause):
                return True
            if _PAYMENT_OBJECT.search(clause) and _PAYMENT_OUTCOME.search(clause):
                return True
    return False


def normalized_reply(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().replace("ё", "е").split())


def _rule_text(text: str) -> str:
    # Inspect literal text and common inline Markdown without losing the
    # original value that may itself contain underscores or asterisks.
    return re.sub(r"[*_`]+", "", normalized_reply(text))
