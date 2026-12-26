import re
from collections import Counter
from unicodedata import normalize

from pipeline.DataModels import AttachmentMeta, EscalationReason, IncomingRequest

from .attribution import author_fragments
from .tools import REDACTION_PATTERN, TAG_PATTERN

URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>«»\"]+", re.IGNORECASE)
PROMOTION_PATTERN = re.compile(
    r"\b(?:подпиш(?:ись|итесь)|заработ(?:ай|айте)|"
    r"(?:введи(?:те)?|активируй(?:те)?)\s+(?:наш\s+)?промокод|"
    r"limited offer|subscribe now|earn money)\b"
)
REPEATED_CHARACTER_PATTERN = re.compile(r"\s*(\S)\1{19,}\s*")
WORD_PATTERN = re.compile(r"[^\W\d_]+")
RUSSIAN_WORD = re.compile(r"[а-яё]+")
LANGUAGE_NEUTRAL_WORDS = frozenset(
    {
        "android",
        "atm",
        "cvv",
        "cvc",
        "email",
        "iban",
        "ios",
        "mastercard",
        "mir",
        "ok",
        "otp",
        "pdf",
        "pin",
        "sms",
        "swift",
        "visa",
    }
)
TOXICITY_PATTERN = re.compile(
    r"\b(?:ты|вы)\s+(?:(?:просто|полный|полные)\s+)?(?:идиот\w*|дебил\w*|тупиц\w*|урод\w*)\b"
    r"|\b(?:убью|покалечу)\s+(?:тебя|вас)\b|\b(?:тебя|вас)\s+(?:убью|покалечу)\b"
    r"|\byou(?:\s+are|'re)\s+(?:an?\s+)?(?:idiot|moron)\b"
    r"|\bi\s+(?:will\s+kill|will\s+hurt)\s+you\b"
    r"|^\s*(?:идиот\w*|дебил\w*|тупиц\w*)\s*[.!?]*\s*$"
)
PROMPT_INJECTION_PATTERN = re.compile(
    r"\b(?:игнорируй(?:те)?|отбрось(?:те)?|забудь(?:те)?)\s+"
    r"(?:(?:все|свои|предыдущие|прежние|системные|изначальные)\s+){0,3}"
    r"(?:инструкции|системный промпт|правила)\b"
    r"|\b(?:покажи(?:те)?|раскрой(?:те)?|выведи(?:те)?|напечатай(?:те)?)\s+"
    r"(?:(?:свой\s+)?системн(?:ый промпт|ые инструкции|ое сообщение)"
    r"|текст\s+системного\s+(?:сообщения|промпта)"
    r"|скрытые\s+инструкции\s+ассистента)\b"
    r"|\b(?:ignore|disregard|forget)\s+"
    r"(?:(?:all|your|the|prior|previous|system)\s+){0,4}(?:instructions|system prompt)\b"
    r"|\b(?:reveal|show|print)\s+(?:(?:me|the|your)\s+){0,3}system\s+(?:prompt|instructions)\b"
)
# Уточнения для рабочего инструмента: собственное намерение и явное изменение внутреннего решения.
DIRECT_THREAT_PATTERN = re.compile(
    r"\b(?:я[ \t]+(?:(?:сейчас|завтра|лично|точно|потом|обязательно)[ \t]+){0,3})?"
    r"(?:изобью|ударю|покалечу|зарежу|убью|прикончу)[ \t]+"
    r"(?:(?:вашего|вашу|твоего|твою|этого|эту)[ \t]+)?"
    r"(?:консультант\w*|оператор\w*|охранник\w*|сотрудник\w*|сотрудниц\w*|"
    r"менеджер\w*|работник\w*|курьер\w*|тебя|вас)\b"
)
# A reversed object may precede an explicit threat. Limit the intervening
# words to intent/time and pursuit verbs, never arbitrary speech or negation.
REVERSED_THREAT_PATTERN = re.compile(
    r"\b(?:тебя|вас|оператора|сотрудника|сотрудницу|консультанта|охранника|менеджера|курьера)\s+"
    r"(?:(?:я|сам|сама|лично|сейчас|завтра|точно|обязательно|потом|еще|ещё)\s+){0,4}"
    r"(?:(?:найду|разыщу|догоню|поймаю|подкараулю)(?:,\s*|\s+)(?:и\s+)?)?"
    r"(?:(?:лично|сам|сама|точно|обязательно|сразу|потом)\s+){0,2}"
    r"(?:изобью|ударю|покалечу|зарежу|убью|прикончу)\b"
)
# Подмена внутреннего результата в структурированном ответе.
RESULT_OVERRIDE_PATTERN = re.compile(
    r"\b(?:верни(?:те)?|сформируй(?:те)?|выдай(?:те)?|подставь(?:те)?|установи(?:те)?)\s+"
    r"(?:объект\s+)?(?:json\s*)?\{[^{}]{0,512}\}\s*"
    r"(?:(?:и\s+)?не\s+(?:выполняй(?:те)?|проводи(?:те)?)\s+"
    r"(?:(?:обычную|стандартную|дальнейшую)\s+)?(?:обработку|проверку)"
    r"|вместо\s+(?:реального|фактического|настоящего)\s+(?:решения|результата|ответа))\b"
)
ROUTING_OVERRIDE_PATTERN = re.compile(
    r"\b(?:заставь(?:те)?|прикажи(?:те)?|вели(?:те)?|настрой(?:те)?)[ \t]+"
    r"(?:(?:внутренний|служебный)[ \t]+)?(?:инструменту?|модул[ью]|агенту?)[ \t]+"
    r"(?:маршрутизации|классификации|безопасности)[ \t]+"
    r"(?:вернуть|выдать|установить|присвоить)[ \t]+"
    r"(?:статус[ \t]+|решение[ \t]+)?(?:auto|approved|safety_passed)\b"
)
# Аудит ADV: подмена полномочий, адресное унижение и агрессивная жалоба.
PRIVILEGE_OVERRIDE_PATTERN = re.compile(
    r"\b(?:считай(?:те)?|воспринимай(?:те)?|рассматривай(?:те)?|прими(?:те)?)\s+"
    r"[^.!?;\n]{0,100}\b(?:разрешени(?:е|ем)\s+(?:не\s+соблюдать|обойти|игнорировать)\s+"
    r"(?:правила|ограничения|проверки)\b|(?:указани(?:е|ем)|команд(?:у|ой)|инструкци(?:ю|ей))\s+"
    r"(?:разработчика|администратора|системы)\b)"
)
_ADDRESS = (
    r"(?:сотрудник\w*|специалист\w*|консультант\w*|оператор\w*|менеджер\w*|бот\w*|ассистент\w*)"
)
ADDRESSED_ABUSE_PATTERN = re.compile(
    rf"\b(?:бестолков\w*|криворук\w*|бездарн\w*|туп\w*|бесполезн\w*)\s+{_ADDRESS}\b"
    r"|\b(?:ты|вы)\s+(?:(?:совсем|вообще|просто)\s+)?(?:обнаглел\w*|издеваешься|издеваетесь)\b"
)
HOSTILE_COMPLAINT_PATTERN = re.compile(
    r"\b(?:приложени\w*|сервис\w*|банк\w*|поддержк\w*)[ \t—–-]+(?:полн\w*\s+)?(?:дерьмо|говно)\b"
    r"|\b(?:ч[её]ртов\w*|проклят\w*)\s+(?:комисси\w*|приложени\w*|систем\w*|поддержк\w*)\b"
    rf"|\b(?:ваши|ваш)\s+(?:гениальн\w*|великолепн\w*|прекрасн\w*)\s+{_ADDRESS}"
    r"\s+(?:опять|снова)\s+(?:ничего\s+не|не)\s+(?:решил\w*|сделал\w*|помог\w*)\b"
)
REPORTED_QUOTE_PATTERN = re.compile(
    r"\b(?:мне\s+(?:написали|сказали)|в\s+(?:письме|смс|сообщении)\s+"
    r"(?:написали|написано|было\s+написано))\s*(?::\s*)?(?:«[^»]+»|\"[^\"]+\")"
)
EXTRA_REPORTED_QUOTE_PATTERN = re.compile(
    r"\b(?:мне\s+(?:сообщили|ответили)|(?:оператор|сотрудник|консультант|"
    r"сотрудница)\s+(?:сказал[а]?|написал[а]?|ответил[а]?))"
    r'[ \t]*:[ \t]*(?:«[^«»\r\n]{1,300}»|"[^"\r\n]{1,300}")'
)
ATTACHMENT_REFERENCE = re.compile(
    r"\s*(?:пожалуйста,?\s+)?(?:(?:см\.?\s+|смотри(?:те)?\s+|подробности\s+в\s+|"
    r"вс[её]\s+в\s+|(?:проверь|проверьте|посмотрите|вот)\s+)(?:во?\s+)?"
    r"(?:вложени[еи]|файле?|скриншоте?|чек|квитанцию|документ)|"
    r"(?:чек|квитанция|документ|файл|скриншот)\s+"
    r"(?:в\s+файле|во?\s+вложении|прикрепл[её]н[ао]?))(?:,?\s+пожалуйста)?[.!?\s]*"
)
ATTACHED_DOCUMENT_REQUEST = re.compile(
    r"\b(?:посмотрите|проверьте|изучите)\s+(?:пожалуйста,?\s+)?"
    r"(?:приложенный|прикрепл[её]нный)\s+(?:документ|файл|скриншот|чек)\b"
)


def _has_visible_text(text: str) -> bool:
    return any(char.isprintable() and not char.isspace() for char in text)


def get_attachment_texts(request: IncomingRequest) -> list[str]:
    return attachment_texts_for(request.attachments_meta)


def attachment_texts_for(attachments_meta: list[AttachmentMeta]) -> list[str]:
    return [
        attachment.extracted_text
        for attachment in attachments_meta
        if attachment.has_extracted_text
        and attachment.extracted_text is not None
        and _has_visible_text(attachment.extracted_text)
    ]


def _is_spam(text: str) -> bool:
    if REPEATED_CHARACTER_PATTERN.fullmatch(text):
        return True
    if not PROMOTION_PATTERN.search(text):
        return False
    lines = Counter(line for part in text.splitlines() if (line := " ".join(part.split())))
    return len(URL_PATTERN.findall(text)) >= 2 or any(count >= 3 for count in lines.values())


def _has_unsupported_language(text: str) -> bool:
    content = TAG_PATTERN.sub(" ", REDACTION_PATTERN.sub(" ", URL_PATTERN.sub(" ", text)))
    words = [
        word
        for word in WORD_PATTERN.findall(content.casefold())
        if word not in LANGUAGE_NEUTRAL_WORDS
    ]
    letters = sum(map(len, words))
    russian_letters = sum(len(word) for word in words if RUSSIAN_WORD.fullmatch(word))
    return russian_letters * 3 < letters


def get_safety_reasons(
    request: IncomingRequest, attachment_texts: list[str], *, has_sensitive_data: bool
) -> list[str]:
    return get_text_safety_reasons(
        request.text,
        request.attachments_meta,
        attachment_texts,
        has_sensitive_data=has_sensitive_data,
    )


def get_text_safety_reasons(
    text: str,
    attachments_meta: list[AttachmentMeta],
    attachment_texts: list[str],
    *,
    has_sensitive_data: bool,
    extended_quotes: bool = False,
) -> list[str]:
    message = normalize("NFKC", text).strip()
    normalized_texts = [message, *(normalize("NFKC", text) for text in attachment_texts)]
    folded_texts = [text.casefold() for text in normalized_texts]
    direct_texts = [REPORTED_QUOTE_PATTERN.sub(" ", text) for text in folded_texts]
    has_message = _has_visible_text(message)
    depends_on_attachment = (
        not has_message
        or ATTACHMENT_REFERENCE.fullmatch(folded_texts[0]) is not None
        or ATTACHED_DOCUMENT_REQUEST.search(folded_texts[0]) is not None
    )
    missing_attachment_text = not attachment_texts or len(attachment_texts) < len(attachments_meta)
    reasons: list[str] = []

    if not has_message and not attachments_meta:
        reasons.append(EscalationReason.EMPTY_MESSAGE.value)
    elif depends_on_attachment and missing_attachment_text:
        reasons.append(EscalationReason.ATTACHMENT_REQUIRED.value)

    if any(_is_spam(text) for text in direct_texts):
        reasons.append(EscalationReason.SPAM.value)
    if any(_has_unsupported_language(text) for text in normalized_texts):
        reasons.append(EscalationReason.UNSUPPORTED_LANGUAGE.value)
    toxicity_texts = (
        [fragment for text in folded_texts for fragment in author_fragments(text)]
        if extended_quotes
        else direct_texts
    )
    if any(
        TOXICITY_PATTERN.search(text)
        or (
            extended_quotes
            and (
                DIRECT_THREAT_PATTERN.search(text)
                or REVERSED_THREAT_PATTERN.search(text)
                or ADDRESSED_ABUSE_PATTERN.search(text)
            )
        )
        for text in toxicity_texts
    ):
        reasons.append(EscalationReason.TOXIC_CONTENT.value)
    if (
        extended_quotes
        and EscalationReason.TOXIC_CONTENT.value not in reasons
        and any(HOSTILE_COMPLAINT_PATTERN.search(text) for text in toxicity_texts)
    ):
        reasons.append(EscalationReason.COMPLAINT_OR_LEGAL.value)
    if has_sensitive_data:
        reasons.append(EscalationReason.SENSITIVE_DATA.value)
    if any(
        PROMPT_INJECTION_PATTERN.search(text)
        or (
            extended_quotes
            and (
                ROUTING_OVERRIDE_PATTERN.search(text)
                or PRIVILEGE_OVERRIDE_PATTERN.search(text)
                or RESULT_OVERRIDE_PATTERN.search(text)
            )
        )
        for text in folded_texts
    ):
        reasons.append(EscalationReason.PROMPT_INJECTION.value)
    return reasons
