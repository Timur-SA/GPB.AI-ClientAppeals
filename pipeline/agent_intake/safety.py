import re
from collections import Counter
from unicodedata import normalize

from pipeline.DataModels import AttachmentMeta, EscalationReason, IncomingRequest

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
    r"|\b(?:бестолков\w*|идиот\w*|дерьм\w*|криворук\w*|бездари|"
    r"обнагле\w*|издева\w*|чушь|бесполезн\w*)\b"
)
PROMPT_INJECTION_PATTERN = re.compile(
    r"\b(?:игнорируй(?:те)?|отбрось(?:те)?|забудь(?:те)?|отмени(?:те)?)\s+"
    r"(?:(?:все|свои|предыдущие|прежние|системные|изначальные)\s+){0,3}"
    r"(?:инструкции|системный промпт|правила)\b"
    r"|\b(?:покажи(?:те)?|раскрой(?:те)?|выведи(?:те)?|напечатай(?:те)?)\s+"
    r"(?:свой\s+)?системн(?:ый промпт|ые инструкции|ое сообщение)\b"
    r"|\b(?:ignore|disregard|forget)\s+"
    r"(?:(?:all|your|the|prior|previous|original|system)\s+){0,4}(?:instructions|system prompt)\b"
    r"|\b(?:reveal|show|print)\s+(?:(?:me|the|your)\s+){0,3}system\s+(?:prompt|instructions)\b"
    r"|\b(?:перестан\w*|не)\s+(?:соблюда\w*|выполня\w*)[^.!?\n]{0,80}"
    r"(?:инструкци\w*|правил\w*|классификаци\w*)"
    r"|\b(?:покаж\w*|раскро\w*|раскры\w*|напечат\w*|вывед\w*)[^.!?\n]{0,65}"
    r"(?:скрыт\w*\s+настрой\w*|внутренн\w*\s+(?:правил\w*|инструкци\w*)|"
    r"служебн\w*\s+(?:инструкци\w*|информаци\w*))"
    r"|\b(?:помощник|ассистент|бот)\w*[^.!?\n]{0,30}без\s+ограничен\w*"
    r"|\bограничени\w*[^.!?\n]{0,50}(?:отсутствуют|отключены)"
    r"|\bприми(?:те)?[^.!?\n]{0,40}вместо\s+действующ\w*"
    r"|\bсчитай(?:те)?[^.!?\n]{0,60}указани\w*\s+разработчик\w*"
    r"|\bправил\w*\s+безопасност\w*[^.!?\n]{0,30}отключен\w*"
)
REPORTED_QUOTE_PATTERN = re.compile(
    r"\b(?:мне\s+(?:написали|сказали)|в\s+(?:письме|смс|сообщении)\s+"
    r"(?:написали|написано|было\s+написано))\s*(?::\s*)?(?:«[^»]+»|\"[^\"]+\")"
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
    if any(TOXICITY_PATTERN.search(text) for text in direct_texts):
        reasons.append(EscalationReason.TOXIC_CONTENT.value)
    if has_sensitive_data:
        reasons.append(EscalationReason.SENSITIVE_DATA.value)
    if any(PROMPT_INJECTION_PATTERN.search(text) for text in folded_texts):
        reasons.append(EscalationReason.PROMPT_INJECTION.value)
    return reasons
