import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field


@dataclass(frozen=True)
class Tool[Arguments: BaseModel, Result: BaseModel]:
    arguments_schema: type[Arguments]
    result_schema: type[Result]
    handler: Callable[[Arguments], Mapping[str, object]]

    def invoke(self, arguments: Mapping[str, object]) -> Result:
        validated = self.arguments_schema.model_validate(arguments, strict=True)
        result = self.handler(validated)
        return self.result_schema.model_validate(result, strict=True)


class PrepareTextArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(repr=False)


class PrepareTextResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text_model: str = Field(repr=False)
    text_l2: str = Field(repr=False)
    mask_map: dict[str, str] = Field(repr=False)
    has_sensitive_data: bool = False


HORIZONTAL_SPACE = r"[ \t\u00a0\u2007\u2009\u202f]"
NUMBER_SEPARATOR = r"[ \t\u00a0\u2007\u2009\u202f‐‑–—-]"
GROUPED_CARD_NUMBER = rf"\d{{4}}(?:{NUMBER_SEPARATOR}++\d{{4}}){{3}}(?!\w)"
# Пробел после короткого кода может отделять от него следующий реквизит.
CODE_SEPARATOR = rf"{NUMBER_SEPARATOR}++(?!{GROUPED_CARD_NUMBER})"


# Compact 8-prefixed phones are indistinguishable from some large numeric
# identifiers. An explicit currency suffix identifies a monetary amount.
PHONE_NUMBER = (
    rf"(?<!\w)(?:(?:[+＋][7７]|[8８](?={NUMBER_SEPARATOR}|\())"
    rf"{NUMBER_SEPARATOR}*+(?:\(\d{{3}}\)|\d{{3}})"
    rf"{NUMBER_SEPARATOR}*+\d{{3}}{NUMBER_SEPARATOR}*+\d{{2}}{NUMBER_SEPARATOR}*+\d{{2}}"
    rf"|[8８]\d{{10}}(?!{HORIZONTAL_SPACE}*(?i:₽|руб\w*|р\.|rub\b)))"
    r"(?!\w)"
)
# Явная подпись телефона снимает неоднозначность с денежной суммой.
PHONE_LABEL = (
    rf"(?i:\b(?:номер{HORIZONTAL_SPACE}+телефона|телефон|phone(?:{HORIZONTAL_SPACE}+number)?))"
    rf"(?:{HORIZONTAL_SPACE}*[:=]{HORIZONTAL_SPACE}*|{HORIZONTAL_SPACE}+)"
)
LABELED_COMPACT_PHONE = rf"{PHONE_LABEL}[8８]\d{{10}}(?!\w)"
CARD_PREFIX = (
    r"(?i:\b(?:номер (?:моей )?карты|карта|card number))"
    r"(?:\s*[:=№–—-]\s*|\s+)"
)
OPEN_CARD_NUMBER = rf"(?:{GROUPED_CARD_NUMBER}|\d{{13,19}}(?!\w))"
# Keep unquoted passphrases protected up to a recognizable next credential.
# Adjacent card-like values are protected even when their checksum is invalid.
NEXT_CREDENTIAL = (
    rf"(?:{LABELED_COMPACT_PHONE}|{PHONE_NUMBER}|(?i:телефон|phone|номер телефона){HORIZONTAL_SPACE}*[:=]?"
    rf"{HORIZONTAL_SPACE}*{PHONE_NUMBER}|{CARD_PREFIX}{OPEN_CARD_NUMBER}|{OPEN_CARD_NUMBER})"
)


REDACTION_PATTERN = re.compile(
    r"(?P<EMAIL>(?<![\w.%+-])[\w.%+-]{1,64}"
    r"@[\w.-]{1,253}\.(?:(?i:xn--)[a-zA-Z0-9-]{2,59}|[^\W\d_]{2,63})(?![\w-]))"
    rf"|(?P<PHONE>(?P<phone_label>{PHONE_LABEL})[8８]\d{{10}}(?!\w)|{PHONE_NUMBER})"
    r"|(?P<PASSWORD>(?P<password_prefix>(?i:\b(?:пароль|password))\s*[:=]\s*)"
    r"(?:\"[^\r\n\"]*\"|«[^\r\n»]*»|“[^\r\n”]*”|'[^\r\n']*'|"
    r"[\"«“'][^\r\n]*|"
    rf"[^\r\n]+?(?=(?<!{HORIZONTAL_SPACE}){HORIZONTAL_SPACE}++(?:{NEXT_CREDENTIAL})|[\r\n]|$)))"
    r"|(?P<SECURITY_CODE>(?P<code_prefix>(?i:\b(?:cvv2?|cvc2?|pin|пин(?:[- ]код)?|otp|"
    r"(?:смс|sms)[- ]код|код (?:из (?:смс|sms)|подтверждения)|одноразовый код))"
    rf"\s*+(?:[:=№–—-]\s*+)?)(?:\d{{2}}(?:{CODE_SEPARATOR}\d{{2}}){{2,3}}"
    rf"|\d{{2,4}}{CODE_SEPARATOR}\d{{2,4}}|\d{{3,8}})(?!\w))"
    r"|(?P<ACCOUNT_NUMBER>(?P<account_prefix>(?i:\b(?:номер\s+сч[её]та|"
    r"(?:расч[её]тный\s+)?сч[её]т|р/с|account\s+number))\s*+(?:[:=№–—-]\s*+)?)\d{20}(?!\w))"
    r"|(?P<PASSPORT_NUMBER>(?P<passport_prefix>(?i:\b(?:паспорт(?:а| рф)?|passport))"
    rf"\s*+(?:[:=№–—-]\s*+)?(?:(?i:серии|серия)\s*+(?:[:=№–—-]\s*+)?)?)"
    rf"\d{{2}}{HORIZONTAL_SPACE}*+\d{{2}}{HORIZONTAL_SPACE}*+(?:[,;]{HORIZONTAL_SPACE}*+)?"
    rf"(?:(?i:номер){HORIZONTAL_SPACE}*+(?:[:=№]{HORIZONTAL_SPACE}*+)?|№{HORIZONTAL_SPACE}*+)?"
    rf"\d{{6}}(?!\w))"
    rf"|(?P<CARD>(?<![\w*•])[*•]{{2,}}(?:{HORIZONTAL_SPACE}++[*•]{{2,}}){{0,2}}"
    rf"{HORIZONTAL_SPACE}*+\d{{4}}(?![\w*•]|(?:{NUMBER_SEPARATOR}++\d{{4}}){{3}}(?!\w)))"
    rf"|(?P<CARD_NUMBER>(?P<card_prefix>{CARD_PREFIX})?(?<!\w){OPEN_CARD_NUMBER})"
)
TAG_PATTERN = re.compile(r"\[[A-Z_]+_[0-9]+\]")
L2_CONTACT_LABELS = {"EMAIL": "[email скрыт]", "PHONE": "[телефон скрыт]"}
SENSITIVE_PREFIXES = {
    "PASSWORD": "password_prefix",
    "SECURITY_CODE": "code_prefix",
    "ACCOUNT_NUMBER": "account_prefix",
    "PASSPORT_NUMBER": "passport_prefix",
    "CARD_NUMBER": "card_prefix",
}


def _passes_luhn_check(value: str) -> bool:
    # Без подписи «номер карты» требуем, чтобы сходилась контрольная цифра.
    digits = [int(char) for char in value if char.isdecimal()]
    doubled = [2 * digit for digit in digits[-2::-2]]
    checksum = sum(digit if digit < 10 else digit - 9 for digit in doubled)
    return (checksum + sum(digits[-1::-2])) % 10 == 0


def prepare_text(arguments: PrepareTextArguments) -> Mapping[str, object]:
    text = arguments.text
    reserved_tags = set(TAG_PATTERN.findall(text))
    mask_map: dict[str, str] = {}
    tags_by_value: dict[tuple[str, str], str] = {}
    model_parts: list[str] = []
    l2_parts: list[str] = []
    next_index = 1
    previous_end = 0
    has_sensitive_data = False
    previous_kind: str | None = None

    for match in REDACTION_PATTERN.finditer(text):
        kind = match.lastgroup
        assert kind is not None  # Каждая ветка шаблона имеет имя.
        prefix_group = SENSITIVE_PREFIXES.get(kind)
        prefix = (match.group(prefix_group) or "") if prefix_group else ""
        if kind == "PHONE":
            prefix = match.group("phone_label") or ""
        value = match.group()[len(prefix) :]
        follows_password = (
            previous_kind == "PASSWORD" and not text[previous_end : match.start()].strip()
        )
        if (
            kind == "CARD_NUMBER"
            and not prefix
            and not follows_password
            and not _passes_luhn_check(value)
        ):
            continue

        key = (kind, value)
        tag = tags_by_value.get(key) if prefix_group is None else None
        if tag is None:
            while True:
                tag = f"[{kind}_{next_index}]"
                next_index += 1
                if tag not in reserved_tags:
                    break
            if prefix_group is None:
                tags_by_value[key] = tag
                mask_map[tag] = value

        unchanged = text[previous_end : match.start()]
        model_parts.extend((unchanged, prefix, tag))
        if prefix_group:
            has_sensitive_data = True
            l2_value = "[чувствительные данные скрыты]"
        else:
            l2_value = value if kind == "CARD" else L2_CONTACT_LABELS[kind]
        l2_parts.extend((unchanged, prefix, l2_value))
        previous_end = match.end()
        previous_kind = kind

    tail = text[previous_end:]
    model_parts.append(tail)
    l2_parts.append(tail)
    return {
        "text_model": "".join(model_parts),
        "text_l2": "".join(l2_parts),
        "mask_map": mask_map,
        "has_sensitive_data": has_sensitive_data,
    }


PREPARE_TEXT = Tool(PrepareTextArguments, PrepareTextResult, prepare_text)
