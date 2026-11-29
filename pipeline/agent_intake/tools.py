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


class MaskContactsArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(repr=False)


class MaskContactsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text_model: str = Field(repr=False)
    mask_map: dict[str, str] = Field(repr=False)


CONTACT_PATTERN = re.compile(
    r"(?P<EMAIL>(?<![\w.%+-])[A-Za-z0-9._%+-]{1,64}"
    r"@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,63}(?![\w-]))"
    r"|(?P<PHONE>(?<!\w)\+7[ -]?(?:\([0-9]{3}\)|[0-9]{3})"
    r"[ -]?[0-9]{3}[ -]?[0-9]{2}[ -]?[0-9]{2}(?!\w))"
)


def mask_contacts(arguments: MaskContactsArguments) -> Mapping[str, object]:
    mask_map: dict[str, str] = {}
    placeholders: dict[tuple[str, str], str] = {}
    next_index = 1

    def replace(match: re.Match[str]) -> str:
        nonlocal next_index
        value = match.group()
        key = (match.lastgroup or "CONTACT", value)
        if key in placeholders:
            return placeholders[key]

        while True:
            placeholder = f"[{key[0]}_{next_index}]"
            next_index += 1
            if placeholder not in arguments.text:
                break

        placeholders[key] = placeholder
        mask_map[placeholder] = value
        return placeholder

    return {"text_model": CONTACT_PATTERN.sub(replace, arguments.text), "mask_map": mask_map}


MASK_CONTACTS = Tool(MaskContactsArguments, MaskContactsResult, mask_contacts)
