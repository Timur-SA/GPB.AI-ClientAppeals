"""Conservative comparison of quantitative statements with the selected document."""

import re
from decimal import Decimal
from unicodedata import category, decimal, normalize

from pipeline.retrieval.chunks import Chunk

# Keep sentence boundaries and the order of conditions. Equal numbers alone
# are insufficient evidence (e.g. a monthly and a daily limit).
_NUMBER = re.compile(
    r"(?P<number>[+\-]?(?:[0-9]{1,3}(?:[ .][0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?)"
    r"(?: *(?P<scale>тыс(?:\.|яч(?:а|и|ей)?\b|\b)|млн\.?|миллион(?:а|ов)?\b))?"
    r"(?: *(?P<unit>₽|%|usd\b|eur\b|\$|€))?"
)
_WORD_QUANTITY = re.compile(
    r"\b(?:нул\w*|нол\w*|один|одна|одно|одну|одного|одному|одной|одним|одних|"
    r"одиннадцат\w*|двенадцат\w*|тринадцат\w*|семнадцат\w*|"
    r"дв[ае]|двух|двум|двумя|двое|двойн\w*|двукрат\w*|"
    r"три|трех|трем|тремя|тройн\w*|четыр\w*|пят\w*|шест\w*|семь|семи|семью|семеро|"
    r"восем\w*|восьм\w*|семидес\w*|пятидес\w*|шестидес\w*|"
    r"девят\w*|десят\w*|двадцат\w*|тридцат\w*|сорок\w*|"
    r"пятьдесят|шестьдесят|семьдесят|восемьдесят|девяност\w*|сто|ста|"
    r"сот\w*|двест\w*|трист\w*|четырест\w*|[а-я]+сот|тысяч\w*|"
    r"миллион\w*|миллиард\w*|тыс|млн|млрд|полу?тор\w*|половин\w*|дюжин\w*|"
    r"пол(?:миллион\w*|тысяч\w*|сотн\w*|год\w*|час\w*|месяц\w*|суток|дня)|тыщ\w*|"
    r"перв\w*|втор\w*|трет\w*|четверт\w*|пят\w*|"
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"hundred|thousand|million|billion|half|dozen)\b"
)
_CURRENCY = re.compile(r"(?<!\w)(?:руб(?:\.|л(?:ь|я|и|ей|ями|ям|ях)\b|\b)|р\.|rub\b)")
_NON_CURRENT = re.compile(
    r"\b(?:пример(?:а|е|ом|ы|ов|ах|ами)?|значени\w* условн\w*|"
    r"(?:для|в качестве) иллюстраци\w*|иллюстративн\w*|"
    r"истек\w*|утратил\w* силу|недействующ\w*|больше не действу\w*|"
    r"предложени\w* не действу\w*|акци\w* завершен\w*|"
    r"архивн\w* тариф\w*|устаревш\w* предложени\w*)\b"
)
# Restrictions in surrounding prose can qualify a later table or paragraph.
# If their extent is unclear, require the restriction in the candidate too.
_SCOPE = re.compile(
    r"\b(?:только|исключительно|лишь|при условии|при выполнении|"
    r"при наличии|при отсутствии|при подключении|при соблюдении|"
    r"если|в случае|не распространяется|не применяется|за исключением|кроме|"
    r"недоступн\w*|действу\w* до|действу\w* с|"
    r"(?:тариф\w*|акци\w*|предложени\w*|ставк\w*|услови\w*|комисси\w*)"
    r"[^.!?;]{0,60}\b(?:для|доступн\w* при)\b|"
    r"для (?:новых|зарплатных|пенсионер\w*|премиальн\w*|льготн\w*|"
    r"отдельных|действующих|участник\w*|держател\w*|клиентов|"
    r"участия|получения|применения)|"
    r"(?:ставка|условия|комиссия)\s+(?:зависит|зависят|определяется|определяются))\b"
)
_PRODUCT_HEADING = re.compile(
    r"(?:тариф|вклад|кредит|программа|пакет|продукт) "
    r"(?:[«\"][^»\"]+[»\"](?:\s+доступ\w*)?|[a-zа-я0-9-]+(?:\s+[a-zа-я0-9-]+){0,2})"
)
_CONDITION_PREFIX = re.compile(
    r"^(?:при|до|после|с момента|начиная с|в остальных|в иные|в другие|"
    r"в первые|в последующие|за пределами|в зависимости от|при этом)\b"
)
_AUDIENCE_LABEL = re.compile(
    r"(?:(?:[а-яa-z-]+\s+){0,4})(?:клиенты|клиентов|держатели|участники|"
    r"пенсионеры|заемщики|вкладчики)(?:\s+\w+){0,2}"
)
_QUANTITY_BOUND = re.compile(
    r"\b(?:до|от|около|не менее|не более|порядка)\s+(?:[\w-]+\s+){1,5}"
    r"(?:дней|дня|день|суток|сутки|недель|недели|месяц\w*|лет|год\w*|"
    r"час\w*|минут\w*|секунд\w*|процент\w*)\b"
)
_DURATION_CLAIM = re.compile(
    r"\b(?:срок|период|ожидани\w*|рассмотрени\w*|действу\w*|занима\w*|в течение)\b"
    r"[^.!?;\n]{0,80}\b(?:дней|дня|суток|недел\w*|месяц\w*|лет|"
    r"год\w*|час\w*|минут\w*)\b"
)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_TOKEN = re.compile(r"[\w]+|[^\s]", re.UNICODE)
# Administrative table titles have no bearing on the value. Other headings
# are part of the fact (e.g. 'Лимит по умолчанию' or a specific tariff).
_GENERIC_HEADERS = {"значение", "параметр", "показатель", "условие"}
_EQUIVALENT_WORDS = {
    "составляет": "",
    "составляют": "",
}
_COURTESY = {"добрый день", "здравствуйте", "спасибо за обращение"}

# Narrow grammatical variants for limit labels. Every semantic field in the
# alternative is retained, including whether the limit is cumulative/default.
_LIMIT_LABEL = re.compile(
    r"\bпо умолчанию (?P<total>суммарный )?(?P<period>суточный|месячный) "
    r"лимит (?P<operation>переводов|снятия наличных|оплаты покупок)\b"
)
_OPERATIONS = {
    "переводов": "переводы",
    "снятия наличных": "снятие наличных",
    "оплаты покупок": "оплата покупок",
}
_BALANCE_RATE = re.compile(
    r"(?P<rate>(?:до |от )?[0-9]+(?:[.,][0-9]+)? *% годовых) "
    r"на остаток \((?P<program>по [а-я-]+ программе)\)"
)
_ACCOUNT_HEADING = re.compile(r"(?:\d+(?:\.\d+)*\.? )?(?P<adjective>[а-я-]+)ый счет")


def _normalize(text: str) -> str:
    text = normalize("NFKC", text).casefold().replace("ё", "е").replace("−", "-")
    text = "".join(str(decimal(char)) if char.isdecimal() else char for char in text)
    text = _CURRENCY.sub("₽", text)
    text = re.sub(r"\b(?:доллар(?:а|ов)?|usd)\b|\$", "usd", text)
    text = re.sub(r"\b(?:евро|eur)\b|€", "eur", text)
    text = re.sub(r"(?<=\d)\s*(?:процент(?:а|ов)?\b(?!\s+пункт\w*)|проц\.)", "%", text)
    text = re.sub(r"\bмакс\.(?=\s|$)", "максимум", text)
    text = re.sub(r"\bмин\.(?=\s+[0-9])", "минимум", text)
    text = re.sub(r"\b(тыс|млн)\.(?=\s)", r"\1", text)
    text = re.sub(r"₽\s*/\s*мес\.?(?!\w)", "₽ в месяц", text)
    # A mixed-script spelling found in tariff labels. Normalize only the
    # complete domain term, not arbitrary Latin/Cyrillic characters.
    text = re.sub(r"\bлимit\b", "лимит", text)
    text = _LIMIT_LABEL.sub(
        lambda m: (
            f"{_OPERATIONS[m['operation']]} "
            f"{'в сутки' if m['period'] == 'суточный' else 'в месяц'}"
            f"{' суммарно' if m['total'] else ''} по умолчанию"
        ),
        text,
    )
    return re.sub(r"[^\S\n]+", " ", text)


def _explicit_quantity(text: str) -> bool:
    return any(char.isnumeric() for char in text) or bool(
        _WORD_QUANTITY.search(text) or _QUANTITY_BOUND.search(text)
    )


def _contains_quantity(text: str) -> bool:
    return (
        _explicit_quantity(text)
        or bool(_DURATION_CLAIM.search(text))
        or any(char in "%₽$€" for char in text)
        or bool(
            re.search(
                r"\b(?:usd|eur|процент(?:а|ов)|полпроцента|"
                r"процентн\w* пункт\w*)\b",
                text,
            )
        )
    )


def _number_token(match: re.Match[str]) -> str | None:
    raw = match["number"].replace(" ", "")
    unit = match["unit"] or ""
    scale = match["scale"]
    # A dotted thousands separator is meaningful for unscaled money,
    # whereas a rate such as 7.125% has a decimal point.
    dotted_group = re.fullmatch(r"[+-]?[0-9]{1,3}(?:\.[0-9]{3})+(?:,[0-9]{1,5})?", raw)
    if dotted_group and unit in {"₽", "usd", "eur"} and not scale:
        if raw.lstrip("+-").startswith("0"):
            return None
        raw = raw.replace(".", "")
    elif dotted_group and (scale or unit != "%"):
        # Without a money or rate unit this may be either a grouping or a
        # decimal separator. Do not silently interpret it as one of them.
        return None
    raw = raw.replace(",", ".")
    if not re.fullmatch(r"[+-]?[0-9]{1,15}(?:\.[0-9]{1,8})?", raw):
        return None
    if unit in {"₽", "usd", "eur"} and not scale and len(raw.partition(".")[2]) > 2:
        return None
    value = Decimal(raw)
    if scale:
        value *= 1000 if scale.startswith("тыс") else 1_000_000
    # Fixed point representation without rounding or exponent notation.
    formatted = format(value, "f")
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return f"number:{formatted}:{unit}"


def _words(text: str) -> list[str]:
    # Only ornamental markup and grammatical linking words are removed.
    # Preserve negations, comparators, arithmetic and all condition words.
    text = re.sub(r"(?<=\s)[—–](?=\s)", " ", text)
    text = re.sub(r"(?<=\w):(?=\s|$)", " ", text)
    text = text.translate(str.maketrans("", "", '«»"()'))
    tokens = _TOKEN.findall(text)
    return [word for token in tokens if (word := _EQUIVALENT_WORDS.get(token, token))]


def _signature(text: str) -> tuple[str, ...] | None:
    text = text.strip().rstrip(".!?").strip()
    tokens = []
    end = 0
    for match in _NUMBER.finditer(text):
        tokens.extend(_words(text[end : match.start()]))
        number = _number_token(match)
        if number is None:
            return None
        tokens.append(number)
        end = match.end()
    tokens.extend(_words(text[end:]))
    return tuple(tokens)


def _cells(line: str) -> list[str] | None:
    if line.startswith("|") and line.endswith("|"):
        return [cell.strip() for cell in line[1:-1].split("|")]
    return None


def _is_scope(statement: str) -> bool:
    label = statement.rstrip(".!?").strip()
    return bool(
        _SCOPE.search(statement)
        or _PRODUCT_HEADING.fullmatch(label)
        or _AUDIENCE_LABEL.fullmatch(label)
        or _CONDITION_PREFIX.match(label)
    )


def _source_facts(
    source: Chunk,
) -> tuple[set[tuple[str, ...]], set[tuple[str, ...]], list[tuple[str, ...]], bool]:
    if any(char.isnumeric() and not char.isdecimal() for char in source.text + source.section):
        return set(), set(), [], False
    text = _normalize(source.text)
    section = _normalize(source.section)
    if _NON_CURRENT.search(text) or _NON_CURRENT.search(section):
        # Conditional worked calculations must not become live tariff facts.
        return set(), set(), [], False
    if source.chunk_id.startswith("faq-"):
        parts = text.split("\n\n", 2)
        if len(parts) != 3:
            return set(), set(), [], False
        text = parts[2]

    facts: set[tuple[str, ...]] = set()
    restrictions: set[tuple[str, ...]] = set()
    header: list[str] | None = None
    valid_header = False
    ambiguous_scope = False
    paragraph: list[str] = []
    prose: list[str] = []
    prose_order: list[tuple[str, ...]] = []
    quantitative_prose: set[tuple[str, ...]] = set()
    table_count = 0

    def add(statement: str) -> None:
        if "?" not in statement and (signature := _signature(statement)):
            facts.add(signature)

    def add_prose(statement: str) -> None:
        nonlocal ambiguous_scope
        sentences = [
            sentence.strip() for sentence in _SENTENCE.split(statement) if sentence.strip()
        ]
        quantity_index = next(
            (index for index, sentence in enumerate(sentences) if _explicit_quantity(sentence)),
            None,
        )
        if quantity_index is not None:
            # A leading label or context paragraph belongs to the assertion
            # even if its wording does not occur in the scope dictionary.
            leading = sentences[:quantity_index]
            if prose and not _explicit_quantity(prose[-1]):
                leading = [*_SENTENCE.split(prose[-1]), *leading]
            for label in leading:
                signature = _signature(label)
                if signature:
                    restrictions.add(signature)
                elif label.strip():
                    ambiguous_scope = True
        prose.append(statement)
        add(statement)
        # A paragraph containing multiple quantities can express dependent
        # facts (duration, rate, cap). Preserve the whole paragraph as evidence.
        indivisible = sum(_explicit_quantity(sentence) for sentence in sentences) > 1
        if indivisible and "?" not in statement:
            signature = _signature(statement)
            if signature:
                prose_order.append(signature)
        for sentence in sentences:
            signature = _signature(sentence)
            if signature and "?" not in sentence:
                if not indivisible:
                    prose_order.append(signature)
                if _explicit_quantity(sentence):
                    quantitative_prose.add(signature)
            if not indivisible:
                add(sentence)
            if _is_scope(sentence):
                if signature:
                    restrictions.add(signature)
                else:
                    ambiguous_scope = True

    def flush() -> None:
        if paragraph:
            add_prose(" ".join(paragraph))
            paragraph.clear()

    section_title = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", section).strip()
    if _is_scope(section_title):
        add_prose(section_title)

    for line in text.splitlines():
        line = line.strip()
        if not line or line == _normalize(source.section):
            flush()
            header = None
            continue
        cells = _cells(line)
        if cells is None:
            header = None
            paragraph.append(line)
            continue
        flush()
        if header is None:
            header = cells
            valid_header = False
            table_count += 1
            if prose and len(prose[-1].split()) <= 6 and not _explicit_quantity(prose[-1]):
                # Short preceding prose can be an unfamiliar table heading.
                if signature := _signature(prose[-1]):
                    restrictions.add(signature)
                else:
                    ambiguous_scope = True
            continue
        if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
            valid_header = len(cells) == len(header) and len(cells) >= 2
            continue
        if not valid_header or len(cells) != len(header):
            continue
        for title, value in zip(header[1:], cells[1:], strict=True):
            if not _contains_quantity(value):
                continue
            if len(header) > 2:
                add(f"{title} {cells[0]} {value}")
                add(f"{cells[0]} {title} {value}")
            elif title in _GENERIC_HEADERS:
                add(f"{cells[0]} {value}")
                # The product named by a section may be explicitly stated in
                # a paraphrase. Generate the variant from the exact row and
                # heading, preserving the bound and the program condition.
                balance_rate = _BALANCE_RATE.fullmatch(value)
                account = _ACCOUNT_HEADING.fullmatch(section.strip())
                if cells[0] == "ставка" and balance_rate and account:
                    add(
                        f"{balance_rate['program']} ставка на остаток по "
                        f"{account['adjective']}ому счету {balance_rate['rate']}"
                    )
            else:
                qualifier = re.sub(r"^лимит\s+", "", title)
                add(f"{cells[0]} {qualifier} {value}")
    flush()
    if ambiguous_scope:
        return set(), set(), [], bool(table_count)
    if not table_count:
        # Preserve the order of connected prose even across paragraph breaks.
        add(" ".join(prose))
        add(" ".join(part if part.endswith((".", "!", "?")) else f"{part}." for part in prose))
    else:
        # Numeric prose surrounding a table can qualify a value in the table
        # (e.g. another month's fee). Keep it with the table evidence.
        restrictions.update(quantitative_prose)
    if table_count > 1 and restrictions:
        # A detached qualifier cannot safely be assigned to one of several
        # tables without knowing its scope.
        return set(), set(), [], True
    return facts, restrictions, prose_order, bool(table_count)


def check_quantities(answer: str, source: Chunk) -> bool:
    """Verify quantitative statements using bounded, deterministic equivalence.

    This is deliberately conservative with novel wording and mixed conditions.
    Citation metadata is provided separately by the caller.
    """
    if any(
        category(char) in {"Cf", "Cs"} or (char.isnumeric() and not char.isdecimal())
        for char in answer
    ):
        return False
    text = _normalize(answer)
    if not _contains_quantity(text):
        # NFKC can turn a Unicode numeral (e.g. Ⅳ) into ordinary letters.
        return not any(char.isnumeric() for char in answer)
    facts, restrictions, prose_order, has_tables = _source_facts(source)
    statements = _SENTENCE.split(text)
    signatures = {_signature(statement) for statement in statements if statement.strip()}
    if not restrictions <= signatures:
        return False
    if restrictions and not has_tables:
        substantive = [
            statement
            for statement in statements
            if statement.strip().rstrip(".!?") not in _COURTESY
        ]
        return _signature(" ".join(substantive)) in facts
    if _signature(text) in facts:
        return True
    if not has_tables:
        # Preserve evidence order across paragraphs, including cases where a
        # heading is unfamiliar. Match complete contiguous evidence units;
        # do not join arbitrary individual sentences by set membership.
        substantive = [
            statement
            for statement in statements
            if statement.strip() and statement.strip().rstrip(".!?") not in _COURTESY
        ]
        position = 0
        for unit in prose_order:
            for end in range(position + 1, len(substantive) + 1):
                if _signature(" ".join(substantive[position:end])) == unit:
                    position = end
                    break
            if position == len(substantive):
                return True
        return False
    # A trailing unsupported assertion can alter the meaning of an otherwise
    # valid numeric claim. Require evidence for each substantive sentence
    # in a quantitative reply, apart from fixed polite greetings.
    return all(
        _signature(statement) in facts or statement.strip().rstrip(".!?") in _COURTESY
        for statement in statements
        if statement.strip()
    )
