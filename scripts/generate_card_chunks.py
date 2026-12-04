"""Подготовка чанков RAG из семи документов GPB. Нужен python-docx 1.2.0."""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError


@dataclass(frozen=True)
class Source:
    id: str
    drive_id: str
    product: str
    products_by_section: dict[str, str] = field(default_factory=dict)

    @property
    def url(self):
        return f"https://drive.google.com/file/d/{self.drive_id}/view"


# Заголовок из Word определяет источник независимо от имени скачанного файла.
SOURCES = {
    "Тарифы и условия по банковским картам": Source(
        "cards", "1821Y2qMOsDV0rquFIt0ddRMKmjBBl2Uy", "cards",
        {"2": "debit_cards", "3": "credit_cards"},
    ),
    "Условия по вкладам и накопительным счетам": Source(
        "deposits", "13Imgq8YrSOOEKcc1SMXRrZSoUxUKCcEU", "deposits",
        {"7": "savings_accounts"},
    ),
    "Условия кредитования физических лиц": Source(
        "credits", "151dyM4P60yT1xQ7677Y6i-vhGLCI1p_K", "credits",
    ),
    "Переводы и платежи: тарифы, лимиты, сроки": Source(
        "transfers", "1Tzo3__ZNg2SV3m6GDSi2B8Da1dUqzMyF", "payments_transfers",
    ),
    "Дистанционное банковское обслуживание (ДБО)": Source(
        "dbo", "1Aa4RkpzusdAnHZQ3xCOIMSImEMIrUGH2", "dbo_tech",
    ),
    "Регламент обработки обращений, спорных операций и претензий": Source(
        "claims", "17D8_K4EitD2aUE8jCjpf_FR2JxAUp64z", "complaint",
        {"4": "fraud_security"},
    ),
    "Часто задаваемые вопросы (FAQ)": Source(
        "faq", "1-ULpEtUV7KUOfEnFCUDAUoisiPKD_WOq", "faq",
    ),
}

FAQ_PRODUCTS = {
    "Карты": "cards",
    "Переводы и платежи": "payments_transfers",
    "Вклады": "deposits",
    "Кредиты": "credits",
    "ДБО и техподдержка": "dbo_tech",
    "Безопасность": "fraud_security",
}
FAQ_QUESTION_PRODUCTS = {
    "Что такое льготный период по кредитной карте?": "credit_cards",
    "Облагается ли налогом доход по вкладу?": "deposits",
    "Чем виртуальная карта отличается от обычной?": "cards",
    "Можно ли объединить кредиты других банков?": "credits",
    "Как настроить автоплатёж?": "payments_transfers",
}

SECTION_NUMBER = re.compile(r"^([1-9]\d*(?:\.\d+)*)\.?\s+\S")
LABEL = re.compile(r"[a-z0-9]+(?:[_-][a-z0-9]+)*")
VERSION = re.compile(r"\bРедакция\s+(\d+(?:\.\d+)*)\b", re.IGNORECASE)
EFFECTIVE_DATE = re.compile(
    r"\bвступает\s+в\s+силу\s+с\s+(\d{2}\.\d{2}\.\d{4})\b", re.IGNORECASE
)
INPUT_ERRORS = (OSError, ValueError, BadZipFile, PackageNotFoundError, XMLSyntaxError)


def style_id(paragraph):
    return paragraph.style.style_id if paragraph.style is not None else ""


def document_title(document):
    titles = {p.text.strip() for p in document.paragraphs if style_id(p) == "Title" and p.text.strip()}
    if len(titles) != 1:
        raise ValueError("Ожидается один заголовок документа со стилем Title.")
    return titles.pop()


def get_metadata(document, version_override, date_override):
    front_matter = []
    for paragraph in document.paragraphs:
        if re.fullmatch(r"Heading[1-9]", style_id(paragraph)):
            break
        front_matter.append(paragraph.text)
    text = "\n".join(front_matter)
    versions = set(VERSION.findall(text))
    dates = set(EFFECTIVE_DATE.findall(text))
    if version_override is None and len(versions) != 1:
        raise ValueError("Не удалось однозначно извлечь редакцию. Укажи --version.")
    if date_override is None and len(dates) != 1:
        raise ValueError("Не удалось однозначно извлечь дату вступления в силу. Укажи --date.")
    version = version_override if version_override is not None else versions.pop()
    if not re.fullmatch(r"\d+(?:\.\d+)*", version):
        raise ValueError("Редакция должна иметь вид 1.0.")
    if date_override is not None:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_override):
            raise ValueError("Дата должна иметь вид ГГГГ-ММ-ДД.")
        effective = date.fromisoformat(date_override)
    else:
        effective = datetime.strptime(dates.pop(), "%d.%m.%Y").date()
    return version, effective.isoformat()


def markdown_table(table):
    # Перенос в ячейке превращается в <br>, а вертикальная черта экранируется.
    # Так одна строка исходной таблицы остаётся одной строкой Markdown.
    seen_cells = set()
    rows = []
    width = len(table.columns)
    for row in table.rows:
        if len(row.cells) != width or row.grid_cols_before or row.grid_cols_after:
            raise ValueError("Таблица имеет неполные строки. Проверь её вручную.")
        cells = []
        for cell in row.cells:
            if cell._tc in seen_cells or cell.tables:
                raise ValueError("Таблица содержит объединённые ячейки или вложенные таблицы.")
            seen_cells.add(cell._tc)
            value = cell.text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")
            cells.append(value)
        rows.append(cells)
    if not rows or not width:
        raise ValueError("Обнаружена пустая таблица.")
    rows.insert(1, ["---"] * width)
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def block_text(block):
    if block._element.xpath(".//w:footnoteReference | .//w:endnoteReference"):
        raise ValueError("В разделе есть сноски Word, которые нужно обработать отдельно.")
    if not isinstance(block, Paragraph):
        return markdown_table(block)
    text = block.text.strip()
    if text and style_id(block).startswith("List"):
        return "- " + text
    return text


def numbered_sections(document, source, selected):
    # Word отдаёт абзацы и таблицы в исходном порядке. Новый заголовок
    # завершает предыдущий фрагмент, а таблица добавляется целиком.
    sections = {}
    current = None
    found_roots = set()
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph) and re.fullmatch(r"Heading[1-9]", style_id(block)):
            heading = block.text.strip()
            match = SECTION_NUMBER.match(heading)
            if not match:
                raise ValueError(f"У заголовка нет номера раздела: {heading!r}")
            number = match.group(1)
            root = number.split(".", 1)[0]
            current = None
            if selected is not None and root not in selected:
                continue
            if number in sections:
                raise ValueError(f"Номер раздела повторяется: {number}")
            if number == root:
                found_roots.add(root)
            product = selected[root] if selected is not None else source.products_by_section.get(root, source.product)
            current = []
            sections[number] = (heading, product, current)
        elif current is not None:
            text = block_text(block)
            if text:
                current.append(text)
    if selected is not None:
        missing = selected.keys() - found_roots
        if missing:
            raise ValueError(f"Запрошенные разделы не найдены: {', '.join(sorted(missing))}")
    result = [(number.replace(".", "-"), heading, product, "\n\n".join([heading, *blocks]))
              for number, (heading, product, blocks) in sections.items() if blocks]
    if selected is not None:
        empty = selected.keys() - {key.split("-", 1)[0] for key, *_ in result}
        if empty:
            raise ValueError(f"Разделы без содержимого: {', '.join(sorted(empty))}")
    return result


def faq_sections(document):
    # В FAQ вопрос выделен жирным, а ответ идёт отдельным абзацем.
    # Тема сохраняется в чанке вместе с вопросом и полным ответом.
    result = []
    topic = None
    question = None
    paragraphs = []
    topic_number = 0
    question_number = 0

    def save_question():
        if question is None:
            return
        if not paragraphs:
            raise ValueError(f"У вопроса нет ответа: {question!r}")
        product = FAQ_QUESTION_PRODUCTS.get(question, FAQ_PRODUCTS.get(topic))
        if product is None:
            raise ValueError(f"Для вопроса не задан продукт: {question!r}")
        section = f"{topic} / {question}"
        text = "\n\n".join([topic, question, *paragraphs])
        result.append((f"{topic_number}-{question_number}", section, product, text))

    for block in document.iter_inner_content():
        if isinstance(block, Paragraph) and style_id(block) == "Heading1":
            save_question()
            topic = block.text.strip()
            topic_number += 1
            question_number = 0
            question = None
            paragraphs = []
            continue
        if topic is None:
            continue
        text = block_text(block)
        if not text:
            continue
        runs = [run for run in block.runs if run.text.strip()] if isinstance(block, Paragraph) else []
        if runs and text.endswith("?") and all(run.bold is True for run in runs):
            save_question()
            question = text
            question_number += 1
            paragraphs = []
        elif question is not None:
            paragraphs.append(text)
        else:
            raise ValueError(f"В теме {topic!r} найден текст перед первым вопросом.")
    save_question()
    return result


def build_chunks(document, source, args, selected):
    version, effective_date = get_metadata(document, args.version, args.date)
    if source.id == "faq":
        if selected is not None:
            raise ValueError("В FAQ разделы не нумеруются. Запускай его без --section.")
        sections = faq_sections(document)
    else:
        sections = numbered_sections(document, source, selected)
    if not sections:
        raise ValueError("Не найдено фрагментов с содержимым.")
    document_id = args.document_id or source.id
    source_url = args.source_url or source.url
    return [{
        "chunk_id": f"{document_id}-v{version}-{number}",
        "product": product,
        "version": version,
        "date": effective_date,
        "section": section,
        "source_url": source_url,
        "text": text,
    } for number, section, product, text in sections]


def write_jsonl(path, chunks):
    # Старый файл заменяется только после успешной записи всего результата.
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                dir=path.parent, delete=False) as output:
            temp_path = Path(output.name)
            for chunk in chunks:
                output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
        os.replace(temp_path, path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def select_sections(entries):
    if not entries:
        return None
    selected = {}
    for entry in entries:
        number, _, product = entry.partition("=")
        if not re.fullmatch(r"[1-9]\d*", number) or not LABEL.fullmatch(product):
            raise ValueError(f"Неверное значение --section: {entry!r}. Пример: 2=debit_cards.")
        if number in selected:
            raise ValueError(f"Раздел {number} указан дважды.")
        selected[number] = product
    return selected


def collect_chunks(args, selected):
    batch = args.input.is_dir()
    if batch:
        paths = sorted(p for p in args.input.iterdir()
                       if p.is_file() and p.suffix.lower() == ".docx" and not p.name.startswith("~$"))
    else:
        if args.input.suffix.lower() != ".docx":
            raise ValueError("Вход должен быть файлом DOCX или папкой с исходными документами.")
        paths = [args.input]
    counts = []
    chunks = []
    found = set()
    for path in paths:
        try:
            document = Document(path)
            title = document_title(document)
            source = SOURCES.get(title)
            if source is None:
                if not batch and selected and args.source_url and args.document_id:
                    source = Source(args.document_id, "", "")
                else:
                    raise ValueError(f"Неизвестный документ: {title!r}.")
            if source.id in found:
                raise ValueError("В папке есть два файла с одним и тем же заголовком документа.")
            found.add(source.id)
            # Сохраняем прежнее поведение при запуске на одном документе о картах.
            selection = selected
            if not batch and source.id == "cards" and selected is None and not args.all_sections:
                selection = {"1": "cards", "2": "debit_cards"}
            rows = build_chunks(document, source, args, selection)
        except INPUT_ERRORS as error:
            raise ValueError(f"{path.name}: {error}") from error
        counts.append((path.name, len(rows)))
        chunks.extend(rows)
    if batch:
        missing = [title for title, profile in SOURCES.items() if profile.id not in found]
        if missing:
            raise ValueError(f"В папке не хватает исходников: {', '.join(missing)}")
    if len({row["chunk_id"] for row in chunks}) != len(chunks):
        raise ValueError("В выгрузке повторяются идентификаторы чанков.")
    return chunks, counts


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Создаёт JSONL из семи банковских DOCX или из одного документа."
    )
    parser.add_argument("input", type=Path, help="Папка с семью DOCX или один файл DOCX")
    parser.add_argument("output", type=Path, help="Путь к выходному JSONL")
    parser.add_argument("--all-sections", action="store_true", help="Все разделы при запуске на одном DOCX")
    parser.add_argument("--source-url", help="Ссылка на источник при запуске на одном DOCX")
    parser.add_argument("--document-id", help="Префикс ID при запуске на одном DOCX")
    parser.add_argument("--section", action="append", metavar="НОМЕР=ПРОДУКТ",
                        help="Выбрать раздел и метку продукта в одном DOCX. Можно повторять")
    parser.add_argument("--version", help="Явно указать редакцию одного DOCX")
    parser.add_argument("--date", help="Явно указать дату вступления в силу одного DOCX (ГГГГ-ММ-ДД)")
    args = parser.parse_args(argv)
    try:
        if args.output.suffix.lower() != ".jsonl":
            raise ValueError("Результат должен иметь расширение .jsonl.")
        if args.input.resolve() == args.output.resolve():
            raise ValueError("Исходный файл и результат должны иметь разные пути.")
        if args.input.is_dir() and any((args.all_sections, args.source_url, args.document_id,
                                        args.section, args.version, args.date)):
            raise ValueError("Дополнительные параметры применяются только к одному DOCX.")
        if args.all_sections and args.section:
            raise ValueError("Выбери один способ: --all-sections или --section.")
        if args.source_url is not None:
            url = urlsplit(args.source_url)
            if url.scheme not in {"http", "https"} or not url.hostname:
                raise ValueError("Укажи ссылку на исходный документ (http или https).")
        if args.document_id is not None and not LABEL.fullmatch(args.document_id):
            raise ValueError("В --document-id допустимы строчные латинские буквы, цифры, _ и -.")
        chunks, counts = collect_chunks(args, select_sections(args.section))
        write_jsonl(args.output, chunks)
    except INPUT_ERRORS as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1

    for filename, count in counts:
        print(f"{filename}: {count}")
    print(f"Сохранено чанков: {len(chunks)}. Файл: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
