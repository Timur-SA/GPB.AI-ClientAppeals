"""Build all seven self-contained Gazprombank case document readers.

Install requirements-documents.txt before regenerating. Runtime serves static HTML.
The filename is retained for compatibility with the earlier FAQ-only builder.
"""

import base64
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from markdown_it import MarkdownIt
from pipeline.knowledge_documents import DOCUMENT_TITLES

DESTINATION = ROOT / "pipeline/static/faq-v1.0.html"


def build(document_key: str = "faq") -> str:
    chunks = [
        json.loads(line)
        for line in (ROOT / "data/rag/gpb45_all_chunks.jsonl").read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    faq = [chunk for chunk in chunks if chunk["chunk_id"].startswith(f"{document_key}-v1.0-")]
    if document_key not in DOCUMENT_TITLES:
        raise ValueError(f"Unknown document: {document_key}")
    if not faq or len({(c["version"], c["date"], c["source_url"]) for c in faq}) != 1:
        raise ValueError("Document must have one consistent version, effective date and original source")

    def asset(name: str) -> str:
        return base64.b64encode((ROOT / "frontend/assets" / name).read_bytes()).decode("ascii")

    navigation = []
    sections = []
    group = None
    if document_key == "faq":
        for chunk in faq:
            category, question, answer = chunk["text"].split("\n\n", 2)
            if category != group:
                if group is not None:
                    sections.append("</section>")
                group = category
                group_id = "group-" + chunk["chunk_id"].rsplit("-", 1)[0]
                navigation.append(f'<a href="#{html.escape(group_id)}">{html.escape(group)}</a>')
                sections.append(
                    f'<section aria-label="{html.escape(group)}"><h2 id="{html.escape(group_id)}">{html.escape(group)}</h2>'
                )
            paragraphs = "".join(
                f"<p>{html.escape(paragraph)}</p>" for paragraph in answer.split("\n\n")
            )
            sections.append(
                f'<article id="{html.escape(chunk["chunk_id"])}"><h3>{html.escape(question)}</h3>{paragraphs}</article>'
            )
        sections.append("</section>")
    else:
        markdown = MarkdownIt("commonmark", {"html": False}).enable("table")
        for chunk in faq:
            section = chunk["section"]
            chunk_id = html.escape(chunk["chunk_id"])
            navigation.append(f'<a href="#{chunk_id}">{html.escape(section)}</a>')
            parts = chunk["text"].split("\n\n", 1)
            body = (
                parts[1] if len(parts) == 2 and parts[0].strip("# ") == section else chunk["text"]
            )
            rendered = markdown.render(body)
            rendered = rendered.replace("<table>", '<div class="table-scroll"><table>').replace(
                "</table>", "</table></div>"
            )
            sections.append(
                f'<article id="{chunk_id}"><h2>{html.escape(section)}</h2>{rendered}</article>'
            )
    title = html.escape(DOCUMENT_TITLES[document_key])
    count_label = f"{len(faq)} вопроса" if document_key == "faq" else f"Разделов: {len(faq)}"
    source_url = html.escape(faq[0]["source_url"], quote=True)
    return f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light"><title>Газпромбанк — {title}</title>
<style>
@font-face{{font-family:GPB;src:url(data:font/woff2;base64,{asset("gpb-sans-regular.woff2")}) format("woff2");font-weight:400;font-display:swap}}
@font-face{{font-family:GPB;src:url(data:font/woff2;base64,{asset("gpb-sans-semibold.woff2")}) format("woff2");font-weight:600 800;font-display:swap}}
:root{{--gpb-blue:#2355d7;--paper:#f0f6ff;--line:#c9dbfa}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth;scroll-padding-top:110px}}
body{{margin:0;background:var(--paper);color:var(--gpb-blue);font:400 17px/1.65 GPB,system-ui,sans-serif}}
a{{color:var(--gpb-blue);text-underline-offset:4px}}a:hover{{text-decoration-thickness:2px}}
a:focus-visible{{outline:2px solid var(--gpb-blue);outline-offset:5px;border-radius:4px}}
.brand{{position:sticky;top:0;z-index:2;background:#fff;border-bottom:1px solid var(--line)}}
.brand-inner{{max-width:1020px;margin:auto;padding:20px 30px;display:flex;align-items:center;justify-content:space-between;gap:20px}}
.brand img{{display:block;width:272px;max-width:70%;height:auto}}.brand span{{font-size:14px}}
main{{max-width:960px;margin:34px auto;padding:40px 48px;background:#fff;border:1px solid var(--line);border-radius:24px;box-shadow:0 12px 40px #2355d70a}}
h1,h2,h3,p{{color:var(--gpb-blue)}}h1{{font-size:clamp(28px,4vw,40px);line-height:1.2;font-weight:600;margin:0 0 16px}}
.subtitle{{margin:0 0 20px;font-size:16px}}.metadata{{display:flex;gap:10px;flex-wrap:wrap;margin:22px 0}}
.metadata span{{padding:7px 13px;background:#edf4ff;border:1px solid var(--line);border-radius:10px;font-size:14px}}
nav{{display:flex;gap:10px;flex-wrap:wrap;padding:20px 0 30px;border-bottom:1px solid var(--line)}}
nav a{{padding:7px 13px;border:1px solid var(--line);border-radius:9px;text-decoration:none;background:#f6f9ff;font-size:15px}}
nav a:hover{{background:#e8f0ff}}h2{{margin:36px 0 20px;font-size:26px;font-weight:600}}
article{{padding:22px 24px;margin:0 0 16px;background:#f6f9ff;border:1px solid var(--line);border-radius:15px;scroll-margin-top:115px}}
article:target{{border-color:var(--gpb-blue);box-shadow:0 0 0 2px #2355d71f}}
h3{{margin:0 0 12px;font-size:19px;line-height:1.4;font-weight:600}}article p{{margin:0 0 12px}}article p:last-child{{margin-bottom:0}}
.table-scroll{{max-width:100%;overflow-x:auto;margin:18px 0;border:1px solid var(--line);border-radius:10px}}
table{{width:100%;border-collapse:collapse;font-size:15px;line-height:1.55;color:var(--gpb-blue)}}
th,td{{padding:12px 14px;border:1px solid var(--line);text-align:left;vertical-align:top;min-width:120px}}
th{{background:#e8f1ff;font-weight:600}}td{{background:#fff}}article h2{{margin:0 0 18px;font-size:24px}}
article ul,article ol{{padding-left:24px}}article li{{margin:8px 0}}article strong{{font-weight:600}}
footer{{margin-top:34px;padding-top:22px;border-top:1px solid var(--line);font-size:13px}}footer p{{margin:0 0 10px}}
@media(max-width:680px){{.brand-inner{{padding:16px 20px}}.brand span{{display:none}}main{{margin:16px 12px;padding:26px 20px;border-radius:18px}}article{{padding:19px 17px}}body{{font-size:16px}}}}
@media(prefers-reduced-motion:reduce){{html{{scroll-behavior:auto}}}}
@media print{{body{{background:#fff}}.brand{{position:static}}main{{border:0;box-shadow:none;margin:0;max-width:none;padding:20px}}nav{{display:none}}article{{break-inside:avoid}}}}
</style></head><body>
<header class="brand"><div class="brand-inner"><img src="data:image/webp;base64,{asset("gpb-header-logo.webp")}" alt="Газпромбанк"><span>Клиентские обращения · База знаний</span></div></header>
<main><h1>{title}</h1><p class="subtitle">Учебный документ кейса Газпромбанка</p>
<div class="metadata"><span>Версия {html.escape(faq[0]["version"])}</span><span>Дата вступления в силу: {html.escape(faq[0]["date"])}</span><span>{count_label}</span></div>
<nav aria-label="Разделы документа">{"".join(navigation)}</nav>
{"".join(sections)}
<footer><p>Учебный синтетический документ организаторов. Продукты, ставки и условия вымышлены и не являются публичной офертой. Текст документа сохранён без изменения условий.</p>
<a href="{source_url}" target="_blank" rel="noopener noreferrer">Исходный документ организаторов</a></footer>
</main></body></html>'''


if __name__ == "__main__":
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    for key in DOCUMENT_TITLES:
        path = DESTINATION.with_name(f"{key}-v1.0.html")
        path.write_text(build(key), encoding="utf-8")
        print(path)
