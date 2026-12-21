from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.knowledge_documents import DOCUMENT_TITLES
from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks


class VisibleText(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skip = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"style", "script"}:
            self.skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"style", "script"}:
            self.skip = False

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self.parts.append(data)


def test_faq_reader_preserves_every_source_question_and_answer(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as client:
        response = client.get("/v1/documents/faq?version=1.0")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    parser = VisibleText()
    parser.feed(response.text)
    visible = " ".join(" ".join(parser.parts).split())
    assert "Газпромбанк" in visible
    assert "Учебный синтетический документ организаторов" in visible
    faq = [chunk for chunk in load_chunks(DEFAULT_SOURCE) if chunk.chunk_id.startswith("faq-v1.0-")]
    assert len(faq) == 22
    for chunk in faq:
        _, question, answer = chunk.text.split("\n\n", 2)
        assert " ".join(f"{question} {answer}".split()) in visible
        assert f'id="{chunk.chunk_id}"' in response.text
        assert str(chunk.source_url) in response.text
        assert chunk.date.isoformat() in visible


def test_faq_reader_does_not_substitute_an_unknown_version(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as client:
        assert client.get("/v1/documents/faq?version=2.0").status_code == 404


class TableCells(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.cells: list[str] = []
        self.current: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"th", "td"}:
            self.current = []

    def handle_data(self, data: str) -> None:
        if self.current is not None:
            self.current.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"th", "td"} and self.current is not None:
            self.cells.append(" ".join("".join(self.current).split()))
            self.current = None


@pytest.mark.parametrize("document_key", [key for key in DOCUMENT_TITLES if key != "faq"])
def test_specialist_documents_preserve_sections_metadata_and_tariff_cells(
    tmp_path: Path, document_key: str
) -> None:
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as client:
        response = client.get(f"/v1/documents/{document_key}?version=1.0")
    assert response.status_code == 200
    visible = VisibleText()
    visible.feed(response.text)
    text = " ".join(" ".join(visible.parts).split())
    assert DOCUMENT_TITLES[document_key] in text
    chunks = [
        c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id.startswith(f"{document_key}-v1.0-")
    ]
    expected_cells = []
    for chunk in chunks:
        assert f'id="{chunk.chunk_id}"' in response.text
        assert chunk.section in text
        assert chunk.date.isoformat() in text
        assert str(chunk.source_url) in response.text
        for line in chunk.text.splitlines():
            if not line.startswith("|"):
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if all(not cell.strip("-: ") for cell in cells):
                continue
            expected_cells.extend(" ".join(cell.replace("**", "").split()) for cell in cells)
    rendered = TableCells()
    rendered.feed(response.text)
    assert rendered.cells == expected_cells
    assert len(rendered.cells) > 0


def test_unknown_document_is_not_served(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as client:
        assert client.get("/v1/documents/unrecognized?version=1.0").status_code == 404
