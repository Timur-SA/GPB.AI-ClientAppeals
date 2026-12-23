"""Review regressions, including the actual API-to-workspace source contract."""

import copy
import importlib
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.orchestrator.build import build_graph
from pipeline.retrieval.chunks import DEFAULT_SOURCE, SearchResult, load_chunks
from streamlit.testing.v1 import AppTest

FRONTEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND))
workspace = importlib.import_module("app")


class ReviewRegressionTests(unittest.TestCase):
    def setUp(self):
        health = patch("api_client.health", return_value=True)
        health.start()
        self.addCleanup(health.stop)

    def app(self):
        at = AppTest.from_file(str(FRONTEND / "app.py")).run(timeout=15)
        self.assertFalse(at.exception)
        return at

    def test_clarification_is_displayed_without_a_ticket_read(self):
        accepted = {
            "request_id": str(uuid4()),
            "thread_id": str(uuid4()),
            "decision": "clarify",
            "reasons": ["clarification_required"],
            "clarification": "Уточните, о каком лимите речь?",
        }
        post = Mock()
        post.json.return_value = accepted
        trace = Mock()
        trace.json.return_value = dict(accepted, trace=[])
        at = self.app()
        at.text_area(key="message_text").set_value("Какой лимит по карте?").run()
        with (
            patch("api_client.requests.post", return_value=post),
            patch("api_client.requests.get", return_value=trace) as read,
        ):
            at.button(key="send_message").click().run()
        read.assert_called_once()
        self.assertIn("/trace", read.call_args.args[0])
        self.assertEqual(at.session_state.saved_result["result"]["read_notes"], [])
        self.assertIn(accepted["clarification"], [element.value for element in at.text])
        self.assertFalse(at.exception)

    @patch.dict("os.environ", {"AGENT_PROFILE": "development", "AGENT_SAFETY_MODE": "rules_only"})
    def test_api_sources_reach_the_workspace_with_their_actual_links(self):
        # Exercise the real HTTP endpoints and retrieval trace serializer.
        # The lightweight frontend suite has no safety model weights. Use the
        # explicit development profile; mandatory ML is tested separately.
        chunk = next(chunk for chunk in load_chunks(DEFAULT_SOURCE) if chunk.product == "deposits")
        hit = SearchResult(chunk=chunk, score=1, bm25_score=1, dense_score=1)
        for hits in ([hit], []):
            with self.subTest(found=bool(hits)), TemporaryDirectory() as directory:
                search = Mock()
                search.search.return_value = hits
                with patch(
                    "pipeline.agent_intake.main.build_graph",
                    side_effect=lambda search=search, **kwargs: build_graph(
                        **dict(kwargs, retrieval=search)
                    ),
                ):
                    backend = create_app(Path(directory) / "agent.sqlite3")
                with TestClient(backend) as client:
                    at = self.app()
                    at.text_area(key="message_text").set_value("Как открыть вклад?").run()
                    with (
                        patch(
                            "api_client.requests.post",
                            side_effect=lambda url, **kwargs: client.post(
                                urlsplit(url).path, json=kwargs["json"]
                            ),
                        ) as post,
                        patch(
                            "api_client.requests.get",
                            side_effect=lambda url, **kwargs: client.get(urlsplit(url).path),
                        ),
                    ):
                        at.button(key="send_message").click().run()
                    post.assert_called_once()
                    self.assertFalse(at.exception)
                    result = at.session_state.saved_result["result"]
                    self.assertEqual(result["decision"], "auto")
                    self.assertEqual(result["read_notes"], [])
                    event = next(event for event in result["trace"] if event["node"] == "retrieval")
                    documents = workspace.documents_for(result)
                    self.assertEqual(len(documents), len(result["sources"]))
                    for document, source in zip(documents, result["sources"], strict=True):
                        for key, value in source.items():
                            self.assertEqual(document[key], value)
                    self.assertEqual(len(result["sources"]), len(event["details"]["sources"]))
                    if hits:
                        markup = "\n".join(item.value for item in at.markdown)
                        self.assertIn(
                            result["sources"][0]["document_name"], [item.label for item in at.expander]
                        )
                        self.assertIn(chunk.version, markup)
                        self.assertIn(f"<dt>ID фрагмента</dt><dd>{chunk.chunk_id}</dd>", markup)
                        links = at.get("link_button")
                        self.assertEqual(len(links), 1)
                        self.assertIn("/v1/documents/deposits?version=1.0#", links[0].proto.url)
                        reader_url = urlsplit(links[0].proto.url)
                        reader = client.get(reader_url.path + "?" + reader_url.query)
                        self.assertEqual(reader.status_code, 200)
                        self.assertIn(chunk.section, reader.text)
                    else:
                        markup = "\n".join(item.value for item in at.markdown)
                        self.assertIn("Не указан агентом", markup)
                        self.assertEqual(len(at.get("link_button")), 0)

    def test_sources_do_not_hide_distinct_trace_quotes_links_or_documents(self):
        first = {
            "title": "Условия",
            "version": "1.0",
            "date": "2026-12-01",
            "section": "4",
            "quote": "Первая цитата",
            "source_url": "https://example.test/a",
        }
        for change in (
            {"quote": "Другая цитата"},
            {"source_url": "https://example.test/b"},
            {"title": "Другой документ"},
            {"version": "2.0"},
            {"section": "5"},
        ):
            with self.subTest(change=change):
                second = dict(first, **change)
                result = {
                    "sources": [first],
                    "trace": [
                        {"details": {"sources": [dict(reversed(list(first.items()))), second]}}
                    ],
                }
                self.assertEqual(workspace.documents_for(result), [first, second])

    def test_partial_sources_merge_metadata_and_aliases_without_mutating_the_input(self):
        source = {
            "chunk_id": "deposits-v1.0-1",
            "document_name": "Вклады",
            "source_url": "https://example.test/a",
            "excerpt": "Ставка по вкладу",
        }
        trace_source = {
            "chunk_id": source["chunk_id"],
            "title": source["document_name"],
            "url": source["source_url"],
            "quote": source["excerpt"],
            "version": "1.0",
            "effective_date": "2026-12-01",
            "section": "Условия",
            "score": 0.9,
        }
        for first, second in ((source, trace_source), (trace_source, source)):
            with self.subTest(first=first):
                result = {"sources": [first], "trace": [{"details": {"sources": [second]}}]}
                before = copy.deepcopy(result)
                documents = workspace.documents_for(result)
                self.assertEqual(len(documents), 1)
                self.assertEqual(documents[0], dict(first, **second))
                self.assertEqual(result, before)

    def test_no_chunk_id_is_required_to_merge_aliases_and_missing_metadata(self):
        source = {"document_name": "Условия", "section": "4", "source_url": "https://example.test/a"}
        trace_source = {"title": "Условия", "section_id": "4", "version": "1.0", "date": "2026-12-01"}
        documents = workspace.documents_for({
            "sources": [source], "trace": [{"details": {"documents": [trace_source]}}],
        })
        self.assertEqual(documents, [dict(source, **trace_source)])

    def test_shared_url_or_missing_quote_does_not_merge_conflicting_chunks(self):
        first = {"chunk_id": "faq-v1.0-1", "source_url": "https://example.test/a", "quote": "Первая цитата"}
        second = dict(first, quote="Другая цитата")
        third = dict(first, chunk_id="faq-v1.0-2")
        sparse = {"chunk_id": first["chunk_id"], "source_url": first["source_url"]}
        result = {"sources": [first, second, third], "trace": [{"details": {"sources": [sparse]}}]}
        self.assertEqual(workspace.documents_for(result), [first, second, third])

    def test_shared_version_or_section_alone_does_not_identify_a_document(self):
        first = {"title": "Вклады", "version": "1.0", "section": "4"}
        second = {"source_url": "https://example.test/unknown", "version": "1.0", "section": "4"}
        self.assertEqual(workspace.documents_for({"sources": [first, second]}), [first, second])

    def test_workspace_renders_trace_only_document_with_nonempty_api_sources(self):
        accepted = {
            "request_id": str(uuid4()), "thread_id": str(uuid4()), "decision": "auto",
            "reasons": [], "reply": "Ответ банка",
            "sources": [{"document_name": "Первый документ", "source_url": "https://example.test/a", "excerpt": "Первая цитата"}],
            "trace": [{"details": {"sources": [{"title": "Документ из трейса", "url": "https://example.test/b", "quote": "Цитата из трейса"}]}}],
        }
        at = self.app()
        at.text_area(key="message_text").set_value("Вопрос по тарифам").run()
        with patch("api_client.submit", return_value=accepted):
            at.button(key="send_message").click().run()
        self.assertFalse(at.exception)
        self.assertIn("Документ из трейса", [item.label for item in at.expander])
        self.assertIn("Цитата из трейса", [item.value for item in at.text])
        self.assertEqual({item.proto.url for item in at.get("link_button")}, {"https://example.test/a", "https://example.test/b"})

    def test_url_only_source_and_metadata_only_source_are_not_hidden(self):
        for document in (
            {"source_url": "https://example.test/a"},
            {"version": "1.0"},
            {"chunk_id": "deposits-v1.0-1"},
        ):
            with self.subTest(document=document):
                self.assertEqual(workspace.documents_for({"sources": [document]}), [document])

    def test_demo_history_continuation_preserves_the_entire_compose_context(self):
        at = self.app()
        at.button(key="play_demo_scenario").click().run()
        demo = copy.deepcopy(at.session_state.saved_result)
        at.button(key="new_dialogue").click().run()
        at.text_area(key="message_text").set_value("Мой черновик с вложением").run()
        at.text_input(key="client_id").set_value("draft-client").run()
        at.selectbox(key="channel").select("email").run()
        at.text_input(key="thread_id").set_value("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa").run()
        at.session_state.carried_attachments = [
            {
                "filename": "draft.pdf",
                "mime_type": "application/pdf",
                "size_bytes": 120,
                "has_extracted_text": False,
            }
        ]
        # A previous backup and an uncertain API outcome must also survive viewing history.
        at.session_state.ui_error = {
            "origin": "compose",
            "message": "Статус отправки не подтверждён",
            "uncertain": True,
        }
        at.run()
        keys = (
            "message_text",
            "client_id",
            "channel",
            "thread_id",
            "carried_attachments",
            "upload_version",
            "saved_draft",
            "saved_result",
            "ui_error",
            "show_result",
        )
        before = {key: copy.deepcopy(at.session_state[key]) for key in keys}
        with patch("api_client.submit") as post:
            at.button(key="view_" + demo["result"]["request_id"]).click().run()
            at.button(key="history_continue_demo").click().run()
            self.assertEqual({key: at.session_state[key] for key in keys}, before)
            self.assertEqual(len(at.session_state.history), 2)
            at.button(key="return_to_draft").click().run()
        post.assert_not_called()
        self.assertEqual(at.text_area(key="message_text").value, before["message_text"])
        self.assertEqual(at.session_state.carried_attachments, before["carried_attachments"])
        self.assertEqual(at.session_state.ui_error, before["ui_error"])
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
