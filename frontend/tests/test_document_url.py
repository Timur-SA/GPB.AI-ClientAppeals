"""The reader anchors belong to original sections, even for finer-grained evidence."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from frontend.api_client import document_url
from pipeline.agent_intake.main import create_app
from pipeline.retrieval.handbook import units

ENDPOINT = "http://testserver/v1/messages"


class DocumentUrlTests(unittest.TestCase):
    @patch.dict("os.environ", {"AGENT_PUBLIC_API_URL": "http://testserver"})
    def test_each_excerpt_opens_its_source_section_and_keeps_its_evidence_id(self):
        with (
            TemporaryDirectory() as directory,
            TestClient(create_app(Path(directory) / "agent.sqlite3")) as client,
        ):
            for key, chunk in units().items():
                with self.subTest(key=key):
                    document = {"chunk_id": chunk.chunk_id, "version": chunk.version}
                    link = urlsplit(document_url(ENDPOINT, document))
                    self.assertEqual(document["chunk_id"], chunk.chunk_id)
                    self.assertEqual(link.fragment + "~" + key, chunk.chunk_id)
                    response = client.get(f"{link.path}?{link.query}")
                    self.assertEqual(response.status_code, 200)
                    self.assertIn(f'id="{link.fragment}"', response.text)

    def test_unrecognized_excerpt_retains_external_url_including_fragment(self):
        source = "https://example.test/external#example~part"
        document = {"chunk_id": "external-v1.0-1~part", "version": "1.0", "source_url": source}
        self.assertEqual(document_url(ENDPOINT, document), source)
