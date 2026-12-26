import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from scripts import check_demo


class DemoAccessTests(unittest.TestCase):
    def test_missing_token_stops_before_network_and_demo_requests(self):
        with (
            patch.dict(os.environ, {"AGENT_OPERATOR_TOKEN": ""}),
            patch("sys.argv", ["check_demo.py"]),
            patch.object(check_demo.requests, "get") as get,
            patch.object(check_demo, "check_case") as case,
            self.assertRaisesRegex(SystemExit, "задайте AGENT_OPERATOR_TOKEN"),
        ):
            check_demo.main()
        get.assert_not_called()
        case.assert_not_called()

    def test_cli_checks_the_token_at_the_real_api_boundary(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(os.environ, {"AGENT_OPERATOR_TOKEN": "test-demo-operator"}),
            TestClient(create_app(Path(temp) / "demo.sqlite3", profile="stub")) as client,
            patch("sys.argv", ["check_demo.py"]),
        ):

            def get(url, **kwargs):
                path = urlsplit(url).path
                if path == "/readyz":
                    return Mock(json=Mock(return_value={"status": "ok", "safety_mode": "required"}))
                kwargs.pop("timeout", None)
                return client.get(path, **kwargs)

            with (
                patch.object(check_demo.requests, "get", side_effect=get),
                patch.object(check_demo, "check_case", return_value="tested") as case,
                patch("builtins.print"),
            ):
                with (
                    patch.dict(os.environ, {"AGENT_OPERATOR_TOKEN": "wrong-demo-operator"}),
                    self.assertRaisesRegex(
                        SystemExit, "API отклонил AGENT_OPERATOR_TOKEN"
                    ) as error,
                ):
                    check_demo.main()
                self.assertNotIn("wrong-demo-operator", str(error.exception))
                case.assert_not_called()

                check_demo.main()
                self.assertEqual(case.call_count, len(check_demo.CASES))
