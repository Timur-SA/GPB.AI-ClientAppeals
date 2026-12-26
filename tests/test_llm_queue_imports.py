import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("module", ["messages", "store", "dispatcher", "faq", "worker"])
def test_queue_module_imports_without_starting_api(module: str) -> None:
    code = (
        "import sys\n"
        f"import pipeline.llm_queue.{module}\n"
        "assert 'pipeline.agent_intake.main' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
