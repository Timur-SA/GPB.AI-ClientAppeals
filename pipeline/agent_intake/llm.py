import json
import os
from dataclasses import dataclass, field
from math import isfinite
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pipeline.l2.budget import reserve_call


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class LLMClient:
    base_url: str = field(repr=False)
    api_key: str = field(repr=False)
    model: str
    timeout_seconds: float

    @classmethod
    def from_env(cls) -> LLMClient:
        base_url = os.environ.get("LLM_BASE_URL", "").strip().rstrip("/")
        api_key = os.environ.get("LLM_API_KEY", "").strip()
        model = os.environ.get("LLM_MODEL", "").strip()
        try:
            timeout = float(os.environ.get("LLM_TIMEOUT_SEC", "10"))
            url = urlsplit(base_url)
        except ValueError:
            raise ValueError("Invalid LLM configuration") from None
        if (
            url.scheme != "https"
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or not api_key
            or not model
            or not isfinite(timeout)
            or not 0 < timeout <= 30
        ):
            raise ValueError("Production requires LLM_API_KEY, a HTTPS LLM_BASE_URL and LLM_MODEL")
        return cls(base_url, api_key, model, timeout)

    def verify_model(self) -> None:
        """Check model visibility with a read-only request containing no customer data."""
        reserve_call()
        request = Request(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"},
        )
        try:
            with build_opener(_NoRedirect()).open(
                request, timeout=self.timeout_seconds
            ) as response:
                body = response.read(1_000_001)
            if len(body) > 1_000_000:
                raise ValueError("Response too large")
            catalog = json.loads(body)
        except OSError, ValueError:
            raise RuntimeError("LLM provider model check failed") from None
        models = catalog.get("data") if isinstance(catalog, dict) else None
        if not isinstance(models, list) or not any(
            isinstance(item, dict) and item.get("id") == self.model for item in models
        ):
            raise RuntimeError("Configured LLM model is unavailable")
