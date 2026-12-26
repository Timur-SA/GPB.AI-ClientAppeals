"""HTTP adapter for the intake, trace and ticket APIs. No routing decisions here."""
import os
from datetime import datetime, timezone
from http.cookiejar import DefaultCookiePolicy
from urllib.parse import quote, urlsplit, urlunsplit
from uuid import UUID, uuid4

from requests import HTTPError, RequestException, Session, Timeout


class _NoSessionCookies(DefaultCookiePolicy):
    def set_ok(self, cookie, request):
        return False


# The API uses no cookies. Reuse connections without carrying state between users.
requests = Session()
requests.cookies.set_policy(_NoSessionCookies())


class ApiError(Exception):
    def __init__(self, message, *, uncertain=False):
        super().__init__(message)
        self.uncertain = uncertain


def api_base(endpoint):
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Укажите HTTP(S)-адрес API")
    path = parsed.path.rstrip("/")
    if path.endswith("/v1/messages"):
        path = path[:-len("/v1/messages")]
    else:
        raise ValueError("Адрес приёма должен оканчиваться на /v1/messages")
    return urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))


def validate_accepted(data):
    if not isinstance(data, dict):
        raise ValueError("Ожидался JSON-объект")
    for key in ("request_id", "thread_id"):
        UUID(str(data[key]))
    if not isinstance(data.get("decision"), str) or not data["decision"].strip():
        raise ValueError("Не передан маршрут")
    if not isinstance(data.get("reasons"), list) or not all(isinstance(x, str) for x in data["reasons"]):
        raise ValueError("Некорректный список причин")
    result = dict(data)
    if "reply" not in result and isinstance(result.get("response"), str):
        result["reply"] = result["response"]  # Older recorded responses.
    if "reply" in result and not isinstance(result["reply"], str):
        raise ValueError("Некорректный текст ответа")
    return result


def health(endpoint):
    try:
        response = requests.get(api_base(endpoint) + "/healthz", timeout=(1, 2))
        return response.ok and response.json().get("status") == "ok"
    except (RequestException, ValueError, AttributeError):
        return False


def document_url(endpoint, document):
    chunk_id = str(document.get("chunk_id", ""))
    key, separator, _ = chunk_id.partition("-v1.0-")
    if separator and key in {"cards", "deposits", "credits", "transfers", "dbo", "claims", "faq"} and document.get("version") == "1.0":
        public_base = os.getenv("AGENT_PUBLIC_API_URL", api_base(endpoint)).rstrip("/")
        return public_base + f"/v1/documents/{key}?version=1.0#" + quote(chunk_id, safe="-")
    return next((document[key] for key in ("url", "uri", "link", "source_url") if document.get(key)), "")


def enrich(endpoint, accepted):
    result = validate_accepted(accepted)
    request_id = str(result["request_id"])
    base = api_base(endpoint)
    notes = []
    detail_urls = [("trace", f"/v1/requests/{request_id}/trace")]
    if result["decision"].lower() != "clarify":
        detail_urls.append(("ticket", f"/v1/tickets/{request_id}"))
    for field, url in detail_urls:
        try:
            response = requests.get(base + url, timeout=(2, 8))
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict) or str(data.get("request_id")) != request_id:
                raise ValueError("Детали относятся к другому обращению")
            if field == "trace":
                if (str(data.get("thread_id")) != str(result["thread_id"])
                        or str(data.get("decision", "")).lower() != result["decision"].lower()
                        or not isinstance(data.get("trace"), list)):
                    raise ValueError("Трасса не соответствует решению")
                result["trace"] = data["trace"]
            else:
                UUID(str(data["ticket_id"]))
                result["ticket"] = data
        except (RequestException, ValueError, KeyError, TypeError) as error:
            # Never repeat a POST because an optional read failed.
            notes.append(f"Не удалось получить {'трассу' if field == 'trace' else 'тикет'}: {type(error).__name__}")
    events = result.get("trace", [])
    for event in events:
        if isinstance(event, dict) and event.get("node") == "classification" and event.get("status") == "ok":
            details = event.get("details")
            if isinstance(details, dict):
                result["classification"] = details
    classification = result.get("classification", {})
    if not isinstance(classification, dict):
        classification = {}
    source = classification.get("source")
    if source and not result.get("source"):
        result["source"] = {"code": source, "label": "Классификатор по правилам" if source == "keyword_stub" else "Классификатор агента", "is_stub": source == "keyword_stub"}
    elif not result.get("source"):
        safety = next((e for e in events if isinstance(e, dict) and e.get("node") == "safety" and e.get("status") == "ok" and isinstance(e.get("details"), dict) and e["details"].get("blocks")), None)
        if safety:
            result["source"] = {"code": "safety", "label": "Проверка безопасности", "is_stub": bool(safety.get("is_stub"))}
    result["read_notes"] = notes
    return result


def submit_accepted(endpoint, payload):
    try:
        response = requests.post(endpoint, json=payload, timeout=(3, 45))
        response.raise_for_status()
    except Timeout as error:
        raise ApiError("Время ожидания истекло. Сервер мог принять обращение. Безопасный повтор использует тот же ID запроса.", uncertain=True) from error
    except HTTPError as error:
        code = error.response.status_code
        messages = {404: "Диалог не найден. Проверьте ID диалога и адрес API.",
                    422: "API отклонил данные. Проверьте поля обращения.",
                    401: "Для API требуется авторизация.", 403: "Нет доступа к API.",
                    429: "Слишком много запросов. Повторите позже."}
        raise ApiError(messages.get(code, f"Ошибка API ({code}). Повторите позже."), uncertain=code >= 500) from error
    except RequestException as error:
        raise ApiError("Нет связи с агентом. Проверьте подключение к API.", uncertain=True) from error
    try:
        return validate_accepted(response.json())
    except (ValueError, KeyError, TypeError) as error:
        raise ApiError("Получен некорректный ответ API. Сервер мог принять обращение; результат не подтверждён.", uncertain=True) from error


def submit(endpoint, payload):
    return enrich(endpoint, submit_accepted(endpoint, payload))


def make_payload(text, client_id, channel, attachments, thread_id=""):
    if not text.strip() or not client_id.strip():
        raise ValueError("Введите сообщение и ID клиента.")
    payload = {"text": text.strip(), "client_id": client_id.strip(), "channel": channel,
               "request_id": str(uuid4()),
               "timestamp": datetime.now(timezone.utc).isoformat(), "attachments_meta": attachments}
    if thread_id.strip():
        try:
            payload["thread_id"] = str(UUID(thread_id.strip()))
        except ValueError as error:
            raise ValueError("ID диалога должен быть UUID.") from error
    return payload


def save_feedback(endpoint, request_id, client_id, rating):
    try:
        response = requests.put(
            api_base(endpoint) + f"/v1/requests/{UUID(str(request_id))}/feedback",
            json={"client_id": client_id, "rating": rating}, timeout=(2, 8),
        )
        response.raise_for_status()
        data = response.json()
        if str(data.get("request_id")) != str(request_id) or data.get("rating") != rating:
            raise ValueError("Оценка относится к другому обращению")
        return data
    except (RequestException, ValueError, AttributeError) as error:
        raise ApiError("Не удалось сохранить оценку. Повторите позже.") from error


def _call(method, endpoint, path, **kwargs):
    try:
        response = requests.request(method, api_base(endpoint) + path, timeout=(2, 10), **kwargs)
        response.raise_for_status()
        return response.json()
    except HTTPError as error:
        code = error.response.status_code
        messages = {404: "Обращение не найдено в API.", 409: "На это обращение уже ответили.",
                    422: "API отклонил данные."}
        raise ApiError(messages.get(code, f"Ошибка API ({code}). Повторите позже.")) from error
    except (RequestException, ValueError) as error:
        raise ApiError("Нет связи с API. Повторите позже.") from error


def _operator_headers():
    token = os.getenv("AGENT_OPERATOR_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def operator_data(endpoint):
    return {**operator_tickets(endpoint), "stats": operator_stats(endpoint)}


def operator_tickets(endpoint):
    return _call("GET", endpoint, "/v1/operator/tickets", headers=_operator_headers())


def operator_stats(endpoint):
    return _call("GET", endpoint, "/v1/operator/stats")


def client_tickets(endpoint, client_id):
    headers = _operator_headers()
    if headers:
        return _call("GET", endpoint, "/v1/operator/tickets", params={"client_id": client_id},
                     headers=headers)
    return _call("GET", endpoint, "/v1/operator/tickets")


def client_context(endpoint, client_id):
    return _call("GET", endpoint, "/v1/crm/" + quote(client_id, safe=""))["context"]


def reply(endpoint, request_id, text):
    return _call("POST", endpoint, f"/v1/tickets/{UUID(request_id)}/reply", json={"text": text})


def escalate(endpoint, request_id):
    path = f"/v1/tickets/{UUID(request_id)}"
    ticket = _call("GET", endpoint, path, headers=_operator_headers())
    return _call("POST", endpoint, path + "/escalate", json={
        "reason": "operator_request", **{key: ticket[key] for key in ("priority", "entities", "summary", "draft")}})
