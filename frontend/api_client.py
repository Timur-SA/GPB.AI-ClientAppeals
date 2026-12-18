"""HTTP adapter for the intake, trace and ticket APIs. No routing decisions here."""
from datetime import datetime, timezone
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID

import requests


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
    return dict(data)


def health(endpoint):
    try:
        response = requests.get(api_base(endpoint) + "/healthz", timeout=(1, 2))
        return response.ok and response.json().get("status") == "ok"
    except (requests.RequestException, ValueError, AttributeError):
        return False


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
        except (requests.RequestException, ValueError, KeyError, TypeError) as error:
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


def submit(endpoint, payload):
    try:
        response = requests.post(endpoint, json=payload, timeout=(3, 45))
        response.raise_for_status()
    except requests.Timeout as error:
        raise ApiError("Время ожидания истекло. Сервер мог принять обращение. Проверьте его статус перед повторной отправкой.", uncertain=True) from error
    except requests.HTTPError as error:
        code = error.response.status_code
        messages = {404: "Диалог не найден. Проверьте ID диалога и адрес API.",
                    422: "API отклонил данные. Проверьте поля обращения.",
                    401: "Для API требуется авторизация.", 403: "Нет доступа к API.",
                    429: "Слишком много запросов. Повторите позже."}
        raise ApiError(messages.get(code, f"Ошибка API ({code}). Повторите позже."), uncertain=code >= 500) from error
    except requests.RequestException as error:
        raise ApiError("Нет связи с агентом. Проверьте подключение к API.", uncertain=True) from error
    try:
        accepted = validate_accepted(response.json())
    except (ValueError, KeyError, TypeError) as error:
        raise ApiError("Получен некорректный ответ API. Сервер мог принять обращение; результат не подтверждён.", uncertain=True) from error
    return enrich(endpoint, accepted)


def make_payload(text, client_id, channel, attachments, thread_id=""):
    if not text.strip() or not client_id.strip():
        raise ValueError("Введите сообщение и ID клиента.")
    payload = {"text": text.strip(), "client_id": client_id.strip(), "channel": channel,
               "timestamp": datetime.now(timezone.utc).isoformat(), "attachments_meta": attachments}
    if thread_id.strip():
        try:
            payload["thread_id"] = str(UUID(thread_id.strip()))
        except ValueError as error:
            raise ValueError("ID диалога должен быть UUID.") from error
    return payload
