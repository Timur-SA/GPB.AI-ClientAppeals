import base64
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

import requests
import streamlit as st


API_URL = os.getenv("AGENT_API_URL", "http://127.0.0.1:8502/v1/messages")
CHANNEL_LABELS = {
    "app_chat": "Чат в приложении", "web_chat": "Чат на сайте",
    "email": "Электронная почта", "messenger": "Мессенджер", "web_form": "Форма на сайте",
}
EXAMPLES = {
    "Выписка": "Как получить выписку по счёту за последние три месяца?",
    "Перевод": "Перевод списан со счёта, но получателю деньги не поступили. Прошу проверить операцию.",
    "Мошенничество": "Обнаружил списание по карте, которое я не совершал. Возможно, это мошенничество.",
}
REASONS = {
    "request_validated": "Входные данные проверены",
    "financial_action": "Требуется финансовое действие", "complaint_or_legal": "Жалоба или правовой вопрос",
    "fraud_or_security": "Риск мошенничества", "prompt_injection": "Попытка подмены инструкций",
    "low_confidence": "Недостаточная уверенность", "vip_or_large_amount": "VIP-клиент или крупная сумма",
    "out_of_domain": "Запрос вне банковской тематики", "attachment_required": "Нужны данные из вложения",
    "system_fallback": "Сбой сервиса",
}


@st.cache_data(show_spinner=False)
def font_styles():
    assets = Path(__file__).with_name("assets")
    rules = []
    for weight, filename in [(400, "gpb-sans-regular.woff2"), (600, "gpb-sans-semibold.woff2")]:
        data = base64.b64encode((assets / filename).read_bytes()).decode("ascii")
        rules.append(
            f'@font-face{{font-family:"GPB Sans";src:url(data:font/woff2;base64,{data}) '
            f'format("woff2");font-style:normal;font-weight:{weight};font-display:swap;}}'
        )
    return "".join(rules)


@st.cache_data(show_spinner=False)
def asset_url(filename):
    path = Path(__file__).with_name("assets") / filename
    mime = "image/webp" if path.suffix == ".webp" else "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def choose_example(name):
    st.session_state.message_text = EXAMPLES[name]
    st.session_state.selected_example = name
    st.session_state.focus_message = True
    st.session_state.focus_sequence = st.session_state.get("focus_sequence", 0) + 1


def render_example_cards():
    st.subheader("Примеры обращений")
    st.caption("Выберите пример — текст появится в форме.")
    with st.container(key="example_grid"):
        examples = [
            ("Выписка", "СЧЕТА И ДОКУМЕНТЫ", "gpb-documents.webp", "account"),
            ("Перевод", "КАРТЫ И ПЛАТЕЖИ", "gpb-cards.webp", "cards"),
            ("Мошенничество", "БЕЗОПАСНОСТЬ", "gpb-security.webp", "security"),
        ]
        for name, category, filename, variant in examples:
            with st.container(key=f"example_{variant}"):
                selected = st.session_state.get("selected_example") == name and st.session_state.message_text == EXAMPLES[name]
                status = "✓ Текст добавлен в форму" if selected else "Заполнить обращение"
                image = asset_url(filename)
                selected_class = " selected" if selected else ""
                st.markdown(
                    f'<div class="example-art {variant}{selected_class}">'
                    f'<span class="example-category">{category}</span>'
                    f'<img src="{image}" alt="" aria-hidden="true">'
                    f'<span class="example-hint" role="status">{status}</span></div>',
                    unsafe_allow_html=True,
                )
                st.button(name, key=f"choose_{variant}", on_click=choose_example, args=(name,),
                          help="Заполнить форму этим примером", use_container_width=True,
                          disabled=bool(st.session_state.pending_submission))


def validate_result(data):
    if not isinstance(data, dict):
        raise ValueError("Ожидался JSON-объект")
    for key in ("request_id", "thread_id", "decision", "reasons"):
        if key not in data:
            raise ValueError(f"В ответе отсутствует {key}")
    UUID(str(data["request_id"]))
    UUID(str(data["thread_id"]))
    if not isinstance(data["decision"], str) or not data["decision"].strip():
        raise ValueError("Некорректный статус")
    if not isinstance(data["reasons"], list) or not all(isinstance(x, str) for x in data["reasons"]):
        raise ValueError("Некорректный список причин")
    return data


def continue_dialogue(saved):
    st.session_state.client_id = saved["client_id"]
    st.session_state.channel = saved["channel"]
    st.session_state.thread_id = str(saved["result"]["thread_id"])
    st.session_state.message_text = ""
    st.session_state.example = None
    st.session_state.previous_example = None
    st.session_state.selected_example = None
    st.session_state.saved_result = saved
    st.session_state.request_error = None
    st.session_state.upload_version += 1


def new_dialogue():
    st.session_state.request_error = None
    st.session_state.thread_id = ""
    st.session_state.message_text = ""
    st.session_state.saved_result = None
    st.session_state.example = None
    st.session_state.previous_example = None
    st.session_state.selected_example = None
    st.session_state.upload_version += 1


def show_result(saved):
    result = saved["result"]
    st.caption(f"Клиент: {saved['client_id']} · {CHANNEL_LABELS.get(saved['channel'], saved['channel'])}")
    route = result["decision"].strip().upper()
    badges = {
        "READY_FOR_PROCESSING": ("accepted", "Принято"), "AUTO": ("auto", "AUTO · Автоматический ответ"),
        "L2": ("l2", "L2 · Специалист"), "ESCALATED": ("escalated", "ESCALATED · Эскалация"),
    }
    with st.container(key="result_status"):
        if route in badges:
            css, title = badges[route]
            st.markdown(f'<div class="result-badge {css}">{title}</div>', unsafe_allow_html=True)
        else:
            st.text(f"Статус: {result['decision']}")
        if route == "READY_FOR_PROCESSING":
            st.info("Сервер принял обращение. Итоговое решение ещё не возвращено. Автоматическое обновление статуса пока не поддерживается API.")
        elif route == "AUTO":
            st.markdown("**Ответ клиенту**")
            reply = result.get("response")
            if isinstance(reply, str) and reply.strip():
                st.text(reply)
            else:
                st.warning("Текст ответа не получен.")
        elif route in {"L2", "ESCALATED"}:
            ticket = result.get("ticket")
            if isinstance(ticket, dict) and ticket.get("id"):
                for key, label in [("id", "Тикет"), ("status", "Статус"), ("queue", "Очередь"),
                                   ("summary", "Саммари"), ("entities", "Сущности"), ("draft_reply", "Черновик ответа")]:
                    if ticket.get(key) is not None:
                        st.markdown(f"**{label}**")
                        st.write(ticket[key])
            else:
                st.warning("Тикет не получен.")
    with st.container(key="result_reason"):
        st.markdown("**Основание · Причина решения**")
        st.text("; ".join(REASONS.get(x, x) for x in result["reasons"]) or "Не передана сервером")
    with st.container(key="result_source"):
        st.markdown("**Источник решения**")
        source = result.get("source")
        if isinstance(source, str) and source.strip():
            st.text(source)
        elif isinstance(source, (dict, list)) and source:
            st.json(source)
        else:
            st.caption("Не передан сервером")

    classification = result.get("classification")
    if isinstance(classification, dict) and classification:
        with st.expander("Классификация", expanded=True):
            for key, label in [("category", "Категория"), ("subcategory", "Подкатегория"),
                               ("complexity", "Сложность"), ("priority", "Приоритет"),
                               ("sentiment", "Тональность"), ("confidence", "Уверенность")]:
                if key in classification:
                    st.write(f"**{label}:**", classification[key])
    for key, label in [("crm_context", "CRM-контекст"), ("safety", "Проверки безопасности"), ("trace", "Трейс обработки")]:
        if result.get(key) is not None:
            with st.expander(label):
                st.json(result[key])
    st.button("Продолжить этот диалог", on_click=continue_dialogue, args=(saved,), use_container_width=True)
    with st.expander("Детали запроса"):
        st.caption("ID обращения")
        st.code(str(result["request_id"]), language=None)
        st.caption("ID диалога")
        st.code(str(result["thread_id"]), language=None)
        st.caption(f"Время ответа API: {saved['elapsed']:.2f} с · {saved['sent_at']}")
        st.text(saved["text"])
        if saved["attachments"]:
            st.json(saved["attachments"])
        st.json(result)


def result_header():
    emblem = (Path(__file__).with_name("assets") / "gpb-result.svg").read_text()
    st.markdown(
        '<div class="result-heading"><div><span class="panel-kicker">ОТВЕТ АГЕНТА</span>'
        f'<h3>Результат обработки</h3></div>{emblem}</div>', unsafe_allow_html=True,
    )


def focus_message_after_example():
    """One-shot, static DOM enhancement; never interpolates client text or API data."""
    if not st.session_state.pop("focus_message", False):
        return
    st.html(
        Path(__file__).with_name("focus-message.html").read_text().replace(
            "__FOCUS_SEQUENCE__", str(st.session_state.get("focus_sequence", 0))
        ),
        unsafe_allow_javascript=True,
    )


def render_history():
    with st.container(key="session_history"):
        st.subheader("Последние диалоги")
        st.caption("Только в текущей сессии · до 20 обращений")
        if not st.session_state.history:
            st.markdown(
                '<div class="history-empty"><svg viewBox="0 0 24 24" fill="none" '
                'stroke="currentColor" stroke-width="1.6" stroke-linecap="round" '
                'stroke-linejoin="round" aria-hidden="true">'
                '<path d="M21 11.5a8.4 8.4 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 '
                '8.4 8.4 0 0 1-3.8-.9L3 21l1.9-5.7a8.4 8.4 0 0 1-.9-3.8 '
                '8.5 8.5 0 0 1 4.7-7.6 8.4 8.4 0 0 1 3.8-.9h.5a8.5 8.5 0 0 1 8 8v.5Z"/>'
                '<path d="M8 11h8M8 14h5"/></svg><div>'
                '<strong>Диалогов пока нет</strong>'
                '<p>Отправьте первое обращение. Здесь можно будет вернуться к диалогу.</p>'
                '</div></div>', unsafe_allow_html=True,
            )
        else:
            for i, saved in enumerate(reversed(st.session_state.history)):
                with st.container(key=f"history_{i}"):
                    preview = saved["text"][:85] + ("…" if len(saved["text"]) > 85 else "")
                    st.button(preview, key=f"resume_{i}", on_click=continue_dialogue,
                              args=(saved,), use_container_width=True,
                              disabled=bool(st.session_state.pending_submission))
                    st.caption(f"{saved['client_id']} · {saved['result']['decision']}")


def send_pending():
    """One explicit POST per submission. Render loading before the blocking request."""
    pending = st.session_state.pending_submission
    payload = pending["payload"]
    try:
        start = time.monotonic()
        response = requests.post(API_URL, json=payload, timeout=(3, 30))
        response.raise_for_status()
        result = validate_result(response.json())
        saved = {"text": payload["text"], "client_id": payload["client_id"],
                 "channel": payload["channel"], "result": result,
                 "sent_at": payload["timestamp"], "elapsed": time.monotonic() - start,
                 "attachments": payload["attachments_meta"]}
        st.session_state.saved_result = saved
        st.session_state.history = (st.session_state.history + [saved])[-20:]
    except requests.Timeout:
        st.session_state.request_error = "Время ожидания истекло. Сервер мог принять сообщение. Перед повторной отправкой проверьте его статус у оператора."
    except requests.HTTPError as error:
        status = error.response.status_code
        messages = {404: "Диалог не найден или недоступен. Проверьте ID диалога и адрес API.",
                    422: "Сервер отклонил данные обращения. Проверьте поля формы.",
                    401: "Требуется доступ к API. Обратитесь к администратору.",
                    403: "Нет доступа к API.", 429: "Слишком много запросов. Повторите позже."}
        st.session_state.request_error = messages.get(status, f"Ошибка сервера ({status}). Повторите позже.")
        if status == 422:
            try:
                st.session_state.error_details = error.response.json().get("detail", [])
            except (ValueError, AttributeError):
                pass
    except (ValueError, TypeError):
        st.session_state.request_error = "Ответ сервера не соответствует формату. Результат обработки не подтверждён."
    except requests.RequestException:
        st.session_state.request_error = "Не удалось связаться с агентом. Проверьте запуск сервера и адрес подключения."
    finally:
        st.session_state.pending_submission = None


def main():
    st.set_page_config(page_title="Газпромбанк · AI-агент", page_icon="📨", layout="wide", initial_sidebar_state="collapsed")
    defaults = {"saved_result": None, "history": [], "upload_version": 0, "client_id": "demo-client",
                "channel": "app_chat", "thread_id": "", "message_text": "", "selected_example": None,
                "pending_submission": None, "request_error": None, "error_details": None}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    if "dark_theme" not in st.session_state:
        st.session_state.dark_theme = st.query_params.get("theme") == "dark"
    sending = bool(st.session_state.pending_submission)
    styles = font_styles() + Path(__file__).with_name("styles.css").read_text()
    if st.session_state.dark_theme:
        styles += Path(__file__).with_name("dark.css").read_text()
    st.markdown(f"<style>{styles}</style>", unsafe_allow_html=True)
    with st.container(key="site_header"):
        brand, context, theme_control = st.columns([1.1, 2, 1], vertical_alignment="center")
        with brand:
            wordmark = (Path(__file__).with_name("assets") / "gpb-wordmark.svg").read_text()
            st.markdown(f'<div class="bank-wordmark">{wordmark}</div>', unsafe_allow_html=True)
        with context:
            st.markdown('<div class="header-context">AI-агент <span>/ Рабочее место эксперта</span></div>', unsafe_allow_html=True)
        with theme_control:
            st.toggle("Тёмная тема", key="dark_theme", disabled=sending)
    st.query_params["theme"] = "dark" if st.session_state.dark_theme else "light"
    st.markdown(f'<div class="appeals-hero"><div class="hero-copy"><h1>Клиентские обращения</h1>'
                f'<p>Отправьте сообщение агенту и посмотрите результат обработки.</p></div>'
                f'<img class="hero-mobile" src="{asset_url("gpb-mobile.webp")}" '
                'alt="Иллюстрация мобильного банка Газпромбанка"></div>', unsafe_allow_html=True)
    with st.container(key="workspace"):
        examples_side, compose = st.columns([1, 2.25], gap="medium")
        with examples_side:
            with st.container(key="examples_panel"):
                render_example_cards()
                render_history()
        with compose:
            with st.container(key="compose_card"):
                st.subheader("Сообщение клиента")
                text = st.text_area("Текст обращения", key="message_text", height=132, max_chars=5000,
                                    placeholder="Опишите вопрос или проблему клиента", disabled=sending)
                # max_chars uses Streamlit's live client-side character counter.
                a, b = st.columns(2)
                with a:
                    client_id = st.text_input("ID клиента", key="client_id", max_chars=200, disabled=sending)
                with b:
                    channel = st.selectbox("Канал", list(CHANNEL_LABELS), key="channel",
                                           format_func=CHANNEL_LABELS.get, disabled=sending)
                with st.expander("Диалог и вложения", expanded=bool(st.session_state.thread_id)):
                    thread_id = st.text_input("ID диалога", key="thread_id", disabled=sending,
                                              help="Пустое поле создаёт новый диалог. Для продолжения можно использовать кнопку в результате.")
                    uploads = st.file_uploader("Вложения", accept_multiple_files=True,
                                               key=f"uploads_{st.session_state.upload_version}", disabled=sending)
                    st.caption("Передаются только имя, тип и размер файла. Содержимое файлов не отправляется и не распознаётся.")
                with st.container(key="compose_actions"):
                    send_col, reset_col = st.columns([2, 1])
                    with send_col:
                        submitted = st.button("Отправка…" if sending else "Отправить обращение",
                                              icon=":material/progress_activity:" if sending else ":material/send:",
                                              key="send_message", type="primary", use_container_width=True,
                                              disabled=sending or not text.strip() or not client_id.strip())
                    with reset_col:
                        st.button("Новый диалог", on_click=new_dialogue, use_container_width=True, disabled=sending)
                if st.session_state.thread_id:
                    st.caption("Сообщение будет отправлено в указанный диалог.")
            if submitted:
                st.session_state.request_error = None
                st.session_state.error_details = None
                if thread_id.strip():
                    try:
                        thread_id = str(UUID(thread_id.strip()))
                    except ValueError:
                        st.session_state.request_error = "ID диалога должен быть UUID. Исправьте его в блоке «Диалог и вложения»."
                if not st.session_state.request_error:
                    attachments = [{"filename": file.name, "mime_type": file.type or "application/octet-stream",
                                    "size_bytes": file.size, "has_extracted_text": False} for file in uploads]
                    payload = {"text": text.strip(), "client_id": client_id.strip(), "channel": channel,
                               "attachments_meta": attachments, "timestamp": datetime.now(timezone.utc).isoformat()}
                    if thread_id.strip():
                        payload["thread_id"] = thread_id.strip()
                    st.session_state.saved_result = None
                    st.session_state.pending_submission = {"payload": payload}
                    st.rerun()
            with st.container(key="result_card"):
                result_header()
                if sending:
                    with st.spinner("Агент принимает обращение…"):
                        st.markdown('<div class="result-loading" role="status" aria-live="polite">'
                                    '<span class="skeleton"></span><span class="skeleton short"></span>'
                                    '<p>Ожидаем ответ сервера</p></div>', unsafe_allow_html=True)
                        send_pending()
                    st.rerun()
                elif st.session_state.request_error:
                    st.error(st.session_state.request_error)
                    st.caption("Текст сохранён в форме. Исправьте данные или подключение и отправьте обращение снова.")
                    if st.session_state.error_details:
                        with st.expander("Ошибки полей"):
                            st.json(st.session_state.error_details)
                elif st.session_state.saved_result:
                    show_result(st.session_state.saved_result)
                else:
                    st.markdown('<div class="empty-result"><div class="empty-status"><span></span>Ожидает отправки</div>'
                                '<p>Результат появится после ответа агента</p></div>'
                                '<div class="result-placeholder"><span>Результат</span><strong>Ответ или тикет</strong></div>'
                                '<div class="result-placeholder"><span>Основание</span><strong>Причина и источник</strong></div>', unsafe_allow_html=True)
    focus_message_after_example()
    with st.expander("Подключение к агенту"):
        st.code(API_URL, language=None)
        st.caption("Адрес задаётся через AGENT_API_URL. Текущий API принимает обращение; итоговое решение возвращается только при поддержке сервером.")
    st.markdown('<div class="footer"><span>Газпромбанк · AI-агент клиентских обращений</span>'
                '<span class="prototype-label">Прототип · Рабочее место эксперта</span></div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
