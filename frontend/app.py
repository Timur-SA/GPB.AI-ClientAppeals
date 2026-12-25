import base64
import html
import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st

import api_client
import sprint_metrics

HERE = Path(__file__).parent
API_URL = os.getenv('AGENT_API_URL', 'http://127.0.0.1:8000/v1/messages')
CHANNEL_LABELS = {'app_chat': 'Чат в приложении', 'web_chat': 'Чат на сайте', 'email': 'Электронная почта',
                  'messenger': 'Мессенджер', 'web_form': 'Форма на сайте'}
ROUTES = {'auto': ('Автоматически', 'Простое обращение'), 'l2': ('Специалисту', 'Нужна проверка'),
          'clarify': ('Уточнение', 'Нужны дополнительные сведения'),
          'escalated': ('Эскалация', 'Требуется эксперт'), 'ready_for_processing': ('Принято', 'Ожидает обработки')}
CASES = {'auto': ('Простой вопрос', 'Как получить выписку?'),
         'l2': ('Не пришёл перевод', 'Перевод по СБП не приходит.'),
         'escalated': ('Подозрение на мошенничество', 'Подозреваю мошенничество: обнаружил незнакомую операцию.')}
LIVE_CASES = {
    'auto': ('Автоответ с источником', 'Где взять выписку по счёту?'),
    'l2': ('Передача в L2', 'Перевод по СБП списан, но получатель его не получил.'),
    'escalated': ('Эскалация (HITL)', CASES['escalated'][1]),
}
DEMO_SCENARIOS = json.loads((HERE / 'tests' / 'fixtures' / 'ui_scenarios.json').read_text(encoding='utf-8'))['cases']
DEMO_LABELS = {'auto': 'Ответ с банковским документом', 'l2': 'Передача специалисту L2',
               'escalated': 'Эскалация оператору (HITL)'}
REASONS = {'request_validated': 'Входные данные проверены', 'financial_action': 'Требуется финансовое действие',
           'clarification_required': 'Требуется уточнение', 'insufficient_evidence': 'Недостаточно опоры на источник',
           'complaint_or_legal': 'Жалоба или правовой вопрос', 'fraud_or_security': 'Риск мошенничества',
           'prompt_injection': 'Попытка подмены инструкций', 'low_confidence': 'Недостаточная уверенность',
           'vip_or_large_amount': 'Премиальный клиент или крупная сумма', 'out_of_domain': 'Запрос вне банковской тематики',
           'attachment_required': 'Нужны данные из вложения', 'system_fallback': 'Сбой сервиса',
           'crm_degraded': 'CRM-контекст получен не полностью', 'sensitive_data': 'Обнаружены чувствительные данные'}
QUEUES = {'accounts': 'Счета', 'payments': 'Переводы', 'human_review': 'Ручная проверка', 'cards': 'Карты', 'general': 'Общая очередь'}
CATEGORIES = {'account_info': 'Счета и документы', 'payments_transfers': 'Переводы и платежи', 'fraud_security': 'Безопасность',
              'cards': 'Карты', 'credits': 'Кредиты', 'deposits': 'Вклады', 'dbo_tech': 'Онлайн-банк'}


def esc(value):
    return html.escape(str(value), quote=True)


def attr(value):
    return esc(value).replace("\r", "&#13;").replace("\n", "&#10;")


def stamp(value):
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(ZoneInfo('Europe/Moscow')).strftime('%d.%m · %H:%M')
    except (ValueError, AttributeError):
        return str(value)


@st.cache_data(ttl=15, show_spinner=False)
def check_api(endpoint):
    return api_client.health(endpoint)



def attachment_meta():
    uploads = st.session_state.get(f'uploads_{st.session_state.upload_version}', []) or []
    fresh = [{'filename': f.name, 'mime_type': f.type or 'application/octet-stream',
              'size_bytes': f.size, 'has_extracted_text': False} for f in uploads]
    return st.session_state.carried_attachments + fresh


def keep_draft():
    sent = st.session_state.saved_result
    if (sent and st.session_state.message_text.strip() == sent['text']
            and st.session_state.client_id == sent['client_id'] and st.session_state.channel == sent['channel']
            and (not st.session_state.thread_id or st.session_state.thread_id == str(sent['result']['thread_id']))
            and attachment_meta() == sent['attachments']):
        return  # The unchanged submitted message is already available in history.
    if st.session_state.message_text.strip() or attachment_meta():
        st.session_state.saved_draft = {key: st.session_state[key] for key in ('message_text', 'client_id', 'channel', 'thread_id')}
        st.session_state.saved_draft['attachments'] = attachment_meta()


def request_focus():
    st.session_state.focus_message = True
    st.session_state.focus_sequence = st.session_state.get('focus_sequence', 0) + 1


def new_dialogue():
    keep_draft()
    st.session_state.failed_submission = None
    st.session_state.feedback_error = None
    st.session_state.message_text = ''
    st.session_state.thread_id = ''
    st.session_state.saved_result = None
    st.session_state.ui_error = None
    st.session_state.show_result = False
    st.session_state.view = 'compose'
    st.session_state.carried_attachments = []
    st.session_state.upload_version += 1
    st.session_state.client_example = None
    request_focus()


def restore_draft():
    draft = st.session_state.saved_draft
    if draft:
        for key in ('message_text', 'client_id', 'channel', 'thread_id'):
            st.session_state[key] = draft[key]
        st.session_state.carried_attachments = draft['attachments']
        st.session_state.upload_version += 1
        st.session_state.saved_draft = None
        st.session_state.show_result = False
        st.session_state.view = 'compose'
        st.session_state.client_example = None
        request_focus()


def open_history(request_id):
    # Viewing an old request must not mutate a draft, client, channel, thread or upload widget.
    st.session_state.history_selection = request_id
    st.session_state.view = 'history'


def return_to_draft():
    st.session_state.show_result = False
    st.session_state.view = 'compose'
    request_focus()


def continue_dialogue(saved):
    keep_draft()
    st.session_state.client_id = saved['client_id']
    st.session_state.channel = saved['channel']
    st.session_state.thread_id = str(saved['result']['thread_id'])
    st.session_state.message_text = ''
    st.session_state.saved_result = None
    st.session_state.ui_error = None
    st.session_state.show_result = False
    st.session_state.view = 'compose'
    st.session_state.carried_attachments = []
    st.session_state.upload_version += 1
    st.session_state.client_example = None
    request_focus()


def _demo_saved(case, result, *, continuation=False):
    return {'text': case['text'], 'client_id': case['client_id'], 'channel': case['channel'],
            'sent_at': datetime.now().astimezone().isoformat(), 'elapsed': None, 'attachments': [],
            'result': json.loads(json.dumps(result)), 'origin': 'demo', 'demo_case': case['key'],
            'demo_continuation': continuation}


def play_demo_scenario(case_key):
    case = dict(DEMO_SCENARIOS[case_key], key=case_key)
    keep_draft()
    saved = _demo_saved(case, case['result'])
    history = [item for item in st.session_state.history
               if not (item.get('origin') == 'demo' and item.get('demo_case') == case_key)]
    st.session_state.history = (history + [saved])[-20:]
    st.session_state.saved_result = saved
    st.session_state.message_text = case['text']
    st.session_state.client_id = case['client_id']
    st.session_state.channel = case['channel']
    st.session_state.thread_id = ''
    st.session_state.carried_attachments = []
    st.session_state.upload_version += 1
    st.session_state.client_example = None
    st.session_state.ui_error = None
    st.session_state.view = 'compose'
    st.session_state.history_selection = None
    st.session_state.show_result = True


def continue_demo_scenario(saved):
    case = DEMO_SCENARIOS.get(saved.get('demo_case'), {})
    continuation = case.get('continuation')
    if not continuation:
        return
    next_case = dict(case, key=saved.get('demo_case'), text=continuation['text'])
    next_saved = _demo_saved(next_case, continuation['result'], continuation=True)
    history = [item for item in st.session_state.history
               if not (item.get('origin') == 'demo' and item.get('demo_case') == saved.get('demo_case')
                       and item.get('demo_continuation'))]
    st.session_state.history = (history + [next_saved])[-20:]
    # This is a history preview, not a submission or an editor action. Keep the
    # active result, draft backup, uploads and any uncertain API outcome intact.
    st.session_state.view = 'history'
    st.session_state.history_selection = str(next_saved['result']['request_id'])


def use_example(case):
    keep_draft()
    st.session_state.message_text = CASES[case][1]
    st.session_state.show_result = False
    st.session_state.view = 'compose'
    request_focus()
    st.toast('Пример добавлен в сообщение.', icon=':material/check:')


def start_live_demo(case):
    if st.session_state.pending_submission:
        return
    failed = st.session_state.failed_live_demos.get(case)
    if failed:
        retry_failed_submission(failed)
    else:
        payload = api_client.make_payload(LIVE_CASES[case][1], 'demo-standard', 'app_chat', [])
        st.session_state.pending_submission = {'origin': 'live_demo', 'case': case, 'payload': payload}
        st.session_state.ui_error = None
    st.session_state.view = 'compose'
    st.session_state.show_result = True


def failed_submission_for(error):
    if error['origin'] == 'live_demo':
        return st.session_state.failed_live_demos.get(error['case'])
    return st.session_state.failed_submission


def run_submission():
    pending = st.session_state.pending_submission
    start = time.monotonic()
    try:
        result = api_client.submit(API_URL, pending['payload'])
        payload = pending['payload']
        saved = {'text': payload['text'], 'client_id': payload['client_id'], 'channel': payload['channel'],
                 'sent_at': payload['timestamp'], 'elapsed': time.monotonic() - start,
                 'attachments': payload['attachments_meta'], 'result': result, 'origin': pending['origin']}
        if pending['origin'] == 'live_demo':
            saved['demo_case'] = pending['case']
        st.session_state.history = (st.session_state.history + [saved])[-20:]
        st.session_state.saved_result = saved
        st.session_state.show_result = True
        st.session_state.ui_error = None
        if pending['origin'] == 'live_demo':
            st.session_state.failed_live_demos.pop(pending['case'], None)
        else:
            st.session_state.failed_submission = None
        check_api.clear()
    except api_client.ApiError as error:
        if pending['origin'] == 'live_demo':
            if error.uncertain:
                st.session_state.failed_live_demos[pending['case']] = pending
        else:
            st.session_state.failed_submission = pending if error.uncertain else None
        st.session_state.ui_error = {'origin': pending['origin'], 'case': pending.get('case'),
                                     'message': str(error), 'uncertain': error.uncertain}
    finally:
        st.session_state.pending_submission = None


def retry_failed_submission(failed):
    st.session_state.pending_submission = failed
    st.session_state.ui_error = None


PRIORITIES = {'low': 'Низкий', 'normal': 'Обычный', 'high': 'Высокий', 'urgent': 'Срочный', 'critical': 'Критический'}
TICKET_STATUSES = {'open': 'Открыт', 'queued': 'Готовим ответ', 'auto-resolved': 'Решён автоматически', 'closed': 'Закрыт'}
COMPLEXITIES = {'simple': 'Типовой вопрос', 'complex': 'Нужна дополнительная проверка', 'escalation': 'Требуется участие человека'}
STEPS = {'intake': 'Приём сообщения', 'crm': 'Проверка данных клиента', 'safety': 'Проверка безопасности',
         'classification': 'Определение темы', 'retrieval': 'Поиск по документам', 'knowledge': 'Поиск по документам',
         'auto': 'Подготовка ответа', 'l2': 'Передача специалисту', 'escalated': 'Передача человеку',
         'human_review': 'Проверка оператором', 'hitl': 'Проверка оператором', 'operator': 'Проверка оператором'}
ENTITY_LABELS = {'amount': 'Сумма', 'currency': 'Валюта', 'transaction_id': 'ID операции', 'date': 'Дата',
                 'product': 'Продукт', 'recipient': 'Получатель', 'account': 'Счёт',
                 'amounts': 'Суммы', 'amount_ranges': 'Диапазоны сумм', 'card_masks': 'Маски карт',
                 'dates': 'Даты', 'products': 'Продукты', 'channel': 'Канал', 'category': 'Категория',
                 'subcategory': 'Подкатегория'}


def apply_selected_example():
    choice = st.session_state.get('client_example')
    if choice in CASES:
        use_example(choice)


def clear_example_selection():
    choice = st.session_state.get('client_example')
    if choice and st.session_state.message_text != CASES[choice][1]:
        st.session_state.client_example = None


def reason_text(value):
    return REASONS.get(str(value), str(value))


def facts(items):
    rows = ''.join(f'<div><dt>{esc(label)}</dt><dd>{esc(value)}</dd></div>' for label, value in items if value is not None and value != '')
    if rows:
        st.markdown(f'<dl class="facts">{rows}</dl>', unsafe_allow_html=True)


def entity_facts(entities):
    items = []
    for key, value in entities.items():
        if value in (None, '', [], {}):
            continue
        if isinstance(value, str):
            if key == 'channel':
                value = CHANNEL_LABELS.get(value, value)
            elif key == 'category':
                value = CATEGORIES.get(value, value)
            elif key == 'subcategory' and value == 'fraud_report':
                value = 'Сообщение о мошенничестве'
        elif isinstance(value, list) and all(isinstance(item, str) for item in value):
            value = ', '.join(CATEGORIES.get(item, item) if key == 'products' else item for item in value)
        elif isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        items.append((ENTITY_LABELS.get(key, key), value))
    return items


def _document_items(value):
    if isinstance(value, dict):
        nested_keys = ('documents', 'document', 'sources', 'source', 'citations', 'references',
                       'retrieved_documents', 'chunks', 'results', 'details', 'retrieval', 'knowledge',
                       'evidence', 'matches')
        nested = [item for key in nested_keys if key in value for item in _document_items(value[key])]
        document_fields = ('title', 'document_title', 'document_name', 'name', 'chunk_id', 'section',
                           'section_id', 'chapter', 'url', 'uri', 'link', 'source_url', 'quote', 'excerpt', 'snippet',
                           'text_snippet', 'citation')
        own_document = bool(_document_value(value, *document_fields))
        # Retrieval details also contain the search version, including for zero
        # hits. A container's version/date alone does not describe another source.
        if not any(key in value for key in nested_keys):
            own_document = own_document or bool(_document_value(
                value, 'version', 'document_version', 'revision', 'date', 'effective_date',
                'published_at', 'valid_from'))
        return nested + ([value] if own_document else [])
    if isinstance(value, list):
        return [item for value_item in value for item in _document_items(value_item)]
    return []


def _document_value(document, *keys, default=''):
    return next((document[key] for key in keys if document.get(key) not in (None, '')), default)


def _same_document(first, second):
    fields = {
        'chunk_id': ('chunk_id',),
        'title': ('title', 'document_title', 'document_name', 'name'),
        'section': ('section', 'section_id', 'chapter'),
        'version': ('version', 'document_version', 'revision'),
        'date': ('effective_date', 'date', 'published_at', 'valid_from'),
        'url': ('url', 'uri', 'link', 'source_url'),
        'quote': ('quote', 'excerpt', 'snippet', 'text_snippet', 'citation'),
    }
    left = {key: str(_document_value(first, *aliases)).strip() for key, aliases in fields.items()}
    right = {key: str(_document_value(second, *aliases)).strip() for key, aliases in fields.items()}
    # Missing metadata can be filled in, but conflicting citations, links,
    # sections or versions must remain separate, even for the same chunk ID.
    if any(left[key] and right[key] and left[key] != right[key] for key in fields):
        return False
    # A shared version/date/section alone cannot identify a document. Sparse
    # metadata-only records are deduplicated only when all their fields agree.
    return left == right or any(
        left[key] and left[key] == right[key] for key in ('chunk_id', 'title', 'url', 'quote')
    )


def documents_for(result):
    # Only the response carries approved citations. Retrieval traces also
    # contain rejected documents and must never supply client-facing sources.
    if 'decision' in result:
        if result.get('decision') != 'auto' or result.get('status') in {'queued','rejected','failed'}:
            return []
        if (result.get('ticket') or {}).get('status') not in (None, 'auto-resolved'):
            return []
        result = {'sources': result.get('sources', result.get('documents', []))}
    candidates = []
    for key in ('documents', 'sources', 'citations', 'source', 'references', 'retrieved_documents'):
        candidates.extend(_document_items(result.get(key)))
    events = result.get('trace', [])
    if isinstance(events, list):
        for event in events:
            if isinstance(event, dict):
                candidates.extend(_document_items(event))

    documents = []
    for document in candidates:
        if not isinstance(document, dict):
            continue
        match = next((item for item in documents if _same_document(item, document)), None)
        if match is None:
            documents.append(dict(document))
        else:
            match.update({key: value for key, value in document.items()
                          if match.get(key) in (None, '') and value not in (None, '')})
    return documents


def render_documents(result, *, expand_first=False):
    docs = documents_for(result)
    if not docs:
        st.caption('Банковский документ в ответе агента не указан.')
        return
    st.markdown('**Документы**')
    for index, doc in enumerate(docs):
        title = _document_value(doc, 'title', 'document_title', 'document_name', 'name')
        url = _document_value(doc, 'url', 'uri', 'link', 'source_url')
        section = _document_value(doc, 'section', 'section_id', 'chapter')
        label = title or (f'Раздел {section}' if section else url or 'Документ без названия')
        with st.expander(str(label), expanded=expand_first and index == 0):
            details = [('ID фрагмента', doc.get('chunk_id')),
                       ('Версия', _document_value(doc, 'version', 'document_version', 'revision')),
                       ('Дата вступления в силу', _document_value(doc, 'effective_date', 'date', 'published_at', 'valid_from')),
                       ('Раздел', _document_value(doc, 'section', 'section_id', 'chapter'))]
            citation = _document_value(doc, 'citation')
            if citation and not isinstance(citation, (dict, list)):
                details.append(('Цитата', citation))
            if url and not (isinstance(url, str) and url.startswith(('https://', 'http://'))):
                details.append(('Ссылка', url))
            facts(details)
            quote = _document_value(doc, 'quote', 'excerpt', 'snippet', 'text_snippet')
            if quote:
                st.text(str(quote))
            if isinstance(url, str) and url.startswith(('https://', 'http://')):
                reader_url = api_client.document_url(API_URL, doc)
                st.link_button('Открыть документ', reader_url, type='primary')


def render_trace(result, *, expanded=False):
    events = result.get('trace', [])
    events = [e for e in events if isinstance(e, dict)] if isinstance(events, list) else []
    if not events:
        return
    with st.expander(f'Шаги обработки · {len(events)}', expanded=expanded):
        for event in events:
            ok = event.get('status') == 'ok'
            duration = event.get('duration_ms')
            timing = f'{duration:g} мс' if isinstance(duration, (int, float)) else ''
            st.markdown(f'<div class="trace-step"><span class="trace-mark {"ok" if ok else "failed"}">{"✓" if ok else "!"}</span>'
                        f'<div><strong>{esc(STEPS.get(event.get("node"), event.get("node", "Шаг")))}</strong>'
                        f'<span>{"Выполнено" if ok else "Ошибка"}{" · тестовый шаг" if event.get("is_stub") else ""}</span></div><small>{esc(timing)}</small></div>', unsafe_allow_html=True)
            details = event.get('details', {})
            if event.get('node') == 'classification' and isinstance(details, dict):
                facts([('Тема', CATEGORIES.get(details.get('category'), details.get('category'))),
                       ('Сложность', COMPLEXITIES.get(details.get('complexity'), details.get('complexity')))])


def render_crm(result):
    context = result.get('crm_context')
    events = result.get('trace')
    events = events if isinstance(events, list) else []
    crm_step = next((e for e in events if isinstance(e, dict) and e.get('node') == 'crm'), {})
    details = crm_step.get('details', {})
    if not isinstance(details, dict):
        details = {}
    if not context and not details:
        return
    with st.expander('Контекст клиента'):
        if isinstance(context, dict) and context:
            facts([('Сегмент', context.get('client_segment')), ('Продукты', ', '.join(map(str, context.get('active_products', []))))])
            st.caption('Данные, которые агент получил из CRM.')
        else:
            segment = {'mass': 'Массовый', 'premium': 'Премиальный', 'vip': 'VIP', 'unknown': 'Не определён'}.get(details.get('segment'), details.get('segment'))
            facts([('Сегмент', segment), ('Активных продуктов', details.get('products'))])
            st.caption('Тестовая CRM' if details.get('source') == 'mock_crm' else 'Данные CRM из шага обработки')
            if details.get('degraded'):
                st.warning('Агент получил данные клиента не полностью.')


def set_feedback(request_id, value, client_id, is_demo):
    if not is_demo:
        try:
            api_client.save_feedback(API_URL, request_id, client_id, 5 if value == 'helpful' else 1)
        except api_client.ApiError as error:
            st.session_state.feedback_error = str(error)
            return
    st.session_state.feedback_error = None
    st.session_state.feedback[request_id] = value


def render_feedback(saved, prefix):
    result = saved['result']
    reply = result.get('reply', result.get('response'))
    if not isinstance(reply, str) or not reply.strip():
        return
    rid = str(result['request_id'])
    value = st.session_state.feedback.get(rid)
    with st.container(key=f'{prefix}_feedback'):
        is_demo = saved.get('origin') == 'demo'
        st.caption('Оценка ответа в этой сессии' if is_demo else 'Оценка ответа сохраняется в системе')
        if st.session_state.get('feedback_error'):
            st.error(st.session_state.feedback_error)
        yes, no = st.columns(2)
        yes.button('Полезно' + (' ✓' if value == 'helpful' else ''), key=f'{prefix}_good', icon=':material/thumb_up:',
                   on_click=set_feedback, args=(rid, 'helpful', saved['client_id'], is_demo), use_container_width=True)
        no.button('Нужна правка' + (' ✓' if value == 'needs_work' else ''), key=f'{prefix}_bad', icon=':material/thumb_down:',
                  on_click=set_feedback, args=(rid, 'needs_work', saved['client_id'], is_demo), use_container_width=True)


def render_outcome(saved, *, prefix):
    result = saved['result']
    route = result['decision'].lower()
    title = {'auto': 'Ответ клиенту', 'l2': 'Карточка для специалиста', 'escalated': 'Передача человеку', 'clarify': 'Уточняющий вопрос', 'ready_for_processing': 'Обращение принято'}.get(route, 'Результат агента')
    icon = {'auto': '<path d="M6 6h20v16H13l-7 5V6Z"/><path d="m11 13 3 3 7-7"/>',
            'l2': '<circle cx="16" cy="10" r="4"/><path d="M8 27v-3a8 8 0 0 1 16 0v3"/>',
            'escalated': '<path d="m16 4 13 24H3L16 4Z"/><path d="M16 12v7m0 4v1"/>'}.get(route, '<path d="M7 6h18v20H7zM12 12h8m-8 5h8"/>')
    st.markdown(f'<div class="outcome-title" data-route="{esc(route)}"><span class="outcome-icon"><svg viewBox="0 0 32 32" aria-hidden="true">{icon}</svg></span><h2>{esc(title)}</h2></div>', unsafe_allow_html=True)
    live_demo = saved.get('origin') == 'live_demo'
    demo_mark = {'demo': ' · ДЕМО, API не вызывался', 'live_demo': ' · Живой ответ API'}.get(saved.get('origin'), '')
    st.caption(f'{ROUTES.get(route, (result["decision"],))[0]} · {stamp(saved["sent_at"])}{demo_mark}')
    if live_demo and route != saved['demo_case']:
        st.warning(f'Ожидаемый маршрут: {LIVE_CASES[saved["demo_case"]][0]}. Показан результат API.')
    reply = result.get('reply', result.get('response'))
    ticket = result.get('ticket')
    ticket = ticket if isinstance(ticket, dict) else {}
    ticket_status = ticket.get('status')
    status_label = TICKET_STATUSES.get(ticket_status, ticket_status) if isinstance(ticket_status, str) else None
    classification = result.get('classification')
    classification = classification if isinstance(classification, dict) else {}
    if route not in {'l2', 'escalated'}:
        quoted = esc(saved['text']).replace('\r\n', '\n').replace('\r', '\n').replace('\n', '<br>')
        st.markdown(f'<section class="result-request"><div class="result-block-label" role="heading" aria-level="3">Исходное обращение</div><div class="request-copy">{quoted}</div></section>', unsafe_allow_html=True)
    if route == 'auto':
        if isinstance(reply, str) and reply.strip():
            answer = esc(reply).replace('\r\n', '\n').replace('\r', '\n').replace('\n', '<br>')
            st.markdown(f'<section class="result-answer"><div class="result-block-label" role="heading" aria-level="3">Ответ агента</div><div class="client-answer">{answer}</div></section>', unsafe_allow_html=True)
            st.markdown(f'<button class="copy-response" data-copy-text="{attr(reply)}" type="button">Скопировать ответ</button><span class="copy-status" role="status"></span>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="missing-answer"><strong>Текст ответа не получен</strong><p>Агент выбрал автоматический маршрут, но эта сборка API пока не формирует ответ клиенту.</p></div>', unsafe_allow_html=True)
    elif route == 'clarify':
        st.text(result.get('clarification') or 'Требуется уточнение обращения.')
    elif route in {'l2', 'escalated'}:
        if route == 'escalated':
            escalation = ticket.get('escalation_reason')
            if not escalation:
                escalation = '; '.join(reason_text(x) for x in result['reasons'] if x != 'request_validated')
            st.markdown(f'<div class="escalation-note"><strong>Причина передачи</strong><p>{esc(reason_text(escalation) if escalation else "Агент не передал причину")}</p></div>', unsafe_allow_html=True)
        st.markdown('**Проблема**')
        summary = ticket.get('summary', '')
        generated = f'{classification.get("category")}/{classification.get("subcategory")} ({classification.get("complexity")})'
        st.text(summary if summary and summary != generated else saved['text'])
        if not ticket:
            st.info('Решение получено. Карточка специалиста пока недоступна.')
        facts([('Очередь', QUEUES.get(ticket.get('queue'), ticket.get('queue'))),
               ('Приоритет', PRIORITIES.get(ticket.get('priority'), ticket.get('priority'))),
               ('Статус тикета', status_label),
               ('Тикет', str(ticket['ticket_id'])[:8] if ticket.get('ticket_id') else None)])
        entities = ticket.get('entities')
        details = entity_facts(entities) if isinstance(entities, dict) else []
        if details:
            st.markdown('**Детали из сообщения**')
            facts(details)
        draft = ticket.get('draft', ticket.get('draft_reply'))
        if isinstance(draft, str) and draft.strip():
            st.markdown('**Черновик ответа**')
            st.text(draft)
    else:
        st.info('Сервер подтвердил приём сообщения. Итоговое решение пока недоступно.' if route == 'ready_for_processing' else f'API вернул результат: {result["decision"]}')
        if isinstance(reply, str):
            st.text(reply)
    explanation = COMPLEXITIES.get(classification.get('complexity'), '')
    category = CATEGORIES.get(classification.get('category'), '')
    reasons = list(dict.fromkeys(reason_text(x) for x in result['reasons'] if x != 'request_validated'))
    source = result.get('source')
    source_label = 'Не передан агентом'
    stub = False
    if isinstance(source, dict):
        source_label = str(source.get('label') or source.get('title') or source.get('code') or source_label)
        stub = bool(source.get('is_stub'))
    elif isinstance(source, str) and source:
        source_label = source
    items = []
    if route == 'auto' and status_label:
        items.append(('Статус тикета', status_label))
    if explanation:
        items.append(('Тип обращения', explanation))
    if category:
        items.append(('Тема', category))
    if reasons or not explanation:
        items.append(('Основание', '; '.join(reasons) or 'Агент не передал объяснение решения.'))
    items.append(('Источник решения', source_label + (' · тестовая сборка' if stub else '')))
    docs = documents_for(result)
    if not docs:
        items.append(('Банковский документ', 'Не указан агентом'))
    cells = ''.join(f'<div class="decision-cell"><dt>{esc(k)}</dt><dd>{esc(v)}</dd></div>' for k, v in items)
    st.markdown(f'<section class="decision-panel"><div class="result-block-label" role="heading" aria-level="3">Почему такое решение</div><dl class="decision-grid">{cells}</dl></section>', unsafe_allow_html=True)
    if docs:
        render_documents(result, expand_first=live_demo and route == 'auto')
    if result.get('read_notes'):
        st.warning('Обращение принято, но детали пока недоступны.' if route == 'ready_for_processing' else 'Решение получено, но часть деталей загрузить не удалось.')
        if st.button('Загрузить детали', key=f'{prefix}_refresh'):
            try:
                saved['result'] = api_client.enrich(API_URL, result)
            except (ValueError, api_client.ApiError):
                st.error('Детали пока недоступны. Обращение повторно не отправлено.')
            else:
                st.rerun()
    with st.expander('Подробнее об обработке', expanded=live_demo):
        render_trace(result, expanded=live_demo)
        render_crm(result)
        with st.expander('Технические данные'):
            facts([('ID обращения', result['request_id']), ('ID диалога', result['thread_id']), ('ID тикета', ticket.get('ticket_id'))])
            if saved.get('elapsed') is not None:
                st.caption(f'Время ответа: {saved["elapsed"]:.2f} с')
    render_feedback(saved, prefix)


def render_history_list(sending):
    count = len({str(x['result']['thread_id']) for x in st.session_state.history})
    st.markdown(f'<div class="list-heading"><h2>История</h2><span>{count}</span></div>', unsafe_allow_html=True)
    if not st.session_state.history:
        st.markdown('<div class="history-empty"><p>Пока нет обращений</p><small>Отправленные сообщения будут здесь.</small></div>', unsafe_allow_html=True)
        return
    search = st.text_input('Поиск в истории', key='history_search', placeholder='Найти обращение', label_visibility='collapsed', disabled=sending)
    with st.container(key='history_list'):
        seen = set()
        count = 0
        for saved in reversed(st.session_state.history):
            tid = str(saved['result']['thread_id'])
            if tid in seen:
                continue
            seen.add(tid)
            if search and search.casefold() not in (saved['text'] + ' ' + saved['client_id']).casefold():
                continue
            count += 1
            rid = str(saved['result']['request_id'])
            selected = st.session_state.view == 'history' and st.session_state.history_selection == rid
            with st.container(key=f'history_row_{rid}'):
                st.markdown(f'<span hidden class="history-row-state" data-selected="{str(selected).lower()}"></span>', unsafe_allow_html=True)
                st.button(saved['text'][:90] + ('…' if len(saved['text']) > 90 else ''), key=f'view_{rid}',
                          on_click=open_history, args=(rid,), disabled=sending, use_container_width=True)
                route = saved['result']['decision'].lower()
                st.markdown(f'<div class="history-meta"><span class="history-dot {esc(route)}"></span>{esc(ROUTES.get(route, (route,))[0])}<time>{esc(stamp(saved["sent_at"]))}</time></div>', unsafe_allow_html=True)
        if not count:
            st.caption('Ничего не найдено.')


def render_history_view(sending):
    selected = next((x for x in st.session_state.history if str(x['result']['request_id']) == st.session_state.history_selection), None)
    if not selected:
        st.info('Выберите обращение из истории.')
        return
    st.markdown('<div class="workspace-heading"><h1>Просмотр диалога</h1><p>Текущий черновик сохранён.</p></div>', unsafe_allow_html=True)
    a, b = st.columns(2)
    a.button('К черновику', key='return_to_draft', on_click=return_to_draft, disabled=sending, use_container_width=True)
    if selected.get('origin') == 'demo':
        case = DEMO_SCENARIOS.get(selected.get('demo_case'), {})
        if case.get('continuation') and not selected.get('demo_continuation'):
            b.button('Показать продолжение демо-треда', key='history_continue_demo', on_click=continue_demo_scenario,
                     args=(selected,), disabled=sending, type='primary', use_container_width=True)
        else:
            b.caption('В демо показан готовый ответ; API не вызывается.')
    else:
        b.button('Продолжить диалог', key='history_continue', on_click=continue_dialogue, args=(selected,), disabled=sending, type='primary', use_container_width=True)
    thread_id = str(selected['result']['thread_id'])
    conversation = [x for x in st.session_state.history if str(x['result']['thread_id']) == thread_id]
    for i, saved in enumerate(conversation):
        st.markdown(f'<div class="message-bubble"><span>{esc(saved["client_id"])} · {esc(stamp(saved["sent_at"]))}</span><p>{esc(saved["text"])}</p></div>', unsafe_allow_html=True)
        render_outcome(saved, prefix=f'history_{i}')


def main():
    st.set_page_config(page_title='Газпромбанк · Обращения', page_icon='✉', layout='wide', initial_sidebar_state='collapsed')
    defaults = {'saved_result': None, 'history': [], 'message_text': '', 'client_id': 'demo-client', 'channel': 'app_chat',
                'thread_id': '', 'upload_version': 0, 'pending_submission': None, 'ui_error': None,
                'view': 'compose', 'history_selection': None, 'saved_draft': None, 'carried_attachments': [], 'feedback': {}, 'show_result': False,
                'failed_submission': None, 'failed_live_demos': {}, 'feedback_error': None}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    previous = st.session_state.pop('failed_live_demo', None)
    if previous:
        st.session_state.failed_live_demos.setdefault(previous['case'], previous)
    st.session_state.pop('dark_theme', None)
    sending = st.session_state.pending_submission is not None
    viewing = st.session_state.view == 'history'
    readonly = sending or viewing
    active = st.session_state.pending_submission or st.session_state.ui_error or st.session_state.saved_result
    live = st.session_state.show_result and active and active['origin'] == 'live_demo'
    styles = (HERE / 'styles.css').read_text(encoding='utf-8')
    brand_font = base64.b64encode((HERE / 'assets/gpb-sans-semibold.woff2').read_bytes()).decode()
    styles = styles.replace('__GPB_BRAND_FONT__', 'data:font/woff2;base64,' + brand_font)
    text_font = base64.b64encode((HERE / 'assets/gpb-sans-regular.woff2').read_bytes()).decode()
    styles = styles.replace('__GPB_TEXT_FONT__', 'data:font/woff2;base64,' + text_font)
    art = base64.b64encode((HERE / 'assets/aurora-blue.svg').read_bytes()).decode()
    styles = styles.replace('__AURORA_BLUE__', 'data:image/svg+xml;base64,' + art)
    logo = base64.b64encode((HERE / 'assets/gpb-header-logo.webp').read_bytes()).decode('ascii')
    styles = styles.replace('__GPB_HEADER_LOGO__', 'data:image/webp;base64,' + logo)
    st.markdown(f'<style>{styles}</style>', unsafe_allow_html=True)
    with st.container(key='site_header'):
        brand, settings = st.columns([1, .05], vertical_alignment='center')
        with brand:
            st.markdown(
                '<div class="bank-wordmark" role="img" aria-label="Газпромбанк"></div>',
                unsafe_allow_html=True,
            )
        with settings:
            with st.popover('', icon=':material/tune:', help='Подключение к агенту', disabled=sending):
                st.subheader('Подключение к агенту')
                st.code(API_URL, language=None)
                online = check_api(API_URL)
                st.caption('API доступен' if online else 'Нет подключения к API')
    if 'theme' in st.query_params:
        del st.query_params['theme']
    with st.container(key='workbench'):
        nav, content = st.columns([1, 4.5], gap='large')
        with nav:
            with st.container(key='work_sidebar'):
                stage = 1 if sending else 2 if st.session_state.show_result else 0
                error = st.session_state.ui_error
                second_status = ('Запрос к агенту' if sending else
                                 'Статус не подтверждён' if error and error.get('uncertain') else
                                 'Запрос не выполнен' if error else
                                 'Ответ получен' if stage == 2 else 'После ввода сообщения')
                elapsed = (st.session_state.saved_result or {}).get('elapsed')
                if elapsed is not None and stage == 2 and not error:
                    second_status += f' · {elapsed:.2f} с'
                steps = []
                for i, label in enumerate(['Ввод обращения', 'Отправка', 'Результат']):
                    state = 'current' if i == stage else 'done' if i < stage else ''
                    number = '!' if i == 1 and error else '✓' if i < stage else str(i + 1)
                    status = (f'<small><span class="sending-caption">Запрос к агенту</span>'
                              f'<span class="step-caption">{esc(second_status)}</span></small>') if i == 1 else ''
                    steps.append(f'<li class="{state}" aria-current="{"step" if i == stage else "false"}">'
                                 f'<span>{number}</span><div class="step-copy"><span class="step-label">{label}</span>'
                                 f'{status}</div></li>')
                st.markdown('<div class="workspace-intro"><h1>Клиентские<br> обращения</h1></div>', unsafe_allow_html=True)
                st.markdown(f'<div class="flow-title">Обработка обращения</div><ol class="appeal-steps">{"".join(steps)}</ol>', unsafe_allow_html=True)
                st.button('Новое обращение', key='new_dialogue', on_click=new_dialogue, disabled=sending, use_container_width=True, icon=':material/add:')
                with st.expander(f'История обращений · {len({str(x["result"]["thread_id"]) for x in st.session_state.history})}', expanded=False):
                    render_history_list(sending)
        with content:
            with st.container(key='sprint_demo'):
                metrics = st.expander('Метрики качества и стоимости', key='sprint4_metrics', on_change='rerun')
                if metrics.open:
                    with metrics:
                        sprint_metrics.render()
                with st.expander('Живое демо', expanded=True, key='live_panel'):
                    st.caption(('API доступен' if online else 'Нет подключения к API') +
                               ' · сценарии отправляют тестовые обращения')
                    for column, (case, (label, _)) in zip(st.columns(3), LIVE_CASES.items(), strict=True):
                        selected = live and (active.get('case') or active.get('demo_case')) == case
                        column.button(label, key=f'live_{case}', disabled=sending, width='stretch',
                                      type='primary' if selected else 'secondary',
                                      on_click=start_live_demo, args=(case,))
            if viewing:
                st.markdown(f'<span class="view-history" data-selection="{esc(st.session_state.history_selection)}" hidden></span>', unsafe_allow_html=True)
                with st.container(key='history_panel'):
                    render_history_view(sending)
            with st.container(key='editor_grid'):
                st.markdown(
                    '<nav class="card-nav" aria-label="Карточки обращения">'
                    '<button type="button" data-card="compose" aria-pressed="true">'
                    '<span aria-hidden="true">←</span> Ввод обращения</button>'
                    '<button type="button" data-card="result" aria-pressed="false">'
                    'Результат <span aria-hidden="true">→</span></button>'
                    '</nav>', unsafe_allow_html=True,
                )
                if st.session_state.show_result or sending:
                    st.markdown(f'<span hidden class="screen-result{" live-result" if live else ""}"></span>', unsafe_allow_html=True)
                left, right = st.columns([1, 1.08], gap='large')
                with left:
                    with st.container(key='compose_card'):
                        st.markdown('<div class="chat-header"><h2 class="pane-heading">Сообщение клиента</h2><p class="form-description">Введите обращение или выберите готовый пример.</p></div>', unsafe_allow_html=True)
                        text = st.text_area('Текст обращения', key='message_text', height=180, max_chars=5000,
                                            placeholder='Например, перевод списан, но не поступил получателю…', label_visibility='collapsed', disabled=readonly, on_change=clear_example_selection)
                        st.markdown(f'<span hidden class="compose-state" data-text="{attr(text)}" data-pending="{str(readonly).lower()}" data-sending="{str(sending).lower()}"></span>', unsafe_allow_html=True)
                        with st.container(key='examples_strip'):
                            st.pills('Примеры:', list(CASES), key='client_example', format_func=lambda key: {'auto': 'Выписка', 'l2': 'Перевод', 'escalated': 'Безопасность'}[key],
                                     on_change=apply_selected_example, disabled=readonly)
                        with st.expander('Данные обращения (клиент, канал)'):
                            a, b = st.columns(2)
                            with a:
                                client_id = st.text_input('ID клиента', key='client_id', max_chars=200, disabled=readonly)
                            with b:
                                channel = st.selectbox('Канал', list(CHANNEL_LABELS), key='channel', format_func=CHANNEL_LABELS.get, disabled=readonly)
                            with st.expander('Параметры диалога'):
                                thread_id = st.text_input('ID диалога', key='thread_id', disabled=readonly, help='Пустое поле создаёт новый диалог. Для продолжения — UUID существующего диалога.')
                        with st.expander('Вложения'):
                            st.file_uploader('Прикрепить файлы', accept_multiple_files=True, key=f'uploads_{st.session_state.upload_version}', disabled=readonly)
                            for i, item in enumerate(st.session_state.carried_attachments):
                                st.caption(f'Из черновика: {item["filename"]}')
                                if st.button('Убрать', key=f'remove_carry_{i}', disabled=readonly):
                                    st.session_state.carried_attachments.pop(i)
                                    st.rerun()
                            st.caption('Агент получает только имя, тип и размер файла. Содержимое пока не передаётся.')
                        with st.container(key='compose_actions'):
                            submitted = st.button('Отправка…' if sending else 'Отправить обращение', key='send_message', type='primary', icon=':material/send:',
                                                  help='Быстрая отправка: ⌘ + Enter на Mac или Ctrl + Enter на Windows и Linux.',
                                                  use_container_width=True, disabled=readonly or not text.strip())
                        if st.session_state.saved_draft:
                            st.button('Восстановить черновик', on_click=restore_draft, disabled=readonly, key='restore_draft')
                with right:
                    with st.container(key='result_card'):
                        with st.container(key='demo_scenarios'):
                            with st.expander('Демонстрационные сценарии', expanded=False, key='demo_replay'):
                                st.caption('Заготовленные данные для показа документа, трассы, L2/HITL и продолжения треда. Запрос к API не отправляется.')
                                demo_key = st.selectbox('Сценарий', list(DEMO_SCENARIOS), key='demo_scenario_picker',
                                                        format_func=lambda key: DEMO_LABELS.get(key, key), disabled=sending)
                                st.button('Воспроизвести сценарий', key='play_demo_scenario', on_click=play_demo_scenario,
                                          args=(demo_key,), type='primary', use_container_width=True, disabled=sending)
                        error = st.session_state.ui_error
                        outcome = ''
                        if st.session_state.show_result and not sending:
                            if error:
                                outcome = error['message']
                            elif st.session_state.saved_result:
                                outcome = st.session_state.saved_result['result']['request_id']
                        st.markdown(f'<div class="outcome-state" data-outcome="{esc(outcome)}" role="status">'
                                    '<h2 class="pane-heading">Обработка обращения</h2><p>Ждём ответ агента</p></div>',
                                    unsafe_allow_html=True)
                        if not sending and error and st.session_state.show_result:
                            st.markdown('<h2 class="pane-heading">Не удалось получить результат</h2>', unsafe_allow_html=True)
                            st.error(error['message'])
                            st.caption('Текст сохранён. Автоматической повторной отправки нет.')
                        elif not sending and st.session_state.saved_result and st.session_state.show_result:
                            saved = st.session_state.saved_result
                            render_outcome(saved, prefix='main')
                        elif not sending:
                            st.markdown('<h2 class="pane-heading">Результат</h2><p>Отправьте обращение или выберите сценарий живого демо.</p>', unsafe_allow_html=True)
                        if not sending:
                            with st.container(key='result_actions'):
                                primary, fresh = st.columns([1.35, 1])
                                with primary:
                                    if error and st.session_state.show_result:
                                        st.button('Вернуться к обращению', key='edit_message', on_click=return_to_draft, type='primary', use_container_width=True)
                                        if failed := failed_submission_for(error):
                                            st.button('Повторить безопасно', key='retry_submission', on_click=retry_failed_submission,
                                                      args=(failed,), use_container_width=True)
                                    elif st.session_state.saved_result and st.session_state.show_result:
                                        saved = st.session_state.saved_result
                                        if saved.get('origin') == 'demo':
                                            case = DEMO_SCENARIOS.get(saved.get('demo_case'), {})
                                            if case.get('continuation') and not saved.get('demo_continuation'):
                                                st.button('Продолжить демо-тред', key='main_continue_demo', on_click=continue_demo_scenario,
                                                          args=(saved,), type='primary', use_container_width=True)
                                        elif saved.get('origin') == 'live_demo':
                                            st.button('Вернуться к черновику', key='live_return_to_draft', on_click=return_to_draft,
                                                      type='primary', use_container_width=True)
                                        else:
                                            st.button('Продолжить диалог', key='main_continue', on_click=continue_dialogue,
                                                      args=(saved,), type='primary', use_container_width=True)
                                with fresh:
                                    st.button('Новое обращение', key='result_new', on_click=new_dialogue, use_container_width=True)
            if submitted:
                try:
                    payload = api_client.make_payload(text, client_id, channel, attachment_meta(), thread_id)
                    failed = st.session_state.failed_submission
                    if failed:
                        previous = failed['payload']
                        content = lambda p: {k: v for k, v in p.items() if k not in {'request_id', 'timestamp'}}
                        if content(previous) == content(payload):
                            payload = previous
                except ValueError as error:
                    st.session_state.show_result = True
                    st.session_state.ui_error = {'origin': 'compose', 'message': str(error), 'uncertain': False}
                    st.rerun()
                else:
                    st.session_state.show_result = True
                    st.session_state.pending_submission = {'origin': 'compose', 'payload': payload}
                    st.session_state.ui_error = None
                    st.rerun()
    st.html((HERE / 'workspace-ui.html').read_text(encoding='utf-8'), unsafe_allow_javascript=True)
    if st.session_state.pop('focus_message', False):
        st.html((HERE / 'focus-message.html').read_text(encoding='utf-8').replace('__FOCUS_SEQUENCE__', str(st.session_state.get('focus_sequence', 0))), unsafe_allow_javascript=True)
    if st.session_state.pending_submission:
        run_submission()
        st.rerun()


if __name__ == '__main__':
    main()
