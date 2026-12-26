"""Главная страница: вход, кабинет оператора и кабинет клиента."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import streamlit as st
import streamlit.components.v1 as components

import api_client
import auth

HERE = Path(__file__).resolve().parent
API_URL = os.getenv('AGENT_API_URL', 'http://127.0.0.1:8000/v1/messages')
REPORT = HERE.parent / 'docs' / 'sprint4-metrics.json'
F1 = {'category': 'Категория', 'subcategory': 'Подкатегория', 'complexity': 'Сложность', 'priority': 'Приоритет'}
# Компонент занимает всё окно, отступы Streamlit не нужны.
FULLSCREEN = ('<style>header[data-testid="stHeader"]{display:none}.stApp{background:#0745aa}'
              'iframe{position:fixed;inset:0;width:100vw!important;height:100vh!important;border:0;z-index:10}</style>')
CLIENT_ID = 'demo-standard'  # от чьего имени пишет аккаунт клиента
ALLOWED = {'operator': {'demo', 'client', 'reply', 'escalate'}, 'client': {'demo'}}
TICKETS_TTL = 15
STATS_TTL = 60
# Проверяем срок кэша чаще, чем обновляем очередь, в том числе после мутаций.
REFRESH_CHECK_INTERVAL = 3
view = components.declare_component('operator_cabinet', path=str(HERE / 'assets'))


@st.cache_resource
def stats_executor():
    return ThreadPoolExecutor(max_workers=8)


@st.cache_data
def evaluation():
    """Замер S4-05 для нижнего блока метрик."""
    try:
        report = json.loads(REPORT.read_text(encoding='utf-8'))
        routes = report['by_route']['full']
        targets = report['quality']['unseen']['targets']
        return {'date': datetime.fromisoformat(report['measurement']['utc']).date().isoformat(),
                'routes': {key: routes[name]['requests'] for key, name in
                           (('hitl', 'escalated'), ('l2', 'l2'), ('auto', 'auto'))},
                'f1': [[label, targets[key]['baseline_macro_f1'], targets[key]['candidate_macro_f1']]
                       for key, label in F1.items()]}
    except (OSError, ValueError, KeyError):
        return None


def submit_demo(action):
    """Отправляет демо-обращение тем же путём, что и форма клиента."""
    started = time.monotonic()
    try:
        payload = api_client.make_payload(action['text'], action['client_id'], action['channel'],
                                          action['attachments'], action.get('thread_id') or '')
    except ValueError as error:
        raise api_client.ApiError(str(error)) from error
    result = api_client.submit_accepted(API_URL, payload)
    return {**{key: result.get(key) for key in ('request_id', 'thread_id', 'decision', 'reasons', 'reply')},
            'documents': [source['document_name'] for source in result.get('sources') or []],
            'seconds': time.monotonic() - started}


def enter(action, state):
    """Вход, продолжение сеанса после обновления страницы и выход."""
    kind, result = action['type'], {'id': action['id'], 'error': None}
    if kind == 'login':
        role, result['token'] = auth.login(action['login'], action['password']) or (None, None)
        result['error'] = None if role else 'Неверный логин или пароль'
    elif kind == 'session':
        role = auth.role_of(action['token'])
        result['error'] = None if role else 'Войдите ещё раз'
    else:
        role = auth.logout(action['token'])
    # Данные прежнего аккаунта не должны попасть к следующему.
    pending = state.get('stats_future')
    if pending is not None:
        pending.cancel()
    results = [{'id': item['id'], 'error': None} for item in state.get('results', [])]
    state.clear()
    state.update(role=role, data=None, clients={}, results=results)
    return result


def client_data(data):
    """Клиент видит только свои обращения, без черновиков и служебных полей."""
    keys = ('request_id', 'text', 'created_at', 'attachments', 'reply', 'answered_at')
    return {'tickets': [{**{key: item[key] for key in keys}, 'waiting': item['status'] in ('open', 'queued')}
                        for item in data['tickets'] if item['client_id'] == CLIENT_ID]}


def perform(action, state):
    """Выполняет действие страницы, если оно разрешено роли, и возвращает результат."""
    kind, role = action['type'], state.get('role')
    if kind in ('login', 'session', 'logout'):
        return enter(action, state)
    if kind not in ALLOWED.get(role, ()):
        return {'id': action['id'], 'error': 'Войдите ещё раз'}
    if role == 'client':
        action = {**action, 'client_id': CLIENT_ID}
    if kind in ('demo', 'reply', 'escalate'):
        # A failed response can still mean the API applied the change.
        state.pop('data_refresh', None)
    try:
        if kind == 'demo':
            return {'id': action['id'], 'error': None, 'demo': submit_demo(action)}
        if kind == 'client':
            state['clients'][action['client_id']] = api_client.client_context(API_URL, action['client_id'])
        elif kind == 'reply':
            api_client.reply(API_URL, action['request_id'], action['text'])
        elif kind == 'escalate':
            api_client.escalate(API_URL, action['request_id'])
    except api_client.ApiError as error:
        return {'id': action['id'], 'error': str(error)}
    return {'id': action['id'], 'error': None}


def refresh(state, key, ttl, load):
    """Обновляет часть данных сеанса и сохраняет последний ответ при сбое API."""
    refresh_key = f'{key}_refresh'
    expires, error = state.get(refresh_key, (0, None))
    if time.monotonic() >= expires:
        try:
            data = load()
            if not state.get(f'{key}_version') or data != state.get(key):
                state[key] = data
                state[f'{key}_version'] = uuid4().hex
            error = None
        except api_client.ApiError as failure:
            error = str(failure)
        state[refresh_key] = time.monotonic() + ttl, error
    return error


def refresh_stats(state):
    expires, error = state.get('stats_refresh', (0, None))
    pending = state.get('stats_future')
    if pending is None and time.monotonic() >= expires:
        pending = state['stats_future'] = stats_executor().submit(api_client.operator_stats, API_URL)
    if pending is not None and pending.done():
        state.pop('stats_future')
        return refresh(state, 'stats', STATS_TTL, pending.result)
    return error


@st.fragment(run_every=REFRESH_CHECK_INTERVAL)
def workspace():
    state = st.session_state.setdefault('cabinet_state', {'role': None, 'results': [], 'clients': {}, 'data': None})
    incoming = st.session_state.get('cabinet')
    if isinstance(incoming, dict):
        actions, versions = incoming.get('actions', []), incoming.get('versions', {})
    else:
        actions, versions = incoming or [], {}
    # Значение компонента сохраняется между запусками, поэтому выполненные действия пропускаем.
    done = {item['id'] for item in state['results']}
    for action in actions:
        if action['id'] not in done:
            result = perform(action, state)
            state['results'] = (state['results'] + [result])[-50:]
    error, stats_error, role = None, None, state['role']
    if role:
        def load_tickets():
            if role == 'client':
                return client_data(api_client.client_tickets(API_URL, CLIENT_ID))
            return api_client.operator_tickets(API_URL)

        error = refresh(state, 'data', TICKETS_TTL, load_tickets)
        if role == 'operator':
            stats_error = refresh_stats(state)
    # Без подтверждения браузера отправляем полную версию, в том числе после перезагрузки iframe.
    snapshots = {}
    for key in ('data', 'stats'):
        version = snapshots[f'{key}_version'] = state.get(f'{key}_version')
        if version is None or versions.get(key) != version:
            snapshots[key] = state.get(key)
    view(role=role, **snapshots, stats_error=stats_error,
         clients=state['clients'], results=state['results'], error=error,
         operator_token_configured=bool(os.getenv('AGENT_OPERATOR_TOKEN', '').strip()),
         evaluation=evaluation() if role == 'operator' else None, key='cabinet', default=None)


def cabinet_page():
    st.set_page_config(page_title='Газпромбанк · Клиентские обращения', page_icon='✉', layout='wide')
    st.markdown(FULLSCREEN, unsafe_allow_html=True)
    workspace()


if __name__ == '__main__':
    cabinet_page()
