"""Вход, кабинеты оператора и клиента: действия страницы и данные для неё."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import Future
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

FRONTEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND))
import api_client  # noqa: E402
import auth  # noqa: E402
import cabinet  # noqa: E402


OPERATOR = {'role': 'operator'}


class CabinetTests(unittest.TestCase):
    def setUp(self):
        transport = patch.object(api_client.requests, 'request', side_effect=AssertionError('Unexpected HTTP request'))
        transport.start()
        self.addCleanup(transport.stop)
        executor = self.enterContext(patch.object(cabinet, 'stats_executor')).return_value

        def finish(load, endpoint):
            future = Future()
            try:
                future.set_result(load(endpoint))
            except Exception as error:
                future.set_exception(error)
            return future

        self.submit_stats = executor.submit
        self.submit_stats.side_effect = finish

    def test_reply_and_error_are_reported(self):
        action = {'id': '1', 'type': 'reply', 'request_id': 'r', 'text': 'Ответ'}
        with patch.object(api_client, 'reply') as reply:
            self.assertEqual(cabinet.perform(action, OPERATOR), {'id': '1', 'error': None})
            reply.assert_called_once_with(cabinet.API_URL, 'r', 'Ответ')
            reply.side_effect = api_client.ApiError('Нет связи')
            self.assertEqual(cabinet.perform(action, OPERATOR)['error'], 'Нет связи')

    def test_repeated_run_does_not_repeat_reply(self):
        action = {'id': '1', 'type': 'reply', 'request_id': 'r', 'text': 'Ответ'}
        state = {'cabinet': [action], 'cabinet_state': {'role': 'operator', 'results': [], 'clients': {}, 'data': None}}
        with (patch.object(cabinet.st, 'session_state', state), patch.object(cabinet, 'view'),
              patch.object(api_client, 'operator_tickets', return_value={'tickets': []}) as tickets,
              patch.object(api_client, 'operator_stats', return_value=[]) as stats,
              patch.object(api_client, 'reply') as reply):
            cabinet.workspace.__wrapped__()
            cabinet.workspace.__wrapped__()
        reply.assert_called_once()
        tickets.assert_called_once()
        stats.assert_called_once()

    def test_ttl_starts_after_slow_load(self):
        for key, ttl in (('data', 15), ('stats', 60)):
            with self.subTest(key=key):
                clock = SimpleNamespace(now=100)
                calls = []

                def load():
                    calls.append(clock.now)
                    clock.now += 8
                    return []

                state = {}
                with patch.object(cabinet, 'time', SimpleNamespace(monotonic=lambda: clock.now)):
                    cabinet.refresh(state, key, ttl, load)
                    clock.now = 108 + ttl - 1
                    cabinet.refresh(state, key, ttl, load)
                    self.assertEqual(calls, [100])
                    clock.now = 108 + ttl
                    cabinet.refresh(state, key, ttl, load)
                self.assertEqual(calls, [100, 108 + ttl])

    def test_background_refresh_after_mutation_waits_at_most_one_poll(self):
        clock = SimpleNamespace(now=0)
        polls = []
        action = {'id': '1', 'type': 'reply', 'request_id': 'r', 'text': 'Ответ'}
        state = {'cabinet_state': {'role': 'operator', 'results': [], 'clients': {}, 'data': None}}

        def load(_):
            polls.append(clock.now)
            return {'tickets': []}

        with (patch.object(cabinet.st, 'session_state', state), patch.object(cabinet, 'view'),
              patch.object(cabinet, 'time', SimpleNamespace(monotonic=lambda: clock.now)),
              patch.object(api_client, 'operator_tickets', side_effect=load),
              patch.object(api_client, 'operator_stats', return_value=[]) as stats,
              patch.object(api_client, 'reply') as reply):
            run = cabinet.workspace.__wrapped__
            run()
            clock.now = 1
            state['cabinet'] = [action]
            run()
            interval = cabinet.REFRESH_CHECK_INTERVAL
            for tick in range(interval, 1 + cabinet.TICKETS_TTL + interval, interval):
                clock.now = tick
                run()
        self.assertEqual(polls[:2], [0, 1])
        self.assertEqual(len(polls), 3)
        self.assertGreaterEqual(polls[-1], 1 + cabinet.TICKETS_TTL)
        self.assertLess(polls[-1], 1 + cabinet.TICKETS_TTL + interval)
        self.assertLess(polls[-1], 2 * cabinet.TICKETS_TTL)
        reply.assert_called_once()
        stats.assert_called_once()

    def test_stats_failure_does_not_mark_fresh_queue_as_offline(self):
        clock = SimpleNamespace(now=0)
        state = {'cabinet_state': {'role': 'operator', 'results': [], 'clients': {}, 'data': None}}
        data = {'tickets': []}
        with (patch.object(cabinet.st, 'session_state', state), patch.object(cabinet, 'view') as view,
              patch.object(cabinet, 'time', SimpleNamespace(monotonic=lambda: clock.now)),
              patch.object(api_client, 'operator_tickets', return_value=data),
              patch.object(api_client, 'operator_stats',
                           side_effect=[api_client.ApiError('HTTP 503'), [], api_client.ApiError('HTTP 503')])):
            run = cabinet.workspace.__wrapped__
            run()
            args = view.call_args.kwargs
            self.assertEqual((args['data'], args['error'], args['stats'], args['stats_error']),
                             (data, None, None, 'HTTP 503'))
            clock.now = 60
            run()
            args = view.call_args.kwargs
            self.assertEqual((args['stats'], args['stats_error']), ([], None))
            version = args['stats_version']
            clock.now = 120
            run()
            args = view.call_args.kwargs
            self.assertEqual((args['error'], args['stats'], args['stats_version'], args['stats_error']),
                             (None, [], version, 'HTTP 503'))

    def test_queue_and_reply_are_published_while_stats_are_pending(self):
        state = {'cabinet_state': {'role': 'operator', 'results': [], 'clients': {}, 'data': None}}
        action = {'id': '1', 'type': 'reply', 'request_id': 'r', 'text': 'Ответ'}
        pending = Future()
        self.submit_stats.side_effect = None
        self.submit_stats.return_value = pending
        initial = {'tickets': [{'request_id': 'r'}]}
        with (patch.object(cabinet.st, 'session_state', state), patch.object(cabinet, 'view') as view,
              patch.object(api_client, 'operator_tickets', side_effect=[initial, {'tickets': []}]),
              patch.object(api_client, 'reply') as reply):
            run = cabinet.workspace.__wrapped__
            run()
            self.assertEqual(view.call_args.kwargs['data'], initial)
            self.assertIsNone(view.call_args.kwargs['stats'])
            self.assertIsNone(view.call_args.kwargs['stats_error'])
            state['cabinet'] = {'actions': [action], 'versions': {}}
            run()
            self.assertFalse(pending.done())
            self.assertEqual(view.call_args.kwargs['data'], {'tickets': []})
            self.assertEqual(view.call_args.kwargs['results'], [{'id': '1', 'error': None}])
            self.submit_stats.assert_called_once_with(api_client.operator_stats, cabinet.API_URL)
            pending.set_result([])
            run()
            self.assertEqual(view.call_args.kwargs['stats'], [])
        reply.assert_called_once()

    def test_acknowledged_snapshots_are_not_serialized_again(self):
        state = {'cabinet_state': {'role': 'operator', 'results': [], 'clients': {}, 'data': None}}
        tickets = {'tickets': [{'request_id': 'r', 'text': 'Длинное обращение' * 200}]}
        stats = [{'created_at': '2026-12-26T00:00:00Z'}]
        with (patch.object(cabinet.st, 'session_state', state), patch.object(cabinet, 'view') as view,
              patch.object(api_client, 'operator_tickets', return_value=tickets),
              patch.object(api_client, 'operator_stats', return_value=stats),
              patch.object(api_client, 'reply') as reply):
            run = cabinet.workspace.__wrapped__
            run()
            first = view.call_args.kwargs
            self.assertEqual((first['data'], first['stats']), (tickets, stats))
            versions = {key: first[f'{key}_version'] for key in ('data', 'stats')}
            action = {'id': '1', 'type': 'reply', 'request_id': 'r', 'text': 'Ответ'}
            state['cabinet'] = {'actions': [action], 'versions': versions}
            run()
            lean = view.call_args.kwargs
            self.assertNotIn('data', lean)
            self.assertNotIn('stats', lean)
            self.assertEqual((lean['data_version'], lean['stats_version']), tuple(versions.values()))
            self.assertEqual(lean['results'], [{'id': '1', 'error': None}])
            state['cabinet'] = {'actions': [], 'versions': {'stats': versions['stats']}}
            run()
            self.assertEqual(view.call_args.kwargs['data'], tickets)
            self.assertNotIn('stats', view.call_args.kwargs)
        reply.assert_called_once()

    def test_submit_paths_preserve_request_contract(self):
        self.assertEqual(list(signature(api_client.submit).parameters), ['endpoint', 'payload'])
        accepted = {'request_id': str(uuid4()), 'thread_id': str(uuid4()), 'decision': 'l2', 'reasons': []}
        endpoint = cabinet.API_URL
        with (patch.object(api_client.requests, 'post') as post,
              patch.object(api_client.requests, 'get') as get):
            post.return_value.json.return_value = accepted
            self.assertEqual(api_client.submit_accepted(endpoint, {}), accepted)
            post.assert_called_once_with(endpoint, json={}, timeout=(3, 45))
            get.assert_not_called()
            api_client.submit(endpoint, {})
        self.assertEqual([(call.args[0], call.kwargs['timeout']) for call in get.call_args_list], [
            (f"{api_client.api_base(endpoint)}/v1/requests/{accepted['request_id']}/trace", (2, 8)),
            (f"{api_client.api_base(endpoint)}/v1/tickets/{accepted['request_id']}", (2, 8)),
        ])

    @unittest.skipUnless(shutil.which('node'), 'Node.js is required to exercise cabinet.js')
    def test_metrics_status_in_component(self):
        subprocess.run(['node', '--test', str(Path(__file__).with_name('test_cabinet_metrics.cjs'))], check=True)

    def test_demo_appeal_uses_chosen_settings(self):
        action = {'id': '1', 'type': 'demo', 'text': 'Вопрос', 'client_id': 'demo-private', 'channel': 'email',
                  'attachments': []}
        accepted = {'request_id': 'r', 'thread_id': 't', 'decision': 'auto', 'reasons': [], 'reply': 'Ответ',
                    'sources': [{'document_name': 'FAQ'}]}
        with patch.object(api_client, 'submit_accepted', return_value=accepted) as submit:
            demo = cabinet.perform(action, OPERATOR)['demo']
        payload = submit.call_args.args[1]
        self.assertEqual((payload['text'], payload['client_id'], payload['channel']),
                         ('Вопрос', 'demo-private', 'email'))
        self.assertEqual((demo['decision'], demo['documents']), ('auto', ['FAQ']))
        self.assertIn('Введите', cabinet.perform({**action, 'text': ' '}, OPERATOR)['error'])

    def test_evaluation_comes_from_saved_report(self):
        data = cabinet.evaluation()
        self.assertEqual(data['routes'], {'hitl': 1277, 'l2': 492, 'auto': 37})
        self.assertEqual(data['date'], '2026-12-23')
        self.assertEqual(len(data['f1']), 4)

    def test_actions_need_the_right_role(self):
        reply = {'id': '1', 'type': 'reply', 'request_id': 'r', 'text': 'Ответ'}
        with patch.object(api_client, 'reply') as send:
            for state in ({}, {'role': 'client'}):
                self.assertEqual(cabinet.perform(reply, state)['error'], 'Войдите ещё раз')
        send.assert_not_called()

    def test_guest_gets_no_data(self):
        with (patch.object(cabinet.st, 'session_state', {}), patch.object(cabinet, 'view') as view,
              patch.object(api_client, 'operator_tickets') as tickets,
              patch.object(api_client, 'operator_stats') as stats):
            cabinet.workspace.__wrapped__()
        tickets.assert_not_called()
        stats.assert_not_called()
        self.assertEqual((view.call_args.kwargs['role'], view.call_args.kwargs['data']), (None, None))

    def test_client_sees_and_writes_only_own_appeals(self):
        ticket = {'request_id': 'r', 'text': 'Вопрос', 'created_at': None, 'attachments': 0, 'reply': None,
                  'answered_at': None, 'status': 'open', 'draft': 'Черновик', 'client_id': cabinet.CLIENT_ID}
        data = cabinet.client_data({'tickets': [ticket, {**ticket, 'client_id': 'other'}], 'stats': []})
        self.assertEqual(len(data['tickets']), 1)
        self.assertNotIn('draft', data['tickets'][0])
        self.assertEqual(list(data), ['tickets'])
        action = {'id': '1', 'type': 'demo', 'text': 'Вопрос', 'client_id': 'other', 'channel': 'web_form',
                  'attachments': []}
        with patch.object(api_client, 'submit_accepted', side_effect=api_client.ApiError('Нет связи')) as submit:
            cabinet.perform(action, {'role': 'client'})
        self.assertEqual(submit.call_args.args[1]['client_id'], cabinet.CLIENT_ID)

    def test_login_session_and_logout(self):
        salt = '00' * 16
        with tempfile.TemporaryDirectory() as folder:
            accounts = Path(folder) / 'accounts.json'
            accounts.write_text(json.dumps({'operator': {'role': 'operator', 'salt': salt,
                                                         'hash': auth.hash_password('test', salt)}}))
            with patch.object(auth, 'ACCOUNTS', accounts):
                def enter(name, password):
                    return cabinet.perform({'id': '1', 'type': 'login', 'login': name, 'password': password}, state)
                state = {'results': []}
                for name, password in (('operator', 'нет'), ('nobody', 'test')):
                    self.assertEqual(enter(name, password)['error'], 'Неверный логин или пароль')
                    self.assertIsNone(state['role'])
                token = enter(' Operator ', 'test')['token']
        self.assertEqual(state['role'], 'operator')
        fresh = {}
        cabinet.perform({'id': '2', 'type': 'session', 'token': token}, fresh)
        self.assertEqual(fresh['role'], 'operator')
        pending = Future()
        state.update(data={'tickets': []}, stats_future=pending, results=[{'id': '2', 'error': None, 'demo': {}}])
        cabinet.perform({'id': '3', 'type': 'logout', 'token': token}, state)
        self.assertEqual((state['role'], state['data'], state['results']), (None, None, [{'id': '2', 'error': None}]))
        self.assertTrue(pending.cancelled())
        self.assertEqual(cabinet.perform({'id': '4', 'type': 'session', 'token': token}, {})['error'], 'Войдите ещё раз')

    def test_saved_accounts_have_only_hashes(self):
        accounts = json.loads(auth.ACCOUNTS.read_text(encoding='utf-8'))
        self.assertEqual({name: sorted(item) for name, item in accounts.items()},
                         {'operator': ['hash', 'role', 'salt'], 'client': ['hash', 'role', 'salt']})


if __name__ == '__main__':
    unittest.main()
