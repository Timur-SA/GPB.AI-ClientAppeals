"""Вход, кабинеты оператора и клиента: действия страницы и данные для неё."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

FRONTEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND))
import api_client  # noqa: E402
import auth  # noqa: E402
import cabinet  # noqa: E402


OPERATOR = {'role': 'operator'}


class CabinetTests(unittest.TestCase):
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
              patch.object(api_client, 'operator_data', return_value={}),
              patch.object(api_client, 'reply') as reply):
            cabinet.workspace.__wrapped__()
            cabinet.workspace.__wrapped__()
        reply.assert_called_once()

    def test_demo_appeal_uses_chosen_settings(self):
        action = {'id': '1', 'type': 'demo', 'text': 'Вопрос', 'client_id': 'demo-private', 'channel': 'email',
                  'attachments': []}
        accepted = {'request_id': 'r', 'thread_id': 't', 'decision': 'auto', 'reasons': [], 'reply': 'Ответ',
                    'sources': [{'document_name': 'FAQ'}]}
        with patch.object(api_client, 'submit', return_value=accepted) as submit:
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
              patch.object(api_client, 'operator_data') as load):
            cabinet.workspace.__wrapped__()
        load.assert_not_called()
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
        with patch.object(api_client, 'submit', side_effect=api_client.ApiError('Нет связи')) as submit:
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
        state.update(data={'tickets': []}, results=[{'id': '2', 'error': None, 'demo': {}}])
        cabinet.perform({'id': '3', 'type': 'logout', 'token': token}, state)
        self.assertEqual((state['role'], state['data'], state['results']), (None, None, [{'id': '2', 'error': None}]))
        self.assertEqual(cabinet.perform({'id': '4', 'type': 'session', 'token': token}, {})['error'], 'Войдите ещё раз')

    def test_saved_accounts_have_only_hashes(self):
        accounts = json.loads(auth.ACCOUNTS.read_text(encoding='utf-8'))
        self.assertEqual({name: sorted(item) for name, item in accounts.items()},
                         {'operator': ['hash', 'role', 'salt'], 'client': ['hash', 'role', 'salt']})


if __name__ == '__main__':
    unittest.main()
