"""Regression checks for the expert workspace. HTTP is mocked here."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import requests
from streamlit.testing.v1 import AppTest

FRONTEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FRONTEND))
import api_client
import app as workspace

ENDPOINT = 'http://127.0.0.1:8502/v1/messages'
FIXTURES = json.loads((FRONTEND / 'tests/fixtures/api_responses.json').read_text(encoding='utf-8'))['cases']
UI_SCENARIOS = json.loads((FRONTEND / 'tests/fixtures/ui_scenarios.json').read_text(encoding='utf-8'))['cases']


def recorded(route='l2'):
    return json.loads(json.dumps(FIXTURES[route]))


def scenario(route):
    return json.loads(json.dumps(UI_SCENARIOS[route]))


def button(at, label):
    return next(b for b in at.button if b.label == label)


class ApiContractTests(unittest.TestCase):
    def test_exact_intake_payload_and_continuation(self):
        thread = str(uuid4())
        attachment = {'filename': 'test.pdf', 'mime_type': 'application/pdf', 'size_bytes': 120, 'has_extracted_text': False}
        p = api_client.make_payload(' Вопрос ', ' demo-client ', 'app_chat', [attachment], thread)
        self.assertEqual(set(p), {'text', 'client_id', 'channel', 'timestamp', 'attachments_meta', 'thread_id', 'request_id'})
        self.assertEqual(p['thread_id'], thread)
        self.assertEqual(p['text'], 'Вопрос')
        self.assertEqual(p['attachments_meta'], [attachment])
        with self.assertRaises(ValueError):
            api_client.make_payload('Вопрос', 'demo-client', 'app_chat', [], 'invalid')
        with self.assertRaises(ValueError):
            api_client.make_payload(' ', 'demo-client', 'app_chat', [])

    def test_failed_reads_never_repeat_post(self):
        accepted = recorded()['result']
        accepted = {k: accepted[k] for k in ('request_id', 'thread_id', 'decision', 'reasons')}
        response = Mock()
        response.json.return_value = accepted
        with patch('api_client.requests.post', return_value=response) as post, patch('api_client.requests.get', side_effect=requests.Timeout):
            result = api_client.submit(ENDPOINT, {})
        post.assert_called_once()
        self.assertEqual(result['decision'], 'l2')
        self.assertEqual(len(result['read_notes']), 2)
        self.assertNotIn('ticket', result)

    def test_ticket_excerpts_stay_private_when_trace_is_unavailable(self):
        accepted = recorded()['result']
        ticket = Mock()
        ticket.json.return_value = {
            "request_id": accepted["request_id"], "ticket_id": str(uuid4()),
            "summary": "Непроверенный тариф", "draft": "100 000 в месяц", "draft_reply":"PDF",
        }
        with patch("api_client.requests.get", side_effect=[requests.Timeout, ticket]):
            result = api_client.enrich(ENDPOINT, accepted)
        self.assertEqual(len(result["read_notes"]), 1)
        self.assertFalse({"summary","draft","draft_reply"}.intersection(result["ticket"]))
        self.assertFalse(workspace.documents_for(result))

    def test_mismatched_ticket_is_not_displayed(self):
        accepted = recorded()['result']
        response = Mock()
        response.json.return_value = {'request_id': str(uuid4()), 'ticket_id': str(uuid4())}
        accepted = {k: accepted[k] for k in ('request_id', 'thread_id', 'decision', 'reasons')}
        with patch('api_client.requests.get', return_value=response):
            result = api_client.enrich(ENDPOINT, accepted)
        self.assertNotIn('ticket', result)
        self.assertNotIn('source', result)
        self.assertEqual(len(result['read_notes']), 2)

    def test_timeout_marks_unknown_outcome_without_retry(self):
        with patch('api_client.requests.post', side_effect=requests.Timeout) as post:
            with self.assertRaises(api_client.ApiError) as error:
                api_client.submit(ENDPOINT, {})
        self.assertTrue(error.exception.uncertain)
        post.assert_called_once()


class DocumentExtractionTests(unittest.TestCase):
    def test_titleless_document_is_visible_and_distinct_citations_are_preserved(self):
        first = {'version': 'v2', 'section': '4.2', 'url': 'https://example.test/a', 'quote': 'Первая цитата'}
        second = {'version': 'v2', 'section': '4.2', 'url': 'https://example.test/b', 'quote': 'Вторая цитата'}
        result = {'documents': [first, first.copy(), second]}

        documents = workspace.documents_for(result)

        self.assertEqual(len(documents), 2)
        self.assertEqual({doc['quote'] for doc in documents}, {'Первая цитата', 'Вторая цитата'})
        self.assertEqual(documents[0]['url'], 'https://example.test/a')

    def test_document_metadata_nested_in_trace_is_found_without_a_title(self):
        result = {'trace': [{'details': {'knowledge': {'sources': [
            {'document_version': 'v5', 'effective_date': '2026-12-01', 'section_id': '8.1'}
        ]}}}]}

        documents = workspace.documents_for(result)

        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0]['document_version'], 'v5')
        self.assertEqual(documents[0]['section_id'], '8.1')


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        p = patch('api_client.health', return_value=True)
        p.start()
        self.addCleanup(p.stop)

    def app(self):
        at = AppTest.from_file(str(FRONTEND / 'app.py')).run(timeout=15)
        self.assertFalse(at.exception)
        return at

    def submit(self, at, route='l2'):
        at.text_area(key='message_text').set_value(FIXTURES[route]['text']).run()
        with patch('api_client.submit', return_value=recorded(route)['result']) as submit:
            at.button(key='send_message').click().run()
        self.assertFalse(at.exception)
        submit.assert_called_once()
        return at.session_state.saved_result

    def test_history_view_preserves_draft_and_context(self):
        at = self.app()
        saved = self.submit(at)
        at.text_area(key='message_text').set_value('Неотправленный черновик').run()
        at.text_input(key='client_id').set_value('another-client').run()
        at.selectbox(key='channel').select('email').run()
        with patch('api_client.submit') as submit:
            at.button(key='view_' + saved['result']['request_id']).click().run()
            self.assertEqual(at.session_state.view, 'history')
            button(at, 'К черновику').click().run()
        submit.assert_not_called()
        self.assertEqual(at.text_area(key='message_text').value, 'Неотправленный черновик')
        self.assertEqual(at.text_input(key='client_id').value, 'another-client')
        self.assertEqual(at.selectbox(key='channel').value, 'email')
        self.assertFalse(at.exception)

    def test_demo_continuation_keeps_the_current_unsaved_draft(self):
        at = self.app()
        case = scenario('auto')
        saved = {'text': case['text'], 'client_id': case['client_id'], 'channel': case['channel'],
                 'sent_at': '2026-12-16T08:00:00+00:00', 'elapsed': None, 'attachments': [],
                 'result': case['result'], 'origin': 'demo', 'demo_case': 'auto', 'demo_continuation': False}
        at.session_state.history = [saved]
        at.session_state.saved_result = saved
        at.session_state.message_text = 'Мой несохранённый черновик'
        at.session_state.client_id = 'client-with-draft'
        at.session_state.channel = 'email'
        at.session_state.thread_id = 'thread-with-draft'
        at.session_state.view = 'history'
        at.session_state.history_selection = str(case['result']['request_id'])
        at.session_state.show_result = True
        at.run()

        at.button(key='history_continue_demo').click().run()

        self.assertEqual(at.text_area(key='message_text').value, 'Мой несохранённый черновик')
        self.assertEqual(at.text_input(key='client_id').value, 'client-with-draft')
        self.assertEqual(at.selectbox(key='channel').value, 'email')
        self.assertEqual(at.text_input(key='thread_id').value, 'thread-with-draft')
        self.assertEqual(at.session_state.saved_draft, None)
        self.assertEqual(at.session_state.view, 'history')
        self.assertFalse(at.exception)

    def test_live_presets_submit_through_api_and_preserve_the_editor(self):
        at = self.app()
        at.text_area(key='message_text').set_value('Мой черновик').run()
        at.text_input(key='client_id').set_value('another-client').run()

        for route, (_, text) in workspace.LIVE_CASES.items():
            with self.subTest(route=route):
                result = recorded(route)['result']
                with patch('api_client.submit', return_value=result) as submit:
                    at.button(key=f'live_{route}').click().run()
                endpoint, payload = submit.call_args.args
                submit.assert_called_once()
                self.assertEqual(endpoint, workspace.API_URL)
                self.assertEqual(payload['text'], text)
                self.assertEqual(payload['client_id'], 'demo-standard')
                self.assertNotIn('thread_id', payload)
                self.assertEqual(at.session_state.saved_result['result'], result)
                self.assertEqual(at.session_state.saved_result['origin'], 'live_demo')
                self.assertEqual(at.text_area(key='message_text').value, 'Мой черновик')
                self.assertEqual(at.text_input(key='client_id').value, 'another-client')
                self.assertFalse(at.exception)

    def test_live_preset_retry_reuses_original_request(self):
        at = self.app()
        at.text_area(key='message_text').set_value('Мой черновик').run()
        timeout = api_client.ApiError('Таймаут', uncertain=True)
        with patch('api_client.submit', side_effect=timeout) as failed_compose:
            at.button(key='send_message').click().run()
        with patch('api_client.submit', side_effect=timeout) as failed:
            at.button(key='live_auto').click().run()
        with patch('api_client.submit', return_value=recorded('auto')['result']) as retried:
            at.button(key='live_auto').click().run()
        failed.assert_called_once()
        retried.assert_called_once_with(*failed.call_args.args)
        self.assertEqual(at.session_state.failed_live_demos, {})

        at.button(key='live_return_to_draft').click().run()
        with patch('api_client.submit', return_value=recorded('l2')['result']) as retried_compose:
            at.button(key='send_message').click().run()
        retried_compose.assert_called_once_with(*failed_compose.call_args.args)

    def test_explicit_continue_backs_up_draft_and_restores_it(self):
        at = self.app()
        saved = self.submit(at)
        at.text_area(key='message_text').set_value('Сохранить этот текст').run()
        button(at, 'Продолжить диалог').click().run()
        self.assertEqual(at.text_area(key='message_text').value, '')
        self.assertEqual(at.text_input(key='thread_id').value, saved['result']['thread_id'])
        self.assertEqual(at.session_state.saved_draft['message_text'], 'Сохранить этот текст')
        self.assertTrue(at.button(key='send_message').disabled)
        at.button(key='restore_draft').click().run()
        self.assertEqual(at.text_area(key='message_text').value, 'Сохранить этот текст')
        self.assertEqual(at.text_input(key='thread_id').value, '')
        self.assertFalse(at.exception)

    def test_template_fills_without_post_and_can_restore_draft(self):
        at = self.app()
        self.assertTrue(at.button(key='send_message').disabled)
        at.text_area(key='message_text').set_value('Первоначальный текст').run()
        with patch('api_client.submit') as submit:
            at.get('button_group')[0].set_value('auto').run()
        submit.assert_not_called()
        self.assertEqual(at.text_area(key='message_text').value, FIXTURES['auto']['text'])
        self.assertEqual(at.session_state.saved_draft['message_text'], 'Первоначальный текст')

    def test_error_preserves_input_and_does_not_retry_on_rerun(self):
        at = self.app()
        at.text_area(key='message_text').set_value('Вопрос клиента').run()
        with patch('api_client.submit', side_effect=api_client.ApiError('Нет связи', uncertain=True)) as submit:
            at.button(key='send_message').click().run()
            at.run()
        submit.assert_called_once()
        self.assertEqual(at.text_area(key='message_text').value, 'Вопрос клиента')
        self.assertTrue(at.error)
        self.assertIsNone(at.session_state.pending_submission)
        self.assertFalse(at.exception)

    def test_error_after_previous_success_cannot_continue_stale_dialogue(self):
        at = self.app()
        previous = self.submit(at)
        self.assertIn('main_continue', [b.key for b in at.button])
        self.assertNotIn('edit_message', [b.key for b in at.button])
        at.text_area(key='message_text').set_value('Текущий вопрос клиента').run()
        with patch('api_client.submit', side_effect=api_client.ApiError('Ошибка отправки', uncertain=False)):
            at.button(key='send_message').click().run()
        self.assertEqual(at.session_state.saved_result, previous)
        self.assertNotIn('main_continue', [b.key for b in at.button])
        self.assertEqual(at.button(key='edit_message').label, 'Вернуться к обращению')
        self.assertEqual(len(at.json), 0)
        with patch('api_client.submit') as post:
            at.button(key='edit_message').click().run()
        post.assert_not_called()
        self.assertEqual(at.text_area(key='message_text').value, 'Текущий вопрос клиента')
        self.assertEqual(len(at.session_state.history), 1)
        self.assertFalse(at.session_state.show_result)
        self.assertFalse(at.exception)

    def test_all_three_actual_routes_and_unknown_route(self):
        for route in ['auto', 'l2', 'escalated']:
            with self.subTest(route=route):
                at = self.app()
                self.submit(at, route)
                self.assertEqual(at.session_state.saved_result['result']['decision'], route)
                self.assertEqual(len(at.session_state.history), 1)
                self.assertFalse(at.exception)
        at = self.app()
        result = recorded()['result']
        result['decision'] = 'future_branch'
        at.text_area(key='message_text').set_value('Запрос').run()
        with patch('api_client.submit', return_value=result):
            at.button(key='send_message').click().run()
        markup = '\n'.join(m.value for m in at.markdown if '<style>' not in m.value)
        self.assertIn('future_branch', markup)
        self.assertNotIn('route-map', markup)
        self.assertFalse(at.exception)

    def test_specialist_details_and_escalation_reason_are_displayed(self):
        at = self.app()
        result = recorded('l2')['result']
        result['ticket'].update(summary='Перевод списан, но не зачислен', priority='high',
                                entities={'amount': 1500, 'currency': 'RUB', 'dates': [],
                                          'products': ['payments_transfers']}, draft='Проверяем операцию.')
        at.text_area(key='message_text').set_value('Перевод не пришёл').run()
        with patch('api_client.submit', return_value=result):
            at.button(key='send_message').click().run()
        markup = '\n'.join(m.value for m in at.markdown)
        texts = '\n'.join(t.value for t in at.text)
        self.assertIn('Переводы', markup)
        self.assertIn('Высокий', markup)
        self.assertIn('1500', markup)
        self.assertIn('<dt>Продукты</dt><dd>Переводы и платежи</dd>', markup)
        self.assertNotIn('<dt>Даты</dt>', markup)
        self.assertIn('Проверяем операцию.', texts)
        result = recorded('escalated')['result']
        result['ticket']['escalation_reason'] = 'fraud_or_security'
        with patch('api_client.submit', return_value=result):
            at.button(key='send_message').click().run()
        markup = '\n'.join(m.value for m in at.markdown)
        self.assertIn('Причина передачи', markup)
        self.assertIn('Риск мошенничества', markup)
        self.assertFalse(at.exception)

    def test_actual_answer_document_and_session_feedback(self):
        at = self.app()
        result = recorded('auto')['result']
        result['response'] = 'Тестовый ответ API для проверки отображения.'
        result['documents'] = [{'title': 'Тестовый документ', 'version': '2.1', 'date': '2026-12-01', 'section': '4.2', 'quote': 'Тестовая цитата'}]
        at.text_area(key='message_text').set_value('Вопрос').run()
        with patch('api_client.submit', return_value=result):
            at.button(key='send_message').click().run()
        markup = '\n'.join(m.value for m in at.markdown)
        self.assertIn('Тестовый ответ API', markup)
        self.assertIn('2.1', markup)
        self.assertIn('2026-12-01', markup)
        self.assertIn('4.2', markup)
        self.assertTrue(any(x.value == 'Тестовая цитата' for x in at.text))
        with patch('api_client.submit') as post, patch('api_client.save_feedback') as feedback:
            at.button(key='main_good').click().run()
        feedback.assert_called_once_with(workspace.API_URL, result['request_id'], 'demo-client', 5)
        post.assert_not_called()
        self.assertEqual(at.session_state.feedback[result['request_id']], 'helpful')
        self.assertFalse(at.exception)

    def test_titleless_document_metadata_and_link_are_rendered(self):
        at = self.app()
        result = recorded('auto')['result']
        result['documents'] = [{'version': 'v7', 'date': '2026-12-01', 'section': '8.1',
                                'quote': 'Условия тарифа', 'url': 'https://example.test/tariff'}]
        at.text_area(key='message_text').set_value('Где посмотреть тариф?').run()
        with patch('api_client.submit', return_value=result):
            at.button(key='send_message').click().run()

        markup = '\n'.join(item.value for item in at.markdown)
        self.assertIn('Раздел 8.1', [item.label for item in at.expander])
        self.assertIn('v7', markup)
        self.assertIn('2026-12-01', markup)
        self.assertIn('8.1', markup)
        self.assertIn('Условия тарифа', [item.value for item in at.text])
        self.assertTrue(any(item.label == 'Открыть документ' for item in at.get('link_button')))
        self.assertFalse(at.exception)

    def test_auto_without_reply_never_invents_one_or_a_document(self):
        at = self.app()
        self.submit(at, 'auto')
        markup = '\n'.join(m.value for m in at.markdown if '<style>' not in m.value)
        self.assertIn('Текст ответа не получен', markup)
        self.assertNotIn('Скопировать ответ', markup)
        self.assertNotIn('Открыть документ', markup)
        self.assertFalse(at.exception)

    def test_result_sections_preserve_multiline_and_escape_content(self):
        at = self.app()
        result = recorded('auto')['result']
        result['response'] = 'Первая строка\n\nВторая <строка>'
        at.text_area(key='message_text').set_value('Перевод <списан>\n\nВторая строка').run()
        with patch('api_client.submit', return_value=result):
            at.button(key='send_message').click().run()
        markup = '\n'.join(m.value for m in at.markdown if '<style>' not in m.value)
        self.assertIn('class="result-request"', markup)
        self.assertIn('data-text="Перевод &lt;списан&gt;&#10;&#10;Вторая строка"', markup)
        self.assertIn('data-copy-text="Первая строка&#10;&#10;Вторая &lt;строка&gt;"', markup)
        self.assertIn('Перевод &lt;списан&gt;<br><br>Вторая строка', markup)
        self.assertIn('Первая строка<br><br>Вторая &lt;строка&gt;', markup)
        self.assertIn('class="decision-grid"', markup)
        self.assertIn('<dt>Источник решения</dt>', markup)
        self.assertIn('<dt>Банковский документ</dt><dd>Не указан агентом</dd>', markup)
        self.assertNotIn('class="request-reference"', markup)
        self.assertFalse(at.exception)

    def test_intake_only_api_is_shown_as_accepted_not_final_decision(self):
        at = self.app()
        original = recorded('auto')['result']
        accepted = {k: original[k] for k in ('request_id', 'thread_id', 'reasons')}
        accepted['decision'] = 'ready_for_processing'
        accepted['read_notes'] = ['trace unavailable', 'ticket unavailable']
        at.text_area(key='message_text').set_value('Вопрос клиента').run()
        with patch('api_client.submit', return_value=accepted):
            at.button(key='send_message').click().run()
        markup = '\n'.join(m.value for m in at.markdown if '<style>' not in m.value)
        self.assertIn('Обращение принято', markup)
        self.assertNotIn('Карточка для специалиста', markup)
        self.assertTrue(any('Итоговое решение пока недоступно' in x.value for x in at.info))
        self.assertFalse(at.exception)


if __name__ == '__main__':
    unittest.main()
