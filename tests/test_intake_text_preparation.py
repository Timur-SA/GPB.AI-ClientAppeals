from pathlib import Path

import pytest
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.service import IntakeService
from pipeline.agent_intake.tools import PREPARE_TEXT


@pytest.mark.parametrize("mask", ["**** 1234", "****0007", "**** **** **** 0007", "••••\u00a00007"])
def test_card_mask_is_preserved_for_l2(mask: str) -> None:
    text = f"Перевод с карты {mask} не дошёл."

    prepared = PREPARE_TEXT.invoke({"text": text})

    assert prepared.text_model == "Перевод с карты [CARD_1] не дошёл."
    assert prepared.text_l2 == text
    assert prepared.mask_map == {"[CARD_1]": mask}


def test_repeated_masks_reuse_tags_and_client_tags_are_reserved() -> None:
    text = "Тег [CARD_1]. С карт **** 1234 и **** 0007, ещё раз с **** 1234."

    prepared = PREPARE_TEXT.invoke({"text": text})

    assert prepared.text_model == "Тег [CARD_1]. С карт [CARD_2] и [CARD_3], ещё раз с [CARD_2]."
    assert prepared.text_l2 == text
    assert prepared.mask_map == {"[CARD_2]": "**** 1234", "[CARD_3]": "**** 0007"}


def test_numbers_and_markdown_emphasis_are_preserved() -> None:
    text = "Заявка 1234, сумма **6000**, пятизначный номер **** 12345."

    prepared = PREPARE_TEXT.invoke({"text": text})

    assert prepared.text_model == text
    assert prepared.text_l2 == text
    assert prepared.mask_map == {}


@pytest.mark.parametrize("phone", ["+7\u00a0(000)\u00a0000‑00‑00", "+7  (000) 000-00-00"])
def test_phone_formats_from_documents_are_redacted(phone: str) -> None:
    prepared = PREPARE_TEXT.invoke({"text": f"Мой телефон: {phone}."})

    assert prepared.text_model == "Мой телефон: [PHONE_1]."
    assert prepared.text_l2 == "Мой телефон: [телефон скрыт]."
    assert prepared.mask_map == {"[PHONE_1]": phone}


@pytest.mark.parametrize("address", ["имя@пример.рф", "demo@xn--e1afmkfd.xn--p1ai"])
def test_internationalized_email_is_redacted(address: str) -> None:
    prepared = PREPARE_TEXT.invoke({"text": f"Моя почта: {address}."})

    assert prepared.text_model == "Моя почта: [EMAIL_1]."
    assert prepared.text_l2 == "Моя почта: [email скрыт]."
    assert prepared.mask_map == {"[EMAIL_1]": address}


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("Номер карты: 1234567890123456", "1234567890123456"),
        ("Номер моей карты 4111 1111 1111 1111", "4111 1111 1111 1111"),
        ("Данные карты **** 4111 1111 1111 1111", "4111 1111 1111 1111"),
        ("Карта ４１１１ １１１１ １１１１ １１１１", "４１１１ １１１１ １１１１ １１１１"),
        ("Номер карты: 4111  1111 1111\u00a01111", "4111  1111 1111\u00a01111"),
        ("Перевод с карты 4111‑1111‑1111‑1111", "4111‑1111‑1111‑1111"),
        ("CVC: 012", "012"),
        ("Код из SMS: 012345", "012345"),
        ("Код из SMS: 123 456. Вопрос про карту.", "456"),
        ("Код подтверждения 12\u00a034\u00a056", "56"),
        ("Код из SMS: 123‑456", "456"),
        ("Пароль: fake-test-value", "fake-test-value"),
        ('Пароль: "тестовая фраза". Вопрос про карту.', "фраза"),
        ('Пароль: "тестовая фраза', "фраза"),
        ("Номер счёта: 00000000000000000001", "00000000000000000001"),
        ("Счёт: 00000000000000000001", "00000000000000000001"),
        ("Паспорт 00 00 № 000000", "00 00 № 000000"),
        ("Паспорт: серия 00 00, номер 000000", "000000"),
        ("Паспорт: серия 00\u00a000, номер 000000", "000000"),
    ],
)
def test_open_sensitive_values_are_redacted_and_omitted_from_map(text: str, secret: str) -> None:
    prepared = PREPARE_TEXT.invoke({"text": text})

    assert prepared.has_sensitive_data
    assert secret not in prepared.text_model
    assert secret not in prepared.text_l2
    assert prepared.mask_map == {}


def test_adjacent_security_code_and_card_number_are_both_hidden() -> None:
    prepared = PREPARE_TEXT.invoke({"text": "CVC: 012 4111 1111 1111 1111. Маска **** 0007."})

    assert prepared.text_model == "CVC: [SECURITY_CODE_1] [CARD_NUMBER_2]. Маска [CARD_3]."
    assert prepared.text_l2 == (
        "CVC: [чувствительные данные скрыты] [чувствительные данные скрыты]. Маска **** 0007."
    )
    assert prepared.mask_map == {"[CARD_3]": "**** 0007"}


def test_unquoted_passphrase_is_hidden_to_the_end_of_its_line() -> None:
    prepared = PREPARE_TEXT.invoke({"text": "Пароль: условная тестовая фраза\nГде выписка?"})

    assert prepared.text_model == "Пароль: [PASSWORD_1]\nГде выписка?"
    assert prepared.text_l2 == "Пароль: [чувствительные данные скрыты]\nГде выписка?"
    assert prepared.mask_map == {}


def test_service_keeps_the_two_versions_and_saves_the_tagged_text(tmp_path: Path) -> None:
    history = SQLiteHistory(tmp_path / "intake.sqlite3")
    history.initialize()
    service = IntakeService(history)
    original = IncomingMessage(
        text="Карта **** 0007. Почта demo@example.test, телефон +7 (000) 000-00-00.",
        channel="web_chat",
        client_id="test-client",
        attachments_meta=[],
        timestamp="2026-12-03T11:00:00+03:00",
    )

    state = service.accept(original)
    followup = service.accept(
        original.model_copy(update={"text": "Есть новости?", "thread_id": state.thread_id})
    )

    assert state.text_model == "Карта [CARD_1]. Почта [EMAIL_2], телефон [PHONE_3]."
    assert state.text_l2 == "Карта **** 0007. Почта [email скрыт], телефон [телефон скрыт]."
    assert state.mask_map == {
        "[CARD_1]": "**** 0007",
        "[EMAIL_2]": "demo@example.test",
        "[PHONE_3]": "+7 (000) 000-00-00",
    }
    assert followup.history[0].text_model == state.text_model
    assert followup.mask_map == {}


@pytest.mark.parametrize(
    "phone", ["89991234567", "８９９９１２３４５６７", "8(999)1234567", "8 999 123 45 67"]
)
def test_compact_and_mixed_phone_formats(phone: str) -> None:
    prepared = PREPARE_TEXT.invoke({"text": f"Мой телефон {phone}, где выписка?"})
    assert prepared.text_model == "Мой телефон [PHONE_1], где выписка?"
    assert prepared.text_l2 == "Мой телефон [телефон скрыт], где выписка?"


@pytest.mark.parametrize(
    ("text", "next_tag", "secret"),
    [
        ("Пароль: условная фраза телефон 89991234567", "[PHONE_2]", "89991234567"),
        ("Пароль: условная фраза +7 999 123-45-67", "[PHONE_2]", "+7 999 123-45-67"),
        ("Пароль: условная фраза карта 1234567890123456", "[CARD_NUMBER_2]", "1234567890123456"),
        ("Пароль: условная фраза 4111 1111 1111 1111", "[CARD_NUMBER_2]", "4111 1111 1111 1111"),
        ("Пароль: условная фраза 1234567890123456", "[CARD_NUMBER_2]", "1234567890123456"),
        ('Пароль: "условная фраза", телефон: 89991234567', "[PHONE_2]", "89991234567"),
    ],
)
def test_password_and_next_credential_are_masked_separately(
    text: str, next_tag: str, secret: str
) -> None:
    prepared = PREPARE_TEXT.invoke({"text": text})
    assert prepared.has_sensitive_data
    assert "[PASSWORD_1]" in prepared.text_model
    assert next_tag in prepared.text_model
    for value in ("условная фраза", secret):
        assert value not in prepared.text_model
        assert value not in prepared.text_l2


def test_compact_phone_does_not_match_part_of_identifier_or_ruble_amount() -> None:
    text = "Заявка 189991234567, сумма 89991234567 рублей."
    prepared = PREPARE_TEXT.invoke({"text": text})
    assert prepared.text_model == text


@pytest.mark.parametrize("label", ["телефон ", "Телефон:", "номер телефона: ", "phone number "])
def test_explicit_phone_label_overrides_currency_suffix(label):
    prepared = PREPARE_TEXT.invoke({"text": f"{label}89991234567 рублей"})
    assert prepared.text_model == f"{label}[PHONE_1] рублей"
    assert prepared.text_l2 == f"{label}[телефон скрыт] рублей"
    assert prepared.mask_map == {"[PHONE_1]": "89991234567"}
