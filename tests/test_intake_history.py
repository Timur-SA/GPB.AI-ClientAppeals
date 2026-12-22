import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from pipeline.agent_intake.history import L2Message, SQLiteHistory
from pipeline.agent_intake.main import create_app
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.service import IntakeService
from pipeline.DataModels import HistoryMessage


def incoming_message(text: str, thread_id: UUID | None = None) -> IncomingMessage:
    return IncomingMessage(
        text=text,
        client_id="test-client",
        channel="web_chat",
        attachments_meta=[],
        timestamp="2026-12-03T11:00:00+03:00",
        thread_id=thread_id,
    )


def test_l2_data_survives_restart_and_only_card_masks_are_persisted(tmp_path: Path) -> None:
    path = tmp_path / "intake.sqlite3"
    message = incoming_message("Карта **** 0007. Почта demo@example.test. Код из SMS: 123 456.")
    with TestClient(create_app(path)) as client:
        response = client.post("/v1/messages", json=message.model_dump(mode="json"))

    payload = response.json()
    assert response.status_code == 201
    assert set(payload) == {"thread_id", "request_id", "decision", "reasons", "reply", "sources"}
    assert payload["decision"] == "escalated"

    reopened = SQLiteHistory(path)
    reopened.initialize()
    thread_id = UUID(payload["thread_id"])
    request_id = payload["request_id"]
    record = reopened.get_l2_message(message.client_id, thread_id, request_id)
    assert record is not None
    assert record.text_l2 == (
        "Карта **** 0007. Почта [email скрыт]. Код из SMS: [чувствительные данные скрыты]."
    )
    assert record.mask_map == {"[CARD_1]": "**** 0007"}
    assert record.decision == "escalated"
    assert record.reasons == ["sensitive_data"]
    assert reopened.get_l2_message("another-client", thread_id, request_id) is None
    assert reopened.get_l2_message(message.client_id, uuid4(), request_id) is None

    with closing(sqlite3.connect(path)) as connection:
        text_model, stored_map = connection.execute(
            "SELECT text_model, l2_mask_map FROM messages WHERE request_id = ?", (request_id,)
        ).fetchone()
    assert text_model == "Карта [CARD_1]. Почта [EMAIL_2]. Код из SMS: [SECURITY_CODE_3]."
    assert json.loads(stored_map) == record.mask_map


def test_followup_model_history_excludes_escalated_turns(tmp_path: Path) -> None:
    history = SQLiteHistory(tmp_path / "intake.sqlite3")
    history.initialize()
    service = IntakeService(history)
    first = service.accept(incoming_message("Где выписка?"))
    escalated = service.accept(incoming_message("Вы просто идиоты!", first.thread_id))
    last = service.accept(incoming_message("Где посмотреть перевод?", first.thread_id))

    assert escalated.decision == "escalated"
    assert [turn.request_id for turn in last.history] == [first.request_id]
    assert first.thread_id is not None
    stored = history.get_l2_message(escalated.client_id, first.thread_id, escalated.request_id)
    assert stored is not None
    assert stored.text_l2 == escalated.text_l2
    assert stored.reasons == ["toxic_content"]


def test_storage_filters_mask_map_even_if_changed_after_validation(tmp_path: Path) -> None:
    path = tmp_path / "intake.sqlite3"
    history = SQLiteHistory(path)
    history.initialize()
    message = incoming_message("Карта **** 0007.")
    l2_message = L2Message(
        text_l2=message.text,
        mask_map={"[CARD_1]": "**** 0007"},
        decision="ready_for_processing",
        reasons=["request_validated"],
    )
    l2_message.mask_map.update(
        {
            "[EMAIL_2]": "demo@example.test",
            "[CARD_3]": "4111 1111 1111 1111",
            "[CARD_OTHER_4]": "**** 9999",
        }
    )
    stored_message = HistoryMessage(
        request_id=str(uuid4()), timestamp=message.timestamp, text_model="Карта [CARD_1]."
    )

    history.append(message.client_id, None, stored_message, l2_message=l2_message)

    with closing(sqlite3.connect(path)) as connection:
        (raw_map,) = connection.execute("SELECT l2_mask_map FROM messages").fetchone()
    assert json.loads(raw_map) == {"[CARD_1]": "**** 0007"}


def test_failed_message_write_rolls_back_new_thread(tmp_path: Path) -> None:
    path = tmp_path / "intake.sqlite3"
    with TestClient(create_app(path), raise_server_exceptions=False) as client:
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute(
                """
                CREATE TRIGGER reject_message BEFORE INSERT ON messages
                BEGIN SELECT RAISE(ABORT, 'test write failure'); END
                """
            )

        response = client.post(
            "/v1/messages", json=incoming_message("Где выписка?").model_dump(mode="json")
        )

    assert response.status_code == 500
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM threads").fetchone() == (0,)
        assert connection.execute("SELECT COUNT(*) FROM messages").fetchone() == (0,)


def test_legacy_migration_preserves_rows_and_leaves_them_out_of_model_history(
    tmp_path: Path,
) -> None:
    path = tmp_path / "intake.sqlite3"
    thread_id = uuid4()
    request_id = str(uuid4())
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript(
            """
            CREATE TABLE threads (thread_id TEXT PRIMARY KEY, client_id TEXT NOT NULL);
            CREATE TABLE messages (
                sequence INTEGER PRIMARY KEY,
                thread_id TEXT NOT NULL REFERENCES threads (thread_id),
                request_id TEXT NOT NULL UNIQUE,
                timestamp TEXT NOT NULL,
                text_model TEXT NOT NULL
            );
            """
        )
        connection.execute("INSERT INTO threads VALUES (?, ?)", (str(thread_id), "test-client"))
        connection.execute(
            "INSERT INTO messages (thread_id, request_id, timestamp, text_model) VALUES (?, ?, ?, ?)",
            (str(thread_id), request_id, "2026-12-03T10:00:00+03:00", "Старый текст"),
        )

    history = SQLiteHistory(path)
    with ThreadPoolExecutor(max_workers=3) as executor:
        for migration in [executor.submit(history.initialize) for _ in range(3)]:
            migration.result()
    history.initialize()

    new = IntakeService(history).accept(incoming_message("Где выписка?", thread_id))
    assert new.thread_id == thread_id
    assert new.history == []
    assert history.get_l2_message(new.client_id, thread_id, request_id) is None
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute(
            "SELECT text_model, decision, text_l2 FROM messages WHERE request_id = ?", (request_id,)
        ).fetchone() == ("Старый текст", None, None)
