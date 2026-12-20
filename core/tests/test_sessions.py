"""TDD & Ring-1 Containment tests for Study Session Persistence (Slice 13).

Binding contracts:
- docs/SCHEMAS.md Section 1 (Least-Privilege Database Access Law: mode=ro vs mode=rwc)
- docs/SCHEMAS.md Section 2 (study_sessions & study_messages DDL, CHECK, UNIQUE, FK)
- .agents/rules/security-and-eval.md Section 1 (Single-Subject Session Isolation)
- plans/milestone-2-local-rag.md Slice 13
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from scholardesk.db import connect_ro, connect_rw, init_db
from scholardesk.qa_engine import QAResult
from scholardesk.rag_schemas import (
    Citation,
    GroundedAnswer,
    QATrace,
    StudyMessageRecord,
    StudySessionRecord,
)
from scholardesk.retrieval import SubjectFilterRequiredError
from scholardesk.sessions import (
    SessionNotFoundError,
    StudySessionStore,
    SubjectMismatchError,
)


def _sample_citation(*, chunk_id: str = "abcd1234ef567890_p2_c0") -> Citation:
    return Citation(
        chunk_id=chunk_id,
        filename="CS201_Lecture04.pdf",
        rel_path="CS201/CS201_Lecture04.pdf",
        page_number=2,
        page_start=2,
        page_end=2,
        quote_span="Bellman-Ford relaxes all edges |V|-1 times in O(VE).",
    )


def _sample_grounded_answer(
    *,
    subject: str = "CS201",
    chunk_id: str = "abcd1234ef567890_p2_c0",
) -> GroundedAnswer:
    return GroundedAnswer(
        answer_markdown=(
            "Bellman-Ford runs in O(VE) time and detects negative cycles "
            "[CS201_Lecture04.pdf - Page 2]."
        ),
        citations=[_sample_citation(chunk_id=chunk_id)],
        confidence=0.93,
        refusal_reason=None,
        status="GROUNDED",
        subject=subject,
    )


def _sample_refused_answer(*, subject: str = "CS201") -> GroundedAnswer:
    return GroundedAnswer(
        answer_markdown=(
            f"Unable to provide a grounded answer for subject `{subject}` "
            "(insufficient_evidence: zero matching chunks retrieved)."
        ),
        citations=[],
        confidence=0.0,
        refusal_reason="insufficient_evidence: zero matching chunks retrieved",
        status="REFUSED",
        subject=subject,
    )


def test_create_list_and_get_session_via_ro(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    store = StudySessionStore(db_path)

    s1 = store.create_session(subject="CS201", title="Shortest Paths Review")
    s2 = store.create_session(subject="PHYS101", title="Kinematics Drill")
    s3 = store.create_session(subject="CS201", title="Dynamic Programming")

    assert isinstance(s1, StudySessionRecord)
    assert s1.subject == "CS201"
    assert s1.title == "Shortest Paths Review"

    fetched = store.get_session(s1.session_id)
    assert fetched is not None
    assert fetched == s1

    assert store.get_session("sess_does_not_exist") is None

    all_sessions = store.list_sessions()
    assert len(all_sessions) == 3
    assert {s.session_id for s in all_sessions} == {s1.session_id, s2.session_id, s3.session_id}

    cs201_sessions = store.list_sessions(subject="CS201")
    assert len(cs201_sessions) == 2
    assert all(s.subject == "CS201" for s in cs201_sessions)

    phys_sessions = store.list_sessions(subject="PHYS101")
    assert [s.session_id for s in phys_sessions] == [s2.session_id]


@pytest.mark.parametrize("bad_subject", ["", "   ", "\t\n"])
def test_create_and_list_session_reject_empty_subject(tmp_path: Path, bad_subject: str) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    store = StudySessionStore(db_path)

    with pytest.raises(SubjectFilterRequiredError) as create_exc:
        store.create_session(subject=bad_subject, title="Invalid Session")
    assert create_exc.value.code == "SUBJECT_FILTER_REQUIRED"

    with pytest.raises(SubjectFilterRequiredError) as list_exc:
        store.list_sessions(subject=bad_subject)
    assert list_exc.value.code == "SUBJECT_FILTER_REQUIRED"


def test_append_only_multi_turn_persistence_with_citations_and_refusal(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    store = StudySessionStore(db_path)

    session = store.create_session(subject="CS201", title="Graph Algorithms")
    chunk_ids = ["abcd1234ef567890_p2_c0", "abcd1234ef567890_p3_c1"]

    user_msg = store.append_user_message(session.session_id, "What is Bellman-Ford's complexity?")
    assert isinstance(user_msg, StudyMessageRecord)
    assert user_msg.turn_index == 0
    assert user_msg.role == "user"
    assert user_msg.citations == []
    assert user_msg.chunk_ids == []
    assert user_msg.gate_verdict == "NA"

    grounded = _sample_grounded_answer(subject="CS201")
    assistant_msg = store.append_assistant_answer(
        session.session_id,
        grounded,
        retrieved_chunk_ids=chunk_ids,
    )
    assert isinstance(assistant_msg, StudyMessageRecord)
    assert assistant_msg.turn_index == 1
    assert assistant_msg.role == "assistant"
    assert assistant_msg.gate_verdict == "GROUNDED"
    assert len(assistant_msg.citations) == 1
    assert assistant_msg.citations[0].chunk_id == "abcd1234ef567890_p2_c0"
    assert assistant_msg.chunk_ids == chunk_ids

    # Verify canonical sorted-key JSON serialization in SQLite
    ro_conn = connect_ro(db_path)
    try:
        row = ro_conn.execute(
            "SELECT citations_json, chunk_ids_json, gate_verdict FROM study_messages WHERE message_id = ?",
            (assistant_msg.message_id,),
        ).fetchone()
        assert row is not None
        raw_citations = row["citations_json"]
        parsed_citations = json.loads(raw_citations)
        assert raw_citations == json.dumps(parsed_citations, sort_keys=True)
        assert json.loads(row["chunk_ids_json"]) == chunk_ids
        assert row["gate_verdict"] == "GROUNDED"
    finally:
        ro_conn.close()

    # Turn 2 + 3 via atomic record_qa_turn with a REFUSED QAResult
    refused = _sample_refused_answer(subject="CS201")
    qa_result = QAResult(
        answer=refused,
        trace=QATrace(
            events=["hybrid_search", "grounding_gate"],
            subject="CS201",
            retrieved_chunk_ids=[],
            top_rrf_score=0.0,
            cycles_used=0,
            gate_verdict="REFUSED",
        ),
    )
    u2, a2 = store.record_qa_turn(
        session.session_id,
        question="What is the quantum harmonic oscillator energy?",
        qa_result=qa_result,
    )
    assert u2.turn_index == 2
    assert u2.role == "user"
    assert a2.turn_index == 3
    assert a2.role == "assistant"
    assert a2.gate_verdict == "REFUSED"
    assert a2.citations == []
    assert a2.chunk_ids == []

    # Retrieve all messages in chronological order
    messages = store.get_messages(session.session_id)
    assert [m.turn_index for m in messages] == [0, 1, 2, 3]
    assert [m.role for m in messages] == ["user", "assistant", "user", "assistant"]
    assert [m.gate_verdict for m in messages] == ["NA", "GROUNDED", "NA", "REFUSED"]

    history = store.get_history_for_prompt(session.session_id)
    assert len(history) == 4
    assert history[0] == ("user", "What is Bellman-Ford's complexity?")
    assert history[1][0] == "assistant"


def test_cross_subject_contamination_rejected_atomically(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    store = StudySessionStore(db_path)

    cs_session = store.create_session(subject="CS201", title="Algorithms Only")
    phys_answer = _sample_grounded_answer(subject="PHYS101")

    with pytest.raises(SubjectMismatchError) as exc_info:
        store.append_assistant_answer(
            cs_session.session_id,
            phys_answer,
            retrieved_chunk_ids=["abcd1234ef567890_p2_c0"],
        )
    assert exc_info.value.code == "SUBJECT_MISMATCH"
    assert isinstance(exc_info.value, ValueError)

    # Atomic record_qa_turn must also reject cross-subject without writing the user message
    with pytest.raises(SubjectMismatchError) as turn_exc:
        store.record_qa_turn(
            cs_session.session_id,
            question="Explain Newton's second law",
            answer=phys_answer,
            retrieved_chunk_ids=["abcd1234ef567890_p2_c0"],
        )
    assert turn_exc.value.code == "SUBJECT_MISMATCH"
    assert store.get_messages(cs_session.session_id) == []


def test_unknown_session_id_and_foreign_key_rejected(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    store = StudySessionStore(db_path)
    grounded = _sample_grounded_answer(subject="CS201")

    with pytest.raises(SessionNotFoundError):
        store.append_user_message("sess_missing", "Hello?")

    with pytest.raises(SessionNotFoundError):
        store.append_assistant_answer("sess_missing", grounded)

    with pytest.raises(SessionNotFoundError):
        store.record_qa_turn("sess_missing", question="Hello?", answer=grounded)

    with pytest.raises(SessionNotFoundError):
        store.get_messages("sess_missing")

    # Ring-1 DB-level foreign key containment check
    rw_conn = connect_rw(db_path)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            rw_conn.execute(
                """
                INSERT INTO study_messages (
                    message_id, session_id, turn_index, role, content, gate_verdict
                ) VALUES ('msg_orphan', 'sess_nonexistent', 0, 'user', 'orphan', 'NA')
                """
            )
            rw_conn.commit()
    finally:
        rw_conn.close()


def test_ring1_read_paths_strictly_use_connect_ro(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    store = StudySessionStore(db_path)
    session = store.create_session(subject="CS201", title="Read Isolation Check")
    store.append_user_message(session.session_id, "Check read-only isolation")

    # Prove read paths NEVER call connect_rw
    def _forbid_rw(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Read path attempted to open a read-write SQLite connection!")

    monkeypatch.setattr("scholardesk.sessions.connect_rw", _forbid_rw)

    assert len(store.list_sessions()) == 1
    assert store.get_session(session.session_id) is not None
    assert len(store.get_messages(session.session_id)) == 1
    assert len(store.get_history_for_prompt(session.session_id)) == 1

    # Ring-1 negative DB test: connect_ro rejects all writes at SQLite driver level
    ro_conn = connect_ro(db_path)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro_conn.execute(
                "INSERT INTO study_sessions (session_id, subject, title) VALUES ('s_ro', 'CS201', 'hack')"
            )
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro_conn.execute(
                """
                INSERT INTO study_messages (
                    message_id, session_id, turn_index, role, content, gate_verdict
                ) VALUES ('m_ro', ?, 99, 'user', 'hack', 'NA')
                """,
                (session.session_id,),
            )
    finally:
        ro_conn.close()


def test_ring1_sqlite_check_and_unique_constraints(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    store = StudySessionStore(db_path)
    session = store.create_session(subject="CS201", title="Constraint Checks")
    store.append_user_message(session.session_id, "Turn 0")

    rw_conn = connect_rw(db_path)
    try:
        # Invalid role rejected by CHECK constraint
        with pytest.raises(sqlite3.IntegrityError):
            rw_conn.execute(
                """
                INSERT INTO study_messages (
                    message_id, session_id, turn_index, role, content, gate_verdict
                ) VALUES ('m_bad_role', ?, 1, 'system_override', 'bad', 'NA')
                """,
                (session.session_id,),
            )

        # Invalid gate_verdict rejected by CHECK constraint
        with pytest.raises(sqlite3.IntegrityError):
            rw_conn.execute(
                """
                INSERT INTO study_messages (
                    message_id, session_id, turn_index, role, content, gate_verdict
                ) VALUES ('m_bad_verdict', ?, 1, 'assistant', 'bad', 'BYPASSED')
                """,
                (session.session_id,),
            )

        # Duplicate (session_id, turn_index) rejected by UNIQUE constraint
        with pytest.raises(sqlite3.IntegrityError):
            rw_conn.execute(
                """
                INSERT INTO study_messages (
                    message_id, session_id, turn_index, role, content, gate_verdict
                ) VALUES ('m_dup_turn', ?, 0, 'user', 'overwrite attempt', 'NA')
                """,
                (session.session_id,),
            )
    finally:
        rw_conn.close()


def test_delete_session_cascades_messages_and_preserves_other_sessions(tmp_path: Path) -> None:
    db_path = init_db(tmp_path / "scholardesk.db")
    store = StudySessionStore(db_path)

    s1 = store.create_session(subject="CS201", title="To Be Deleted")
    s2 = store.create_session(subject="CS201", title="Kept Session")
    store.append_user_message(s1.session_id, "Question 1")
    store.append_assistant_answer(s1.session_id, _sample_grounded_answer(subject="CS201"))
    store.append_user_message(s2.session_id, "Question 2")

    assert store.delete_session(s1.session_id) is True
    assert store.delete_session(s1.session_id) is False
    assert store.delete_session("sess_unknown") is False
    assert store.get_session(s1.session_id) is None

    ro_conn = connect_ro(db_path)
    try:
        remaining_s1_msgs = int(
            ro_conn.execute(
                "SELECT COUNT(*) FROM study_messages WHERE session_id = ?",
                (s1.session_id,),
            ).fetchone()[0]
        )
        assert remaining_s1_msgs == 0
    finally:
        ro_conn.close()

    assert store.get_session(s2.session_id) is not None
    assert len(store.get_messages(s2.session_id)) == 1
