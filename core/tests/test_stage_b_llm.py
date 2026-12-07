"""TDD test suite for Slice 9: Stage-B Local llama-server Triage, GBNF & Idle Unload.

Covers:
- Ring-1 loopback-only URL containment (127.0.0.1 / localhost / ::1 only)
- Hardware-budget llama-server flags (-fa, -ctk q8_0, -ctv q8_0)
- Idle Unload Watchdog automatic subprocess termination
- Static KV-cache-safe system prompt and TriageProposal GBNF grammar
- Bounded agent loop (max 3 cycles) and fail-closed needs_manual_review fallback
"""

from __future__ import annotations

import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from scholardesk.llm_runtime import (
    LlamaServerClient,
    LlamaServerConfig,
    LlamaServerManager,
    LoopbackOnlyError,
    validate_loopback_url,
)
from scholardesk.schemas import TriageProposal
from scholardesk.triage_stage_b import (
    MAX_STAGE_B_CYCLES,
    STAGE_B_SYSTEM_PROMPT,
    TRIAGE_PROPOSAL_GBNF,
    StageBTriager,
)
from scholardesk.vault import compute_sha256


class FakePopen:
    """Minimal in-memory subprocess double for testing LlamaServerManager lifecycle."""

    def __init__(self, cmd: list[str], **_kwargs: Any) -> None:
        self.cmd = list(cmd)
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


class FakeHTTPResponse:
    """Minimal context-manager HTTP response double for urllib.request.urlopen."""

    def __init__(self, body: dict[str, Any], status: int = 200) -> None:
        self._raw = json.dumps(body).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


def _chat_completion_body(content: str) -> dict[str, Any]:
    return {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
            }
        ]
    }


def _create_vault_file(vault_root: Path, rel_path: str, content: str) -> tuple[Path, str]:
    file_path = vault_root / rel_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return file_path, compute_sha256(file_path)


# ---------------------------------------------------------------------------
# 1. Ring-1 Containment: Loopback-Only Enforcement & Hardware Flags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "valid_url,expected",
    [
        ("http://127.0.0.1:8080", "http://127.0.0.1:8080"),
        ("http://127.0.0.1:8080/", "http://127.0.0.1:8080"),
        ("http://localhost:11434", "http://localhost:11434"),
        ("http://[::1]:8080", "http://[::1]:8080"),
    ],
)
def test_validate_loopback_url_accepts_local_endpoints(valid_url: str, expected: str) -> None:
    assert validate_loopback_url(valid_url) == expected


@pytest.mark.parametrize(
    "forbidden_url",
    [
        "https://api.openai.com/v1",
        "https://api.anthropic.com",
        "http://0.0.0.0:8080",
        "http://192.168.1.10:8080",
        "http://10.0.0.1:8080",
        "http://8.8.8.8:8080",
        "http://127.0.0.1.evil.com:8080",
        "ftp://127.0.0.1:8080",
        "file:///etc/passwd",
        "http://user:pass@127.0.0.1:8080",
        "",
    ],
)
def test_validate_loopback_url_rejects_remote_or_invalid_endpoints(forbidden_url: str) -> None:
    with pytest.raises(LoopbackOnlyError):
        validate_loopback_url(forbidden_url)


@given(
    host=st.sampled_from(
        [
            "api.openai.com",
            "generativelanguage.googleapis.com",
            "0.0.0.0",
            "192.168.0.1",
            "172.16.0.5",
            "10.1.2.3",
            "example.org",
            "localhost.attacker.test",
        ]
    ),
    port=st.integers(min_value=1, max_value=65535),
)
def test_property_remote_endpoints_always_rejected(host: str, port: int) -> None:
    with pytest.raises(LoopbackOnlyError):
        LlamaServerClient(base_url=f"http://{host}:{port}")


def test_llama_server_config_enforces_hardware_flags_and_loopback() -> None:
    cfg = LlamaServerConfig(
        model_path="models/Qwen3-4B-Q6_K.gguf",
        port=8091,
        idle_timeout_seconds=300.0,
    )
    cmd = cfg.build_command()
    assert "--host" in cmd and cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8091"
    assert "-fa" in cmd
    assert "-ctk" in cmd and cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert "-ctv" in cmd and cmd[cmd.index("-ctv") + 1] == "q8_0"

    with pytest.raises(LoopbackOnlyError):
        LlamaServerConfig(host="0.0.0.0", model_path="models/Qwen3-4B-Q6_K.gguf")


# ---------------------------------------------------------------------------
# 2. Idle Unload Watchdog Lifecycle Tests
# ---------------------------------------------------------------------------


def test_idle_unload_watchdog_terminates_process_after_timeout() -> None:
    spawned: list[FakePopen] = []

    def factory(cmd: list[str], **kwargs: Any) -> FakePopen:
        proc = FakePopen(cmd, **kwargs)
        spawned.append(proc)
        return proc

    cfg = LlamaServerConfig(
        model_path="models/Qwen3-4B-Q6_K.gguf",
        idle_timeout_seconds=0.12,
    )
    with LlamaServerManager(cfg, popen_factory=factory) as manager:
        manager.start()
        assert manager.is_running() is True
        assert len(spawned) == 1

        deadline = time.monotonic() + 1.5
        while manager.is_running() and time.monotonic() < deadline:
            time.sleep(0.02)

        assert manager.is_running() is False
        assert spawned[0].terminated is True


def test_idle_unload_watchdog_resets_on_activity() -> None:
    spawned: list[FakePopen] = []

    def factory(cmd: list[str], **kwargs: Any) -> FakePopen:
        proc = FakePopen(cmd, **kwargs)
        spawned.append(proc)
        return proc

    cfg = LlamaServerConfig(
        model_path="models/Qwen3-4B-Q6_K.gguf",
        idle_timeout_seconds=0.2,
    )
    with LlamaServerManager(cfg, popen_factory=factory) as manager:
        manager.start()
        time.sleep(0.1)
        manager.touch()
        time.sleep(0.12)
        # Should still be alive because touch() refreshed the 0.2s idle window.
        assert manager.is_running() is True

        deadline = time.monotonic() + 1.5
        while manager.is_running() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert manager.is_running() is False
        assert spawned[0].terminated is True


# ---------------------------------------------------------------------------
# 3. KV-Cache Static Prefix & GBNF Grammar Contract Tests
# ---------------------------------------------------------------------------


def test_stage_b_system_prompt_is_static_and_timestamp_free() -> None:
    assert isinstance(STAGE_B_SYSTEM_PROMPT, str)
    assert len(STAGE_B_SYSTEM_PROMPT) >= 80
    for forbidden in ("datetime.now", "time.time", "date.today"):
        assert forbidden not in STAGE_B_SYSTEM_PROMPT


def test_triage_proposal_gbnf_constrains_schema_and_excludes_delete() -> None:
    required_keys = (
        "confidence",
        "doc_type",
        "file_sha256",
        "op_type",
        "rationale",
        "src_rel_path",
        "subject",
        "target_rel_path",
    )
    for key in required_keys:
        assert key in TRIAGE_PROPOSAL_GBNF

    for allowed_op in ("move", "rename", "archive", "needs_manual_review"):
        assert allowed_op in TRIAGE_PROPOSAL_GBNF

    lowered = TRIAGE_PROPOSAL_GBNF.lower()
    assert "hard_delete" not in lowered
    assert '"delete"' not in lowered


def test_client_sends_gbnf_grammar_and_cache_prompt_to_loopback() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 30.0) -> FakeHTTPResponse:
        raw_body = req.data.decode("utf-8") if isinstance(req.data, (bytes, bytearray)) else ""
        captured.append((req.full_url, json.loads(raw_body)))
        return FakeHTTPResponse(_chat_completion_body('{"ok": true}'))

    client = LlamaServerClient(base_url="http://127.0.0.1:8080", urlopen_fn=fake_urlopen)
    out = client.complete_json(
        system_prompt=STAGE_B_SYSTEM_PROMPT,
        user_prompt="Classify file",
        grammar=TRIAGE_PROPOSAL_GBNF,
    )
    assert out == '{"ok": true}'
    assert len(captured) == 1
    url, payload = captured[0]
    assert url == "http://127.0.0.1:8080/v1/chat/completions"
    assert payload["grammar"] == TRIAGE_PROPOSAL_GBNF
    assert payload["cache_prompt"] is True
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][0]["content"] == STAGE_B_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 4. Stage-B Happy Path, Bounded Retries & Fail-Closed Fallback Tests
# ---------------------------------------------------------------------------


def test_stage_b_triager_returns_validated_proposal_on_valid_response(tmp_path: Path) -> None:
    file_path, sha = _create_vault_file(
        tmp_path,
        "inbox/scan_0042.txt",
        "CS229 Machine Learning Lecture 5: Support Vector Machines and Kernel Methods.",
    )
    proposal_payload = {
        "confidence": 0.91,
        "doc_type": "lecture",
        "file_sha256": sha,
        "op_type": "move",
        "rationale": "Content explicitly states CS229 Machine Learning Lecture 5 on SVMs.",
        "src_rel_path": "inbox/scan_0042.txt",
        "subject": "CS229",
        "target_rel_path": "CS229/lectures/scan_0042.txt",
    }

    def fake_urlopen(_req: urllib.request.Request, timeout: float = 30.0) -> FakeHTTPResponse:
        return FakeHTTPResponse(_chat_completion_body(json.dumps(proposal_payload, sort_keys=True)))

    client = LlamaServerClient(base_url="http://127.0.0.1:8080", urlopen_fn=fake_urlopen)
    triager = StageBTriager(vault_root=tmp_path, client=client)

    result = triager.triage_file("inbox/scan_0042.txt")
    assert result.used_fallback is False
    assert result.cycles_used == 1
    assert isinstance(result.proposal, TriageProposal)
    assert result.proposal.op_type == "move"
    assert result.proposal.subject == "CS229"
    assert result.proposal.target_rel_path == "CS229/lectures/scan_0042.txt"
    # Stage-B MUST NEVER mutate disk directly.
    assert file_path.is_file()
    assert compute_sha256(file_path) == sha


def test_stage_b_triager_retries_bounded_and_recovers_on_second_cycle(tmp_path: Path) -> None:
    _, sha = _create_vault_file(
        tmp_path,
        "inbox/ambiguous_notes.txt",
        "MATH101 Calculus I Midterm Review Notes and Formulas.",
    )
    valid_payload = {
        "confidence": 0.88,
        "doc_type": "notes",
        "file_sha256": sha,
        "op_type": "move",
        "rationale": "Preview clearly describes MATH101 Calculus I review notes.",
        "src_rel_path": "inbox/ambiguous_notes.txt",
        "subject": "MATH101",
        "target_rel_path": "MATH101/notes/ambiguous_notes.txt",
    }
    responses = iter(
        [
            "{not valid json",
            json.dumps(valid_payload, sort_keys=True),
        ]
    )

    def fake_urlopen(_req: urllib.request.Request, timeout: float = 30.0) -> FakeHTTPResponse:
        return FakeHTTPResponse(_chat_completion_body(next(responses)))

    client = LlamaServerClient(base_url="http://127.0.0.1:8080", urlopen_fn=fake_urlopen)
    triager = StageBTriager(vault_root=tmp_path, client=client)

    result = triager.triage_file("inbox/ambiguous_notes.txt")
    assert result.used_fallback is False
    assert result.cycles_used == 2
    assert len(result.validation_errors) == 1
    assert result.proposal.subject == "MATH101"


def test_stage_b_triager_fails_closed_after_max_3_invalid_cycles(tmp_path: Path) -> None:
    _, sha = _create_vault_file(tmp_path, "inbox/unknown.txt", "Random untitled snippet.")
    call_count = 0

    def fake_urlopen(_req: urllib.request.Request, timeout: float = 30.0) -> FakeHTTPResponse:
        nonlocal call_count
        call_count += 1
        return FakeHTTPResponse(_chat_completion_body('{"op_type": "hard_delete"}'))

    client = LlamaServerClient(base_url="http://127.0.0.1:8080", urlopen_fn=fake_urlopen)
    triager = StageBTriager(vault_root=tmp_path, client=client)

    result = triager.triage_file("inbox/unknown.txt")
    assert call_count == MAX_STAGE_B_CYCLES == 3
    assert result.used_fallback is True
    assert result.cycles_used == 3
    assert result.proposal.op_type == "needs_manual_review"
    assert result.proposal.file_sha256 == sha
    assert result.proposal.src_rel_path == "inbox/unknown.txt"
    assert result.proposal.target_rel_path == "inbox/unknown.txt"


@pytest.mark.parametrize(
    "exc",
    [
        urllib.error.URLError("Connection refused"),
        TimeoutError("llama-server timed out"),
        urllib.error.HTTPError(
            url="http://127.0.0.1:8080/v1/chat/completions",
            code=503,
            msg="Service Unavailable",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b"loading model"),
        ),
    ],
)
def test_stage_b_triager_fails_closed_when_server_unreachable_or_timeout(
    tmp_path: Path, exc: Exception
) -> None:
    file_path, sha = _create_vault_file(tmp_path, "inbox/offline_case.txt", "Some study text.")

    def failing_urlopen(_req: urllib.request.Request, timeout: float = 30.0) -> FakeHTTPResponse:
        raise exc

    client = LlamaServerClient(base_url="http://127.0.0.1:8080", urlopen_fn=failing_urlopen)
    triager = StageBTriager(vault_root=tmp_path, client=client)

    result = triager.triage_file("inbox/offline_case.txt")
    assert result.used_fallback is True
    assert result.proposal.op_type == "needs_manual_review"
    assert result.proposal.file_sha256 == sha
    assert result.fallback_reason is not None
    assert file_path.is_file()


def test_stage_b_triager_blocks_hallucinated_vault_escape_and_fails_closed(tmp_path: Path) -> None:
    _, sha = _create_vault_file(tmp_path, "inbox/sneaky.txt", "Course material")
    escape_payload = {
        "confidence": 0.99,
        "doc_type": "notes",
        "file_sha256": sha,
        "op_type": "move",
        "rationale": "Attempting to escape vault root.",
        "src_rel_path": "inbox/sneaky.txt",
        "subject": "CS101",
        "target_rel_path": "../../Windows/System32/evil.txt",
    }

    def fake_urlopen(_req: urllib.request.Request, timeout: float = 30.0) -> FakeHTTPResponse:
        return FakeHTTPResponse(_chat_completion_body(json.dumps(escape_payload)))

    client = LlamaServerClient(base_url="http://127.0.0.1:8080", urlopen_fn=fake_urlopen)
    triager = StageBTriager(vault_root=tmp_path, client=client)

    result = triager.triage_file("inbox/sneaky.txt")
    assert result.used_fallback is True
    assert result.proposal.op_type == "needs_manual_review"
    assert result.proposal.target_rel_path == "inbox/sneaky.txt"
