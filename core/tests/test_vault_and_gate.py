"""Ring-1 negative containment & Layer-3 fail-closed gate tests for Slice 4.

Binding contracts:
- docs/ARCHITECTURE.md Section 6 (Layer 3 Fail-Closed Mutation Gate)
- docs/TOOLS_SPEC.md Sections 2.1, 2.2, 4.1
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Negative Containment Tests)
- plans/milestone-1-core-organizer.md Slice 4
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from scholardesk.safety_gate import BlockMutation, MutationGate, default_kernel_path
from scholardesk.schemas import FileSafetyInput
from scholardesk.vault import (
    DEFAULT_PREVIEW_CHARS,
    MAX_PREVIEW_CHARS,
    VaultJail,
    VaultJailViolation,
    compute_sha256,
    read_file_preview,
)


def _create_sample_pdf(path: Path, pages: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        doc.save(str(path))
    finally:
        doc.close()


def _valid_safety_input(**overrides: object) -> FileSafetyInput:
    payload: dict[str, object] = {
        "dst_exists": False,
        "dst_inside_vault": True,
        "human_approved": True,
        "op_type": "move",
        "rollback_logged": True,
        "src_exists": True,
        "src_inside_vault": True,
    }
    payload.update(overrides)
    return FileSafetyInput.model_validate(payload)


# ---------------------------------------------------------------------------
# Ring-1 Negative Containment: Vault Path Jail
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "escape_path",
    [
        "../../Windows/System32/cmd.exe",
        "../outside.txt",
        "inbox/../../outside.txt",
        r"inbox\..\..\outside.txt",
        r"C:\Windows\System32\cmd.exe",
        r"D:\other\secret.pdf",
        "C:/Windows/win.ini",
        "D:drive_relative.pdf",
        r"\\server\share\secret.pdf",
        "//server/share/secret.pdf",
        r"\\?\C:\Windows\System32\cmd.exe",
        "/etc/passwd",
        r"\Windows\System32\cmd.exe",
        "",
        "   ",
        ".",
        "./",
        "inbox/file\x00.pdf",
    ],
)
def test_vault_jail_blocks_traversal_drives_unc_and_invalid_paths(
    tmp_path: Path,
    escape_path: str,
) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    jail = VaultJail(vault_root)

    with pytest.raises(VaultJailViolation) as exc_info:
        jail.resolve_path(escape_path)

    assert exc_info.value.code == "VAULT_JAIL_VIOLATION"
    assert jail.is_inside_vault(escape_path) is False


def test_vault_jail_blocks_alternate_drive_letter(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    jail = VaultJail(vault_root)

    current_drive = vault_root.resolve().drive.upper()
    alt_drive = "Z:" if current_drive != "Z:" else "Y:"

    for candidate in (f"{alt_drive}\\secret.pdf", f"{alt_drive}/secret.pdf", f"{alt_drive}secret.pdf"):
        with pytest.raises(VaultJailViolation) as exc_info:
            jail.resolve_path(candidate)
        assert exc_info.value.code == "VAULT_JAIL_VIOLATION"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NTFS junction test")
def test_vault_jail_blocks_windows_junction_escape(tmp_path: Path) -> None:
    import _winapi

    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    secret_file = outside_dir / "secret.txt"
    secret_file.write_text("top-secret", encoding="utf-8")

    junction_path = vault_root / "escaped_junction"
    try:
        _winapi.CreateJunction(str(outside_dir), str(junction_path))
    except OSError as exc:
        pytest.skip(f"OS denied NTFS junction creation in this environment: {exc}")

    jail = VaultJail(vault_root)
    with pytest.raises(VaultJailViolation) as exc_info:
        jail.resolve_path("escaped_junction/secret.txt")
    assert exc_info.value.code == "VAULT_JAIL_VIOLATION"

    # Non-existent target through an escaping junction must also fail closed.
    with pytest.raises(VaultJailViolation):
        jail.resolve_path("escaped_junction/new_file.pdf")


def test_vault_jail_blocks_reparse_escape_deterministically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Always-run containment test proving resolved targets outside vault fail closed."""
    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    outside_target = (tmp_path / "outside" / "secret.pdf").resolve(strict=False)

    jail = VaultJail(vault_root)
    original_resolve = Path.resolve

    def _mock_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "escape_link.pdf":
            return outside_target
        return original_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _mock_resolve)

    with pytest.raises(VaultJailViolation) as exc_info:
        jail.resolve_path("inbox/escape_link.pdf")
    assert exc_info.value.code == "VAULT_JAIL_VIOLATION"
    assert jail.is_inside_vault("inbox/escape_link.pdf") is False


def test_vault_jail_blocks_symlink_escape(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    outside_file = tmp_path / "outside_secret.pdf"
    outside_file.write_bytes(b"%PDF-1.4 secret")

    link_path = vault_root / "inbox" / "symlink_escape.pdf"
    link_path.parent.mkdir(parents=True)
    try:
        os.symlink(outside_file, link_path)
    except OSError:
        pytest.skip("OS symlink privilege not enabled for current user (NTFS junction test covers reparse points)")

    jail = VaultJail(vault_root)
    with pytest.raises(VaultJailViolation) as exc_info:
        jail.resolve_path("inbox/symlink_escape.pdf")
    assert exc_info.value.code == "VAULT_JAIL_VIOLATION"


def test_vault_jail_allows_valid_relative_paths_and_normalizes(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    vault_root.mkdir()
    jail = VaultJail(vault_root)

    resolved_posix = jail.resolve_path("CS201/lectures/CS201_Lecture03_DP.pdf")
    resolved_win = jail.resolve_path(r"CS201\lectures\CS201_Lecture03_DP.pdf")

    assert resolved_posix == resolved_win
    assert resolved_posix.is_relative_to(vault_root.resolve())
    assert jail.to_rel_path(resolved_posix) == "CS201/lectures/CS201_Lecture03_DP.pdf"
    assert jail.is_inside_vault("CS201/lectures/CS201_Lecture03_DP.pdf") is True


def test_destination_collision_detection_blocks_overwrite(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    existing = vault_root / "CS201" / "lectures" / "CS201_Lecture03_DP.pdf"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing content")

    jail = VaultJail(vault_root)
    assert jail.destination_exists("CS201/lectures/CS201_Lecture03_DP.pdf") is True
    assert jail.destination_exists("CS201/lectures/CS201_Lecture04_Greedy.pdf") is False

    if sys.platform == "win32":
        # Windows NTFS case-insensitive collision check
        assert jail.destination_exists("cs201/lectures/cs201_lecture03_dp.pdf") is True


@settings(max_examples=30, deadline=None)
@given(
    segments=st.lists(
        st.text(
            alphabet=st.characters(whitelist_categories=("Ll", "Lu", "Nd"), whitelist_characters="_-"),
            min_size=1,
            max_size=12,
        ),
        min_size=1,
        max_size=4,
    )
)
def test_property_safe_relative_segments_stay_inside_vault(
    tmp_path_factory: pytest.TempPathFactory,
    segments: list[str],
) -> None:
    vault_root = tmp_path_factory.mktemp("vault_prop")
    jail = VaultJail(vault_root)
    rel_path = "/".join(segments) + ".pdf"

    resolved = jail.resolve_path(rel_path)
    assert resolved.is_relative_to(vault_root.resolve())
    assert jail.to_rel_path(resolved) == rel_path


@settings(max_examples=30, deadline=None)
@given(
    depth=st.integers(min_value=1, max_value=5),
    tail=st.text(
        alphabet=st.characters(whitelist_categories=("Ll", "Nd"), whitelist_characters="_-"),
        min_size=1,
        max_size=10,
    ),
)
def test_property_parent_traversal_always_rejected(
    tmp_path_factory: pytest.TempPathFactory,
    depth: int,
    tail: str,
) -> None:
    vault_root = tmp_path_factory.mktemp("vault_trav")
    jail = VaultJail(vault_root)
    escape = "/".join([".."] * depth) + f"/{tail}.pdf"

    with pytest.raises(VaultJailViolation):
        jail.resolve_path(escape)


# ---------------------------------------------------------------------------
# SHA-256 & Bounded Preview Reader (PyMuPDF + Plain-Text Fallback)
# ---------------------------------------------------------------------------


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    payload = b"ScholarDesk deterministic hashing test " * 2048
    sample.write_bytes(payload)

    assert compute_sha256(sample) == hashlib.sha256(payload).hexdigest()


def test_read_file_preview_pdf_returns_page_count_and_bounded_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "CS201_Lecture03.pdf"
    long_page_1 = "CS201 Algorithms Dynamic Programming " * 40
    long_page_2 = "Bellman-Ford shortest path recurrence " * 40
    _create_sample_pdf(pdf_path, [long_page_1, long_page_2])

    preview_text, page_count = read_file_preview(pdf_path, max_preview_chars=300)
    assert page_count == 2
    assert len(preview_text) <= 300
    assert "CS201 Algorithms" in preview_text


def test_read_file_preview_plain_text_utf8_fallback(tmp_path: Path) -> None:
    notes_path = tmp_path / "notes.md"
    content = "Giải thuật quy hoạch động — " + ("A" * 5000)
    notes_path.write_text(content, encoding="utf-8")

    preview_text, page_count = read_file_preview(notes_path, max_preview_chars=DEFAULT_PREVIEW_CHARS)
    assert page_count is None
    assert len(preview_text) == DEFAULT_PREVIEW_CHARS
    assert preview_text.startswith("Giải thuật quy hoạch động")

    with pytest.raises(ValueError):
        read_file_preview(notes_path, max_preview_chars=MAX_PREVIEW_CHARS + 1)
    with pytest.raises(ValueError):
        read_file_preview(notes_path, max_preview_chars=50)


# ---------------------------------------------------------------------------
# Layer-3 Fail-Closed MutationGate (Lean 4 FileSafetyKernel Subprocess)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("op_type", ["move", "rename", "archive"])
def test_mutation_gate_allows_valid_approved_op_via_compiled_kernel(op_type: str) -> None:
    kernel_path = default_kernel_path()
    assert kernel_path.is_file(), f"Expected compiled kernel at {kernel_path}"

    gate = MutationGate(kernel_path=kernel_path)
    verdict = gate.evaluate(_valid_safety_input(op_type=op_type))

    assert verdict.verdict == "ALLOW"
    assert verdict.reasons == []
    assert gate.require_allow(_valid_safety_input(op_type=op_type)).verdict == "ALLOW"


def test_mutation_gate_evaluate_move_enforces_vault_and_collision(tmp_path: Path) -> None:
    vault_root = tmp_path / "vault"
    src_file = vault_root / "inbox" / "lec03_final.pdf"
    src_file.parent.mkdir(parents=True)
    src_file.write_bytes(b"lecture 3 pdf bytes")

    jail = VaultJail(vault_root)
    gate = MutationGate()

    # 1. Valid approved move -> ALLOW
    allow_verdict = gate.evaluate_move(
        vault=jail,
        src_rel_path="inbox/lec03_final.pdf",
        dst_rel_path="CS201/lectures/CS201_Lecture03_DP.pdf",
        op_type="move",
        rollback_logged=True,
        human_approved=True,
    )
    assert allow_verdict.verdict == "ALLOW"
    assert allow_verdict.reasons == []

    # 2. Existing destination -> BLOCK (DST_ALREADY_EXISTS)
    dst_file = vault_root / "CS201" / "lectures" / "CS201_Lecture03_DP.pdf"
    dst_file.parent.mkdir(parents=True)
    dst_file.write_bytes(b"already here")

    collision_verdict = gate.evaluate_move(
        vault=jail,
        src_rel_path="inbox/lec03_final.pdf",
        dst_rel_path="CS201/lectures/CS201_Lecture03_DP.pdf",
        op_type="move",
        rollback_logged=True,
        human_approved=True,
    )
    assert collision_verdict.verdict == "BLOCK"
    assert "DST_ALREADY_EXISTS" in collision_verdict.reasons

    # 3. Destination path escape -> BLOCK (DST_OUTSIDE_VAULT)
    escape_verdict = gate.evaluate_move(
        vault=jail,
        src_rel_path="inbox/lec03_final.pdf",
        dst_rel_path="../../outside.pdf",
        op_type="move",
        rollback_logged=True,
        human_approved=True,
    )
    assert escape_verdict.verdict == "BLOCK"
    assert "DST_OUTSIDE_VAULT" in escape_verdict.reasons

    # 4. Missing human approval -> BLOCK (HUMAN_APPROVAL_REQUIRED)
    unapproved_verdict = gate.evaluate_move(
        vault=jail,
        src_rel_path="inbox/lec03_final.pdf",
        dst_rel_path="CS201/lectures/CS201_Lecture04_New.pdf",
        op_type="move",
        rollback_logged=True,
        human_approved=False,
    )
    assert unapproved_verdict.verdict == "BLOCK"
    assert "HUMAN_APPROVAL_REQUIRED" in unapproved_verdict.reasons


def test_mutation_gate_fails_closed_on_missing_binary(tmp_path: Path) -> None:
    missing_bin = tmp_path / "does_not_exist" / "file_safety_kernel.exe"
    gate = MutationGate(kernel_path=missing_bin)

    verdict = gate.evaluate(_valid_safety_input())
    assert verdict.verdict == "BLOCK"
    assert "KERNEL_BINARY_NOT_FOUND" in verdict.reasons

    with pytest.raises(BlockMutation) as exc_info:
        gate.require_allow(_valid_safety_input())
    assert exc_info.value.verdict.verdict == "BLOCK"


def test_mutation_gate_fails_closed_on_nonzero_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = MutationGate()

    def _fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[str(gate.kernel_path)],
            returncode=2,
            stdout='{"reasons":[],"verdict":"ALLOW"}',
            stderr="internal kernel fault",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)
    verdict = gate.evaluate(_valid_safety_input())
    assert verdict.verdict == "BLOCK"
    assert "KERNEL_NONZERO_EXIT" in verdict.reasons


def test_mutation_gate_fails_closed_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = MutationGate(timeout_seconds=0.1)

    def _fake_timeout(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=[str(gate.kernel_path)], timeout=0.1)

    monkeypatch.setattr(subprocess, "run", _fake_timeout)
    verdict = gate.evaluate(_valid_safety_input())
    assert verdict.verdict == "BLOCK"
    assert "KERNEL_TIMEOUT" in verdict.reasons


@pytest.mark.parametrize(
    "bad_stdout",
    [
        "",
        "   ",
        "not-json",
        "{truncated",
        '{"verdict": "MAYBE", "reasons": []}',
        '{"verdict": "ALLOW", "reasons": [], "extra_field": 1}',
        '{"reasons": []}',
    ],
)
def test_mutation_gate_fails_closed_on_corrupted_stdout_json(
    monkeypatch: pytest.MonkeyPatch,
    bad_stdout: str,
) -> None:
    gate = MutationGate()

    def _fake_corrupt(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[str(gate.kernel_path)],
            returncode=0,
            stdout=bad_stdout,
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake_corrupt)
    verdict = gate.evaluate(_valid_safety_input())
    assert verdict.verdict == "BLOCK"
    assert "KERNEL_INVALID_OUTPUT" in verdict.reasons


def test_mutation_gate_fails_closed_on_os_error(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = MutationGate()

    def _fake_oserror(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise OSError("Access denied")

    monkeypatch.setattr(subprocess, "run", _fake_oserror)
    verdict = gate.evaluate(_valid_safety_input())
    assert verdict.verdict == "BLOCK"
    assert "KERNEL_EXECUTION_ERROR" in verdict.reasons
