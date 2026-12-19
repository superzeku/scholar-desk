"""Unit tests for Lean 4 kernel binary resolution order and server_entry Ring-1 guards."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from scholardesk import server_entry
from scholardesk.reranker import default_grounding_kernel_path
from scholardesk.safety_gate import KERNEL_BIN_DIR_ENV, default_kernel_path


def _exe_name(stem: str) -> str:
    return f"{stem}.exe" if sys.platform == "win32" else stem


def test_env_var_takes_priority_over_frozen_and_dev(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_bin = tmp_path / "custom-bin"
    env_bin.mkdir()

    fake_exe = tmp_path / "bundle" / "sdesk-server" / "sdesk-server.exe"
    fake_exe.parent.mkdir(parents=True)
    fake_exe.write_bytes(b"")

    monkeypatch.setenv(KERNEL_BIN_DIR_ENV, str(env_bin))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert default_kernel_path() == env_bin.resolve() / _exe_name("file_safety_kernel")
    assert default_grounding_kernel_path() == env_bin.resolve() / _exe_name("grounding_kernel")


def test_frozen_resolves_direct_sibling_bin_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app_dir = tmp_path / "app"
    direct_bin = app_dir / "bin"
    direct_bin.mkdir(parents=True)

    fs_bin = direct_bin / _exe_name("file_safety_kernel")
    gr_bin = direct_bin / _exe_name("grounding_kernel")
    fs_bin.write_bytes(b"")
    gr_bin.write_bytes(b"")

    fake_exe = app_dir / "sdesk-server.exe"
    fake_exe.write_bytes(b"")

    monkeypatch.delenv(KERNEL_BIN_DIR_ENV, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert default_kernel_path() == fs_bin.resolve()
    assert default_grounding_kernel_path() == gr_bin.resolve()


def test_frozen_resolves_bundle_parent_sibling_bin_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = tmp_path / "backend-bundle"
    server_dir = bundle_dir / "sdesk-server"
    bin_dir = bundle_dir / "bin"
    server_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True)

    fs_bin = bin_dir / _exe_name("file_safety_kernel")
    gr_bin = bin_dir / _exe_name("grounding_kernel")
    fs_bin.write_bytes(b"")
    gr_bin.write_bytes(b"")

    fake_exe = server_dir / "sdesk-server.exe"
    fake_exe.write_bytes(b"")

    monkeypatch.delenv(KERNEL_BIN_DIR_ENV, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert default_kernel_path() == fs_bin.resolve()
    assert default_grounding_kernel_path() == gr_bin.resolve()


def test_frozen_without_existing_binaries_stays_in_frozen_bin_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_dir = tmp_path / "isolated"
    server_dir.mkdir(parents=True)
    fake_exe = server_dir / "sdesk-server.exe"
    fake_exe.write_bytes(b"")

    monkeypatch.delenv(KERNEL_BIN_DIR_ENV, raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert default_kernel_path() == server_dir.resolve() / "bin" / _exe_name("file_safety_kernel")
    assert default_grounding_kernel_path() == server_dir.resolve() / "bin" / _exe_name("grounding_kernel")


def test_dev_path_fallback_when_unfrozen_and_no_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(KERNEL_BIN_DIR_ENV, "   ")
    monkeypatch.setattr(sys, "frozen", False, raising=False)

    fs_path = default_kernel_path()
    gr_path = default_grounding_kernel_path()

    assert fs_path.parts[-5:] == ("formal-spec", ".lake", "build", "bin", _exe_name("file_safety_kernel"))
    assert gr_path.parts[-5:] == ("formal-spec", ".lake", "build", "bin", _exe_name("grounding_kernel"))


def test_server_entry_rejects_non_loopback_host_and_llm_url(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    vault = tmp_path / "vault"
    db = tmp_path / "scholardesk.db"

    rc_host = server_entry.main(
        ["--host", "0.0.0.0", "--port", "0", "--vault", str(vault), "--db", str(db)]
    )
    assert rc_host == 1
    assert "NON_LOOPBACK_ENDPOINT" in capsys.readouterr().err

    rc_llm = server_entry.main(
        [
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--vault",
            str(vault),
            "--db",
            str(db),
            "--llm-url",
            "https://example.com",
        ]
    )
    assert rc_llm == 1
    assert "NON_LOOPBACK_ENDPOINT" in capsys.readouterr().err
