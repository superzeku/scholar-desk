"""Standalone frozen-binary entry point for the ScholarDesk local HTTP API server.

Designed to be compiled with PyInstaller (--onedir) as ``sdesk-server.exe`` and
managed as a child process by the Stage 4 Tauri v2 desktop shell.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1, 3, 6 (100% offline, loopback-only, fail-closed)
- .agents/rules/python-core.md (Python 3.11+, strict typing, no cloud SDKs, no HardDelete)
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

from scholardesk.db import init_db
from scholardesk.llm_runtime import (
    DEFAULT_HOST as DEFAULT_LLM_HOST,
)
from scholardesk.llm_runtime import (
    DEFAULT_PORT as DEFAULT_LLM_PORT,
)
from scholardesk.llm_runtime import (
    LoopbackOnlyError,
    validate_loopback_host,
    validate_loopback_url,
)
from scholardesk.local_api import DEFAULT_API_HOST, DEFAULT_API_PORT, create_local_api_server
from scholardesk.reranker import DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000
from scholardesk.retrieval import DeterministicHashEmbedder, Embedder, LlamaServerEmbedder

_DEFAULT_VAULT_ENV = "SCHOLARDESK_VAULT"
_DEFAULT_DB_ENV = "SCHOLARDESK_DB"
_DEFAULT_LANCEDB_ENV = "SCHOLARDESK_LANCEDB"
_DEFAULT_INBOX_ENV = "SCHOLARDESK_INBOX"
_DEFAULT_LLM_URL = f"http://{DEFAULT_LLM_HOST}:{DEFAULT_LLM_PORT}"


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for the standalone ``sdesk-server`` executable."""
    parser = argparse.ArgumentParser(
        prog="sdesk-server",
        description="ScholarDesk standalone loopback-only local API backend.",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_API_HOST,
        help=f"Loopback bind host ONLY (default: {DEFAULT_API_HOST}).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_API_PORT,
        help=f"Loopback bind port (default: {DEFAULT_API_PORT}).",
    )
    parser.add_argument(
        "--vault",
        default=None,
        help="Path to the ScholarDesk Vault root directory.",
    )
    parser.add_argument(
        "--db",
        default=None,
        help="Path to the ScholarDesk SQLite WAL database file.",
    )
    parser.add_argument(
        "--lancedb",
        default=None,
        help="Path to the embedded LanceDB directory (must be outside Vault).",
    )
    parser.add_argument(
        "--llm-url",
        default=_DEFAULT_LLM_URL,
        help=f"Loopback-only llama-server base URL (default: {_DEFAULT_LLM_URL}).",
    )
    parser.add_argument(
        "--embedder",
        choices=("hash", "llama"),
        default="hash",
        help="Local offline embedder backend (default: hash).",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000,
        help=(
            "Lean GroundingKernel min_threshold_x1000 "
            f"(default: {DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000})."
        ),
    )
    parser.add_argument(
        "--inbox-dir",
        default=None,
        help="Optional Inbox directory path (defaults to <vault>/inbox).",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="Optional local GGUF models directory for /models/catalog detection.",
    )
    parser.add_argument(
        "--active-model",
        default=None,
        help="Optional currently configured GGUF model file path.",
    )
    parser.add_argument(
        "--allow-web-fetch",
        dest="allow_web_fetch",
        action="store_true",
        default=True,
        help=(
            "Enable one-way outbound-sanitized academic web search (ddgs) "
            "(default: enabled for Hybrid mode)."
        ),
    )
    parser.add_argument(
        "--disable-web-fetch",
        dest="allow_web_fetch",
        action="store_false",
        help="Disable one-way web search and run strictly offline.",
    )
    return parser


def _resolve_runtime_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    vault_raw = args.vault or os.environ.get(_DEFAULT_VAULT_ENV)
    db_raw = args.db or os.environ.get(_DEFAULT_DB_ENV)
    lancedb_raw = args.lancedb or os.environ.get(_DEFAULT_LANCEDB_ENV)
    inbox_raw = getattr(args, "inbox_dir", None) or os.environ.get(_DEFAULT_INBOX_ENV)

    vault_root = Path(vault_raw).expanduser().resolve() if vault_raw else (Path.cwd() / "vault").resolve()
    db_path = (
        Path(db_raw).expanduser().resolve()
        if db_raw
        else (Path.cwd() / ".scholardesk" / "scholardesk.db").resolve()
    )
    lancedb_dir = (
        Path(lancedb_raw).expanduser().resolve(strict=False)
        if lancedb_raw
        else (db_path.parent / "lancedb").resolve(strict=False)
    )
    inbox_dir = (
        Path(inbox_raw).expanduser().resolve(strict=False)
        if inbox_raw and str(inbox_raw).strip()
        else (vault_root / "inbox").resolve(strict=False)
    )
    return vault_root, db_path, lancedb_dir, inbox_dir


def _build_embedder(embedder_name: str, llm_url: str) -> Embedder:
    if embedder_name == "llama":
        return LlamaServerEmbedder(base_url=llm_url)
    return DeterministicHashEmbedder()


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI args, initialize Vault/DB if needed, and serve until SIGINT/SIGTERM."""
    parser = build_parser()
    args = parser.parse_args(argv)

    vault_root, db_path, lancedb_dir, inbox_dir = _resolve_runtime_paths(args)

    # Ring-1 Containment: reject non-loopback host or LLM URL BEFORE binding any socket.
    try:
        validated_host = validate_loopback_host(args.host)
        validated_llm_url = validate_loopback_url(args.llm_url)
        embedder = _build_embedder(args.embedder, validated_llm_url)
    except LoopbackOnlyError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr, flush=True)
        return 1

    # Ensure Vault root, Inbox dir, and SQLite WAL database exist so fresh launches report healthy.
    try:
        vault_root.mkdir(parents=True, exist_ok=True)
        (vault_root / "inbox").mkdir(parents=True, exist_ok=True)
        inbox_dir.mkdir(parents=True, exist_ok=True)
        if not db_path.is_file():
            init_db(db_path)
    except OSError as exc:
        print(f"[ERROR] Failed to initialize Vault or database: {exc}", file=sys.stderr, flush=True)
        return 1

    try:
        server = create_local_api_server(
            host=validated_host,
            port=args.port,
            vault_root=vault_root,
            db_path=db_path,
            lancedb_dir=lancedb_dir,
            llm_url=validated_llm_url,
            embedder=embedder,
            min_threshold_x1000=args.threshold,
            warmup=True,
            allow_web_fetch=bool(args.allow_web_fetch),
            inbox_dir=inbox_dir,
            models_dir=getattr(args, "models_dir", None) or os.environ.get("SCHOLARDESK_MODELS_DIR"),
            active_model_path=getattr(args, "active_model", None) or os.environ.get("SCHOLARDESK_ACTIVE_MODEL"),
        )
    except LoopbackOnlyError as exc:
        print(f"[BLOCKED] {exc.code}: {exc}", file=sys.stderr, flush=True)
        return 1
    except (ValueError, OSError) as exc:
        print(f"[ERROR] Failed to start local API server: {exc}", file=sys.stderr, flush=True)
        return 1

    shutdown_started = threading.Event()

    def _request_shutdown(_signum: int, _frame: object) -> None:
        if shutdown_started.is_set():
            return
        shutdown_started.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _request_shutdown)
            except (OSError, ValueError):
                pass

    print(f"ScholarDesk local API listening on {server.base_url} (loopback-only)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if not shutdown_started.is_set():
            shutdown_started.set()
            server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
