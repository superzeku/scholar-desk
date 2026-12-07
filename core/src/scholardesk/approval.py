"""Ring-4 in-memory single-use, diff-bound human approval token store.

Binding contracts:
- docs/TOOLS_SPEC.md Section 2.3 (execute_verified_move approval_token, APPROVAL_TOKEN_INVALID)
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-4 Permissions)
- plans/milestone-1-core-organizer.md Slice 5
"""

from __future__ import annotations

import hmac
import re
import secrets
import threading
from dataclasses import dataclass

from scholardesk.schemas import SHA256_PATTERN, SafeOpType

_ALLOWED_SAFE_OPS: frozenset[str] = frozenset({"move", "rename", "archive"})
_SHA256_RE = re.compile(SHA256_PATTERN)
_TOKEN_PREFIX = "hitl_"
_MIN_TOKEN_LEN = 16


class ApprovalTokenError(PermissionError):
    """Raised when a Ring-4 human approval token is missing, forged, replayed, or mismatched."""

    code: str = "APPROVAL_TOKEN_INVALID"

    def __init__(self, message: str = "Ring-4 human approval token not verified.") -> None:
        super().__init__(message)


@dataclass(frozen=True)
class ApprovalDiff:
    """Exact immutable diff payload to which a single-use approval token is bound."""

    file_sha256: str
    src_rel_path: str
    dst_rel_path: str
    op_type: SafeOpType


class ApprovalTokenStore:
    """Thread-safe, in-memory per-process store of cryptographically random diff-bound tokens."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokens: dict[str, ApprovalDiff] = {}

    @property
    def pending_count(self) -> int:
        """Return the number of currently unconsumed tokens held in memory."""
        with self._lock:
            return len(self._tokens)

    def issue(
        self,
        *,
        file_sha256: str,
        src_rel_path: str,
        dst_rel_path: str,
        op_type: SafeOpType,
    ) -> str:
        """Issue a cryptographically random, single-use token bound to the exact move diff."""
        if op_type not in _ALLOWED_SAFE_OPS:
            raise ValueError(f"Unsupported safe operation type: {op_type!r}")
        if not _SHA256_RE.match(file_sha256):
            raise ValueError("file_sha256 must be a 64-character lowercase hex digest.")
        if not src_rel_path.strip() or not dst_rel_path.strip():
            raise ValueError("src_rel_path and dst_rel_path must be non-empty.")

        binding = ApprovalDiff(
            file_sha256=file_sha256,
            src_rel_path=src_rel_path,
            dst_rel_path=dst_rel_path,
            op_type=op_type,
        )
        token = f"{_TOKEN_PREFIX}{secrets.token_hex(16)}"

        with self._lock:
            self._tokens[token] = binding

        return token

    def verify_and_consume(
        self,
        *,
        token: str,
        file_sha256: str,
        src_rel_path: str,
        dst_rel_path: str,
        op_type: SafeOpType,
    ) -> bool:
        """Atomically verify and consume a token iff it matches the exact bound diff."""
        if (
            not isinstance(token, str)
            or len(token) < _MIN_TOKEN_LEN
            or not token.startswith(_TOKEN_PREFIX)
        ):
            return False

        with self._lock:
            expected = self._tokens.get(token)
            if expected is None:
                return False

            matches = (
                hmac.compare_digest(expected.file_sha256.encode("utf-8"), file_sha256.encode("utf-8"))
                and hmac.compare_digest(expected.src_rel_path.encode("utf-8"), src_rel_path.encode("utf-8"))
                and hmac.compare_digest(expected.dst_rel_path.encode("utf-8"), dst_rel_path.encode("utf-8"))
                and hmac.compare_digest(expected.op_type.encode("utf-8"), op_type.encode("utf-8"))
            )
            if not matches:
                return False

            del self._tokens[token]
            return True
