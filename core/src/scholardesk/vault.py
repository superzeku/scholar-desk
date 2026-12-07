"""Ring-1 Vault Path Jail, deterministic SHA-256 hashing, and bounded file preview.

Binding contracts:
- docs/ARCHITECTURE.md Section 6 (Vault path jail via Path.resolve() prefix check)
- docs/TOOLS_SPEC.md Section 2.1 (inspect_vault_file, VAULT_JAIL_VIOLATION)
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment)
- plans/milestone-1-core-organizer.md Slice 4
"""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath, PureWindowsPath

import pymupdf

DEFAULT_PREVIEW_CHARS = 2000
MIN_PREVIEW_CHARS = 100
MAX_PREVIEW_CHARS = 4000
_HASH_CHUNK_BYTES = 65536


class VaultJailViolation(ValueError):
    """Raised whenever a path attempts to escape or violate the configured Vault root."""

    code: str = "VAULT_JAIL_VIOLATION"

    def __init__(self, message: str = "Resolved path escapes configured vault root.") -> None:
        super().__init__(message)


class VaultJail:
    """Ring-1 containment boundary enforcing all paths remain strictly inside vault_root."""

    def __init__(self, vault_root: Path | str) -> None:
        self.vault_root: Path = Path(vault_root).resolve(strict=False)

    def resolve_path(self, rel_path: str) -> Path:
        """Resolve a vault-relative path and guarantee it stays strictly inside vault_root."""
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise VaultJailViolation("Vault relative path must be a non-empty string.")
        if "\x00" in rel_path:
            raise VaultJailViolation("Null byte is forbidden in vault paths.")
        if rel_path.startswith("\\\\") or rel_path.startswith("//"):
            raise VaultJailViolation("UNC paths are forbidden inside the Vault jail.")

        win_path = PureWindowsPath(rel_path)
        posix_path = PurePosixPath(rel_path)

        if win_path.drive or win_path.root or posix_path.root:
            raise VaultJailViolation("Absolute paths and Windows drive-letter paths are forbidden.")

        if ".." in win_path.parts or ".." in posix_path.parts:
            raise VaultJailViolation("Parent directory traversal ('..') is forbidden.")

        parts = [part for part in win_path.parts if part not in ("", ".")]
        if not parts:
            raise VaultJailViolation("Path must refer to an entry strictly inside the vault root.")

        candidate = self.vault_root.joinpath(*parts)
        resolved = candidate.resolve(strict=False)

        if not resolved.is_relative_to(self.vault_root) or resolved == self.vault_root:
            raise VaultJailViolation("Resolved path escapes configured vault root.")

        return resolved

    def to_rel_path(self, path: Path) -> str:
        """Convert an in-vault path into a normalized POSIX relative path."""
        resolved = Path(path).resolve(strict=False)
        if not resolved.is_relative_to(self.vault_root) or resolved == self.vault_root:
            raise VaultJailViolation("Resolved path escapes configured vault root.")
        return resolved.relative_to(self.vault_root).as_posix()

    def is_inside_vault(self, rel_path: str) -> bool:
        """Return True iff rel_path resolves strictly inside the Vault root."""
        try:
            self.resolve_path(rel_path)
        except VaultJailViolation:
            return False
        return True

    def destination_exists(self, dst_rel_path: str) -> bool:
        """Check whether a jailed destination already exists (preventing overwrites)."""
        resolved = self.resolve_path(dst_rel_path)
        return resolved.exists() or resolved.is_symlink()

    def inspect_file(
        self,
        rel_path: str,
        max_preview_chars: int = DEFAULT_PREVIEW_CHARS,
    ) -> dict[str, object]:
        """Inspect a jailed file returning metadata, SHA-256, page_count, and bounded preview."""
        resolved = self.resolve_path(rel_path)
        normalized_rel = self.to_rel_path(resolved)
        if not resolved.is_file():
            return {
                "exists": False,
                "rel_path": normalized_rel,
            }

        preview_text, page_count = read_file_preview(resolved, max_preview_chars=max_preview_chars)
        return {
            "exists": True,
            "file_sha256": compute_sha256(resolved),
            "file_size_bytes": resolved.stat().st_size,
            "page_count": page_count,
            "preview_text": preview_text,
            "rel_path": normalized_rel,
        }


def compute_sha256(path: Path) -> str:
    """Compute lowercase 64-char hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def read_file_preview(
    path: Path,
    max_preview_chars: int = DEFAULT_PREVIEW_CHARS,
) -> tuple[str, int | None]:
    """Read bounded preview text (100..4000 chars) via PyMuPDF for PDFs or UTF-8 fallback."""
    if max_preview_chars < MIN_PREVIEW_CHARS or max_preview_chars > MAX_PREVIEW_CHARS:
        raise ValueError(
            f"max_preview_chars must be between {MIN_PREVIEW_CHARS} and {MAX_PREVIEW_CHARS}; got {max_preview_chars}."
        )

    if path.suffix.lower() == ".pdf":
        chunks: list[str] = []
        collected = 0
        with pymupdf.open(str(path)) as doc:
            page_count = len(doc)
            for page in doc:
                text = str(page.get_text("text"))
                if text:
                    chunks.append(text)
                    collected += len(text)
                    if collected >= max_preview_chars:
                        break
        return "".join(chunks)[:max_preview_chars], page_count

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        preview_text = handle.read(max_preview_chars)
    return preview_text, None
