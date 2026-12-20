"""Ring-1 Vault Path Jail, deterministic SHA-256 hashing, and bounded file preview.

Binding contracts:
- docs/ARCHITECTURE.md Section 6 (Vault path jail via Path.resolve() prefix check)
- docs/TOOLS_SPEC.md Section 2.1 (inspect_vault_file, VAULT_JAIL_VIOLATION)
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment)
- plans/milestone-1-core-organizer.md Slice 4
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

import pymupdf

logger = logging.getLogger(__name__)

DEFAULT_PREVIEW_CHARS = 2000
MIN_PREVIEW_CHARS = 100
MAX_PREVIEW_CHARS = 4000
_HASH_CHUNK_BYTES = 65536

# Walk-time pruned non-study/environment/build directories (matched case-insensitively on Windows).
PRUNED_DIR_NAMES: frozenset[str] = frozenset(
    {
        "node_modules",
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        "site-packages",
        "target",
        "dist",
        "build",
        ".next",
        ".nuxt",
        ".cache",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".idea",
        ".vscode",
        "bin",
        "obj",
        "coverage",
        ".gradle",
    }
)

IGNORED_SYSTEM_FILENAMES: frozenset[str] = frozenset(
    {
        ".ds_store",
        "thumbs.db",
        "desktop.ini",
    }
)

IGNORED_TEMP_SUFFIXES: tuple[str, ...] = (".tmp", ".part", ".crdownload")

# Supported academic & code file extensions for Inbox discovery & Dry-Run triage (aligned with Rust).
SUPPORTED_STUDY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf",
        ".doc",
        ".docx",
        ".ppt",
        ".pptx",
        ".txt",
        ".md",
        ".csv",
        ".xlsx",
        ".ipynb",
        ".py",
        ".c",
        ".cpp",
        ".java",
        ".rs",
        ".ts",
        ".js",
        ".html",
        ".json",
    }
)

# Common binary/media/archive/compiled extensions rejected purely by filename without opening file handles.
UNSUPPORTED_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".msi",
        ".bin",
        ".o",
        ".obj",
        ".a",
        ".lib",
        ".pdb",
        ".pyc",
        ".pyo",
        ".pyd",
        ".class",
        ".jar",
        ".war",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".iso",
        ".dmg",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".webp",
        ".ico",
        ".svg",
        ".tiff",
        ".psd",
        ".mp3",
        ".wav",
        ".flac",
        ".aac",
        ".ogg",
        ".mp4",
        ".mkv",
        ".avi",
        ".mov",
        ".wmv",
        ".webm",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".db-wal",
        ".db-shm",
        ".gguf",
        ".onnx",
        ".pt",
        ".pth",
        ".safetensors",
        ".pkl",
        ".parquet",
        ".lance",
        ".lock",
    }
)


@dataclass(frozen=True)
class ScannedFileEntry:
    """Single file discovered during fast `os.scandir` walk with cached `WIN32_FIND_DATA` stat fields."""

    rel_path: str
    abs_path: Path
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True)
class DirectoryScanResult:
    """Aggregate result of a pruned `os.scandir` directory walk."""

    files: list[ScannedFileEntry]
    pruned_dirs_count: int
    ignored_unsupported_count: int


def is_pruned_dir_name(name: str) -> bool:
    """Return True if a directory name should be pruned BEFORE descending or statting children."""
    if not name:
        return True
    lower = name.lower()
    if lower in PRUNED_DIR_NAMES:
        return True
    if name.startswith("."):
        return True
    return False


def is_ignored_filename(name: str) -> bool:
    """Return True for Office temp locks (`~$*`), hidden files, OS metadata, and partial downloads."""
    trimmed = name.strip()
    if not trimmed:
        return True
    if trimmed.startswith(".") or trimmed.startswith("~$"):
        return True
    lower = trimmed.lower()
    if lower in IGNORED_SYSTEM_FILENAMES:
        return True
    if lower.endswith(IGNORED_TEMP_SUFFIXES):
        return True
    return False


def _file_extension_lower(name: str) -> str:
    _, dot, ext = name.rpartition(".")
    if not dot or not ext:
        return ""
    return f".{ext.lower()}"


def scan_directory_fast(
    scan_root: Path,
    *,
    allowed_extensions: frozenset[str] | None = None,
    exclude_top_dirs: frozenset[str] = frozenset(),
    rel_prefix: str = "",
    max_depth: int | None = None,
) -> DirectoryScanResult:
    """Walk `scan_root` via iterative `os.scandir` with in-place directory pruning and zero-open filtering.

    Ring-1 safety:
    - Never follows symlinks (`follow_symlinks=False`), preventing symlink escape outside `scan_root`.
    - Never opens or modifies any file handle during scanning.
    - On Windows, `DirEntry.stat(follow_symlinks=False)` reuses `WIN32_FIND_DATA` with zero extra syscalls.
    """
    resolved_root = Path(scan_root).resolve(strict=False)
    if not resolved_root.is_dir():
        return DirectoryScanResult(files=[], pruned_dirs_count=0, ignored_unsupported_count=0)

    exclude_top_lower = frozenset(d.lower() for d in exclude_top_dirs)
    normalized_prefix = rel_prefix.strip("/")
    discovered: list[ScannedFileEntry] = []
    pruned_dirs_count = 0
    ignored_unsupported_count = 0

    # Iterative stack: (current_abs_dir, current_rel_posix, depth)
    stack: list[tuple[Path, str, int]] = [(resolved_root, normalized_prefix, 0)]

    while stack:
        current_dir, current_rel, depth = stack.pop()
        try:
            scanner = os.scandir(current_dir)
        except OSError as exc:
            logger.debug("Skipping unreadable directory '%s' during scan: %s", current_dir, exc)
            continue

        subdirs: list[tuple[Path, str, int]] = []
        with scanner:
            for entry in scanner:
                name = entry.name
                try:
                    if entry.is_symlink():
                        ignored_unsupported_count += 1
                        continue
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    ignored_unsupported_count += 1
                    continue

                if is_dir:
                    if is_pruned_dir_name(name):
                        pruned_dirs_count += 1
                        continue
                    if depth == 0 and exclude_top_lower and name.lower() in exclude_top_lower:
                        pruned_dirs_count += 1
                        continue
                    if max_depth is not None and depth >= max_depth:
                        continue
                    child_rel = f"{current_rel}/{name}" if current_rel else name
                    subdirs.append((Path(entry.path), child_rel, depth + 1))
                    continue

                try:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                except OSError:
                    ignored_unsupported_count += 1
                    continue

                if is_ignored_filename(name):
                    ignored_unsupported_count += 1
                    continue

                ext = _file_extension_lower(name)
                if allowed_extensions is not None:
                    if ext not in allowed_extensions:
                        ignored_unsupported_count += 1
                        continue
                elif ext in UNSUPPORTED_BINARY_EXTENSIONS:
                    ignored_unsupported_count += 1
                    continue

                try:
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    ignored_unsupported_count += 1
                    continue

                file_rel = f"{current_rel}/{name}" if current_rel else name
                discovered.append(
                    ScannedFileEntry(
                        rel_path=file_rel,
                        abs_path=Path(entry.path),
                        size_bytes=int(st.st_size),
                        mtime_ns=int(st.st_mtime_ns),
                    )
                )

        if subdirs:
            # Push in reverse sorted order for deterministic traversal order.
            subdirs.sort(key=lambda item: item[1], reverse=True)
            stack.extend(subdirs)

    discovered.sort(key=lambda item: item.rel_path)
    return DirectoryScanResult(
        files=discovered,
        pruned_dirs_count=pruned_dirs_count,
        ignored_unsupported_count=ignored_unsupported_count,
    )


def _suppress_mupdf_diagnostics() -> None:
    """Suppress noisy C-level MuPDF stderr warnings/errors without swallowing Python exceptions."""
    tools = getattr(pymupdf, "TOOLS", None)
    if tools is None:
        return
    display_errors = getattr(tools, "mupdf_display_errors", None)
    if callable(display_errors):
        display_errors(False)
    display_warnings = getattr(tools, "mupdf_display_warnings", None)
    if callable(display_warnings):
        display_warnings(False)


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
        _suppress_mupdf_diagnostics()
        chunks: list[str] = []
        collected = 0
        try:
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
        except (pymupdf.FileDataError, RuntimeError, ValueError, OSError, UnicodeDecodeError) as exc:
            logger.warning("Skipping unreadable PDF preview for '%s': %s", path.name, exc)
            return "", 0

    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            preview_text = handle.read(max_preview_chars)
        return preview_text, None
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        logger.warning("Skipping unreadable text preview for '%s': %s", path.name, exc)
        return "", None
