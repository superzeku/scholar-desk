"""Slice 21: Content-Aware Topic Classifier & Smart Filename Normalizer.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1-6 (100% offline, VaultJail read-only, deterministic-first, loopback-only LLM)
- docs/SCHEMAS.md Section 4 (Pydantic v2 extra='forbid' constrained JSON contracts)
- Zero Vault mutations: only produces immutable TopicProposal records; file moves stay gated by HITL + Lean 4.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import threading
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import pymupdf
from pydantic import ValidationError

from scholardesk.db import (
    get_llm_topic_cache_smart_entries,
    put_llm_topic_cache_entries,
)
from scholardesk.ingestion import (
    SUPPORTED_EXTENSIONS,
    UNREADABLE_DOCUMENT_ERRORS,
    OfficeExtractionError,
    _extract_drawingml_blocks,
    _extract_legacy_doc_fallback,
    _normalize_newlines,
    _open_safe_zip,
    _read_zip_member_bounded,
    _suppress_mupdf_diagnostics,
    extract_pages,
    format_unreadable_file_reason,
)
from scholardesk.llm_runtime import LlamaRuntimeError, LlamaServerClient, validate_loopback_url
from scholardesk.schemas import TopicLLMRefinement, TopicProposal
from scholardesk.topic_taxonomy import (
    BROAD_SHORTLIST_FALLBACK_SLUGS,
    TAXONOMY_VERSION,
    TOPIC_METADATA_BY_SLUG,
    UNIVERSAL_TOPIC_TAXONOMY,
)
from scholardesk.vault import ScannedFileEntry, VaultJail

logger = logging.getLogger(__name__)

DEFAULT_MAX_SNIPPET_PAGES = 3
DEFAULT_MAX_SNIPPET_CHARS = 2500
FAST_DRY_RUN_SNIPPET_PAGES = 1
FAST_DRY_RUN_PPTX_SNIPPET_PAGES = 2
FAST_DRY_RUN_SNIPPET_CHARS = 4096
FAST_DRY_RUN_MAX_FILE_BYTES = 20 * 1024 * 1024  # 20 MiB fast Dry-Run content extraction cap
FAST_DRY_RUN_MAX_OFFICE_ARCHIVE_BYTES = 100 * 1024 * 1024  # 100 MiB cap for O(1) ZIP central-dir PPTX/DOCX XML reads
DEFAULT_CLASSIFY_WORKERS: int = min(8, max(2, os.cpu_count() or 2))
DEFAULT_FAST_PATH_CONFIDENCE_THRESHOLD = 0.75
DEFAULT_FAST_PATH_MIN_MARGIN = 0.15
DEFAULT_LLM_ESCALATION_CONFIDENCE_THRESHOLD = 0.75
DEFAULT_LLM_BATCH_SIZE = 12
MAX_LLM_BATCH_SIZE = 15
DEFAULT_LLM_BATCH_SNIPPET_CHARS = 150
DEFAULT_LLM_BATCH_MAX_TOKENS = 256
DEFAULT_LLM_BATCH_SMART_MAX_TOKENS = 512
DEFAULT_LLM_SHORTLIST_MIN = 15
DEFAULT_LLM_SHORTLIST_MAX = 25
DEFAULT_LLM_SHORTLIST_SIZE = 20
DEFAULT_MAX_FILENAME_LENGTH = 80
DEFAULT_SMART_TITLE_MAX_STEM_LENGTH = 64
DEFAULT_LLM_CONFIDENCE_THRESHOLD = 0.65
DEFAULT_LLM_TIMEOUT_SECONDS = 15.0
DEFAULT_FALLBACK_TOPIC = "general"
ORGANIZED_DIR_NAME = "organized"

POLYSEMOUS_TOKENS: frozenset[str] = frozenset(
    {
        "derivative",
        "derivatives",
        "oop",
        "object-oriented",
        "object oriented",
        "matrix",
        "network",
        "model",
        "tree",
        "distribution",
        "analysis",
        "architecture",
        "strategy",
        "system",
        "design",
    }
)

GENERIC_FILENAME_TOKENS: frozenset[str] = frozenset(
    {
        "chap",
        "chapter",
        "ch",
        "lecture",
        "lec",
        "lab",
        "assignment",
        "exercise",
        "exercises",
        "bai",
        "tap",
        "bai-tap",
        "slides",
        "slide",
        "notes",
        "note",
        "part",
        "week",
        "unit",
        "module",
        "final",
        "midterm",
        "exam",
        "review",
        "intro",
        "introduction",
        "practice",
        "homework",
        "hw",
        "doc",
        "file",
        "scan",
        "ontap",
        "pe",
        "section",
        "selfstudying",
        "document",
    }
)

GENERIC_REJECTED_TITLES: frozenset[str] = frozenset(
    {
        "document",
        "file",
        "untitled",
        "presentation",
        "slide",
        "slides",
        "page",
        "notes",
        "chapter",
        "lecture",
        "microsoft-word",
        "powerpoint-presentation",
        "intrduction",
        "introduction",
        "unknown",
        "none",
        "null",
        "general",
        "temp",
        "tmp",
        "index",
        "content",
        "contents",
        "table-of-contents",
    }
)

_LANG_EXTENSION_TO_TOPIC: dict[str, str] = {
    ".py": "python",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".java": "java",
    ".sql": "sql",
}

_CONFLICTING_LANG_SLUGS: frozenset[str] = frozenset(
    {
        "python",
        "cpp",
        "java",
        "javascript-typescript",
        "rust-go",
        "sql",
    }
)

_TEXT_LIKE_SNIPPET_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".txt",
        ".csv",
        ".ipynb",
        ".py",
        ".c",
        ".cpp",
        ".hpp",
        ".java",
        ".sql",
        ".rs",
        ".ts",
        ".js",
        ".html",
        ".json",
    }
)
_PPTX_SLIDE_RE = re.compile(r"^ppt/slides/slide(\d+)\.xml$", re.IGNORECASE)
_PPTX_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
_WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_CAMEL_CASE_BOUNDARY_RE = re.compile(
    r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[0-9])(?=[A-Za-z])|(?<=[A-Za-z])(?=[0-9])"
)
_GENERIC_FOLDER_NAMES: frozenset[str] = frozenset(
    {
        "",
        ".",
        "inbox",
        "organized",
        "vault",
        "studyvault",
        "documents",
        "downloads",
        "desktop",
        "files",
        "misc",
        "other",
        "general",
        "temp",
        "tmp",
        "notes",
        "books",
        "slides",
        "lectures",
    }
)
FOLDER_KEYWORD_WEIGHT_MULTIPLIER = 1.6

WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

_SAFE_EXTENSION_RE = re.compile(r"^\.[a-z0-9]{1,16}$")
_PAREN_NOISE_RE = re.compile(
    r"\(\s*(?:\d+|copy|compress(?:ed)?|v\d+)\s*\)",
    re.IGNORECASE,
)
_NOISE_TOKEN_RE = re.compile(
    r"(?:^|[\s_\-\.]+)(?:copy|compress|compressed)(?=$|[\s_\-\.]+)",
    re.IGNORECASE,
)
_LONG_NUMERIC_ID_RE = re.compile(r"(?<![a-z0-9])\d{9,}(?![a-z0-9])")
_LONG_HEX_HASH_RE = re.compile(r"(?<![a-z0-9])(?=[a-f0-9]{10,}(?![a-z0-9]))(?=.*\d)(?=.*[a-f])[a-f0-9]+(?![a-z0-9])")
_SQL_QUERY_STRUCTURE_RE = re.compile(r"\bselect\b.{1,100}\bfrom\b.{1,100}\bwhere\b", re.IGNORECASE | re.DOTALL)
_CPP_LANG_TOKEN_RE = re.compile(r"(?<![a-z0-9])c\+\+(?![a-z0-9+])", re.IGNORECASE)
_CSHARP_LANG_TOKEN_RE = re.compile(r"(?<![a-z0-9])c#(?![a-z0-9#])", re.IGNORECASE)
_FILENAME_SEPARATOR_RE = re.compile(r"[_\-\.]+")
_INVERTED_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\+\+|#)?")
_ALPHA_DIGIT_SUFFIX_RE = re.compile(r"^([a-z]{3,})\d+[a-z]?$")

FILENAME_KEYWORD_WEIGHT_MULTIPLIER = 2.2

TopicTaxonomyInput = Mapping[str, Mapping[str, float] | Sequence[str]]

DEFAULT_TOPIC_TAXONOMY: dict[str, dict[str, float]] = UNIVERSAL_TOPIC_TAXONOMY

# Layer-1 Static System Prompt: immutable, ZERO timestamps or UUIDs for KV-cache prefix reuse.
TOPIC_REFINEMENT_SYSTEM_PROMPT = (
    "You are ScholarDesk's offline content-aware topic classifier and filename normalizer. "
    "Analyze the provided file metadata and read-only content snippet, then output a single strict JSON object "
    "with keys: confidence, proposed_filename, reason, topic_slug. "
    "topic_slug must be a concise lowercase kebab-case ASCII slug (e.g., python, machine-learning, quantum-computing). "
    "proposed_filename must be a clean lowercase kebab-case filename preserving the original file extension, "
    "with no directory separators, no path traversal, and no Windows reserved device names."
)

_FIXED_REFINEMENT_SCHEMA_SEGMENT = json.dumps(
    {
        "additionalProperties": False,
        "properties": {
            "confidence": "number in [0.0, 1.0]",
            "proposed_filename": "clean kebab-case filename preserving original extension",
            "reason": "concise explanation (5..500 chars)",
            "topic_slug": "lowercase kebab-case ASCII slug (1..64 chars)",
        },
        "required": ["confidence", "proposed_filename", "reason", "topic_slug"],
        "title": "TopicLLMRefinement",
    },
    sort_keys=True,
)

TOPIC_REFINEMENT_GBNF = "\n".join(
    [
        (
            r'root ::= "{" ws "\"confidence\"" ws ":" ws probability "," ws '
            r'"\"proposed_filename\"" ws ":" ws json-string "," ws '
            r'"\"reason\"" ws ":" ws json-string "," ws '
            r'"\"topic_slug\"" ws ":" ws json-string ws "}"'
        ),
        r'probability ::= ("0" ("." [0-9] [0-9]? [0-9]? [0-9]?)?) | ("1" (".0" "0"*)?)',
        r'hex ::= [0-9a-fA-F]',
        r'json-string ::= "\"" ( [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex) )* "\""',
        r'ws ::= [ \t\n\r]*',
    ]
)

# Layer-1 Static System Prompt for compact batched topic classification (ZERO timestamps/UUIDs).
TOPIC_BATCH_SYSTEM_PROMPT = (
    "You are ScholarDesk's offline academic file topic classifier. "
    "Classify each numbered file into exactly ONE topic slug from the provided allowed_topics list. "
    "Output ONLY a compact JSON object mapping each string id (\"0\", \"1\", ...) to a single allowed topic slug. "
    "Do NOT output explanations, markdown fences, or reasoning."
)

# Layer-1 Static System Prompt for unified batched topic + smart title refinement (ZERO timestamps/UUIDs).
TOPIC_BATCH_SMART_SYSTEM_PROMPT = (
    "You are ScholarDesk's offline academic file topic classifier and smart title namer. "
    "For each numbered file, choose exactly ONE topic slug from allowed_topics AND a concise lowercase ASCII "
    "kebab-case title slug (max 64 chars, no extension, descriptive of the actual document subject/chapter, "
    "never generic words like document, file, untitled, or presentation). "
    "Output ONLY a compact JSON object mapping each string id (\"0\", \"1\", ...) to "
    "{\"topic\": \"<allowed_slug>\", \"title\": \"<kebab-case-title>\"}. "
    "Do NOT output explanations, markdown fences, or reasoning."
)

TOPIC_BATCH_GBNF = "\n".join(
    [
        r'root ::= "{" ws ( pair ( ws "," ws pair )* )? ws "}"',
        r'pair ::= "\"" [0-9]+ "\"" ws ":" ws "\"" [a-z0-9] [a-z0-9\-]* "\""',
        r'ws ::= [ \t\n\r]*',
    ]
)


def build_organized_rel_path(topic_slug: str, filename: str) -> str:
    """Return canonical nested Vault path `organized/<topic-slug>/<filename>`."""
    return f"{ORGANIZED_DIR_NAME}/{topic_slug}/{filename}"


def _fold_diacritics(text: str) -> str:
    """Normalize Unicode and fold Vietnamese/Latin diacritics to ASCII lowercase."""
    if text.isascii():
        return text.lower()
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", replaced)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def _normalize_topic_slug(raw_slug: str) -> str:
    """Normalize a topic name into a strict lowercase kebab-case ASCII slug (1..64 chars)."""
    if not isinstance(raw_slug, str) or not raw_slug.strip():
        raise ValueError("Topic slug must be a non-empty string.")
    if any(bad in raw_slug for bad in ("/", "\\", "..", "\x00", ":")):
        raise ValueError(f"Unsafe characters in topic slug: '{raw_slug}'.")
    folded = _fold_diacritics(raw_slug)
    slug = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")[:64].strip("-")
    if not slug or slug in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Invalid or reserved topic slug: '{raw_slug}'.")
    return slug


def _normalize_taxonomy(
    taxonomy: TopicTaxonomyInput | None,
) -> dict[str, dict[str, float]]:
    """Normalize default or custom taxonomy into folded keyword -> positive weight maps."""
    source: TopicTaxonomyInput = DEFAULT_TOPIC_TAXONOMY if taxonomy is None else taxonomy
    normalized: dict[str, dict[str, float]] = {}
    for raw_slug, entries in source.items():
        slug = _normalize_topic_slug(raw_slug)
        weighted: dict[str, float] = {}
        if isinstance(entries, Mapping):
            for kw, weight in entries.items():
                folded_kw = _fold_diacritics(str(kw)).strip()
                if folded_kw and float(weight) > 0.0:
                    weighted[folded_kw] = float(weight)
        else:
            for kw in entries:
                folded_kw = _fold_diacritics(str(kw)).strip()
                if folded_kw:
                    weighted[folded_kw] = 2.0
        normalized[slug] = weighted
    return normalized


@functools.lru_cache(maxsize=2048)
def _compile_keyword_pattern(folded_keyword: str) -> re.Pattern[str]:
    """Compile a boundary-aware regex that handles both word and symbol keywords (e.g., c++, std::)."""
    escaped = re.escape(folded_keyword)
    prefix = r"(?<![a-z0-9])"
    suffix = r"(?![a-z0-9])" if folded_keyword[-1].isalnum() else r"(?=$|\s|[,.;:!?()\[\]{}/\"'<>_])"
    return re.compile(f"{prefix}{escaped}{suffix}")


def _expand_identifier_text(raw_text: str) -> str:
    """Split CamelCase and common path/filename separators before folding diacritics."""
    camel_split = _CAMEL_CASE_BOUNDARY_RE.sub(" ", raw_text)
    folded = _fold_diacritics(camel_split)
    return _FILENAME_SEPARATOR_RE.sub(" ", folded)


def _extract_parent_folder_tokens(rel_path: str) -> list[str]:
    """Return meaningful non-generic parent folder names from a POSIX relative path.

    Ignores ScholarDesk's own top-level canonical topic folders (e.g., legacy `computer-vision/...`,
    `java/...`, `investments-portfolio/...`) and `organized/<topic-slug>/...` so re-organizing a Vault
    never traps misclassified files inside their previous topic folder. User-created subfolders inside
    `inbox/...` are preserved as helpful context hints.
    """
    parts = [p.strip() for p in PurePosixPath(rel_path.replace("\\", "/")).parent.parts if p.strip() and p != "."]
    if not parts:
        return []

    first_folded = _fold_diacritics(parts[0])
    if first_folded == ORGANIZED_DIR_NAME:
        parts = parts[1:]
        if parts:
            second_slug = re.sub(r"[^a-z0-9]+", "-", _fold_diacritics(parts[0])).strip("-")
            if second_slug in TOPIC_METADATA_BY_SLUG or second_slug == DEFAULT_FALLBACK_TOPIC:
                parts = parts[1:]
    elif first_folded != "inbox":
        top_slug = re.sub(r"[^a-z0-9]+", "-", first_folded).strip("-")
        if top_slug in TOPIC_METADATA_BY_SLUG or top_slug == DEFAULT_FALLBACK_TOPIC:
            parts = parts[1:]

    meaningful: list[str] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned or _fold_diacritics(cleaned) in _GENERIC_FOLDER_NAMES:
            continue
        meaningful.append(cleaned)
    return meaningful


def _is_windows_reserved_stem(stem: str) -> bool:
    """Return True if a filename stem (before any dot/whitespace noise) is a Windows reserved device name."""
    base = stem.strip().rstrip(".").lower()
    if not base:
        return False
    first_dot = base.split(".", 1)[0].strip()
    return base in WINDOWS_RESERVED_NAMES or first_dot in WINDOWS_RESERVED_NAMES


def propose_clean_filename(
    filename: str,
    *,
    max_length: int = DEFAULT_MAX_FILENAME_LENGTH,
    fallback_stem: str = "document",
) -> str:
    """Normalize a noisy filename into a safe kebab-case ASCII filename preserving original extension."""
    if max_length < 8:
        raise ValueError(f"max_length must be >= 8; got {max_length}.")
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename must be a non-empty string.")
    if "\x00" in filename or "/" in filename or "\\" in filename or ".." in filename or ":" in filename:
        raise ValueError(f"Path traversal or forbidden characters in filename: '{filename}'.")

    cleaned_input = filename.strip()
    if cleaned_input in (".", "..") or cleaned_input.startswith("."):
        raise ValueError(f"Hidden or dot-only filename is not allowed: '{filename}'.")

    path_obj = PurePosixPath(cleaned_input)
    ext = path_obj.suffix.lower()
    raw_stem = path_obj.stem.strip()

    if ext and not _SAFE_EXTENSION_RE.match(ext):
        raise ValueError(f"Unsafe or unsupported file extension: '{ext}'.")
    if not raw_stem:
        raise ValueError(f"Filename must have a non-empty stem: '{filename}'.")
    if _is_windows_reserved_stem(raw_stem):
        raise ValueError(f"Windows reserved device name is forbidden: '{filename}'.")

    # Strip noisy suffixes, parenthesized counters, and long ISBN/hash tokens.
    folded = _fold_diacritics(raw_stem)
    folded = _CPP_LANG_TOKEN_RE.sub("cpp", folded)
    folded = _CSHARP_LANG_TOKEN_RE.sub("csharp", folded)
    folded = _PAREN_NOISE_RE.sub(" ", folded)
    folded = _LONG_NUMERIC_ID_RE.sub(" ", folded)
    folded = _LONG_HEX_HASH_RE.sub(" ", folded)
    # Remove noisy copy/compress tokens iteratively (e.g. "_compress-Copy").
    previous = None
    while previous != folded:
        previous = folded
        folded = _NOISE_TOKEN_RE.sub(" ", folded)

    normalized_stem = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")

    if normalized_stem and _is_windows_reserved_stem(normalized_stem):
        raise ValueError(f"Normalized stem resolves to Windows reserved device name: '{filename}'.")

    if not normalized_stem:
        safe_fallback = re.sub(r"[^a-z0-9]+", "-", _fold_diacritics(fallback_stem)).strip("-")
        if not safe_fallback or _is_windows_reserved_stem(safe_fallback):
            raise ValueError(f"Invalid fallback_stem: '{fallback_stem}'.")
        normalized_stem = safe_fallback

    max_stem_len = max_length - len(ext)
    if max_stem_len < 1:
        raise ValueError(f"max_length ({max_length}) too short for extension '{ext}'.")

    if len(normalized_stem) > max_stem_len:
        normalized_stem = normalized_stem[:max_stem_len].rstrip("-")
        if not normalized_stem:
            normalized_stem = "doc"[:max_stem_len]

    if _is_windows_reserved_stem(normalized_stem):
        raise ValueError(f"Truncated stem resolves to Windows reserved device name: '{filename}'.")

    return f"{normalized_stem}{ext}"


_JUNK_TITLE_PREFIX_RE = re.compile(
    r"^(?:microsoft\s+word|powerpoint\s+presentation|adobe\s+pdf|slide\s*\d+|page\s*\d+)\s*[-–:]?\s*",
    re.IGNORECASE,
)
_CHAPTER_SUBTITLE_RE = re.compile(
    r"^(?:chapter|chap|ch|lecture|lec|unit|module|section|part|bai|chuong)\s*\.?\s*\d+\s*[:\-–.]\s*(.+)$",
    re.IGNORECASE,
)
_AUTHOR_OR_EDITION_LINE_RE = re.compile(
    r"^(?:by\s+|author\s*:|copyright|©|\d+(?:st|nd|rd|th)\s+edition|edition\s+\d+|"
    r"pearson|mcgraw|wiley|springer|oreilly|o'reilly|william\s+stallings)",
    re.IGNORECASE,
)
_RAW_FILENAME_TITLE_RE = re.compile(r"\.(?:pdf|pptx?|docx?|xlsx?|txt|md|py|java|cpp)$", re.IGNORECASE)
_CHAPTER_NUM_PREFIX_RE = re.compile(r"^(?:chapter|chap|ch|lecture|lec|bai|chuong)[-_\s]*(\d+)[-_\s]*", re.IGNORECASE)
_SPACED_DECORATIVE_HEADER_RE = re.compile(r"^(?:[A-Za-z]\s+){3,}[A-Za-z0-9\s\-]*$")
_BARE_CHAPTER_MARKER_RE = re.compile(
    r"^(?:chapter|chap|ch|lecture|lec|unit|module|section|part|bai|chuong|week|slide|page)"
    r"\s*\.?\s*\d+[a-z]?\s*[:\-–.]?$",
    re.IGNORECASE,
)
_NUMBERED_PROSE_QUESTION_RE = re.compile(r"^\d+[.)]\s*\S+")
_MCQ_OPTION_LINE_RE = re.compile(
    r"^[a-eA-E](?:[.)]\s*\S*|\s+(?:true|false|yes|no|all\s+of\s+the\s+above|none\s+of\s+the\s+above)\b)",
    re.IGNORECASE,
)
_CODE_TITLE_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".c", ".cpp", ".hpp", ".java", ".sql", ".js", ".ts", ".rs"}
)


def _clean_title_candidate(raw: str) -> str:
    """Clean a candidate document title line, returning empty string if junk/generic."""
    cleaned = re.sub(r"^[\s\-:•|·–—]+|[\s\-:•|·–—]+$", "", " ".join(raw.replace("\u00a0", " ").split()))
    if not cleaned or len(cleaned) < 4 or len(cleaned) > 160:
        return ""
    if "http://" in cleaned.lower() or "https://" in cleaned.lower() or "@" in cleaned:
        return ""
    if _RAW_FILENAME_TITLE_RE.search(cleaned):
        return ""
    if _SPACED_DECORATIVE_HEADER_RE.match(cleaned):
        return ""
    if _BARE_CHAPTER_MARKER_RE.match(cleaned):
        return ""
    if _MCQ_OPTION_LINE_RE.match(cleaned):
        return ""
    if _JUNK_TITLE_PREFIX_RE.match(cleaned):
        cleaned = _JUNK_TITLE_PREFIX_RE.sub("", cleaned).strip(" \t\r\n-:•|")
        if not cleaned or len(cleaned) < 4:
            return ""
    if _AUTHOR_OR_EDITION_LINE_RE.match(cleaned):
        return ""
    words = cleaned.split()
    if _NUMBERED_PROSE_QUESTION_RE.match(cleaned) and len(words) >= 7:
        return ""
    if cleaned.endswith((".", "?")) and len(words) >= 8:
        return ""
    # Reject lines that are mostly digits/symbols (e.g. dates, slide numbers, equations)
    alpha_chars = sum(1 for ch in cleaned if ch.isalpha())
    if alpha_chars < 4 or alpha_chars / max(len(cleaned), 1) < 0.45:
        return ""
    folded_slug = re.sub(r"[^a-z0-9]+", "-", _fold_diacritics(cleaned)).strip("-")
    if not folded_slug or folded_slug in GENERIC_REJECTED_TITLES:
        return ""
    return cleaned


def _select_best_document_title(candidates: Sequence[str]) -> str:
    """Pick the most informative human-readable document title from ordered Page 1 / Slide 1 lines."""
    raw_lines: list[str] = []
    for raw in candidates:
        for subline in raw.splitlines():
            compact = " ".join(subline.replace("\u00a0", " ").split()).strip()
            if compact:
                raw_lines.append(compact)

    # First check two-line / two-shape textbook title layout:
    # e.g. shape N = "Chapter 15", shape N+1 = "Assembly Language and Related Topics".
    for idx, line in enumerate(raw_lines[:10]):
        if _BARE_CHAPTER_MARKER_RE.match(line):
            for next_line in raw_lines[idx + 1 : idx + 4]:
                if _BARE_CHAPTER_MARKER_RE.match(next_line):
                    break
                cleaned_next = _clean_title_candidate(next_line)
                if cleaned_next:
                    return cleaned_next

    valid: list[str] = []
    seen: set[str] = set()
    for subline in raw_lines:
        cleaned = _clean_title_candidate(subline)
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            valid.append(cleaned)
    if not valid:
        return ""

    # Prefer a specific chapter/lecture/unit title line (e.g. "Chapter 15: Assembly Language and Related Topics")
    # over a repeating textbook series header (e.g. "Computer Organization and Architecture").
    for line in valid[:6]:
        m = _CHAPTER_SUBTITLE_RE.match(line)
        if m is not None:
            sub = _clean_title_candidate(m.group(1))
            if sub:
                return line

    return valid[0]


def _is_cryptic_or_generic_stem(stem: str) -> bool:
    """Return True when a filename stem is cryptic/generic and benefits from title-aware smart renaming."""
    folded = _fold_diacritics(stem)
    folded = _PAREN_NOISE_RE.sub(" ", folded)
    folded = _LONG_NUMERIC_ID_RE.sub(" ", folded)
    folded = _LONG_HEX_HASH_RE.sub(" ", folded)
    tokens = _INVERTED_TOKEN_RE.findall(_CAMEL_CASE_BOUNDARY_RE.sub(" ", folded))
    if not tokens:
        return True
    descriptive_alpha_words = [
        tok
        for tok in tokens
        if tok.isalpha() and len(tok) >= 4 and tok not in GENERIC_FILENAME_TOKENS
    ]
    return len(descriptive_alpha_words) < 2


def sanitize_smart_title_filename(
    raw_title: str,
    original_filename: str,
    *,
    max_stem_length: int = DEFAULT_SMART_TITLE_MAX_STEM_LENGTH,
) -> str | None:
    """Sanitize a proposed title into a safe lowercase ASCII kebab-case filename preserving original extension."""
    if not isinstance(raw_title, str) or not raw_title.strip():
        return None
    orig_path = PurePosixPath(original_filename.strip())
    orig_ext = orig_path.suffix.lower()
    if orig_ext and not _SAFE_EXTENSION_RE.match(orig_ext):
        return None

    candidate = raw_title.strip()
    if any(bad in candidate for bad in ("/", "\\", "..", "\x00", ":")):
        # Allow colons inside document titles ("Chapter 15: Assembly Language") by replacing with space
        if any(bad in candidate for bad in ("/", "\\", "..", "\x00")):
            return None
        candidate = candidate.replace(":", " ")

    # Strip matching extension if LLM accidentally echoed it
    if orig_ext and candidate.lower().endswith(orig_ext):
        candidate = candidate[: -len(orig_ext)]

    folded = _fold_diacritics(candidate)
    folded = _CPP_LANG_TOKEN_RE.sub("cpp", folded)
    folded = _CSHARP_LANG_TOKEN_RE.sub("csharp", folded)
    slug = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")
    if not slug or len(slug) < 3 or slug in GENERIC_REJECTED_TITLES or _is_windows_reserved_stem(slug):
        return None

    if len(slug) > max_stem_length:
        cut = slug[:max_stem_length]
        if "-" in cut and len(cut.rsplit("-", 1)[0]) >= 12:
            cut = cut.rsplit("-", 1)[0]
        slug = cut.rstrip("-")
    if not slug or slug in GENERIC_REJECTED_TITLES or _is_windows_reserved_stem(slug):
        return None
    return f"{slug}{orig_ext}"


def synthesize_heuristic_smart_filename(
    original_filename: str,
    extracted_title: str,
    *,
    max_filename_length: int = DEFAULT_MAX_FILENAME_LENGTH,
    max_stem_length: int = DEFAULT_SMART_TITLE_MAX_STEM_LENGTH,
) -> str:
    """Synthesize a descriptive kebab-case filename from extracted Page 1 / Slide 1 title when stem is cryptic."""
    baseline = propose_clean_filename(original_filename, max_length=max_filename_length)
    orig_path = PurePosixPath(original_filename.strip())
    orig_ext = orig_path.suffix.lower()
    orig_stem = orig_path.stem.strip()
    if not extracted_title or not _is_cryptic_or_generic_stem(orig_stem):
        return baseline

    clean_title_file = sanitize_smart_title_filename(
        extracted_title,
        original_filename,
        max_stem_length=max_stem_length,
    )
    if clean_title_file is None:
        return baseline

    title_slug = PurePosixPath(clean_title_file).stem
    base_stem = PurePosixPath(baseline).stem

    # Strip redundant chapter/lecture number prefix from title if original stem already starts with it
    orig_num_match = _CHAPTER_NUM_PREFIX_RE.match(base_stem)
    title_num_match = _CHAPTER_NUM_PREFIX_RE.match(title_slug)
    trimmed_title_slug = title_slug
    if (
        orig_num_match
        and title_num_match
        and orig_num_match.group(1).lstrip("0") == title_num_match.group(1).lstrip("0")
    ):
        remainder = title_slug[title_num_match.end() :].strip("-")
        if remainder and len(remainder) >= 4:
            trimmed_title_slug = remainder

    if trimmed_title_slug == base_stem or trimmed_title_slug in base_stem:
        return baseline

    # Keep short identifying prefix (e.g. `ch15-coa11e`) + descriptive title (`assembly-language-and-related-topics`)
    if (
        base_stem
        and len(base_stem) <= 24
        and base_stem not in trimmed_title_slug
        and base_stem not in GENERIC_REJECTED_TITLES
    ):
        combined = f"{base_stem}-{trimmed_title_slug}"
    else:
        combined = trimmed_title_slug

    effective_stem_cap = min(max_stem_length, max(8, max_filename_length - len(orig_ext)))
    final_file = sanitize_smart_title_filename(
        combined,
        original_filename,
        max_stem_length=effective_stem_cap,
    )
    return final_file if final_file is not None else baseline


def _extract_pdf_title_and_snippet_bounded(path: Path, *, max_pages: int, max_chars: int) -> tuple[str, str]:
    """Read ONLY the first `max_pages` of a PDF, returning `(extracted_title, snippet)`."""
    _suppress_mupdf_diagnostics()
    selected_texts: list[str] = []
    title_candidates: list[str] = []
    total_len = 0
    with pymupdf.open(str(path)) as doc:
        meta_title = str((doc.metadata or {}).get("title") or "").strip()
        page_limit = min(len(doc), max_pages)
        for idx in range(page_limit):
            raw_text = _normalize_newlines(str(doc[idx].get_text("text"))).strip()
            if raw_text:
                if idx == 0:
                    title_candidates.extend(raw_text.splitlines()[:8])
                selected_texts.append(raw_text)
                total_len += len(raw_text) + 2
                if total_len >= max_chars:
                    break
        if meta_title:
            title_candidates.append(meta_title)
    snippet = "\n\n".join(selected_texts).strip()[:max_chars]
    return _select_best_document_title(title_candidates), snippet


def _extract_pdf_snippet_bounded(path: Path, *, max_pages: int, max_chars: int) -> str:
    """Read ONLY the first `max_pages` of a PDF (stopping early at `max_chars`)."""
    _, snippet = _extract_pdf_title_and_snippet_bounded(path, max_pages=max_pages, max_chars=max_chars)
    return snippet


def _extract_pptx_slide_title_placeholders(root: ET.Element) -> list[str]:
    """Extract text from Slide 1 title/ctrTitle/subTitle placeholder shapes in order."""
    sp_tag = f"{{{_PPTX_NS}}}sp"
    ph_tag = f"{{{_PPTX_NS}}}ph"
    titles: list[str] = []
    for sp in root.iter(sp_tag):
        ph = sp.find(f".//{ph_tag}")
        if ph is None:
            continue
        ph_type = ph.attrib.get("type", "").lower()
        if ph_type in ("title", "ctrtitle", "subtitle"):
            blocks = _extract_drawingml_blocks(sp)
            for block in blocks:
                if block.strip():
                    titles.append(block.strip())
    return titles


def _extract_pptx_title_and_snippet_bounded(path: Path, *, max_pages: int, max_chars: int) -> tuple[str, str]:
    """Read ONLY the first `max_pages` slides of a PPTX archive, returning `(extracted_title, snippet)`."""
    with _open_safe_zip(path) as zf:
        slide_entries: list[tuple[int, Any]] = []
        for info in zf.infolist():
            match = _PPTX_SLIDE_RE.match(info.filename)
            if match:
                slide_entries.append((int(match.group(1)), info))
        slide_entries.sort(key=lambda item: item[0])
        selected_texts: list[str] = []
        title_candidates: list[str] = []
        remaining = 64 * 1024 * 1024
        total_len = 0
        for slide_idx, (_, info) in enumerate(slide_entries[:max_pages]):
            xml_bytes = _read_zip_member_bounded(zf, info, remaining_total_bytes=remaining)
            remaining -= len(xml_bytes)
            try:
                root = ET.fromstring(xml_bytes)
            except ET.ParseError as exc:
                raise OfficeExtractionError(f"Malformed PPTX slide XML '{info.filename}': {exc}") from exc
            blocks = _extract_drawingml_blocks(root)
            if slide_idx == 0:
                ph_titles = _extract_pptx_slide_title_placeholders(root)
                title_candidates.extend(ph_titles)
                title_candidates.extend(blocks[:8])
            slide_text = "\n".join(blocks).strip()
            if slide_text:
                selected_texts.append(slide_text)
                total_len += len(slide_text) + 2
                if total_len >= max_chars:
                    break
    snippet = "\n\n".join(selected_texts).strip()[:max_chars]
    return _select_best_document_title(title_candidates), snippet


def _extract_pptx_snippet_bounded(path: Path, *, max_pages: int, max_chars: int) -> str:
    """Read ONLY the first `max_pages` slides of a PPTX archive (Ring-1 ZIP-bomb protected)."""
    _, snippet = _extract_pptx_title_and_snippet_bounded(path, max_pages=max_pages, max_chars=max_chars)
    return snippet


def _extract_docx_title_and_snippet_bounded(path: Path, *, max_chars: int) -> tuple[str, str]:
    """Read ONLY the opening paragraphs of a DOCX up to `max_chars`, returning `(extracted_title, snippet)`."""
    with _open_safe_zip(path) as zf:
        doc_info = next((info for info in zf.infolist() if info.filename == "word/document.xml"), None)
        if doc_info is None:
            raise OfficeExtractionError(f"Missing word/document.xml in '{path.name}'.")
        xml_bytes = _read_zip_member_bounded(zf, doc_info)
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise OfficeExtractionError(f"Malformed DOCX XML in '{path.name}': {exc}") from exc
    t_tag = f"{{{_WORD_NS}}}t"
    p_tag = f"{{{_WORD_NS}}}p"
    pstyle_tag = f"{{{_WORD_NS}}}pStyle"
    val_attr = f"{{{_WORD_NS}}}val"
    selected_texts: list[str] = []
    heading_candidates: list[str] = []
    total_len = 0
    for p_elem in root.iter(p_tag):
        text = "".join(t.text for t in p_elem.iter(t_tag) if t.text).strip()
        if text:
            pstyle = p_elem.find(f".//{pstyle_tag}")
            if pstyle is not None:
                style_val = pstyle.attrib.get(val_attr, "").lower()
                if "title" in style_val or "heading1" in style_val or style_val == "heading 1":
                    heading_candidates.append(text)
            selected_texts.append(text)
            total_len += len(text) + 1
            if total_len >= max_chars:
                break
    snippet = "\n".join(selected_texts).strip()[:max_chars]
    title = _select_best_document_title(heading_candidates + selected_texts[:5])
    return title, snippet


def _extract_docx_snippet_bounded(path: Path, *, max_chars: int) -> str:
    """Read ONLY the opening paragraphs of a DOCX up to `max_chars` (Ring-1 ZIP-bomb protected)."""
    _, snippet = _extract_docx_title_and_snippet_bounded(path, max_chars=max_chars)
    return snippet


def _extract_text_title_from_snippet(raw_text: str, suffix: str) -> str:
    """Extract a heading, top docstring, or top comment line from Markdown/code/text snippets."""
    if not raw_text:
        return ""
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    if not lines:
        return ""
    candidates: list[str] = []
    if suffix == ".md":
        for line in lines[:10]:
            if line.startswith("#"):
                candidates.append(line.lstrip("#").strip())
    elif suffix in _CODE_TITLE_EXTENSIONS:
        joined_head = "\n".join(lines[:10])
        doc_match = re.search(r'(?:"""|\'\'\')(.+?)(?:"""|\'\'\')', joined_head, re.DOTALL)
        if doc_match:
            candidates.append(doc_match.group(1).strip().splitlines()[0])
        for line in lines[:6]:
            if line.startswith(("#", "//", "--", "/*")):
                candidates.append(line.lstrip("#/-* ").rstrip("*/ ").strip())
        # Never treat raw code syntax (import/class/def) as a document title.
        return _select_best_document_title(candidates)
    candidates.extend(lines[:4])
    return _select_best_document_title(candidates)


def extract_document_title_and_snippet(
    vault: VaultJail | Path | str,
    rel_path: str,
    *,
    max_pages: int = DEFAULT_MAX_SNIPPET_PAGES,
    max_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    parse_warnings: list[str] | None = None,
    fast_mode: bool = False,
    max_file_bytes: int | None = None,
) -> tuple[str, str]:
    """Extract `(extracted_title, snippet)` in a single bounded read-only pass."""
    if max_pages < 1:
        raise ValueError(f"max_pages must be >= 1; got {max_pages}.")
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1; got {max_chars}.")

    jail = vault if isinstance(vault, VaultJail) else VaultJail(vault)
    resolved = jail.resolve_path(rel_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Vault file not found: {rel_path}")

    suffix = resolved.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS and suffix not in _TEXT_LIKE_SNIPPET_EXTENSIONS:
        return "", ""

    if max_file_bytes is not None:
        effective_max_bytes = (
            max(max_file_bytes, FAST_DRY_RUN_MAX_OFFICE_ARCHIVE_BYTES)
            if fast_mode and suffix in (".pptx", ".docx")
            else max_file_bytes
        )
        try:
            file_size = resolved.stat().st_size
        except OSError as exc:
            reason = format_unreadable_file_reason(exc)
            if parse_warnings is not None:
                parse_warnings.append(reason)
            return "", ""
        if file_size > effective_max_bytes:
            return "", ""

    try:
        if suffix == ".pdf":
            return _extract_pdf_title_and_snippet_bounded(resolved, max_pages=max_pages, max_chars=max_chars)
        if suffix == ".pptx":
            effective_slides = max(max_pages, FAST_DRY_RUN_PPTX_SNIPPET_PAGES) if fast_mode else max_pages
            return _extract_pptx_title_and_snippet_bounded(
                resolved,
                max_pages=effective_slides,
                max_chars=max_chars,
            )
        if suffix == ".docx":
            return _extract_docx_title_and_snippet_bounded(resolved, max_chars=max_chars)
        if suffix == ".doc":
            pages = _extract_legacy_doc_fallback(resolved) if fast_mode else extract_pages(resolved)
            selected_texts = [text.strip() for _, text in pages[:max_pages] if text and text.strip()]
            joined = "\n\n".join(selected_texts).strip()[:max_chars]
            return _select_best_document_title(joined.splitlines()[:6]), joined
        if suffix in _TEXT_LIKE_SNIPPET_EXTENSIONS:
            read_limit = max(4096, max_chars * 2)
            with resolved.open("r", encoding="utf-8", errors="replace") as handle:
                raw_text = _normalize_newlines(handle.read(read_limit)).strip()
            snippet = raw_text[:max_chars]
            return _extract_text_title_from_snippet(snippet, suffix), snippet
        pages = extract_pages(resolved)
    except UNREADABLE_DOCUMENT_ERRORS as exc:
        reason = format_unreadable_file_reason(exc)
        logger.warning("Read-only snippet extraction skipped for '%s': %s", resolved.name, reason)
        if parse_warnings is not None:
            parse_warnings.append(reason)
        return "", ""

    selected_texts = [text.strip() for _, text in pages[:max_pages] if text and text.strip()]
    joined = "\n\n".join(selected_texts).strip()[:max_chars]
    return _select_best_document_title(joined.splitlines()[:6]), joined


def extract_content_snippet(
    vault: VaultJail | Path | str,
    rel_path: str,
    *,
    max_pages: int = DEFAULT_MAX_SNIPPET_PAGES,
    max_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    parse_warnings: list[str] | None = None,
    fast_mode: bool = False,
    max_file_bytes: int | None = None,
) -> str:
    """Extract a bounded read-only text snippet from a Vault-jailed file without parsing full heavy docs."""
    _, snippet = extract_document_title_and_snippet(
        vault,
        rel_path,
        max_pages=max_pages,
        max_chars=max_chars,
        parse_warnings=parse_warnings,
        fast_mode=fast_mode,
        max_file_bytes=max_file_bytes,
    )
    return snippet


def _tokenize_for_index(raw_text: str, *, expand_camel_and_suffix: bool = False) -> list[str]:
    """Tokenize text into folded O(tokens) lookup units preserving `c++`/`c#` symbols."""
    if not raw_text:
        return []
    prepared = _CAMEL_CASE_BOUNDARY_RE.sub(" ", raw_text) if expand_camel_and_suffix else raw_text
    folded = _fold_diacritics(prepared)
    return _INVERTED_TOKEN_RE.findall(folded)


@dataclass(frozen=True)
class CompiledTaxonomyIndex:
    """Pre-compiled O(tokens) inverted index across all canonical/custom topics."""

    slugs: tuple[str, ...]
    slug_set: frozenset[str]
    single_token_index: dict[str, tuple[tuple[str, float, str], ...]]
    phrase_by_first_token: dict[str, tuple[tuple[tuple[str, ...], str, float, str], ...]]
    symbol_substrings: tuple[tuple[str, str, float, str], ...]
    domain_to_slugs: dict[str, tuple[str, ...]]


def compile_taxonomy_index(
    taxonomy: Mapping[str, Mapping[str, float]],
) -> CompiledTaxonomyIndex:
    """Compile a normalized taxonomy into an O(tokens) inverted token + phrase index."""
    single_acc: dict[str, list[tuple[str, float, str]]] = {}
    phrase_acc: dict[str, list[tuple[tuple[str, ...], str, float, str]]] = {}
    symbol_acc: list[tuple[str, str, float, str]] = []
    domain_acc: dict[str, list[str]] = {}

    for slug, keywords in taxonomy.items():
        meta = TOPIC_METADATA_BY_SLUG.get(slug)
        if meta is not None and meta.domain != "general":
            domain_acc.setdefault(meta.domain, []).append(slug)
        if not keywords:
            continue
        for kw, weight in keywords.items():
            folded_kw = _fold_diacritics(kw).strip()
            if not folded_kw or weight <= 0.0:
                continue
            # Symbol-bearing literals like `std::`, `#include`, `vector<` stay in tiny substring list.
            if any(ch in folded_kw for ch in (":", "#", "<", ">")) and not folded_kw.endswith("#"):
                symbol_acc.append((folded_kw, slug, float(weight), kw))
                continue
            tokens = _INVERTED_TOKEN_RE.findall(folded_kw)
            if not tokens:
                symbol_acc.append((folded_kw, slug, float(weight), kw))
            elif len(tokens) == 1:
                single_acc.setdefault(tokens[0], []).append((slug, float(weight), kw))
            else:
                phrase_tuple = tuple(tokens)
                phrase_acc.setdefault(phrase_tuple[0], []).append((phrase_tuple, slug, float(weight), kw))

    return CompiledTaxonomyIndex(
        slugs=tuple(sorted(taxonomy.keys())),
        slug_set=frozenset(taxonomy.keys()),
        single_token_index={k: tuple(v) for k, v in single_acc.items()},
        phrase_by_first_token={k: tuple(v) for k, v in phrase_acc.items()},
        symbol_substrings=tuple(symbol_acc),
        domain_to_slugs={d: tuple(s) for d, s in domain_acc.items()},
    )


_DEFAULT_NORMALIZED_TAXONOMY: dict[str, dict[str, float]] = _normalize_taxonomy(None)
_DEFAULT_COMPILED_INDEX: CompiledTaxonomyIndex = compile_taxonomy_index(_DEFAULT_NORMALIZED_TAXONOMY)


def get_default_taxonomy_index() -> CompiledTaxonomyIndex:
    """Return the pre-compiled O(tokens) inverted index for the universal ~200-topic taxonomy."""
    return _DEFAULT_COMPILED_INDEX


def _resolve_compiled_index(
    taxonomy: TopicTaxonomyInput | CompiledTaxonomyIndex | None,
) -> CompiledTaxonomyIndex:
    if taxonomy is None:
        return _DEFAULT_COMPILED_INDEX
    if isinstance(taxonomy, CompiledTaxonomyIndex):
        return taxonomy
    if taxonomy is DEFAULT_TOPIC_TAXONOMY or taxonomy is _DEFAULT_NORMALIZED_TAXONOMY:
        return _DEFAULT_COMPILED_INDEX
    return compile_taxonomy_index(_normalize_taxonomy(taxonomy))


def _collect_token_matches(
    *,
    tokens: Sequence[str],
    folded_raw: str,
    index: CompiledTaxonomyIndex,
    expand_edition_suffix: bool,
    counts_by_slug_kw: dict[tuple[str, str], tuple[float, int]],
) -> None:
    """Scan a token sequence in O(len(tokens)) time against the inverted index."""
    single_idx = index.single_token_index
    phrase_idx = index.phrase_by_first_token
    n_tokens = len(tokens)

    for i, tok in enumerate(tokens):
        hits = single_idx.get(tok)
        if hits is None and len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            hits = single_idx.get(tok[:-1])
            if hits is None and len(tok) > 5 and tok.endswith("es"):
                hits = single_idx.get(tok[:-2])
        if hits is not None:
            for slug, weight, kw in hits:
                key = (slug, kw)
                prev = counts_by_slug_kw.get(key)
                counts_by_slug_kw[key] = (weight, 1) if prev is None else (prev[0], prev[1] + 1)

        if expand_edition_suffix and not tok.isalpha():
            # Handle universal edition/volume digit suffixes (e.g. `coa11e` -> `coa`, `kanji1` -> `kanji`).
            m_alpha = _ALPHA_DIGIT_SUFFIX_RE.match(tok)
            if m_alpha is not None:
                stem_tok = m_alpha.group(1)
                stem_hits = single_idx.get(stem_tok)
                if stem_hits is not None:
                    for slug, weight, kw in stem_hits:
                        key = (slug, kw)
                        prev = counts_by_slug_kw.get(key)
                        counts_by_slug_kw[key] = (weight, 1) if prev is None else (prev[0], prev[1] + 1)

        phrase_candidates = phrase_idx.get(tok)
        if phrase_candidates is not None:
            for phrase_tokens, slug, weight, kw in phrase_candidates:
                p_len = len(phrase_tokens)
                if i + p_len <= n_tokens and tuple(tokens[i : i + p_len]) == phrase_tokens:
                    key = (slug, kw)
                    prev = counts_by_slug_kw.get(key)
                    counts_by_slug_kw[key] = (weight, 1) if prev is None else (prev[0], prev[1] + 1)

    if folded_raw and index.symbol_substrings:
        for sym, slug, weight, kw in index.symbol_substrings:
            if sym in folded_raw:
                key = (slug, kw)
                prev = counts_by_slug_kw.get(key)
                counts_by_slug_kw[key] = (weight, 1) if prev is None else (prev[0], prev[1] + 1)


def _is_polysemous_only_matches(matched_terms: Sequence[str], filename_stem: str) -> bool:
    """Return True if filename/folder matches rely ONLY on polysemous/generic tokens or extension alone."""
    _ = filename_stem
    if not matched_terms:
        return True
    for raw_term in matched_terms:
        folded = _fold_diacritics(raw_term).strip()
        if not folded or folded.startswith("ext:"):
            continue
        if folded in POLYSEMOUS_TOKENS or folded in GENERIC_FILENAME_TOKENS:
            continue
        sub_tokens = _INVERTED_TOKEN_RE.findall(folded)
        if sub_tokens and all(
            tok in POLYSEMOUS_TOKENS or tok in GENERIC_FILENAME_TOKENS or tok.isdigit()
            for tok in sub_tokens
        ):
            continue
        return False
    return True


def _detect_dominant_language(filename_stem: str, file_ext: str) -> tuple[str | None, bool]:
    """Return `(dominant_lang_slug, from_extension)` for programming-language coherence."""
    ext_lower = file_ext.lower().strip()
    ext_lang = _LANG_EXTENSION_TO_TOPIC.get(ext_lower)
    if ext_lang is not None:
        return ext_lang, True

    if filename_stem:
        folded = _fold_diacritics(filename_stem)
        tokens = set(_INVERTED_TOKEN_RE.findall(_CAMEL_CASE_BOUNDARY_RE.sub(" ", folded)))
        if "python" in tokens or "pythonlearn" in tokens or "python3" in tokens or "pythonlearn" in folded:
            return "python", False
        if "java" in tokens and "javascript" not in tokens:
            return "java", False
    return None, False


def _score_taxonomy_raw(
    *,
    content_snippet: str,
    filename_stem: str,
    index: CompiledTaxonomyIndex,
    parent_folders: Sequence[str] = (),
    file_ext: str = "",
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Compute raw topic scores & matched keywords in O(tokens) time."""
    scores: dict[str, float] = {}
    matched_terms: dict[str, list[str]] = {}

    if content_snippet:
        folded_content = _fold_diacritics(content_snippet)
        content_tokens = _INVERTED_TOKEN_RE.findall(folded_content)
        content_hits: dict[tuple[str, str], tuple[float, int]] = {}
        _collect_token_matches(
            tokens=content_tokens,
            folded_raw=folded_content,
            index=index,
            expand_edition_suffix=False,
            counts_by_slug_kw=content_hits,
        )
        for (slug, kw), (weight, cnt) in content_hits.items():
            scores[slug] = scores.get(slug, 0.0) + weight * (1.0 + 0.25 * min(cnt - 1, 4))
            matched_terms.setdefault(slug, []).append(kw)

        if "sql" in index.slug_set and _SQL_QUERY_STRUCTURE_RE.search(folded_content):
            scores["sql"] = scores.get("sql", 0.0) + 4.5
            matched_terms.setdefault("sql", []).append("select..from..where")

    if filename_stem:
        folded_fn = _fold_diacritics(filename_stem)
        raw_fn_tokens = _INVERTED_TOKEN_RE.findall(folded_fn)
        fn_hits: dict[tuple[str, str], tuple[float, int]] = {}
        _collect_token_matches(
            tokens=raw_fn_tokens,
            folded_raw=folded_fn,
            index=index,
            expand_edition_suffix=True,
            counts_by_slug_kw=fn_hits,
        )
        if not (filename_stem.islower() and filename_stem.isalpha()):
            split_fn_tokens = _tokenize_for_index(filename_stem, expand_camel_and_suffix=True)
            if split_fn_tokens != raw_fn_tokens:
                _collect_token_matches(
                    tokens=split_fn_tokens,
                    folded_raw="",
                    index=index,
                    expand_edition_suffix=True,
                    counts_by_slug_kw=fn_hits,
                )
        for (slug, kw), (weight, _cnt) in fn_hits.items():
            scores[slug] = scores.get(slug, 0.0) + weight * FILENAME_KEYWORD_WEIGHT_MULTIPLIER
            hits_list = matched_terms.setdefault(slug, [])
            if kw not in hits_list:
                hits_list.append(kw)

    if parent_folders:
        joined_folders = " ".join(f for f in parent_folders if f and f.lower() not in _GENERIC_FOLDER_NAMES)
        if joined_folders:
            folded_folders = _fold_diacritics(joined_folders)
            raw_folder_tokens = _INVERTED_TOKEN_RE.findall(folded_folders)
            folder_hits: dict[tuple[str, str], tuple[float, int]] = {}
            _collect_token_matches(
                tokens=raw_folder_tokens,
                folded_raw=folded_folders,
                index=index,
                expand_edition_suffix=True,
                counts_by_slug_kw=folder_hits,
            )
            if not (joined_folders.islower() and joined_folders.isalpha()):
                split_folder_tokens = _tokenize_for_index(joined_folders, expand_camel_and_suffix=True)
                if split_folder_tokens != raw_folder_tokens:
                    _collect_token_matches(
                        tokens=split_folder_tokens,
                        folded_raw="",
                        index=index,
                        expand_edition_suffix=True,
                        counts_by_slug_kw=folder_hits,
                    )
            for (slug, kw), (weight, _cnt) in folder_hits.items():
                scores[slug] = scores.get(slug, 0.0) + weight * FOLDER_KEYWORD_WEIGHT_MULTIPLIER
                hits_list = matched_terms.setdefault(slug, [])
                if kw not in hits_list:
                    hits_list.append(kw)

    # Enforce programming-language extension & explicit filename coherence:
    # e.g. `.py` / `pythonlearn-*` files default to `python` unless a specialized CS/AI topic clearly wins,
    # and MUST NEVER be misclassified as a conflicting language like `java` or `cpp`.
    dominant_lang, from_ext = _detect_dominant_language(filename_stem, file_ext)
    if dominant_lang is not None and dominant_lang in index.slug_set:
        for conflicting in _CONFLICTING_LANG_SLUGS:
            if conflicting != dominant_lang:
                scores.pop(conflicting, None)
                matched_terms.pop(conflicting, None)
        if from_ext:
            scores[dominant_lang] = scores.get(dominant_lang, 0.0) + 4.5
            hits_list = matched_terms.setdefault(dominant_lang, [])
            ext_marker = f"ext:{file_ext.lower()}"
            if ext_marker not in hits_list:
                hits_list.append(ext_marker)

    return scores, matched_terms


def _score_taxonomy(
    *,
    content_snippet: str,
    filename_stem: str,
    taxonomy: Mapping[str, Mapping[str, float]] | CompiledTaxonomyIndex,
    parent_folders: Sequence[str] = (),
    file_ext: str = "",
) -> tuple[str, float, list[str]]:
    """Score folded content + filename + parent folders in O(tokens) using inverted index."""
    compiled = _resolve_compiled_index(taxonomy)
    scores, matched_terms = _score_taxonomy_raw(
        content_snippet=content_snippet,
        filename_stem=filename_stem,
        index=compiled,
        parent_folders=parent_folders,
        file_ext=file_ext,
    )

    if not scores:
        return DEFAULT_FALLBACK_TOPIC, 0.25, []

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_slug, best_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if best_score < 2.0:
        return DEFAULT_FALLBACK_TOPIC, 0.30, matched_terms.get(best_slug, [])

    strength = best_score / (best_score + 3.5)
    margin = (best_score - runner_up_score) / best_score if best_score > 0.0 else 0.0
    confidence = min(0.98, max(0.35, round(0.45 + 0.40 * strength + 0.13 * margin, 4)))
    return best_slug, confidence, matched_terms[best_slug][:6]


def classify_filename_fast_path(
    *,
    filename: str,
    rel_path: str,
    taxonomy: Mapping[str, Mapping[str, float]] | CompiledTaxonomyIndex | None = None,
    max_filename_length: int = DEFAULT_MAX_FILENAME_LENGTH,
    confidence_threshold: float = DEFAULT_FAST_PATH_CONFIDENCE_THRESHOLD,
    rename: bool = False,
) -> TopicProposal | None:
    """Zero-I/O O(tokens) fast-path classification purely from filename and parent folder signals.

    Returns a `TopicProposal` when filename/folder signals produce a confident, unambiguous match
    (without opening the file handle), or `None` when content inspection is needed (polysemous token,
    narrow score margin, or cryptic filename requiring title extraction when `rename=True`).
    """
    compiled = _resolve_compiled_index(taxonomy)
    dot_idx = filename.rfind(".")
    stem = filename[:dot_idx] if dot_idx > 0 else filename
    file_ext = filename[dot_idx:].lower() if dot_idx > 0 else ""

    # When smart renaming is enabled on a cryptic/generic filename, extract Page 1 / Slide 1 title!
    if rename and _is_cryptic_or_generic_stem(stem):
        return None

    parent_folders = _extract_parent_folder_tokens(rel_path) if "/" in rel_path or "\\" in rel_path else ()
    scores, matched_terms = _score_taxonomy_raw(
        content_snippet="",
        filename_stem=stem,
        index=compiled,
        parent_folders=parent_folders,
        file_ext=file_ext,
    )
    if not scores:
        return None

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    topic_slug, best_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if best_score < 2.0 or topic_slug == DEFAULT_FALLBACK_TOPIC:
        return None

    margin = (best_score - runner_up_score) / best_score if best_score > 0.0 else 0.0
    if runner_up_score > 0.0 and margin < DEFAULT_FAST_PATH_MIN_MARGIN:
        return None

    matched = matched_terms.get(topic_slug, [])[:6]
    if not matched or _is_polysemous_only_matches(matched, stem):
        return None

    strength = best_score / (best_score + 3.5)
    confidence = min(0.98, max(0.35, round(0.45 + 0.40 * strength + 0.13 * margin, 4)))
    if confidence < confidence_threshold:
        return None

    proposed_filename = propose_clean_filename(filename, max_length=max_filename_length)
    target_rel_path = build_organized_rel_path(topic_slug, proposed_filename)
    reason = f"Fast-path filename/folder match for '{topic_slug}': {', '.join(matched)}."
    return TopicProposal(
        confidence=confidence,
        proposed_filename=proposed_filename,
        reason=reason[:500],
        source_rel_path=rel_path,
        source_stage="deterministic",
        target_rel_path=target_rel_path,
        topic_slug=topic_slug,
    )


def _build_refinement_user_prompt(
    *,
    proposal: TopicProposal,
    content_snippet: str,
    allowed_topics: Sequence[str] | None,
) -> str:
    """Assemble Segments 2-5 in KV-cache-safe append-only order with sorted JSON keys."""
    metadata: dict[str, object] = {
        "current_confidence": proposal.confidence,
        "current_filename": proposal.proposed_filename,
        "current_topic_slug": proposal.topic_slug,
        "original_extension": PurePosixPath(proposal.source_rel_path).suffix.lower(),
        "source_rel_path": proposal.source_rel_path,
    }
    if allowed_topics:
        metadata["suggested_topics"] = sorted({str(t) for t in allowed_topics})

    sections = [
        f"[SCHEMA]\n{_FIXED_REFINEMENT_SCHEMA_SEGMENT}",
        f"[FILE_METADATA]\n{json.dumps(metadata, sort_keys=True)}",
        f"[CONTENT_SNIPPET]\n{content_snippet[:DEFAULT_MAX_SNIPPET_CHARS]}",
        "[GOAL]\nReturn a single valid TopicLLMRefinement JSON object.",
    ]
    return "\n\n".join(sections)


def _build_fallback_proposal(proposal: TopicProposal, *, detail: str) -> TopicProposal:
    """Fail closed gracefully back to the deterministic proposal."""
    reason = f"{proposal.reason} (LLM fallback: {detail})"
    if len(reason) > 500:
        reason = reason[:497] + "..."
    return proposal.model_copy(
        update={
            "reason": reason,
            "source_stage": "fallback",
        }
    )


def refine_with_local_llm(
    proposal: TopicProposal,
    *,
    content_snippet: str,
    llm_url: str,
    allowed_topics: Sequence[str] | None = None,
    min_confidence: float = DEFAULT_LLM_CONFIDENCE_THRESHOLD,
    force: bool = False,
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
    client: LlamaServerClient | None = None,
) -> TopicProposal:
    """Optionally refine a low-confidence TopicProposal via loopback-only local llama-server.

    Ring-1 Containment:
    - Always validates llm_url via validate_loopback_url before any short-circuit or I/O.
    - Fails closed gracefully back to the deterministic proposal if llama-server is offline
      or returns malformed/unsafe JSON.
    """
    validated_url = validate_loopback_url(llm_url)
    if client is not None:
        validate_loopback_url(client.base_url)

    if not force and proposal.confidence >= min_confidence:
        return proposal

    active_client = client or LlamaServerClient(
        base_url=validated_url,
        timeout_seconds=timeout_seconds,
    )
    user_prompt = _build_refinement_user_prompt(
        proposal=proposal,
        content_snippet=content_snippet,
        allowed_topics=allowed_topics,
    )

    try:
        raw_output = active_client.complete_json(
            system_prompt=TOPIC_REFINEMENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            grammar=TOPIC_REFINEMENT_GBNF,
            temperature=0.0,
            max_tokens=256,
        )
        parsed = json.loads(raw_output)
        refinement = TopicLLMRefinement.model_validate(parsed)

        clean_slug = _normalize_topic_slug(refinement.topic_slug)
        clean_filename = propose_clean_filename(refinement.proposed_filename)

        orig_ext = PurePosixPath(proposal.source_rel_path).suffix.lower()
        new_ext = PurePosixPath(clean_filename).suffix.lower()
        if orig_ext != new_ext:
            raise ValueError(f"LLM altered file extension from '{orig_ext}' to '{new_ext}'.")

        target_rel_path = build_organized_rel_path(clean_slug, clean_filename)
        return TopicProposal(
            confidence=refinement.confidence,
            proposed_filename=clean_filename,
            reason=refinement.reason,
            source_rel_path=proposal.source_rel_path,
            source_stage="local_llm",
            target_rel_path=target_rel_path,
            topic_slug=clean_slug,
        )
    except (LlamaRuntimeError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        return _build_fallback_proposal(proposal, detail=str(exc))


def classify_file_topic(
    vault: VaultJail | Path | str,
    rel_path: str,
    *,
    taxonomy: TopicTaxonomyInput | None = None,
    max_pages: int = DEFAULT_MAX_SNIPPET_PAGES,
    max_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    max_filename_length: int = DEFAULT_MAX_FILENAME_LENGTH,
    llm_url: str | None = None,
    llm_confidence_threshold: float = DEFAULT_LLM_CONFIDENCE_THRESHOLD,
    force_llm: bool = False,
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
    parse_warnings: list[str] | None = None,
    fast_path: bool = True,
    fast_mode: bool = False,
    max_file_bytes: int | None = None,
    rename: bool = False,
) -> TopicProposal:
    """Classify a Vault-jailed file using filename/folder fast-path first, then bounded content extraction."""
    if llm_url is not None:
        validate_loopback_url(llm_url)

    jail = vault if isinstance(vault, VaultJail) else VaultJail(vault)
    resolved = jail.resolve_path(rel_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Vault file not found: {rel_path}")

    source_rel_path = jail.to_rel_path(resolved)
    compiled_index = _resolve_compiled_index(taxonomy)

    if fast_path and not force_llm:
        fast_proposal = classify_filename_fast_path(
            filename=resolved.name,
            rel_path=source_rel_path,
            taxonomy=compiled_index,
            max_filename_length=max_filename_length,
            rename=rename,
        )
        if fast_proposal is not None:
            jail.resolve_path(fast_proposal.target_rel_path)
            return fast_proposal

    snippet = extract_content_snippet(
        jail,
        source_rel_path,
        max_pages=max_pages,
        max_chars=max_chars,
        parse_warnings=parse_warnings,
        fast_mode=fast_mode,
        max_file_bytes=max_file_bytes,
    )
    parent_folders = _extract_parent_folder_tokens(source_rel_path)
    topic_slug, confidence, matched = _score_taxonomy(
        content_snippet=snippet,
        filename_stem=resolved.stem,
        parent_folders=parent_folders,
        taxonomy=compiled_index,
        file_ext=resolved.suffix.lower(),
    )
    if rename:
        extracted_title = _extract_text_title_from_snippet(snippet, resolved.suffix.lower())
        proposed_filename = synthesize_heuristic_smart_filename(
            resolved.name,
            extracted_title,
            max_filename_length=max_filename_length,
        )
    else:
        proposed_filename = propose_clean_filename(resolved.name, max_length=max_filename_length)
    target_rel_path = build_organized_rel_path(topic_slug, proposed_filename)

    # Verify target_rel_path stays strictly inside VaultJail (Ring-1 invariant).
    jail.resolve_path(target_rel_path)

    if matched:
        reason = f"Deterministic content/filename match for '{topic_slug}': {', '.join(matched)}."
    else:
        reason = f"No strong deterministic topic keywords matched; defaulted to '{topic_slug}'."

    proposal = TopicProposal(
        confidence=confidence,
        proposed_filename=proposed_filename,
        reason=reason[:500],
        source_rel_path=source_rel_path,
        source_stage="deterministic",
        target_rel_path=target_rel_path,
        topic_slug=topic_slug,
    )

    if llm_url is not None and (force_llm or proposal.confidence < llm_confidence_threshold):
        return refine_with_local_llm(
            proposal,
            content_snippet=snippet,
            llm_url=llm_url,
            allowed_topics=list(compiled_index.slugs),
            min_confidence=llm_confidence_threshold,
            force=force_llm,
            timeout_seconds=llm_timeout_seconds,
        )

    return proposal


@dataclass
class BatchClassifiedItem:
    """Result record for a single file processed by `classify_files_batch`."""

    entry: ScannedFileEntry
    proposal: TopicProposal
    snippet: str = ""
    extracted_title: str = ""
    warnings: list[str] = field(default_factory=list)
    used_fast_path: bool = False


@dataclass
class BatchTopicClassificationResult:
    """Aggregate result for fast Dry-Run batch classification + optional batched LLM refinement."""

    items: list[BatchClassifiedItem]
    warnings: list[dict[str, str]]
    skipped_errors: list[dict[str, str]]
    llm_escalated_count: int = 0
    llm_cached_hits: int = 0
    llm_batches_done: int = 0
    llm_batches_total: int = 0
    cancelled: bool = False


def _needs_llm_escalation(
    proposal: TopicProposal,
    *,
    threshold: float = DEFAULT_LLM_ESCALATION_CONFIDENCE_THRESHOLD,
    rename: bool = False,
    original_stem: str = "",
) -> bool:
    """Return True iff a proposal is ambiguous or needs LLM title synthesis for a cryptic filename."""
    if proposal.topic_slug == DEFAULT_FALLBACK_TOPIC or proposal.confidence < threshold:
        return True
    if rename and original_stem and _is_cryptic_or_generic_stem(original_stem):
        return True
    return False


def _compact_snippet_for_batch(snippet: str, max_chars: int = DEFAULT_LLM_BATCH_SNIPPET_CHARS) -> str:
    collapsed = " ".join(snippet.split())
    return collapsed[:max_chars]


def build_batch_candidate_shortlist(
    batch_items: Sequence[BatchClassifiedItem],
    *,
    compiled_index: CompiledTaxonomyIndex | None = None,
    max_candidates: int = DEFAULT_LLM_SHORTLIST_SIZE,
) -> list[str]:
    """Select a compact Top-K shortlist (15-25 plausible topics + `general`) for one escalated LLM batch.

    Never dumps all ~200 topics into a single prompt or GBNF grammar.
    """
    index = _DEFAULT_COMPILED_INDEX if compiled_index is None else compiled_index
    non_general_all = [s for s in index.slugs if s != DEFAULT_FALLBACK_TOPIC]
    has_general = DEFAULT_FALLBACK_TOPIC in index.slug_set

    if len(non_general_all) <= max_candidates:
        shortlist = list(non_general_all)
        if has_general:
            shortlist.append(DEFAULT_FALLBACK_TOPIC)
        return sorted(set(shortlist))

    target_count = max(DEFAULT_LLM_SHORTLIST_MIN, min(int(max_candidates), DEFAULT_LLM_SHORTLIST_MAX))
    aggregate_scores: dict[str, float] = {}
    domain_scores: dict[str, float] = {}

    for item in batch_items:
        # Include any non-general weak heuristic guess first.
        if item.proposal.topic_slug != DEFAULT_FALLBACK_TOPIC and item.proposal.topic_slug in index.slug_set:
            aggregate_scores[item.proposal.topic_slug] = (
                aggregate_scores.get(item.proposal.topic_slug, 0.0) + 3.0
            )
        parent_folders = _extract_parent_folder_tokens(item.entry.rel_path)
        item_scores, _ = _score_taxonomy_raw(
            content_snippet=item.snippet,
            filename_stem=item.entry.abs_path.stem,
            index=index,
            parent_folders=parent_folders,
        )
        for slug, score in item_scores.items():
            if slug == DEFAULT_FALLBACK_TOPIC:
                continue
            aggregate_scores[slug] = aggregate_scores.get(slug, 0.0) + score
            meta = TOPIC_METADATA_BY_SLUG.get(slug)
            if meta is not None and meta.domain != "general":
                domain_scores[meta.domain] = domain_scores.get(meta.domain, 0.0) + score

    selected: list[str] = []
    seen: set[str] = set()

    def _add(slug: str) -> None:
        if slug == DEFAULT_FALLBACK_TOPIC or slug in seen or slug not in index.slug_set:
            return
        if len(selected) < target_count:
            selected.append(slug)
            seen.add(slug)

    # 1. Direct weak/partial token hits across the batch (highest score first).
    for slug, _ in sorted(aggregate_scores.items(), key=lambda kv: (-kv[1], kv[0])):
        _add(slug)

    # 2. Sibling topics from top-scoring academic domains across the batch.
    for domain_id, _ in sorted(domain_scores.items(), key=lambda kv: (-kv[1], kv[0])):
        for sibling_slug in index.domain_to_slugs.get(domain_id, ()):
            _add(sibling_slug)
            if len(selected) >= target_count:
                break
        if len(selected) >= target_count:
            break

    # 3. Round out with broad cross-discipline core topics.
    for fallback_slug in BROAD_SHORTLIST_FALLBACK_SLUGS:
        _add(fallback_slug)
        if len(selected) >= target_count:
            break

    # 4. Deterministic fill if custom taxonomy has different slugs.
    if len(selected) < target_count:
        for slug in non_general_all:
            _add(slug)
            if len(selected) >= target_count:
                break

    if has_general:
        selected.append(DEFAULT_FALLBACK_TOPIC)
    return sorted(set(selected))


def build_dynamic_batch_gbnf(shortlisted_slugs: Sequence[str], *, include_title: bool = False) -> str:
    """Build a single-line llama.cpp GBNF grammar restricting outputs strictly to shortlisted slugs.

    When `include_title=True`, emits a unified `{"0": {"topic": <slug>, "title": "<kebab-case>"}, ...}` grammar
    so topic refinement and smart filename synthesis happen in ONE batched LLM round-trip.
    """
    safe_slugs: list[str] = []
    seen: set[str] = set()
    for raw in shortlisted_slugs:
        try:
            slug = _normalize_topic_slug(raw)
        except ValueError:
            continue
        if slug not in seen:
            seen.add(slug)
            safe_slugs.append(slug)
    if DEFAULT_FALLBACK_TOPIC not in seen:
        safe_slugs.append(DEFAULT_FALLBACK_TOPIC)
    safe_slugs.sort()
    topic_alts = " | ".join(f'"\\"{slug}\\""' for slug in safe_slugs)
    if include_title:
        return "\n".join(
            [
                r'root ::= "{" ws ( pair ( ws "," ws pair )* )? ws "}"',
                r'pair ::= "\"" [0-9]+ "\"" ws ":" ws item',
                (
                    r'item ::= "{" ws "\"topic\"" ws ":" ws topic ws "," ws "\"title\"" ws ":" ws title ws "}" '
                    r'| "{" ws "\"title\"" ws ":" ws title ws "," ws "\"topic\"" ws ":" ws topic ws "}"'
                ),
                f"topic ::= {topic_alts}",
                r'title ::= "\"" [a-z0-9] [a-z0-9\-]* "\""',
                r'ws ::= [ \t\n\r]*',
            ]
        )
    return "\n".join(
        [
            r'root ::= "{" ws ( pair ( ws "," ws pair )* )? ws "}"',
            r'pair ::= "\"" [0-9]+ "\"" ws ":" ws topic',
            f"topic ::= {topic_alts}",
            r'ws ::= [ \t\n\r]*',
        ]
    )


def _build_batch_llm_user_prompt(
    *,
    batch_items: Sequence[BatchClassifiedItem],
    allowed_topics: Sequence[str],
    include_title: bool = False,
) -> str:
    """Build a compact KV-cache-friendly JSON prompt for 10-15 ambiguous files."""
    compact_files = []
    for idx, item in enumerate(batch_items):
        parent_folder = PurePosixPath(item.entry.rel_path).parent.as_posix()
        if parent_folder == ".":
            parent_folder = ""
        file_obj: dict[str, str] = {
            "filename": item.entry.abs_path.name,
            "id": str(idx),
            "parent_folder": parent_folder,
            "snippet": _compact_snippet_for_batch(item.snippet),
        }
        if include_title and item.extracted_title:
            file_obj["extracted_title"] = item.extracted_title[:120]
        compact_files.append(file_obj)
    payload = {
        "allowed_topics": sorted({str(t) for t in allowed_topics}),
        "files": compact_files,
    }
    goal = (
        "[GOAL]\nReturn ONLY a JSON object mapping each string id to "
        '{"topic": "<allowed_slug>", "title": "<concise-kebab-case-title>"}.'
        if include_title
        else "[GOAL]\nReturn ONLY a JSON object mapping each string id to one slug in allowed_topics."
    )
    return f"[INPUT]\n{json.dumps(payload, sort_keys=True, ensure_ascii=False)}\n\n{goal}"


def _parse_batch_llm_json(raw_output: str) -> dict[str, tuple[str, str]]:
    """Parse strict JSON map `{"0": "topic"}` or `{"0": {"topic": "...", "title": "..."}}` from LLM output."""
    cleaned = raw_output.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
    if not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Batch LLM response must be a JSON object.")
    mapping: dict[str, tuple[str, str]] = {}
    for key, value in parsed.items():
        k = str(key).strip()
        if isinstance(value, str) and value.strip():
            mapping[k] = (value.strip(), "")
        elif isinstance(value, dict):
            raw_topic = value.get("topic")
            raw_title = value.get("title", "")
            if isinstance(raw_topic, str) and raw_topic.strip():
                title_str = raw_title.strip() if isinstance(raw_title, str) else ""
                mapping[k] = (raw_topic.strip(), title_str)
    return mapping


def _is_llm_connection_offline_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    markers = (
        "connection refused",
        "actively refused",
        "winerror 10061",
        "failed to establish a new connection",
        "urlopen error",
        "name or service not known",
    )
    return any(marker in msg for marker in markers)


def classify_files_batch(
    jail: VaultJail,
    entries: Sequence[ScannedFileEntry],
    *,
    taxonomy: TopicTaxonomyInput | None = None,
    max_filename_length: int = DEFAULT_MAX_FILENAME_LENGTH,
    rename: bool = False,
    use_llm: bool = False,
    llm_url: str | None = None,
    db_path: Path | str | None = None,
    cache_key_prefix: str = "",
    llm_batch_size: int = DEFAULT_LLM_BATCH_SIZE,
    llm_max_tokens: int | None = None,
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
    llm_escalation_threshold: float = DEFAULT_LLM_ESCALATION_CONFIDENCE_THRESHOLD,
    llm_client: LlamaServerClient | None = None,
    max_workers: int = DEFAULT_CLASSIFY_WORKERS,
    max_file_bytes: int = FAST_DRY_RUN_MAX_FILE_BYTES,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> BatchTopicClassificationResult:
    """Ultra-fast concurrent Dry-Run classifier with escalation-only batched local LLM & SQLite cache.

    Pipeline:
    1. Zero-I/O filename/parent-folder fast-path first (classifies obvious unambiguous files without opening handles).
    2. Bounded concurrent content extraction (page 1 / slide 1-2 / 4 KB, skipping files > 20 MB) for ambiguous
       or cryptic-rename files, extracting real document titles for smart renaming.
    3. Optional 5-layer Local LLM refinement (escalation-only, SQLite v3-200-smart cache, <=15-file JSON batches,
       unified topic+title when `rename=True`, temperature=0.0, max_tokens<=512, 15s/batch timeout,
       cooperative cancel, non-fatal fallback).
    """
    validated_llm_url: str | None = None
    if use_llm:
        if llm_url is None and llm_client is None:
            raise ValueError("llm_url or llm_client is required when use_llm=True.")
        target_url = llm_url if llm_url is not None else llm_client.base_url  # type: ignore[union-attr]
        validated_llm_url = validate_loopback_url(target_url)
        if llm_client is not None:
            validate_loopback_url(llm_client.base_url)

    compiled_index = _resolve_compiled_index(taxonomy)
    allowed_topic_set = compiled_index.slug_set
    cache_taxonomy_version = TAXONOMY_VERSION if taxonomy is None else f"custom-{len(compiled_index.slugs)}"

    total_files = len(entries)
    items_by_index: list[BatchClassifiedItem | None] = [None] * total_files
    warnings: list[dict[str, str]] = []
    skipped_errors: list[dict[str, str]] = []
    ambiguous_indices: list[int] = []
    processed_files = 0
    cancelled = False

    def _emit_progress(
        *,
        current_file: str = "",
        llm_escalated_count: int = 0,
        llm_cached_hits: int = 0,
        llm_batches_done: int = 0,
        llm_batches_total: int = 0,
    ) -> None:
        if on_progress is None:
            return
        on_progress(
            {
                "current_file": current_file,
                "llm_batches_done": llm_batches_done,
                "llm_batches_total": llm_batches_total,
                "llm_cached_hits": llm_cached_hits,
                "llm_escalated_count": llm_escalated_count,
                "processed_files": processed_files,
                "total_files": total_files,
            }
        )

    _emit_progress()

    # Stage 1A: Zero-I/O O(tokens) filename/folder fast-path on every entry.
    for idx, entry in enumerate(entries):
        if cancel_event is not None and cancel_event.is_set():
            cancelled = True
            break
        try:
            fast_prop = classify_filename_fast_path(
                filename=entry.abs_path.name,
                rel_path=entry.rel_path,
                taxonomy=compiled_index,
                max_filename_length=max_filename_length,
                rename=rename,
            )
        except ValueError as exc:
            skipped_errors.append({"path": entry.rel_path, "reason": format_unreadable_file_reason(exc)})
            processed_files += 1
            continue

        if fast_prop is not None:
            items_by_index[idx] = BatchClassifiedItem(
                entry=entry,
                proposal=fast_prop,
                snippet="",
                extracted_title="",
                warnings=[],
                used_fast_path=True,
            )
            processed_files += 1
        else:
            ambiguous_indices.append(idx)

    if processed_files > 0:
        _emit_progress(current_file=entries[min(processed_files - 1, total_files - 1)].rel_path if total_files else "")

    # Stage 1B: Concurrent bounded page-1 / slide 1-2 / 4KB content extraction for ambiguous or cryptic-rename files.
    def _classify_ambiguous_worker(entry: ScannedFileEntry) -> tuple[BatchClassifiedItem | None, str | None]:
        parse_warns: list[str] = []
        try:
            snippet = extract_content_snippet(
                jail,
                entry.rel_path,
                max_pages=FAST_DRY_RUN_SNIPPET_PAGES,
                max_chars=FAST_DRY_RUN_SNIPPET_CHARS,
                parse_warnings=parse_warns,
                fast_mode=True,
                max_file_bytes=max_file_bytes,
            )
            suffix = entry.abs_path.suffix.lower()
            extracted_title = _extract_text_title_from_snippet(snippet, suffix)
            parent_folders = _extract_parent_folder_tokens(entry.rel_path)
            topic_slug, confidence, matched = _score_taxonomy(
                content_snippet=snippet,
                filename_stem=entry.abs_path.stem,
                parent_folders=parent_folders,
                taxonomy=compiled_index,
                file_ext=suffix,
            )
            if rename:
                proposed_filename = synthesize_heuristic_smart_filename(
                    entry.abs_path.name,
                    extracted_title,
                    max_filename_length=max_filename_length,
                )
            else:
                proposed_filename = propose_clean_filename(entry.abs_path.name, max_length=max_filename_length)
            target_rel_path = build_organized_rel_path(topic_slug, proposed_filename)
            jail.resolve_path(target_rel_path)
            if matched:
                reason = f"Deterministic content/filename match for '{topic_slug}': {', '.join(matched)}."
            else:
                reason = f"No strong deterministic topic keywords matched; defaulted to '{topic_slug}'."
            proposal = TopicProposal(
                confidence=confidence,
                proposed_filename=proposed_filename,
                reason=reason[:500],
                source_rel_path=entry.rel_path,
                source_stage="deterministic",
                target_rel_path=target_rel_path,
                topic_slug=topic_slug,
            )
            return (
                BatchClassifiedItem(
                    entry=entry,
                    proposal=proposal,
                    snippet=snippet,
                    extracted_title=extracted_title,
                    warnings=parse_warns,
                    used_fast_path=False,
                ),
                None,
            )
        except UNREADABLE_DOCUMENT_ERRORS as exc:
            return None, format_unreadable_file_reason(exc)

    if not cancelled and ambiguous_indices:
        worker_count = max(1, min(max_workers, len(ambiguous_indices)))
        chunk_size = max(worker_count * 2, 16)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            for start in range(0, len(ambiguous_indices), chunk_size):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                chunk_idxs = ambiguous_indices[start : start + chunk_size]
                futures = [executor.submit(_classify_ambiguous_worker, entries[i]) for i in chunk_idxs]
                for orig_idx, fut in zip(chunk_idxs, futures, strict=True):
                    entry = entries[orig_idx]
                    item, fatal_err = fut.result()
                    if fatal_err is not None:
                        skipped_errors.append({"path": entry.rel_path, "reason": fatal_err})
                    elif item is not None:
                        items_by_index[orig_idx] = item
                        if item.warnings:
                            warnings.append({"path": entry.rel_path, "reason": item.warnings[0]})
                    processed_files += 1
                _emit_progress(current_file=entries[chunk_idxs[-1]].rel_path)

    classified_items = [item for item in items_by_index if item is not None]

    # Stage 2: 5-Layer Local LLM Refinement (Escalation-Only + SQLite Cache + Compact Batched JSON).
    llm_escalated_count = 0
    llm_cached_hits = 0
    llm_batches_done = 0
    llm_batches_total = 0

    if use_llm and not cancelled and classified_items:
        escalated_items = [
            item
            for item in classified_items
            if _needs_llm_escalation(
                item.proposal,
                threshold=llm_escalation_threshold,
                rename=rename,
                original_stem=item.entry.abs_path.stem,
            )
        ]
        llm_escalated_count = len(escalated_items)

        def _cache_rel_key(entry: ScannedFileEntry) -> str:
            if cache_key_prefix:
                return f"{cache_key_prefix}::{entry.rel_path}"
            return entry.rel_path

        uncached_items: list[BatchClassifiedItem] = []
        if escalated_items and db_path is not None:
            lookup_keys = [
                (_cache_rel_key(item.entry), item.entry.mtime_ns, item.entry.size_bytes)
                for item in escalated_items
            ]
            cached_map = get_llm_topic_cache_smart_entries(
                db_path,
                lookup_keys,
                taxonomy_version=cache_taxonomy_version,
            )
            for item in escalated_items:
                key = (_cache_rel_key(item.entry), item.entry.mtime_ns, item.entry.size_bytes)
                cached = cached_map.get(key)
                if cached is not None:
                    cached_slug, cached_conf, cached_reason, cached_title = cached
                    try:
                        norm_slug = _normalize_topic_slug(cached_slug)
                    except ValueError:
                        uncached_items.append(item)
                        continue
                    if norm_slug in allowed_topic_set:
                        chosen_filename = item.proposal.proposed_filename
                        if rename and cached_title:
                            sanitized = sanitize_smart_title_filename(
                                cached_title,
                                item.entry.abs_path.name,
                                max_stem_length=DEFAULT_SMART_TITLE_MAX_STEM_LENGTH,
                            )
                            if sanitized is not None:
                                chosen_filename = sanitized
                        item.proposal = item.proposal.model_copy(
                            update={
                                "confidence": cached_conf,
                                "proposed_filename": chosen_filename,
                                "reason": cached_reason[:500],
                                "source_stage": "local_llm",
                                "target_rel_path": build_organized_rel_path(norm_slug, chosen_filename),
                                "topic_slug": norm_slug,
                            }
                        )
                        llm_cached_hits += 1
                    else:
                        uncached_items.append(item)
                else:
                    uncached_items.append(item)
        else:
            uncached_items = list(escalated_items)

        clamped_batch_size = max(1, min(int(llm_batch_size), MAX_LLM_BATCH_SIZE))
        batches = [
            uncached_items[i : i + clamped_batch_size]
            for i in range(0, len(uncached_items), clamped_batch_size)
        ]
        llm_batches_total = len(batches)
        _emit_progress(
            current_file=uncached_items[0].entry.rel_path if uncached_items else "",
            llm_escalated_count=llm_escalated_count,
            llm_cached_hits=llm_cached_hits,
            llm_batches_done=0,
            llm_batches_total=llm_batches_total,
        )

        if batches:
            active_client = llm_client or LlamaServerClient(
                base_url=validated_llm_url or "http://127.0.0.1:8080",
                timeout_seconds=llm_timeout_seconds,
            )
            max_cap = DEFAULT_LLM_BATCH_SMART_MAX_TOKENS if rename else DEFAULT_LLM_BATCH_MAX_TOKENS
            requested_tokens = max_cap if llm_max_tokens is None else int(llm_max_tokens)
            clamped_max_tokens = max(32, min(requested_tokens, max_cap))
            llm_offline_detected = False

            for batch_idx, batch in enumerate(batches):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break

                if llm_offline_detected:
                    for item in batch:
                        item.proposal = _build_fallback_proposal(
                            item.proposal,
                            detail="local llama-server offline",
                        )
                    llm_batches_done = batch_idx + 1
                    _emit_progress(
                        current_file=batch[-1].entry.rel_path,
                        llm_escalated_count=llm_escalated_count,
                        llm_cached_hits=llm_cached_hits,
                        llm_batches_done=llm_batches_done,
                        llm_batches_total=llm_batches_total,
                    )
                    continue

                batch_shortlist = build_batch_candidate_shortlist(
                    batch,
                    compiled_index=compiled_index,
                    max_candidates=DEFAULT_LLM_SHORTLIST_SIZE,
                )
                batch_shortlist_set = set(batch_shortlist)
                dynamic_gbnf = build_dynamic_batch_gbnf(batch_shortlist, include_title=rename)
                user_prompt = _build_batch_llm_user_prompt(
                    batch_items=batch,
                    allowed_topics=batch_shortlist,
                    include_title=rename,
                )
                try:
                    raw_output = active_client.complete_json(
                        system_prompt=TOPIC_BATCH_SMART_SYSTEM_PROMPT if rename else TOPIC_BATCH_SYSTEM_PROMPT,
                        user_prompt=user_prompt,
                        grammar=dynamic_gbnf,
                        temperature=0.0,
                        max_tokens=clamped_max_tokens,
                    )
                    topic_map = _parse_batch_llm_json(raw_output)
                except (LlamaRuntimeError, json.JSONDecodeError, ValueError, TimeoutError) as exc:
                    detail = str(exc)
                    logger.warning(
                        "Batched local LLM refinement failed for batch %d/%d (%s); falling back to heuristic.",
                        batch_idx + 1,
                        llm_batches_total,
                        detail,
                    )
                    if _is_llm_connection_offline_error(exc):
                        llm_offline_detected = True
                        warnings.append(
                            {
                                "path": "llama-server",
                                "reason": f"Local LLM không khả dụng (fallback heuristic): {detail[:200]}",
                            }
                        )
                    else:
                        warnings.append(
                            {
                                "path": f"llm-batch-{batch_idx + 1}",
                                "reason": (
                                    f"LLM batch {batch_idx + 1}/{llm_batches_total} "
                                    f"fallback heuristic: {detail[:200]}"
                                ),
                            }
                        )
                    for item in batch:
                        item.proposal = _build_fallback_proposal(item.proposal, detail=detail[:160])
                else:
                    cache_rows_to_write: list[tuple[str, int, int, str, float, str, str]] = []
                    for local_id, item in enumerate(batch):
                        parsed_entry = topic_map.get(str(local_id))
                        if parsed_entry is None:
                            item.proposal = _build_fallback_proposal(
                                item.proposal,
                                detail="missing id in LLM batch map",
                            )
                            continue
                        raw_slug, raw_title = parsed_entry
                        try:
                            norm_slug = _normalize_topic_slug(raw_slug)
                        except ValueError:
                            item.proposal = _build_fallback_proposal(
                                item.proposal,
                                detail=f"invalid slug '{raw_slug}'",
                            )
                            continue
                        if norm_slug not in allowed_topic_set or norm_slug not in batch_shortlist_set:
                            item.proposal = _build_fallback_proposal(
                                item.proposal,
                                detail=f"topic '{norm_slug}' not in shortlisted allowed_topics",
                            )
                            continue

                        chosen_filename = item.proposal.proposed_filename
                        cached_title_stem = ""
                        if rename and raw_title:
                            sanitized = sanitize_smart_title_filename(
                                raw_title,
                                item.entry.abs_path.name,
                                max_stem_length=DEFAULT_SMART_TITLE_MAX_STEM_LENGTH,
                            )
                            if sanitized is not None:
                                chosen_filename = sanitized
                                cached_title_stem = PurePosixPath(sanitized).stem

                        llm_conf = 0.82 if norm_slug != DEFAULT_FALLBACK_TOPIC else 0.55
                        llm_reason = f"Local LLM batched classification -> '{norm_slug}'."
                        item.proposal = item.proposal.model_copy(
                            update={
                                "confidence": llm_conf,
                                "proposed_filename": chosen_filename,
                                "reason": llm_reason,
                                "source_stage": "local_llm",
                                "target_rel_path": build_organized_rel_path(norm_slug, chosen_filename),
                                "topic_slug": norm_slug,
                            }
                        )
                        if db_path is not None:
                            cache_rows_to_write.append(
                                (
                                    _cache_rel_key(item.entry),
                                    item.entry.mtime_ns,
                                    item.entry.size_bytes,
                                    norm_slug,
                                    llm_conf,
                                    llm_reason,
                                    cached_title_stem,
                                )
                            )
                    if db_path is not None and cache_rows_to_write:
                        put_llm_topic_cache_entries(
                            db_path,
                            cache_rows_to_write,
                            taxonomy_version=cache_taxonomy_version,
                        )

                llm_batches_done = batch_idx + 1
                _emit_progress(
                    current_file=batch[-1].entry.rel_path,
                    llm_escalated_count=llm_escalated_count,
                    llm_cached_hits=llm_cached_hits,
                    llm_batches_done=llm_batches_done,
                    llm_batches_total=llm_batches_total,
                )

    return BatchTopicClassificationResult(
        items=classified_items,
        warnings=warnings,
        skipped_errors=skipped_errors,
        llm_escalated_count=llm_escalated_count,
        llm_cached_hits=llm_cached_hits,
        llm_batches_done=llm_batches_done,
        llm_batches_total=llm_batches_total,
        cancelled=cancelled,
    )
