"""Isolated One-Way Outbound-Sanitized Academic Web Search Module (`deedy5/ddgs`).

Security & Privacy Invariants (Ring-1 Containment):
- All external web lookups are strictly isolated to this module (`scripts/arch_guard.py`).
- Zero file/Vault uploads, zero cookies, zero auth headers, zero cloud LLM SDKs.
- Outbound query sanitizer strips file paths, filenames, emails, URLs, long numeric/hex IDs,
  and local Vault references, capping outbound queries to <= 8 clean academic keywords (<= 80 chars).
- Unlimited searches (no 5/5 cap), tight bounded timeout (<= 4s for ddgs metasearch),
  multi-backend resilience via `deedy5/ddgs`, and graceful offline detection (`NO_INTERNET`).
"""

from __future__ import annotations

import concurrent.futures
import html
import ipaddress
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import OrderedDict
from collections.abc import Callable, Sequence
from html.parser import HTMLParser
from typing import Any

from lxml import html as lxml_html

from scholardesk.rag_schemas import WebPreviewResponse, WebSource

MAX_WEB_FETCHES_PER_SESSION: int | None = None  # Unlimited (5/5 cap removed)
MAX_OUTBOUND_KEYWORDS = 8
MAX_OUTBOUND_QUERY_CHARS = 80
DDGS_TIMEOUT_SECONDS = 4.0
DEFAULT_DDGS_MAX_RESULTS = 5
WEB_FETCH_TIMEOUT_SECONDS = 4.0
MAX_RESPONSE_BYTES = 256 * 1024  # 256 KiB hard ceiling
MAX_SNIPPET_CHARS = 500
USER_AGENT = "ScholarDesk/0.3.0 (Offline-First-Academic-Study-Assistant; ReadOnly)"

# Stage 2: 3-Layer Agentic Deep WebFetch constants
DEEP_FETCH_MAX_PAGES = 3
DEEP_FETCH_PER_URL_TIMEOUT_SECONDS = 2.5
DEEP_FETCH_OVERALL_BUDGET_SECONDS = 3.5
DEEP_FETCH_MAX_BYTES = 256 * 1024  # 256 KiB hard ceiling per page
DEEP_FETCH_MAX_CHARS_PER_PAGE = 1800
DEEP_FETCH_MAX_TOTAL_CHARS = 4500
DEEP_FETCH_MIN_READABLE_CHARS = 120
DEEP_FETCH_MAX_REDIRECTS = 3
DEEP_FETCH_CACHE_TTL_SECONDS = 15 * 60.0  # 15 minutes
DEEP_FETCH_CACHE_MAX_ENTRIES = 128
LEGACY_FALLBACK_BUDGET_SECONDS = 3.0
LEGACY_FALLBACK_PER_CALL_TIMEOUT_SECONDS = 2.5

_ALLOWED_PAGE_CONTENT_TYPES: frozenset[str] = frozenset(
    {
        "text/html",
        "text/plain",
        "application/xhtml+xml",
    }
)
_BLOCKED_BINARY_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".zip",
    ".exe",
    ".mp4",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".bmp",
    ".tiff",
    ".mp3",
    ".wav",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".rar",
    ".7z",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".iso",
    ".dmg",
    ".msi",
    ".dll",
    ".bin",
    ".docx",
    ".pptx",
    ".xlsx",
    ".doc",
    ".ppt",
    ".xls",
)
_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata.google.internal",
    }
)
_BLOCKED_HOSTNAME_SUFFIXES: tuple[str, ...] = (
    ".local",
    ".internal",
    ".localhost",
    ".home.arpa",
)
_STRIP_HTML_TAGS: tuple[str, ...] = (
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
    "svg",
    "canvas",
    "button",
    "input",
    "select",
    "textarea",
    "template",
)

_PAGE_CACHE_LOCK = threading.Lock()
_PAGE_CACHE: OrderedDict[str, tuple[float, str]] = OrderedDict()

ALLOWED_WEB_DOMAINS: frozenset[str] = frozenset(
    {
        "en.wikipedia.org",
        "vi.wikipedia.org",
        "export.arxiv.org",
        "lite.duckduckgo.com",
    }
)
ORDERED_ALLOWED_DOMAINS: tuple[str, ...] = (
    "vi.wikipedia.org",
    "en.wikipedia.org",
    "export.arxiv.org",
    "lite.duckduckgo.com",
)

# Regexes for aggressive local/PII/path stripping BEFORE any keyword extraction.
_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'<>|]+")
_UNC_PATH_RE = re.compile(r"\\\\[^\s\"'<>|]+")
_POSIX_PATH_RE = re.compile(r"(?:^|(?<=\s))/(?:[^\s\"'<>|]+/)+[^\s\"'<>|]*")
_REL_PATH_RE = re.compile(r"\b(?:inbox|vault|_archive|[A-Za-z0-9_.-]+)/(?:[^\s\"'<>|]+)")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_FILENAME_RE = re.compile(
    r"\b[\w\-()]+\.(?:pdf|docx?|pptx?|xlsx?|csv|md|txt|ipynb|py|cpp|java|rs|ts|js|html|json|zip|gguf|db|sqlite3?|exe|dll)\b",
    re.IGNORECASE,
)
_HEX_OR_LONG_NUM_RE = re.compile(r"\b(?:0x[0-9a-f]{4,}|[0-9a-f]{10,}|\d{4,})\b", re.IGNORECASE)
_LOCAL_META_RE = re.compile(
    r"\b(?:vault|inbox|scholardesk|sdesk|lancedb|sqlite|localhost|127\.0\.0\.1|"
    r"trang\s+\d+|page\s+\d+|tài\s+liệu\s+(?:này|của\s+tôi|trong\s+máy)|"
    r"file\s+(?:này|của\s+tôi)|thư\s+mục\s+(?:này|của\s+tôi)|my\s+(?:file|document|vault|notes))\b",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+(?:[-+#][0-9A-Za-zÀ-ỹ]+)*")
_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "là",
        "gì",
        "như",
        "thế",
        "nào",
        "của",
        "trong",
        "và",
        "hoặc",
        "các",
        "những",
        "một",
        "cho",
        "về",
        "với",
        "tại",
        "sao",
        "hãy",
        "giải",
        "thích",
        "trình",
        "bày",
        "tôi",
        "bạn",
        "mình",
        "được",
        "không",
        "có",
        "này",
        "đó",
        "khi",
        "để",
        "từ",
        "theo",
        "hay",
        "nêu",
        "phân",
        "tích",
        "tóm",
        "tắt",
        "what",
        "is",
        "are",
        "was",
        "were",
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "to",
        "for",
        "with",
        "from",
        "by",
        "about",
        "how",
        "does",
        "do",
        "did",
        "why",
        "when",
        "where",
        "who",
        "explain",
        "describe",
        "summarize",
        "please",
        "tell",
        "me",
        "my",
        "this",
        "that",
        "these",
        "those",
        "and",
        "or",
    }
)

# Aspect / comparative intent tokens & bigrams preserved inside the outbound keyword budget
# so topic tokens NEVER crowd out "điểm yếu", "nhược điểm", "hạn chế", "disadvantages", etc.
_INTENT_SINGLE_TOKENS: frozenset[str] = frozenset(
    {
        "disadvantages",
        "disadvantage",
        "limitations",
        "limitation",
        "weaknesses",
        "weakness",
        "drawbacks",
        "drawback",
        "advantages",
        "advantage",
        "comparison",
        "compare",
        "pros",
        "cons",
        "vs",
        "versus",
        "nhược",
        "ưu",
    }
)
_INTENT_BIGRAMS: frozenset[tuple[str, str]] = frozenset(
    {
        ("điểm", "yếu"),
        ("nhược", "điểm"),
        ("hạn", "chế"),
        ("ưu", "điểm"),
        ("so", "sánh"),
        ("khác", "nhau"),
        ("độ", "phức"),
        ("diem", "yeu"),
        ("nhuoc", "diem"),
        ("han", "che"),
        ("uu", "diem"),
        ("so", "sanh"),
        ("khac", "nhau"),
    }
)


class WebFetchError(RuntimeError):
    """Base error raised by the isolated web_fetch module with machine-readable code."""

    def __init__(self, code: str, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class WebFetchDisabledError(WebFetchError):
    """Raised when one-way web fetch is disabled (default OFF)."""

    def __init__(self, message: str = "One-way web fetch is disabled in configuration.") -> None:
        super().__init__("WEB_FETCH_DISABLED", message, status_code=403)


class WebConfirmationRequiredError(WebFetchError):
    """Raised when POST /web/supplement is called without explicit confirmed=true."""

    def __init__(self, message: str = "Explicit human confirmation (confirmed=true) is required.") -> None:
        super().__init__("WEB_CONFIRMATION_REQUIRED", message, status_code=403)


class WebQuotaExceededError(WebFetchError):
    """Legacy error class retained for compatibility (default web lookup is unlimited)."""

    def __init__(
        self,
        message: str = "Session web fetch quota exhausted.",
    ) -> None:
        super().__init__("WEB_QUOTA_EXCEEDED", message, status_code=429)


class UnsafeOutboundQueryError(WebFetchError):
    """Raised when outbound query sanitization yields an empty or unsafe query."""

    def __init__(self, message: str = "Query cannot be safely sanitized into academic keywords.") -> None:
        super().__init__("UNSAFE_OUTBOUND_QUERY", message, status_code=400)


class DisallowedDomainError(WebFetchError):
    """Raised when an outbound URL targets any host outside ALLOWED_WEB_DOMAINS."""

    def __init__(self, domain: str) -> None:
        super().__init__(
            "DOMAIN_NOT_ALLOWLISTED",
            f"Domain '{domain}' is not in the read-only academic allowlist.",
            status_code=403,
        )


class WebOfflineError(WebFetchError):
    """Raised when network/DNS is unavailable for an allowlisted GET fetch."""

    def __init__(self, detail: str = "No internet connection or remote host unreachable.") -> None:
        super().__init__("NO_INTERNET", detail, status_code=503)


class UnsafeWebUrlError(WebFetchError):
    """Raised when a URL fails SSRF, scheme, credential, or binary-extension checks."""

    def __init__(self, detail: str) -> None:
        super().__init__("UNSAFE_WEB_URL", detail, status_code=403)


def _is_non_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address is loopback, private, link-local, multicast, reserved, or unspecified."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return bool(
        ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
        or not ip_obj.is_global
    )


def _try_parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    cleaned = host.strip().strip("[]")
    if not cleaned:
        return None
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        pass
    # Catch integer/hex/octal IPv4 encodings (e.g., 2130706433, 0x7f000001)
    if cleaned.isdigit():
        try:
            val = int(cleaned, 10)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
        except ValueError:
            pass
    if cleaned.lower().startswith("0x"):
        try:
            val = int(cleaned, 16)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
        except ValueError:
            pass
    return None


def validate_public_http_url(url: str, *, resolve_dns: bool = False) -> str:
    """SSRF-safe validator allowing ONLY public http:// or https:// non-binary page URLs."""
    if not isinstance(url, str) or not url.strip():
        raise UnsafeWebUrlError("URL must be a non-empty string.")
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\x00", "\r", "\n")):
        raise UnsafeWebUrlError("Control characters are forbidden in URLs.")

    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise UnsafeWebUrlError(f"Unsupported URL scheme '{scheme or '(empty)'}'; only http/https allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeWebUrlError("Embedded credentials in URL are forbidden.")

    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise UnsafeWebUrlError("URL is missing a valid hostname.")
    if host in _BLOCKED_HOSTNAMES or host.endswith(_BLOCKED_HOSTNAME_SUFFIXES):
        raise UnsafeWebUrlError(f"Blocked internal/local hostname '{host}'.")

    ip_literal = _try_parse_ip_literal(host)
    if ip_literal is not None:
        if _is_non_public_ip(ip_literal):
            raise UnsafeWebUrlError(f"Blocked non-public IP address '{host}'.")
    else:
        if "." not in host:
            raise UnsafeWebUrlError(f"Blocked single-label non-public hostname '{host}'.")
        if resolve_dns:
            try:
                addrinfos = socket.getaddrinfo(host, parsed.port or (443 if scheme == "https" else 80))
            except OSError as exc:
                raise WebOfflineError(f"DNS lookup failed for '{host}': {exc}") from exc
            if not addrinfos:
                raise UnsafeWebUrlError(f"DNS returned no addresses for '{host}'.")
            for info in addrinfos:
                sockaddr = info[4]
                if not sockaddr:
                    continue
                resolved_ip = _try_parse_ip_literal(str(sockaddr[0]))
                if resolved_ip is None or _is_non_public_ip(resolved_ip):
                    raise UnsafeWebUrlError(
                        f"Host '{host}' resolved to non-public IP '{sockaddr[0]}' (SSRF blocked)."
                    )

    path_lower = urllib.parse.unquote(parsed.path or "").lower()
    if any(path_lower.endswith(ext) for ext in _BLOCKED_BINARY_EXTENSIONS):
        raise UnsafeWebUrlError(f"Skipped binary/non-HTML URL path '{parsed.path}'.")

    return cleaned


def extract_readable_content(
    html_text: str,
    *,
    max_chars: int = DEEP_FETCH_MAX_CHARS_PER_PAGE,
) -> str:
    """Strip HTML boilerplate with lxml, prioritize <article>/<main>, and cap to <= max_chars."""
    if not isinstance(html_text, str) or not html_text.strip():
        return ""
    cap = max(64, int(max_chars))

    # Plain-text fast path (no HTML tags detected)
    if "<" not in html_text and ">" not in html_text:
        compact = "\n".join(line.strip() for line in html_text.splitlines() if line.strip())
        return compact[:cap].rstrip()

    try:
        doc = lxml_html.fromstring(html_text)
    except Exception:
        return _clean_text(html_text, max_chars=cap)

    # Remove noisy non-content elements in-place
    for tag in _STRIP_HTML_TAGS:
        for elem in list(doc.xpath(f".//{tag}")):
            parent = elem.getparent()
            if parent is not None:
                parent.remove(elem)

    # Strip common navigation/sidebar/Wikipedia chrome blocks
    noise_xpaths = (
        ".//*[@role='navigation' or @role='banner' or @role='contentinfo' or @role='complementary']",
        ".//*[contains(@class, 'mw-editsection') or contains(@class, 'navbox') "
        "or contains(@class, 'reflist') or contains(@class, 'toc')]",
    )
    for xp in noise_xpaths:
        try:
            for elem in list(doc.xpath(xp)):
                parent = elem.getparent()
                if parent is not None:
                    parent.remove(elem)
        except Exception:
            pass

    def _extract_blocks(root_elem: Any) -> str:
        lines: list[str] = []
        block_elements = root_elem.xpath(".//h1 | .//h2 | .//h3 | .//h4 | .//p | .//li | .//tr | .//pre")
        if block_elements:
            seen_lines: set[str] = set()
            for elem in block_elements:
                raw = " ".join(elem.itertext()).strip()
                compact = " ".join(raw.split())
                if not compact or compact in seen_lines:
                    continue
                seen_lines.add(compact)
                if elem.tag == "li":
                    lines.append(f"- {compact}")
                else:
                    lines.append(compact)
            joined = "\n".join(lines).strip()
            if joined:
                return joined
        fallback_text = " ".join(root_elem.itertext())
        return " ".join(fallback_text.split()).strip()

    # Prioritize <article>, <main>, or Wikipedia main content container
    preferred_roots = [
        *doc.xpath(".//article"),
        *doc.xpath(".//main"),
        *doc.xpath(".//*[@id='mw-content-text']"),
        *doc.xpath(".//*[contains(@class, 'mw-parser-output')]"),
    ]
    best_text = ""
    for candidate in preferred_roots:
        extracted = _extract_blocks(candidate)
        if len(extracted) >= DEEP_FETCH_MIN_READABLE_CHARS:
            best_text = extracted
            break
        if len(extracted) > len(best_text):
            best_text = extracted

    if len(best_text) < DEEP_FETCH_MIN_READABLE_CHARS:
        body_nodes = doc.xpath(".//body")
        body_root = body_nodes[0] if body_nodes else doc
        body_text = _extract_blocks(body_root)
        if len(body_text) > len(best_text):
            best_text = body_text

    if len(best_text) > cap:
        cut = best_text[:cap].rstrip()
        # Trim cleanly at last whitespace boundary if possible
        if " " in cut[max(0, cap - 120) :]:
            cut = cut.rsplit(" ", 1)[0].rstrip()
        return cut[:cap]
    return best_text


PageFetchFn = Callable[[str, float, int], tuple[str, bytes]]


def _is_allowed_content_type(content_type_header: str) -> bool:
    media_type = content_type_header.split(";", 1)[0].strip().lower()
    if not media_type:
        return True
    return media_type in _ALLOWED_PAGE_CONTENT_TYPES


def _build_primp_client(*, timeout_seconds: float = DEEP_FETCH_PER_URL_TIMEOUT_SECONDS) -> Any:
    """Build a cookieless, non-redirecting `primp.Client` compatible with primp 2.x and academic sites."""
    import primp

    bounded_timeout = max(0.5, min(float(timeout_seconds), DEEP_FETCH_PER_URL_TIMEOUT_SECONDS))
    return primp.Client(
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
            "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
        },
        cookie_store=False,
        follow_redirects=False,
        timeout=bounded_timeout,
    )


def _primp_fetch_public_page(
    url: str,
    timeout_seconds: float = DEEP_FETCH_PER_URL_TIMEOUT_SECONDS,
    max_bytes: int = DEEP_FETCH_MAX_BYTES,
) -> tuple[str, bytes]:
    """Read-only GET fetch via `primp` with per-hop SSRF validation, Content-Type check, and byte cap."""
    current_url = validate_public_http_url(url, resolve_dns=True)
    client = _build_primp_client(timeout_seconds=timeout_seconds)

    for _hop in range(DEEP_FETCH_MAX_REDIRECTS + 1):
        resp = client.get(current_url)
        status = int(resp.status_code)
        headers_lower = {str(k).lower(): str(v) for k, v in dict(resp.headers).items()}
        if status in (301, 302, 303, 307, 308):
            location = headers_lower.get("location", "").strip()
            if not location:
                raise WebFetchError("WEB_REDIRECT_ERROR", "Redirect response missing Location.", status_code=502)
            next_url = urllib.parse.urljoin(current_url, location)
            current_url = validate_public_http_url(next_url, resolve_dns=True)
            continue

        if status != 200:
            raise WebFetchError("WEB_HTTP_ERROR", f"Remote page returned HTTP {status}.", status_code=502)

        content_type = headers_lower.get("content-type", "")
        if not _is_allowed_content_type(content_type):
            raise UnsafeWebUrlError(f"Disallowed Content-Type '{content_type}'.")

        raw = bytes(resp.content[:max_bytes])
        return content_type, raw

    raise WebFetchError("WEB_REDIRECT_LIMIT", "Too many redirects while fetching web page.", status_code=502)


def _page_cache_get(url: str) -> str | None:
    now = time.monotonic()
    with _PAGE_CACHE_LOCK:
        entry = _PAGE_CACHE.get(url)
        if entry is None:
            return None
        expires_at, text = entry
        if now >= expires_at:
            _PAGE_CACHE.pop(url, None)
            return None
        _PAGE_CACHE.move_to_end(url)
        return text


def _page_cache_put(url: str, text: str) -> None:
    expires_at = time.monotonic() + DEEP_FETCH_CACHE_TTL_SECONDS
    with _PAGE_CACHE_LOCK:
        _PAGE_CACHE[url] = (expires_at, text)
        _PAGE_CACHE.move_to_end(url)
        while len(_PAGE_CACHE) > DEEP_FETCH_CACHE_MAX_ENTRIES:
            _PAGE_CACHE.popitem(last=False)


def fetch_clean_pages(
    sources: Sequence[WebSource],
    *,
    max_pages: int = DEEP_FETCH_MAX_PAGES,
    per_url_timeout: float = DEEP_FETCH_PER_URL_TIMEOUT_SECONDS,
    overall_budget_seconds: float = DEEP_FETCH_OVERALL_BUDGET_SECONDS,
    max_bytes: int = DEEP_FETCH_MAX_BYTES,
    max_chars_per_page: int = DEEP_FETCH_MAX_CHARS_PER_PAGE,
    max_total_chars: int = DEEP_FETCH_MAX_TOTAL_CHARS,
    min_readable_chars: int = DEEP_FETCH_MIN_READABLE_CHARS,
    fetch_fn: PageFetchFn | None = None,
    use_cache: bool = True,
) -> tuple[list[WebSource], int]:
    """Concurrently deep-fetch top public URLs, extract clean text with lxml, and fall back to snippets."""
    if not sources:
        return [], 0

    bounded_max_pages = max(1, min(int(max_pages), DEEP_FETCH_MAX_PAGES))
    bounded_per_url = max(0.5, min(float(per_url_timeout), DEEP_FETCH_PER_URL_TIMEOUT_SECONDS))
    bounded_budget = max(0.5, min(float(overall_budget_seconds), DEEP_FETCH_OVERALL_BUDGET_SECONDS))
    bounded_bytes = max(1024, min(int(max_bytes), DEEP_FETCH_MAX_BYTES))
    bounded_page_chars = max(120, min(int(max_chars_per_page), DEEP_FETCH_MAX_CHARS_PER_PAGE))
    bounded_total_chars = max(bounded_page_chars, min(int(max_total_chars), DEEP_FETCH_MAX_TOTAL_CHARS))

    # Select up to `bounded_max_pages` distinct public URLs (SSRF-checked before scheduling)
    candidates: list[tuple[int, str]] = []
    seen_urls: set[str] = set()
    for idx, src in enumerate(sources):
        try:
            safe_url = validate_public_http_url(src.url, resolve_dns=False)
        except WebFetchError:
            continue
        if safe_url in seen_urls:
            continue
        seen_urls.add(safe_url)
        candidates.append((idx, safe_url))
        if len(candidates) >= bounded_max_pages:
            break

    extracted_by_index: dict[int, str] = {}
    to_fetch: list[tuple[int, str]] = []
    for idx, safe_url in candidates:
        if use_cache:
            cached = _page_cache_get(safe_url)
            if cached is not None:
                extracted_by_index[idx] = cached[:bounded_page_chars]
                continue
        to_fetch.append((idx, safe_url))

    active_fetch = fetch_fn if fetch_fn is not None else _primp_fetch_public_page

    def _fetch_one(target_url: str) -> str | None:
        try:
            content_type, raw_bytes = active_fetch(target_url, bounded_per_url, bounded_bytes)
            if not _is_allowed_content_type(content_type):
                return None
            decoded = bytes(raw_bytes[:bounded_bytes]).decode("utf-8", errors="replace")
            cleaned = extract_readable_content(decoded, max_chars=bounded_page_chars)
            if len(cleaned) < min_readable_chars:
                return None
            if use_cache:
                _page_cache_put(target_url, cleaned)
            return cleaned
        except Exception:
            return None

    if to_fetch:
        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(to_fetch), DEEP_FETCH_MAX_PAGES),
            thread_name_prefix="sdesk-webfetch",
        )
        try:
            future_map = {
                executor.submit(_fetch_one, safe_url): idx
                for idx, safe_url in to_fetch
            }
            done, not_done = concurrent.futures.wait(
                future_map.keys(),
                timeout=bounded_budget,
                return_when=concurrent.futures.ALL_COMPLETED,
            )
            for fut in not_done:
                fut.cancel()
            for fut in done:
                idx = future_map[fut]
                try:
                    text = fut.result(timeout=0.05)
                except Exception:
                    text = None
                if text:
                    extracted_by_index[idx] = text
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    # Apply total character budget across deep-fetched sources cleanly
    enriched: list[WebSource] = []
    deep_fetched_count = 0
    total_chars_used = 0
    for idx, src in enumerate(sources):
        page_text = extracted_by_index.get(idx)
        if page_text and total_chars_used < bounded_total_chars:
            remaining = bounded_total_chars - total_chars_used
            clipped = page_text[: min(bounded_page_chars, remaining)].rstrip()
            if len(clipped) >= min_readable_chars:
                total_chars_used += len(clipped)
                deep_fetched_count += 1
                enriched.append(
                    src.model_copy(update={"content": clipped, "deep_fetched": True})
                )
                continue
        enriched.append(src.model_copy(update={"content": None, "deep_fetched": False}))

    return enriched, deep_fetched_count


def sanitize_outbound_query(
    question: str,
    missing_aspects: Sequence[str] = (),
) -> str:
    """Strip paths, filenames, emails, IDs, and local terms; keep <= 8 academic keywords (<= 80 chars).

    Raises UnsafeOutboundQueryError if no clean academic keywords remain.
    """
    if not isinstance(question, str):
        raise UnsafeOutboundQueryError("Question must be a string.")

    # Never include Vault content/snippets; use only the user's question text (and concise fallback
    # if question itself is very short).
    raw_text = question.replace("\x00", " ").strip()
    if not raw_text and missing_aspects:
        raw_text = " ".join(str(item) for item in missing_aspects[:2] if isinstance(item, str))

    cleaned = _WINDOWS_PATH_RE.sub(" ", raw_text)
    cleaned = _UNC_PATH_RE.sub(" ", cleaned)
    cleaned = _POSIX_PATH_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    cleaned = _FILENAME_RE.sub(" ", cleaned)
    cleaned = _REL_PATH_RE.sub(" ", cleaned)
    cleaned = _HEX_OR_LONG_NUM_RE.sub(" ", cleaned)
    cleaned = _LOCAL_META_RE.sub(" ", cleaned)

    tokens = _TOKEN_RE.findall(cleaned)
    filtered_tokens: list[str] = []
    seen: set[str] = set()

    for tok in tokens:
        if len(tok) < 2:
            continue
        # Drop pure digits (e.g. student IDs, section numbers)
        if tok.isdigit():
            continue
        # Drop suspicious path-like or ID-like tokens with >= 4 digits
        if sum(ch.isdigit() for ch in tok) >= 4:
            continue
        key = tok.casefold()
        if key in _QUERY_STOPWORDS or key in seen:
            continue
        seen.add(key)
        filtered_tokens.append(tok)

    # Identify aspect/comparative intent tokens (single words or bigrams like "điểm yếu", "hạn chế", "so sánh")
    intent_indices: set[int] = set()
    lowered = [tok.casefold() for tok in filtered_tokens]
    for idx, key in enumerate(lowered):
        if key in _INTENT_SINGLE_TOKENS:
            intent_indices.add(idx)
        if idx + 1 < len(lowered) and (key, lowered[idx + 1]) in _INTENT_BIGRAMS:
            intent_indices.add(idx)
            intent_indices.add(idx + 1)

    # Budget <= MAX_OUTBOUND_KEYWORDS while guaranteeing intent words are NEVER truncated off the tail.
    if len(filtered_tokens) <= MAX_OUTBOUND_KEYWORDS:
        keywords = list(filtered_tokens)
    else:
        ordered_intent_idx = sorted(intent_indices)[: MAX_OUTBOUND_KEYWORDS - 1]
        reserved_set = set(ordered_intent_idx)
        topic_budget = max(1, MAX_OUTBOUND_KEYWORDS - len(reserved_set))
        chosen_idx: set[int] = set(reserved_set)
        topic_added = 0
        for idx in range(len(filtered_tokens)):
            if idx in reserved_set:
                continue
            if topic_added < topic_budget:
                chosen_idx.add(idx)
                topic_added += 1
        keywords = [filtered_tokens[idx] for idx in sorted(chosen_idx)]

    # Assemble within MAX_OUTBOUND_QUERY_CHARS at clean word boundaries, reserving space for intent tokens.
    kw_lower_set = {filtered_tokens[idx].casefold() for idx in intent_indices}
    intent_kws = [kw for kw in keywords if kw.casefold() in kw_lower_set]
    intent_chars_needed = sum(len(kw) for kw in intent_kws) + max(0, len(intent_kws) - 1)
    selected: list[str] = []
    total_len = 0
    remaining_intent_chars = intent_chars_needed
    remaining_intent_count = len(intent_kws)

    for kw in keywords:
        is_intent = kw.casefold() in kw_lower_set
        added_len = len(kw) + (1 if selected else 0)
        if is_intent:
            if total_len + added_len <= MAX_OUTBOUND_QUERY_CHARS:
                selected.append(kw)
                total_len += added_len
            elif not selected:
                selected.append(kw[:MAX_OUTBOUND_QUERY_CHARS])
                total_len = len(selected[0])
            remaining_intent_count = max(0, remaining_intent_count - 1)
            remaining_intent_chars = max(0, remaining_intent_chars - len(kw) - (1 if remaining_intent_count > 0 else 0))
        else:
            reserve = (remaining_intent_chars + 1) if remaining_intent_count > 0 else 0
            if total_len + added_len + reserve <= MAX_OUTBOUND_QUERY_CHARS:
                selected.append(kw)
                total_len += added_len
            elif not selected and remaining_intent_count == 0:
                selected.append(kw[:MAX_OUTBOUND_QUERY_CHARS])
                total_len = len(selected[0])

    result = " ".join(selected).strip()
    if len(result) < 2:
        raise UnsafeOutboundQueryError(
            "Không trích xuất được từ khóa học thuật an toàn sau khi lọc đường dẫn/tên tệp/dữ liệu cục bộ."
        )
    return result


def validate_allowlisted_url(url: str) -> str:
    """Strictly verify URL uses HTTPS, has no credentials, and targets ALLOWED_WEB_DOMAINS."""
    if not isinstance(url, str) or not url.strip():
        raise DisallowedDomainError("")
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme != "https":
        raise DisallowedDomainError(parsed.hostname or url)
    if parsed.username is not None or parsed.password is not None:
        raise DisallowedDomainError(parsed.hostname or url)
    host = (parsed.hostname or "").strip().lower()
    if host not in ALLOWED_WEB_DOMAINS:
        raise DisallowedDomainError(host)
    return url.strip()


class _AllowlistedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Ensure even HTTP 3xx redirects can NEVER escape ALLOWED_WEB_DOMAINS."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        validate_allowlisted_url(newurl)
        return urllib.request.Request(
            url=newurl,
            headers={
                "Accept": "application/json, application/atom+xml, text/html;q=0.8",
                "User-Agent": USER_AGENT,
            },
            method="GET",
        )


GetBytesFn = Callable[[str, float, int], bytes]
DdgsSearchFn = Callable[[str, int, float], list[dict[str, Any]]]


def _select_ddgs_region(query: str) -> str:
    """Choose a valid `<country>-<lang>` ddgs region so Wikipedia/web engines never resolve `wt.wikipedia.org`."""
    if _VIETNAMESE_DIACRITIC_RE.search(query):
        return "vn-vi"
    return "us-en"


def _is_ddgs_empty_error(exc: Exception) -> bool:
    """Return True when ddgs merely found zero results (not an offline/DNS/timeout error)."""
    msg = str(exc).lower()
    return "no results found" in msg and "dns" not in msg and "timed out" not in msg and "connect" not in msg


def _default_ddgs_search(
    query: str,
    max_results: int = DEFAULT_DDGS_MAX_RESULTS,
    timeout_seconds: float = DDGS_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Run zero-API-key metasearch via `deedy5/ddgs` with hard bounded timeout (<= 4s)."""
    bounded_timeout = max(1.0, min(float(timeout_seconds), DDGS_TIMEOUT_SECONDS))
    primary_region = _select_ddgs_region(query)
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise WebOfflineError("Thư viện tìm kiếm ddgs chưa được cài đặt.") from exc

    def _run_query() -> list[dict[str, Any]]:
        ddgs_timeout = max(1, min(3, int(round(bounded_timeout))))
        # Use a single fast multi-backend call (`bing,google,yahoo`) so we never stack
        # two serial 3s calls inside the 4.0s hard deadline.
        region = "us-en" if primary_region == "us-en" else primary_region
        with DDGS(timeout=ddgs_timeout) as client:
            try:
                raw = client.text(
                    query,
                    region=region,
                    safesearch="moderate",
                    max_results=max_results,
                    backend="bing,google,yahoo",
                )
                return list(raw) if raw else []
            except Exception as exc:
                if _is_ddgs_empty_error(exc):
                    return []
                raise

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="sdesk-ddgs")
    future = executor.submit(_run_query)
    try:
        return future.result(timeout=bounded_timeout)
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        raise WebOfflineError(f"Tìm kiếm Web (ddgs) quá thời gian chờ ({bounded_timeout:.1f}s).") from exc
    except WebFetchError:
        raise
    except Exception as exc:
        if _is_ddgs_empty_error(exc):
            return []
        raise WebOfflineError(f"Không thể tìm kiếm Web qua ddgs ({type(exc).__name__}: {exc}).") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _normalize_ddgs_results(
    raw_results: Sequence[dict[str, Any]],
    *,
    limit: int = DEFAULT_DDGS_MAX_RESULTS,
) -> list[WebSource]:
    """Convert raw `ddgs` result dicts into validated, deduplicated `WebSource` entries."""
    sources: list[WebSource] = []
    seen_urls: set[str] = set()
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        raw_url = str(item.get("href") or item.get("url") or "").strip()
        if not raw_url:
            continue
        parsed = urllib.parse.urlparse(raw_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            continue
        if raw_url in seen_urls:
            continue
        title = _clean_text(str(item.get("title") or parsed.hostname), max_chars=240)
        snippet = _clean_text(str(item.get("body") or item.get("snippet") or title), max_chars=MAX_SNIPPET_CHARS)
        if not title or not snippet:
            continue
        seen_urls.add(raw_url)
        domain = parsed.hostname.lower()[:128]
        sources.append(
            WebSource(
                title=title,
                domain=domain,
                url=raw_url[:1000],
                snippet=snippet,
            )
        )
        if len(sources) >= limit:
            break
    return sources


def http_get_allowlisted(
    url: str,
    timeout_seconds: float = WEB_FETCH_TIMEOUT_SECONDS,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> bytes:
    """Perform a strictly read-only HTTP GET to an allowlisted domain with timeout & byte cap."""
    safe_url = validate_allowlisted_url(url)
    request = urllib.request.Request(
        url=safe_url,
        headers={
            "Accept": "application/json, application/atom+xml, text/html;q=0.8",
            "User-Agent": USER_AGENT,
        },
        method="GET",
    )
    opener = urllib.request.build_opener(_AllowlistedRedirectHandler())
    try:
        with opener.open(request, timeout=timeout_seconds) as response:
            final_url = getattr(response, "geturl", lambda: safe_url)()
            if isinstance(final_url, str) and final_url:
                validate_allowlisted_url(final_url)
            raw = response.read(max_bytes + 1)
            return bytes(raw[:max_bytes])
    except DisallowedDomainError:
        raise
    except urllib.error.HTTPError as exc:
        raise WebFetchError(
            "WEB_HTTP_ERROR",
            f"Allowlisted source returned HTTP {exc.code}.",
            status_code=502,
        ) from exc
    except (urllib.error.URLError, socket.gaierror, TimeoutError, OSError) as exc:
        raise WebOfflineError(f"Không thể kết nối nguồn học thuật ({exc}).") from exc


def _clean_text(raw: str, max_chars: int = MAX_SNIPPET_CHARS) -> str:
    stripped = _HTML_TAG_RE.sub(" ", raw)
    unescaped = html.unescape(stripped)
    compact = " ".join(unescaped.split()).strip()
    if len(compact) > max_chars:
        return compact[: max_chars - 1].rstrip() + "…"
    return compact


class _DuckDuckGoLiteParser(HTMLParser):
    """Minimal read-only HTML parser for lite.duckduckgo.com search results."""

    def __init__(self) -> None:
        super().__init__()
        self.results: list[tuple[str, str, str]] = []
        self._in_link = False
        self._in_snippet = False
        self._current_href = ""
        self._current_title_parts: list[str] = []
        self._current_snippet_parts: list[str] = []
        self._pending_links: list[tuple[str, str]] = []
        self._snippets: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").lower()
        if tag == "a" and "result-link" in cls:
            self._in_link = True
            self._current_href = attr_map.get("href") or ""
            self._current_title_parts = []
        elif tag == "td" and "result-snippet" in cls:
            self._in_snippet = True
            self._current_snippet_parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_link:
            self._in_link = False
            title = _clean_text("".join(self._current_title_parts), max_chars=240)
            href = self._current_href.strip()
            if title and href:
                self._pending_links.append((title, href))
        elif tag == "td" and self._in_snippet:
            self._in_snippet = False
            snippet = _clean_text("".join(self._current_snippet_parts), max_chars=MAX_SNIPPET_CHARS)
            if snippet:
                self._snippets.append(snippet)

    def handle_data(self, data: str) -> None:
        if self._in_link:
            self._current_title_parts.append(data)
        elif self._in_snippet:
            self._current_snippet_parts.append(data)

    def collect(self, limit: int = 3) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        for idx, (title, href) in enumerate(self._pending_links[:limit]):
            snippet = self._snippets[idx] if idx < len(self._snippets) else title
            out.append((title, href, snippet))
        return out


def _fetch_wikipedia_sources(
    query: str,
    *,
    lang: str,
    get_fn: GetBytesFn,
    limit: int = 2,
) -> list[WebSource]:
    domain = "vi.wikipedia.org" if lang == "vi" else "en.wikipedia.org"
    encoded_q = urllib.parse.quote_plus(query)
    url = f"https://{domain}/w/rest.php/v1/search/page?q={encoded_q}&limit={limit}"
    raw = get_fn(url, WEB_FETCH_TIMEOUT_SECONDS, MAX_RESPONSE_BYTES)
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return []

    pages = parsed.get("pages") if isinstance(parsed, dict) else None
    if not isinstance(pages, list):
        return []

    sources: list[WebSource] = []
    for page in pages[:limit]:
        if not isinstance(page, dict):
            continue
        title = _clean_text(str(page.get("title") or ""), max_chars=240)
        key = str(page.get("key") or title.replace(" ", "_"))
        excerpt = _clean_text(
            str(page.get("excerpt") or page.get("description") or ""),
            max_chars=MAX_SNIPPET_CHARS,
        )
        if not title or not excerpt:
            continue
        article_url = f"https://{domain}/wiki/{urllib.parse.quote(key, safe='/_()-')}"
        sources.append(
            WebSource(
                title=title,
                domain=domain,
                url=article_url,
                snippet=excerpt,
            )
        )
    return sources


def _fetch_arxiv_sources(
    query: str,
    *,
    get_fn: GetBytesFn,
    limit: int = 2,
) -> list[WebSource]:
    encoded_q = urllib.parse.quote_plus(f"all:{query}")
    url = f"https://export.arxiv.org/api/query?search_query={encoded_q}&start=0&max_results={limit}"
    raw = get_fn(url, WEB_FETCH_TIMEOUT_SECONDS, MAX_RESPONSE_BYTES)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return []

    atom_ns = "{http://www.w3.org/2005/Atom}"
    sources: list[WebSource] = []
    for entry in root.findall(f"{atom_ns}entry")[:limit]:
        title_el = entry.find(f"{atom_ns}title")
        summary_el = entry.find(f"{atom_ns}summary")
        id_el = entry.find(f"{atom_ns}id")
        title = _clean_text(title_el.text or "", max_chars=240) if title_el is not None else ""
        snippet = _clean_text(summary_el.text or "", max_chars=MAX_SNIPPET_CHARS) if summary_el is not None else ""
        entry_url = (id_el.text or "").strip() if id_el is not None else "https://export.arxiv.org/"
        if not title or not snippet:
            continue
        sources.append(
            WebSource(
                title=title,
                domain="export.arxiv.org",
                url=entry_url[:1000],
                snippet=snippet,
            )
        )
    return sources


def _fetch_duckduckgo_lite_sources(
    query: str,
    *,
    get_fn: GetBytesFn,
    limit: int = 2,
) -> list[WebSource]:
    encoded_q = urllib.parse.quote_plus(query)
    url = f"https://lite.duckduckgo.com/lite/?q={encoded_q}"
    raw = get_fn(url, WEB_FETCH_TIMEOUT_SECONDS, MAX_RESPONSE_BYTES)
    parser = _DuckDuckGoLiteParser()
    parser.feed(raw.decode("utf-8", errors="replace"))
    sources: list[WebSource] = []
    for title, href, snippet in parser.collect(limit=limit):
        if href.startswith("//"):
            href = f"https:{href}"
        elif not href.startswith("http"):
            href = f"https://lite.duckduckgo.com{href if href.startswith('/') else '/'}"
        sources.append(
            WebSource(
                title=title,
                domain="lite.duckduckgo.com",
                url=href[:1000],
                snippet=snippet,
            )
        )
    return sources


class SessionWebQuotaTracker:
    """Thread-safe in-memory per-session web search counter (unlimited by default)."""

    def __init__(self, max_per_session: int | None = MAX_WEB_FETCHES_PER_SESSION) -> None:
        if max_per_session is not None and max_per_session < 1:
            raise ValueError("max_per_session must be None (unlimited) or >= 1.")
        self.max_per_session: int | None = int(max_per_session) if max_per_session is not None else None
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}

    @staticmethod
    def _normalize_key(session_id: str | None) -> str:
        cleaned = (session_id or "").strip()
        return cleaned if cleaned else "__default__"

    def used(self, session_id: str | None) -> int:
        key = self._normalize_key(session_id)
        with self._lock:
            return self._counts.get(key, 0)

    def remaining(self, session_id: str | None) -> int | None:
        if self.max_per_session is None:
            return None
        return max(0, self.max_per_session - self.used(session_id))

    def consume(self, session_id: str | None) -> int | None:
        """Atomically record 1 web search; returns None when unlimited or remaining count when capped."""
        key = self._normalize_key(session_id)
        with self._lock:
            current = self._counts.get(key, 0)
            if self.max_per_session is not None and current >= self.max_per_session:
                raise WebQuotaExceededError()
            self._counts[key] = current + 1
            if self.max_per_session is None:
                return None
            return self.max_per_session - (current + 1)


class WebFetchClient:
    """Isolated outbound-sanitized web search client powered by `deedy5/ddgs` (unlimited, <= 4s timeout)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_per_session: int | None = MAX_WEB_FETCHES_PER_SESSION,
        get_fn: GetBytesFn | None = None,
        ddgs_search_fn: DdgsSearchFn | None = None,
        page_fetch_fn: PageFetchFn | None = None,
        deep_fetch: bool = True,
        timeout_seconds: float = DDGS_TIMEOUT_SECONDS,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.quota = SessionWebQuotaTracker(max_per_session=max_per_session)
        self._explicit_get_fn = get_fn
        self._get_fn: GetBytesFn = get_fn if get_fn is not None else http_get_allowlisted
        self._ddgs_search_fn: DdgsSearchFn | None = ddgs_search_fn
        self._page_fetch_fn: PageFetchFn | None = page_fetch_fn
        self.deep_fetch: bool = bool(deep_fetch)
        self.timeout_seconds: float = max(1.0, min(float(timeout_seconds), DDGS_TIMEOUT_SECONDS))

    def preview(
        self,
        *,
        question: str,
        missing_aspects: Sequence[str] = (),
        session_id: str | None = None,
        local_satisfied: bool = False,
    ) -> WebPreviewResponse:
        """Zero-network preview checking toggle, local-priority guard, and outbound sanitizer."""
        remaining = self.quota.remaining(session_id)
        default_domains = (
            list(ORDERED_ALLOWED_DOMAINS)
            if (self._explicit_get_fn is not None and self._ddgs_search_fn is None)
            else ["ddgs (metasearch)"]
        )

        if not self.enabled:
            return WebPreviewResponse(
                allowed=False,
                sanitized_query="",
                target_domains=default_domains,
                remaining_quota=remaining,
                reason="WEB_FETCH_DISABLED: Tra cứu Web đang tắt trong cài đặt Hệ thống.",
            )

        if local_satisfied:
            return WebPreviewResponse(
                allowed=False,
                sanitized_query="",
                target_domains=default_domains,
                remaining_quota=remaining,
                reason="LOCAL_PRIORITY_SATISFIED: Tài liệu trong Vault đã trả lời đủ với độ tin cậy cao.",
            )

        if remaining is not None and remaining <= 0:
            max_q = self.quota.max_per_session
            return WebPreviewResponse(
                allowed=False,
                sanitized_query="",
                target_domains=default_domains,
                remaining_quota=0,
                reason=f"WEB_QUOTA_EXCEEDED: Đã dùng hết {max_q}/{max_q} lượt tra cứu Web.",
            )

        try:
            sanitized = sanitize_outbound_query(question, missing_aspects)
        except UnsafeOutboundQueryError as exc:
            return WebPreviewResponse(
                allowed=False,
                sanitized_query="",
                target_domains=default_domains,
                remaining_quota=remaining,
                reason=f"{exc.code}: {exc}",
            )

        domains = (
            self._select_target_domains(sanitized)
            if (self._explicit_get_fn is not None and self._ddgs_search_fn is None)
            else ["ddgs (metasearch)"]
        )
        return WebPreviewResponse(
            allowed=True,
            sanitized_query=sanitized,
            target_domains=domains,
            remaining_quota=remaining,
            reason="Sẵn sàng tra cứu Web không giới hạn bằng ddgs.",
        )

    @staticmethod
    def _select_target_domains(sanitized_query: str) -> list[str]:
        if _VIETNAMESE_DIACRITIC_RE.search(sanitized_query):
            return ["vi.wikipedia.org", "en.wikipedia.org", "export.arxiv.org", "lite.duckduckgo.com"]
        return ["en.wikipedia.org", "export.arxiv.org", "lite.duckduckgo.com"]

    def _run_legacy_allowlisted_search(
        self,
        clean_query: str,
        *,
        limit: int = 5,
        budget_seconds: float = LEGACY_FALLBACK_BUDGET_SECONDS,
    ) -> list[WebSource]:
        """Run allowlisted fallback APIs concurrently under a hard wall-clock budget (<= 3.0s)."""
        t_start = time.perf_counter()
        bounded_budget = max(0.5, min(float(budget_seconds), LEGACY_FALLBACK_BUDGET_SECONDS))
        per_call_timeout = min(LEGACY_FALLBACK_PER_CALL_TIMEOUT_SECONDS, bounded_budget)

        def _bounded_get(url: str, _timeout: float, max_bytes: int) -> bytes:
            return self._get_fn(url, min(_timeout, per_call_timeout), max_bytes)

        prefer_vi = bool(_VIETNAMESE_DIACRITIC_RE.search(clean_query))
        wiki_langs = ("vi", "en") if prefer_vi else ("en",)

        tasks: list[Callable[[], list[WebSource]]] = [
            (lambda lg=lang: _fetch_wikipedia_sources(clean_query, lang=lg, get_fn=_bounded_get, limit=2))
            for lang in wiki_langs
        ]
        tasks.append(lambda: _fetch_arxiv_sources(clean_query, get_fn=_bounded_get, limit=2))

        sources_by_idx: dict[int, list[WebSource]] = {}
        offline_errors: list[str] = []

        executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=len(tasks),
            thread_name_prefix="sdesk-legacy-web",
        )
        try:
            future_map = {executor.submit(fn): idx for idx, fn in enumerate(tasks)}
            done, not_done = concurrent.futures.wait(
                future_map.keys(),
                timeout=bounded_budget,
                return_when=concurrent.futures.ALL_COMPLETED,
            )
            for fut in not_done:
                fut.cancel()
            for fut in done:
                idx = future_map[fut]
                try:
                    sources_by_idx[idx] = fut.result(timeout=0.05)
                except WebOfflineError as exc:
                    offline_errors.append(str(exc))
                except WebFetchError:
                    pass
                except Exception:
                    pass
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        sources: list[WebSource] = []
        for idx in range(len(tasks)):
            sources.extend(sources_by_idx.get(idx, []))

        remaining = bounded_budget - (time.perf_counter() - t_start)
        if len(sources) < 2 and remaining > 0.35:
            ddg_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="sdesk-ddg-lite")
            ddg_fut = ddg_exec.submit(
                _fetch_duckduckgo_lite_sources,
                clean_query,
                get_fn=_bounded_get,
                limit=2,
            )
            try:
                sources.extend(ddg_fut.result(timeout=remaining))
            except WebOfflineError as exc:
                offline_errors.append(str(exc))
            except (WebFetchError, concurrent.futures.TimeoutError, TimeoutError):
                ddg_fut.cancel()
            except Exception:
                pass
            finally:
                ddg_exec.shutdown(wait=False, cancel_futures=True)

        if not sources and offline_errors:
            raise WebOfflineError(offline_errors[0])

        deduped: list[WebSource] = []
        seen_urls: set[str] = set()
        for src in sources:
            if src.url in seen_urls:
                continue
            seen_urls.add(src.url)
            deduped.append(src)
            if len(deduped) >= limit:
                break
        return deduped

    def _execute_search_with_timings(
        self,
        clean_query: str,
        *,
        max_results: int = DEFAULT_DDGS_MAX_RESULTS,
    ) -> tuple[list[WebSource], dict[str, int]]:
        t_search0 = time.perf_counter()
        # Legacy test path: explicit `get_fn` injected without `ddgs_search_fn`
        if self._explicit_get_fn is not None and self._ddgs_search_fn is None:
            sources = self._run_legacy_allowlisted_search(clean_query, limit=max_results)
            search_ms = max(0, int(round((time.perf_counter() - t_search0) * 1000.0)))
            return sources, {"search_ms": search_ms, "deep_fetch_ms": 0, "deep_fetched_count": 0}

        search_fn = self._ddgs_search_fn if self._ddgs_search_fn is not None else _default_ddgs_search
        try:
            raw_results = search_fn(clean_query, max_results, self.timeout_seconds)
        except WebFetchError:
            raise
        except (TimeoutError, socket.gaierror, OSError) as exc:
            raise WebOfflineError(f"Không thể kết nối Internet để tìm kiếm Web ({exc}).") from exc
        except Exception as exc:
            raise WebOfflineError(f"Tìm kiếm Web thất bại ({type(exc).__name__}: {exc}).") from exc

        sources = _normalize_ddgs_results(raw_results, limit=max_results)
        # If live ddgs was reachable but returned 0 hits, fall back concurrently to official Wikipedia/arXiv REST APIs.
        if not sources and self._ddgs_search_fn is None:
            try:
                sources = self._run_legacy_allowlisted_search(
                    clean_query,
                    limit=max_results,
                    budget_seconds=LEGACY_FALLBACK_BUDGET_SECONDS,
                )
            except WebFetchError:
                pass
        search_ms = max(0, int(round((time.perf_counter() - t_search0) * 1000.0)))

        # Stage 2: Deep-fetch clean page bodies concurrently under hard wall budget (<= 3.5s)
        deep_fetch_ms = 0
        deep_count = 0
        should_deep_fetch = (
            self.deep_fetch
            and bool(sources)
            and (self._page_fetch_fn is not None or self._ddgs_search_fn is None)
        )
        if should_deep_fetch:
            t_deep0 = time.perf_counter()
            sources, deep_count = fetch_clean_pages(
                sources,
                fetch_fn=self._page_fetch_fn,
            )
            deep_fetch_ms = max(0, int(round((time.perf_counter() - t_deep0) * 1000.0)))

        return sources, {
            "search_ms": search_ms,
            "deep_fetch_ms": deep_fetch_ms,
            "deep_fetched_count": deep_count,
        }

    def _execute_search(self, clean_query: str, *, max_results: int = DEFAULT_DDGS_MAX_RESULTS) -> list[WebSource]:
        sources, _timings = self._execute_search_with_timings(clean_query, max_results=max_results)
        return sources

    def search_auto_with_timings(
        self,
        *,
        question: str,
        missing_aspects: Sequence[str] = (),
        session_id: str | None = None,
        max_results: int = DEFAULT_DDGS_MAX_RESULTS,
        precomputed_query: str | None = None,
    ) -> tuple[list[WebSource], str, dict[str, int]]:
        """Automatic Web-First search returning `(sources, clean_query, stage_timings)`."""
        if not self.enabled:
            raise WebFetchDisabledError()
        raw_outbound = precomputed_query if (precomputed_query and precomputed_query.strip()) else question
        clean_query = sanitize_outbound_query(raw_outbound, missing_aspects)
        self.quota.consume(session_id)
        sources, timings = self._execute_search_with_timings(clean_query, max_results=max_results)
        return sources, clean_query, timings

    def search_auto(
        self,
        *,
        question: str,
        missing_aspects: Sequence[str] = (),
        session_id: str | None = None,
        max_results: int = DEFAULT_DDGS_MAX_RESULTS,
    ) -> tuple[list[WebSource], str]:
        """Automatic Web-First search for Zone 3 (sanitized, unlimited, <= 4s bounded timeout)."""
        sources, clean_query, _timings = self.search_auto_with_timings(
            question=question,
            missing_aspects=missing_aspects,
            session_id=session_id,
            max_results=max_results,
        )
        return sources, clean_query

    def fetch_with_timings(
        self,
        *,
        sanitized_query: str,
        confirmed: bool,
        session_id: str | None = None,
        max_results: int = DEFAULT_DDGS_MAX_RESULTS,
    ) -> tuple[list[WebSource], int | None, str, dict[str, int]]:
        """Execute confirmed outbound-sanitized web search returning per-stage timings."""
        if not self.enabled:
            raise WebFetchDisabledError()
        if confirmed is not True:
            raise WebConfirmationRequiredError()

        clean_query = sanitize_outbound_query(sanitized_query)
        remaining_after = self.quota.consume(session_id)
        sources, timings = self._execute_search_with_timings(clean_query, max_results=max_results)
        return sources, remaining_after, clean_query, timings

    def fetch(
        self,
        *,
        sanitized_query: str,
        confirmed: bool,
        session_id: str | None = None,
        max_results: int = DEFAULT_DDGS_MAX_RESULTS,
    ) -> tuple[list[WebSource], int | None, str]:
        """Execute outbound-sanitized web search after explicit confirmation (unlimited quota)."""
        sources, remaining_after, clean_query, _timings = self.fetch_with_timings(
            sanitized_query=sanitized_query,
            confirmed=confirmed,
            session_id=session_id,
            max_results=max_results,
        )
        return sources, remaining_after, clean_query
