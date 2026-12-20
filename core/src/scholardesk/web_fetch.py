"""Isolated One-Way Outbound-Sanitized Academic Web Fetch Module.

Security & Privacy Invariants (Ring-1 Containment):
- Default DISABLED (`enabled=False`); returns WEB_FETCH_DISABLED immediately when off.
- Strictly ONE-WAY HTTP GET ONLY to explicit academic/reference allowlisted domains:
    * en.wikipedia.org
    * vi.wikipedia.org
    * export.arxiv.org
    * lite.duckduckgo.com
- Zero HTTP POST/PUT/PATCH/DELETE, zero cookies, zero auth headers, zero file/Vault uploads.
- Outbound query sanitizer strips file paths, filenames, emails, URLs, long numeric/hex IDs,
  and local Vault references, capping outbound queries to <= 8 clean academic keywords (<= 80 chars).
- Hard-capped at 5 fetches per session (`MAX_WEB_FETCHES_PER_SESSION = 5`), 8s timeout, 256 KB
  response body ceiling, and graceful offline detection (`NO_INTERNET`).
"""

from __future__ import annotations

import html
import json
import re
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from html.parser import HTMLParser
from typing import Any

from scholardesk.rag_schemas import WebPreviewResponse, WebSource

MAX_WEB_FETCHES_PER_SESSION = 5
MAX_OUTBOUND_KEYWORDS = 8
MAX_OUTBOUND_QUERY_CHARS = 80
WEB_FETCH_TIMEOUT_SECONDS = 8.0
MAX_RESPONSE_BYTES = 256 * 1024  # 256 KiB hard ceiling
MAX_SNIPPET_CHARS = 500
USER_AGENT = "ScholarDesk/0.2.0 (Offline-First-Academic-Study-Assistant; ReadOnly)"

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
        "so",
        "sánh",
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
        "vs",
        "versus",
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
    """Raised when the per-session hard cap of 5 web fetches is exhausted."""

    def __init__(
        self,
        message: str = f"Session web fetch quota exhausted (max {MAX_WEB_FETCHES_PER_SESSION} per session).",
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
    keywords: list[str] = []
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
        keywords.append(tok)
        if len(keywords) >= MAX_OUTBOUND_KEYWORDS:
            break

    # Assemble within MAX_OUTBOUND_QUERY_CHARS at clean word boundaries.
    selected: list[str] = []
    total_len = 0
    for kw in keywords:
        added_len = len(kw) + (1 if selected else 0)
        if total_len + added_len > MAX_OUTBOUND_QUERY_CHARS:
            if not selected:
                selected.append(kw[:MAX_OUTBOUND_QUERY_CHARS])
            break
        selected.append(kw)
        total_len += added_len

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
    """Thread-safe in-memory per-session web fetch quota tracker (hard cap: 5/session)."""

    def __init__(self, max_per_session: int = MAX_WEB_FETCHES_PER_SESSION) -> None:
        if max_per_session < 1:
            raise ValueError("max_per_session must be >= 1.")
        self.max_per_session = int(max_per_session)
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

    def remaining(self, session_id: str | None) -> int:
        return max(0, self.max_per_session - self.used(session_id))

    def consume(self, session_id: str | None) -> int:
        """Atomically consume 1 quota slot and return remaining count, or raise WebQuotaExceededError."""
        key = self._normalize_key(session_id)
        with self._lock:
            current = self._counts.get(key, 0)
            if current >= self.max_per_session:
                raise WebQuotaExceededError()
            self._counts[key] = current + 1
            return self.max_per_session - (current + 1)


class WebFetchClient:
    """Strict opt-in one-way academic web fetcher (default OFF, GET-only, HITL-confirmed)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        max_per_session: int = MAX_WEB_FETCHES_PER_SESSION,
        get_fn: GetBytesFn = http_get_allowlisted,
    ) -> None:
        self.enabled: bool = bool(enabled)
        self.quota = SessionWebQuotaTracker(max_per_session=max_per_session)
        self._get_fn = get_fn

    def preview(
        self,
        *,
        question: str,
        missing_aspects: Sequence[str] = (),
        session_id: str | None = None,
        local_satisfied: bool = False,
    ) -> WebPreviewResponse:
        """Zero-network HITL preview checking toggle, local-priority guard, quota, and sanitizer."""
        remaining = self.quota.remaining(session_id)

        if not self.enabled:
            return WebPreviewResponse(
                allowed=False,
                sanitized_query="",
                target_domains=list(ORDERED_ALLOWED_DOMAINS),
                remaining_quota=remaining,
                reason="WEB_FETCH_DISABLED: Tra cứu Web 1 chiều đang tắt trong cài đặt Hệ thống.",
            )

        if local_satisfied:
            return WebPreviewResponse(
                allowed=False,
                sanitized_query="",
                target_domains=list(ORDERED_ALLOWED_DOMAINS),
                remaining_quota=remaining,
                reason="LOCAL_PRIORITY_SATISFIED: Tài liệu trong Vault đã trả lời đủ với độ tin cậy cao.",
            )

        if remaining <= 0:
            max_q = self.quota.max_per_session
            return WebPreviewResponse(
                allowed=False,
                sanitized_query="",
                target_domains=list(ORDERED_ALLOWED_DOMAINS),
                remaining_quota=0,
                reason=(
                    f"WEB_QUOTA_EXCEEDED: Đã dùng hết {max_q}/{max_q} "
                    "lượt tra cứu Web trong phiên này."
                ),
            )

        try:
            sanitized = sanitize_outbound_query(question, missing_aspects)
        except UnsafeOutboundQueryError as exc:
            return WebPreviewResponse(
                allowed=False,
                sanitized_query="",
                target_domains=list(ORDERED_ALLOWED_DOMAINS),
                remaining_quota=remaining,
                reason=f"{exc.code}: {exc}",
            )

        domains = self._select_target_domains(sanitized)
        return WebPreviewResponse(
            allowed=True,
            sanitized_query=sanitized,
            target_domains=domains,
            remaining_quota=remaining,
            reason="Sẵn sàng tra cứu 1 chiều qua HTTP GET sau khi bạn xác nhận.",
        )

    @staticmethod
    def _select_target_domains(sanitized_query: str) -> list[str]:
        if _VIETNAMESE_DIACRITIC_RE.search(sanitized_query):
            return ["vi.wikipedia.org", "en.wikipedia.org", "export.arxiv.org", "lite.duckduckgo.com"]
        return ["en.wikipedia.org", "export.arxiv.org", "lite.duckduckgo.com"]

    def fetch(
        self,
        *,
        sanitized_query: str,
        confirmed: bool,
        session_id: str | None = None,
    ) -> tuple[list[WebSource], int, str]:
        """Execute allowlisted GET-only fetch after explicit confirmation, re-sanitization, and quota check."""
        if not self.enabled:
            raise WebFetchDisabledError()
        if confirmed is not True:
            raise WebConfirmationRequiredError()

        # Always re-sanitize server-side so client tampering cannot smuggle paths/filenames/PII.
        clean_query = sanitize_outbound_query(sanitized_query)
        remaining_after = self.quota.consume(session_id)

        sources: list[WebSource] = []
        offline_errors: list[str] = []

        prefer_vi = bool(_VIETNAMESE_DIACRITIC_RE.search(clean_query))
        wiki_langs = ("vi", "en") if prefer_vi else ("en",)

        for lang in wiki_langs:
            try:
                sources.extend(_fetch_wikipedia_sources(clean_query, lang=lang, get_fn=self._get_fn, limit=2))
            except WebOfflineError as exc:
                offline_errors.append(str(exc))
            except WebFetchError:
                pass

        try:
            sources.extend(_fetch_arxiv_sources(clean_query, get_fn=self._get_fn, limit=2))
        except WebOfflineError as exc:
            offline_errors.append(str(exc))
        except WebFetchError:
            pass

        if len(sources) < 2:
            try:
                sources.extend(_fetch_duckduckgo_lite_sources(clean_query, get_fn=self._get_fn, limit=2))
            except WebOfflineError as exc:
                offline_errors.append(str(exc))
            except WebFetchError:
                pass

        if not sources and offline_errors:
            raise WebOfflineError(offline_errors[0])

        # Deduplicate sources by URL preserving order.
        deduped: list[WebSource] = []
        seen_urls: set[str] = set()
        for src in sources:
            if src.url in seen_urls:
                continue
            seen_urls.add(src.url)
            deduped.append(src)
            if len(deduped) >= 5:
                break

        return deduped, remaining_after, clean_query
