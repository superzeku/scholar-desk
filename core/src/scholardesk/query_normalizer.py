"""2-Layer Smart Input Preprocessor for ScholarDesk Q&A.

Layer 1 (0 ms deterministic):
- Cleans whitespace and duplicate punctuation.
- Expands standalone technical shorthand safely (`dp`, `lis`, `lcs`, `bfs`, `dfs`,
  `oop`, `dbms`, `cnn`, `rnn`, `rag`, `llm`).
- Detects unaccented Vietnamese / likely typos, ultra-short keyword fragments (<= 4 tokens),
  and polysemous academic terms lacking domain qualifiers (e.g. "quy hoạch động" without
  "thuật toán" / "dynamic programming").
- Skips Layer 2 completely (< 5 ms, 0 LLM calls) when the query is already clear and well-formed.

Layer 2 (conditional ultra-fast local Qwen rewrite):
- Runs ONLY when Layer 1 flags typo/missing-diacritics, ultra-short prompt, or ambiguity.
- Loopback-only via `LlamaServerClient` (`max_tokens=96`, `temperature=0.0`, `timeout <= 2.5s`, GBNF-constrained JSON).
- Degrades gracefully to Layer 1 output on offline/timeout/bad JSON with zero crashes.
- Enforces Ring-1 outbound privacy: `web_search_query` ALWAYS passes through `sanitize_outbound_query`
  so private Vault filenames, paths, and PII can NEVER leak outbound.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence

from pydantic import Field, ValidationError

from scholardesk.llm_runtime import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    LlamaRuntimeError,
    LlamaServerClient,
    validate_loopback_url,
)
from scholardesk.schemas import StrictSchema
from scholardesk.web_fetch import UnsafeOutboundQueryError, sanitize_outbound_query

DEFAULT_NORMALIZER_MAX_TOKENS = 96
DEFAULT_NORMALIZER_TIMEOUT_SECONDS = 2.5
MAX_NORMALIZED_QUESTION_CHARS = 300
MAX_WEB_SEARCH_QUERY_CHARS = 120
MAX_SEARCH_KEYWORDS = 5
MAX_SEARCH_KEYWORD_CHARS = 64

_CASUAL_ZONE3_RE = re.compile(
    r"^(?:xin\s*ch[àa]o|ch[àa]o(?:\s+b[ạa]n)?|hello|hi|hey|c[ảa]m\s*[ơo]n|thanks?|thank\s+you|"
    r"t[ạa]m\s*bi[ệe]t|bye|ok(?:ay)?|good\s+(?:morning|afternoon|evening))[\s!?.]*$",
    re.IGNORECASE,
)

_VIETNAMESE_DIACRITIC_RE = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]",
    re.IGNORECASE,
)
_WORD_TOKEN_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+(?:[-+#][0-9A-Za-zÀ-ỹ]+)*")
_MULTI_PUNCT_RE = re.compile(r"([?!,;:])\1+")
_REPEATED_LETTER_TYPO_RE = re.compile(r"\b[a-zà-ỹ]*([a-zà-ỹ])\1{2,}[a-zà-ỹ]*\b", re.IGNORECASE)
_ALLOWED_TRIPLE_LETTERS: frozenset[str] = frozenset({"iii", "www", "ieee", "viii"})

# Standalone technical shorthand -> (VI expansion, EN expansion, already-present markers)
_SHORTHAND_EXPANSIONS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "dp": (
        "quy hoạch động (Dynamic Programming)",
        "Dynamic Programming (DP)",
        ("dynamic programming", "quy hoạch động", "quy hoach dong"),
    ),
    "lis": (
        "dãy con tăng dài nhất (LIS - Longest Increasing Subsequence)",
        "Longest Increasing Subsequence (LIS)",
        ("longest increasing subsequence", "dãy con tăng dài nhất"),
    ),
    "lcs": (
        "dãy con chung dài nhất (LCS - Longest Common Subsequence)",
        "Longest Common Subsequence (LCS)",
        ("longest common subsequence", "dãy con chung dài nhất"),
    ),
    "bfs": (
        "tìm kiếm theo chiều rộng (BFS - Breadth-First Search)",
        "Breadth-First Search (BFS)",
        ("breadth-first search", "chiều rộng"),
    ),
    "dfs": (
        "tìm kiếm theo chiều sâu (DFS - Depth-First Search)",
        "Depth-First Search (DFS)",
        ("depth-first search", "chiều sâu"),
    ),
    "oop": (
        "lập trình hướng đối tượng (OOP - Object-Oriented Programming)",
        "Object-Oriented Programming (OOP)",
        ("object-oriented programming", "hướng đối tượng"),
    ),
    "dbms": (
        "hệ quản trị cơ sở dữ liệu (DBMS - Database Management System)",
        "Database Management System (DBMS)",
        ("database management system", "cơ sở dữ liệu"),
    ),
    "cnn": (
        "mạng nơ-ron tích chập (CNN - Convolutional Neural Network)",
        "Convolutional Neural Network (CNN)",
        ("convolutional neural network", "tích chập"),
    ),
    "rnn": (
        "mạng nơ-ron hồi tiếp (RNN - Recurrent Neural Network)",
        "Recurrent Neural Network (RNN)",
        ("recurrent neural network", "hồi tiếp"),
    ),
    "rag": (
        "truy xuất tăng cường sinh (RAG - Retrieval-Augmented Generation)",
        "Retrieval-Augmented Generation (RAG)",
        ("retrieval-augmented generation", "retrieval augmented generation"),
    ),
    "llm": (
        "mô hình ngôn ngữ lớn (LLM - Large Language Model)",
        "Large Language Model (LLM)",
        ("large language model", "mô hình ngôn ngữ lớn"),
    ),
}

# Common unaccented Vietnamese bigrams/phrases strongly indicating missing diacritics
_UNACCENTED_VI_PHRASES: tuple[str, ...] = (
    "quy hoach",
    "thuat toan",
    "diem yeu",
    "nhuoc diem",
    "uu diem",
    "han che",
    "bang chu cai",
    "la gi",
    "nhu the nao",
    "khac nhau",
    "so sanh",
    "giai thich",
    "liet ke",
    "bai toan",
    "cau truc",
    "du lieu",
    "he dieu hanh",
    "mang may tinh",
    "co so du lieu",
    "bo nho",
    "tieng nhat",
    "tieng anh",
    "nguyen ly",
    "ung dung",
    "cach dung",
    "cach doc",
    "tai sao",
    "vi sao",
    "co diem",
    "hieu qua",
    "do phuc tap",
    "tim kiem",
    "sap xep",
    "do thi",
    "cay nhi phan",
    "de quy",
    "tham lam",
    "chia de tri",
    "quay lui",
    "hoc may",
    "tri tue nhan tao",
    "phan biet",
    "khai niem",
    "dinh nghia",
    "tinh chat",
    "phan tich",
    "tom tat",
    "vi du",
    "cach tinh",
    "cong thuc",
    "co nhung",
    "hoat dong",
)

# Unambiguous unaccented Vietnamese words (if >= 2 appear in an ASCII query, it is unaccented Vietnamese)
_UNACCENTED_VI_WORDS: frozenset[str] = frozenset(
    {
        "khong",
        "nhung",
        "thuong",
        "cua",
        "trong",
        "nhieu",
        "giup",
        "diem",
        "thuat",
        "toan",
        "hoach",
        "dong",
        "bang",
        "tieng",
        "khac",
        "sanh",
        "giai",
        "thich",
        "nhuoc",
        "han",
        "che",
        "cach",
        "bai",
        "yeu",
        "nao",
        "sao",
        "cho",
        "voi",
        "gi",
        "la",
        "co",
        "va",
        "cung",
        "duoc",
        "khi",
        "de",
        "tu",
    }
)

# Polysemous Vietnamese CS/academic terms that benefit from domain disambiguation when unqualified
_AMBIGUOUS_TERM_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "quy hoạch động",
        ("thuật toán", "dynamic programming", "algorithm", "bài toán", "lập trình", "memoization", "tabulation"),
    ),
    (
        "tham lam",
        ("thuật toán", "greedy", "algorithm", "bài toán", "lập trình"),
    ),
    (
        "quay lui",
        ("thuật toán", "backtracking", "algorithm", "bài toán", "lập trình"),
    ),
    (
        "nhánh cận",
        ("thuật toán", "branch and bound", "algorithm", "bài toán", "lập trình"),
    ),
)

# Clear question / imperative starters indicating a short query is already a complete question
_COMPLETE_QUESTION_PREFIXES: tuple[str, ...] = (
    "what ",
    "how ",
    "why ",
    "when ",
    "where ",
    "who ",
    "which ",
    "explain ",
    "describe ",
    "list ",
    "compare ",
    "summarize ",
    "define ",
    "giải thích ",
    "liệt kê ",
    "so sánh ",
    "tóm tắt ",
    "phân tích ",
    "nêu ",
    "trình bày ",
    "tại sao ",
    "vì sao ",
)
_COMPLETE_QUESTION_PHRASES: tuple[str, ...] = (
    "là gì",
    "như thế nào",
    "tại sao",
    "vì sao",
    "có điểm yếu",
    "có nhược điểm",
    "có ưu điểm",
)

# Static KV-cache-safe system prompt (ZERO dynamic timestamps, dates, or session IDs).
QUERY_NORMALIZER_SYSTEM_PROMPT: str = (
    "Normalize academic queries into JSON: "
    '{"normalized_question":"...","web_search_query":"...","search_keywords":["..."]}. '
    "1) Restore Vietnamese diacritics & fix typos. "
    "2) Expand ultra-short terms (<=4 words) into a full Vietnamese academic question "
    "(e.g. 'katakana' -> "
    '{"normalized_question":"Liệt kê bảng chữ cái Katakana tiếng Nhật và cách đọc cơ bản?",'
    '"web_search_query":"bảng chữ cái katakana tiếng nhật cách đọc",'
    '"search_keywords":["Katakana","Hiragana","Japanese alphabet","bảng chữ cái"]}). '
    "3) Disambiguate CS terms ('quy hoạch động' -> 'Thuật toán quy hoạch động (Dynamic Programming)', "
    "never urban planning). "
    "4) Populate search_keywords with 3 to 5 concise bilingual Vietnamese/English equivalents, acronyms, "
    "and aspect synonyms for Vault lexical lookup (e.g. 'quy hoạch động có nhược điểm gì' -> "
    '["Dynamic Programming","DP","nhược điểm","disadvantages"]). '
    "Return search_keywords: [] for casual greetings or Zone-3 prompts that do not require Vault lookup. "
    "5) If <conversation_history> is provided and the query is a follow-up referencing earlier turns "
    "(e.g. 'giải thích thêm', 'cho ví dụ', '2 bảng đó', 'bảng thứ nhất', 'bảng thứ hai', 'nó', 'cái vừa nói'), "
    "resolve all pronouns/references explicitly using the topic from <conversation_history> so both "
    "normalized_question and web_search_query are completely self-contained. "
    "6) Keep aspect words (điểm yếu, nhược điểm, hạn chế, so sánh, disadvantages, limitations) "
    "and output 3-7 clean keywords in web_search_query with zero paths or PII."
)

# Compact GBNF grammar constraining llama-server to emit exact 3-key JSON cleanly
# (single-line rules compatible with llama.cpp, capping search_keywords at 0..5 items).
QUERY_NORMALIZER_GBNF: str = "\n".join(
    [
        (
            r'root ::= "{" ws "\"normalized_question\"" ws ":" ws string "," ws '
            r'"\"web_search_query\"" ws ":" ws string "," ws '
            r'"\"search_keywords\"" ws ":" ws kw-list ws "}"'
        ),
        (
            r'kw-list ::= "[" ws "]" | "[" ws string '
            r'( "," ws string )? ( "," ws string )? ( "," ws string )? ( "," ws string )? ws "]"'
        ),
        (
            r'string ::= "\"" ( [^"\\\x00-\x1f] | "\\" '
            r'( ["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] ) )* "\""'
        ),
        r'ws ::= [ \t\n\r]*',
    ]
)


class _LLMNormalizedPayload(StrictSchema):
    normalized_question: str = Field(min_length=1, max_length=MAX_NORMALIZED_QUESTION_CHARS)
    web_search_query: str = Field(min_length=1, max_length=MAX_WEB_SEARCH_QUERY_CHARS)
    search_keywords: list[str] = Field(default_factory=list)


class NormalizedQueryResult(StrictSchema):
    """Structured output of the 2-layer Smart Input Preprocessor (with Tier-1 bilingual keywords)."""

    raw_question: str
    normalized_question: str
    web_search_query: str
    search_keywords: list[str] = Field(default_factory=list)
    query_rewritten: bool = False
    rewrite_llm_called: bool = False
    rewrite_reason: str | None = None
    normalize_ms: int = Field(default=0, ge=0)


def _is_casual_zone3_prompt(text: str) -> bool:
    return bool(_CASUAL_ZONE3_RE.match(text.strip()))


def _sanitize_search_keywords(
    raw_keywords: Sequence[str],
    *,
    is_casual: bool = False,
    max_items: int = MAX_SEARCH_KEYWORDS,
) -> list[str]:
    """Deduplicate, clean, and strictly cap bilingual search_keywords (0..5 items, zero paths/PII)."""
    if is_casual or not raw_keywords:
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_keywords:
        if not isinstance(item, str):
            continue
        tok = _collapse_whitespace_and_punctuation(item).strip(" ,.;:!?\"'")
        if not tok or len(tok) < 2:
            continue
        if len(tok) > MAX_SEARCH_KEYWORD_CHARS:
            tok = tok[:MAX_SEARCH_KEYWORD_CHARS].rstrip()
        # Reject file paths, URLs, or emails inside search keywords
        if any(marker in tok for marker in (":\\", "/", "@", "http:", "https:")):
            continue
        key = tok.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(tok)
        if len(cleaned) >= max_items:
            break
    return cleaned


def _collapse_whitespace_and_punctuation(text: str) -> str:
    cleaned = " ".join(text.replace("\x00", " ").strip().split())
    cleaned = _MULTI_PUNCT_RE.sub(r"\1", cleaned)
    return cleaned.strip()


def _has_vietnamese_diacritics(text: str) -> bool:
    return bool(_VIETNAMESE_DIACRITIC_RE.search(text))


def _looks_like_unaccented_vietnamese(text: str) -> bool:
    lower = f" {text.casefold()} "
    for phrase in _UNACCENTED_VI_PHRASES:
        if f" {phrase} " in lower:
            return True
    if not _has_vietnamese_diacritics(text):
        tokens = [tok.casefold() for tok in _WORD_TOKEN_RE.findall(text)]
        vi_word_hits = sum(1 for tok in tokens if tok in _UNACCENTED_VI_WORDS)
        if vi_word_hits >= 2:
            return True
    return False


def _has_obvious_typo(text: str) -> bool:
    for match in _REPEATED_LETTER_TYPO_RE.finditer(text):
        word = match.group(0).casefold()
        if word not in _ALLOWED_TRIPLE_LETTERS:
            return True
    return False


def _find_ambiguous_term(text: str) -> str | None:
    lower = text.casefold()
    for term, qualifiers in _AMBIGUOUS_TERM_RULES:
        if term in lower and not any(q in lower for q in qualifiers):
            return term
    return None


def _expand_standalone_shorthand(text: str, *, prefer_vi: bool) -> tuple[str, bool]:
    """Expand known standalone technical abbreviations safely without duplicating full names."""
    lower = text.casefold()
    updated = text
    expanded_any = False
    for abbr, (vi_exp, en_exp, already_markers) in _SHORTHAND_EXPANSIONS.items():
        if any(marker in lower for marker in already_markers):
            continue
        pattern = re.compile(rf"(?<![0-9A-Za-zÀ-ỹ_]){re.escape(abbr)}(?![0-9A-Za-zÀ-ỹ_])", re.IGNORECASE)
        if pattern.search(updated):
            replacement = vi_exp if prefer_vi else en_exp
            updated = pattern.sub(replacement, updated, count=1)
            lower = updated.casefold()
            expanded_any = True
    return updated, expanded_any


def _is_complete_short_question(cleaned: str) -> bool:
    """Return True if a short query (<= 4 tokens) is already an explicit complete question/command."""
    lower = cleaned.casefold()
    if cleaned.endswith("?"):
        # Bare 1-token shorthand like "DP?" still benefits from expansion; >= 2 tokens with '?' is complete.
        tokens = _WORD_TOKEN_RE.findall(cleaned)
        if len(tokens) >= 2:
            return True
    if any(lower.startswith(prefix) for prefix in _COMPLETE_QUESTION_PREFIXES):
        return True
    if any(phrase in lower for phrase in _COMPLETE_QUESTION_PHRASES):
        return True
    return False


def _safe_web_query(primary: str, fallback: str) -> str:
    """Enforce Ring-1 outbound privacy on web_search_query without raising."""
    for candidate in (primary, fallback):
        if not candidate or not candidate.strip():
            continue
        try:
            return sanitize_outbound_query(candidate)
        except UnsafeOutboundQueryError:
            continue
    return ""


def _build_layer1_disambiguation(cleaned: str) -> tuple[str, bool]:
    """Apply deterministic Layer-1 disambiguation for known polysemous terms when LLM is unavailable."""
    lower = cleaned.casefold()
    if "quy hoạch động" in lower and not any(
        q in lower for q in ("thuật toán", "dynamic programming", "algorithm")
    ):
        updated = re.sub(
            r"quy hoạch động",
            "thuật toán quy hoạch động (Dynamic Programming)",
            cleaned,
            count=1,
            flags=re.IGNORECASE,
        )
        return updated, True
    return cleaned, False


def _disambiguate_web_query(text: str) -> str:
    """Ensure compact CS disambiguation & aspect keywords in outbound web queries (<= 8 tokens)."""
    lower = text.casefold()
    updated = text
    if "quy hoạch động" in lower and "dynamic programming" not in lower:
        # Compact 5-token form keeps both "dynamic programming" and intent words ("điểm yếu") in <= 8 tokens.
        updated = re.sub(
            r"(?:thuật\s+toán\s+)?quy\s+hoạch\s+động",
            "quy hoạch động dynamic programming",
            updated,
            count=1,
            flags=re.IGNORECASE,
        )
        lower = updated.casefold()
    # For Vietnamese CS weakness queries with English topic term, add "limitations" if budget allows
    # so search hits concrete disadvantages pages rather than generic Wikipedia intros.
    if (
        "dynamic programming" in lower
        and any(w in lower for w in ("điểm yếu", "nhược điểm", "hạn chế"))
        and "disadvantage" not in lower
        and "limitation" not in lower
    ):
        updated = f"{updated} limitations"
    return updated


def _expand_ultra_short_fallback(cleaned: str) -> str:
    """Deterministic fallback expansion if a small LLM echoes an ultra-short bare keyword unchanged."""
    low = cleaned.casefold().strip(" ?!.")
    if low == "katakana":
        return "Liệt kê bảng chữ cái Katakana tiếng Nhật và cách đọc cơ bản?"
    if low == "hiragana":
        return "Liệt kê bảng chữ cái Hiragana tiếng Nhật và cách đọc cơ bản?"
    return f"Giải thích khái niệm và kiến thức cơ bản về {cleaned.strip(' ?!.')}?"


def _detect_rewrite_reason(cleaned: str, *, shorthand_expanded: bool) -> str | None:
    """Return a non-None reason string when Layer 2 Qwen rewrite should run, else None (fast-path)."""
    tokens = _WORD_TOKEN_RE.findall(cleaned)
    if not tokens:
        return None

    if _looks_like_unaccented_vietnamese(cleaned) or _has_obvious_typo(cleaned):
        return "unaccented_or_typo"

    if _find_ambiguous_term(cleaned) is not None:
        return "ambiguous_term"

    if len(tokens) <= 4:
        if len(tokens) == 1 and tokens[0].casefold() in _SHORTHAND_EXPANSIONS:
            return "ultra_short"
        if not _is_complete_short_question(cleaned):
            return "ultra_short"

    if shorthand_expanded and len(tokens) <= 4:
        return "ultra_short"

    return None


def _meaningfully_differs(raw: str, candidate: str) -> bool:
    norm_raw = " ".join(raw.strip().casefold().split())
    norm_cand = " ".join(candidate.strip().casefold().split())
    return bool(norm_cand) and norm_cand != norm_raw


_FOLLOWUP_COREF_RE = re.compile(
    r"(?:\bgiải\s+thích\s+thêm\b|\bnói\s+rõ\s+hơn\b|\bchi\s+tiết\s+hơn\b|\bcho\s+ví\s+dụ\b|"
    r"\bví\s+dụ\s+cụ\s+thể\b|\b2\s+bảng\s+(?:đó|này|trên)\b|\bhại?\s+bảng\s+(?:đó|này|trên)\b|"
    r"\bhải?\s+cái\s+(?:đó|này|vừa\s+nói)\b|\b2\s+cái\s+(?:đó|này|vừa\s+nói)\b|"
    r"\bbảng\s+thứ\s+(?:nhất|hai|1|2)\b|\bcái\s+thứ\s+(?:nhất|hai|1|2)\b|"
    r"\bcái\s+(?:đó|này|trên)\b|\bđiều\s+(?:đó|này)\b|\bphần\s+(?:trên|đó|này)\b|"
    r"\bvừa\s+(?:nói|nêu|học)\b|\bở\s+trên\b|\bnhư\s+trên\b|\bthế\s+còn\b|\bvậy\s+còn\b|"
    r"\bnó\b|\bchúng\b|\btiếp\s+theo\b|\bso\s+sánh\s+chúng\b|\bkhi\s+nào\s+dùng\b|"
    r"\bexplain\s+more\b|\btell\s+me\s+more\b|\bgive\s+(?:me\s+)?examples?\b|\belaborate\b|"
    r"\bthose\s+two\b|\bthe\s+first\s+one\b|\bthe\s+second\s+one\b|\bformer\b|\blatter\b|"
    r"\babove\b|\bprevious\b|\bthat\s+one\b|\bwhat\s+about\b|\bhow\s+about\b)",
    flags=re.IGNORECASE,
)

_HISTORY_TOPIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "là",
        "gì",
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
        "dạy",
        "được",
        "không",
        "có",
        "này",
        "đó",
        "khi",
        "để",
        "từ",
        "cách",
        "dùng",
        "thêm",
        "hơn",
        "như",
        "thế",
        "nào",
        "bảng",
        "chữ",
        "cái",
        "gồm",
        "ký",
        "tự",
        "chính",
        "what",
        "is",
        "are",
        "the",
        "and",
        "for",
        "with",
        "about",
        "explain",
        "teach",
        "more",
        "example",
        "examples",
    }
)


def _looks_like_followup_with_history(cleaned: str) -> bool:
    """Return True if the query contains follow-up/coreference cues or is a short fragment."""
    if _FOLLOWUP_COREF_RE.search(cleaned):
        return True
    tokens = _WORD_TOKEN_RE.findall(cleaned)
    return 0 < len(tokens) <= 5


def _format_normalizer_history(
    history: Sequence[tuple[str, str]] | None,
    rolling_summary: str | None = None,
    *,
    max_chars: int = 900,
) -> str:
    """Format compact bounded conversation context for the Layer-2 query normalizer."""
    blocks: list[str] = []
    if rolling_summary and rolling_summary.strip():
        blocks.append(f"Summary: {rolling_summary.strip()[:280]}")
    if history:
        recent = list(history)[-6:]
        for role, content in recent:
            clean = " ".join(str(content).replace("\x00", "").split())
            if not clean:
                continue
            label = "Assistant" if str(role).strip().lower() == "assistant" else "User"
            blocks.append(f"{label}: {clean[:220]}")
    joined = "\n".join(blocks)
    if len(joined) > max_chars:
        joined = joined[-max_chars:]
    return joined


def _extract_history_topic_terms(
    history: Sequence[tuple[str, str]] | None,
    rolling_summary: str | None = None,
    *,
    exclude_text: str = "",
    max_terms: int = 5,
) -> list[str]:
    """Deterministically pull salient topic keywords from recent history (preferring proper/capitalized terms)."""
    exclude_lower = {tok.casefold() for tok in _WORD_TOKEN_RE.findall(exclude_text)}
    sources: list[str] = []
    if history:
        for _role, content in reversed(history):
            sources.append(str(content))
    if rolling_summary:
        sources.append(rolling_summary)

    capitalized: list[str] = []
    general: list[str] = []
    seen: set[str] = set()
    for text in sources:
        for tok in _WORD_TOKEN_RE.findall(text):
            low = tok.casefold()
            if len(tok) < 2 or tok.isdigit() or low in _HISTORY_TOPIC_STOPWORDS or low in exclude_lower or low in seen:
                continue
            seen.add(low)
            if tok[0].isupper() and len(tok) >= 3:
                capitalized.append(tok)
            else:
                general.append(tok)

    ordered = [*capitalized, *general]
    return ordered[:max_terms]


def _build_followup_fallback(
    cleaned: str,
    history: Sequence[tuple[str, str]] | None,
    rolling_summary: str | None = None,
) -> tuple[str, str, bool]:
    """Deterministic Layer-1 follow-up expansion when LLM normalizer is offline/disabled."""
    terms = _extract_history_topic_terms(history, rolling_summary, exclude_text=cleaned, max_terms=4)
    if not terms:
        return cleaned, cleaned, False
    context_label = ", ".join(terms)
    norm_q = f"{cleaned} (ngữ cảnh: {context_label})"
    web_q = f"{' '.join(terms[:3])} {cleaned}"
    return norm_q, web_q, True


def normalize_query(
    question: str,
    *,
    llm_url: str | None = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
    client: LlamaServerClient | None = None,
    timeout_seconds: float = DEFAULT_NORMALIZER_TIMEOUT_SECONDS,
    max_tokens: int = DEFAULT_NORMALIZER_MAX_TOKENS,
    enable_llm: bool = True,
    history: Sequence[tuple[str, str]] | None = None,
    rolling_summary: str | None = None,
) -> NormalizedQueryResult:
    """Run the 2-layer Smart Input Preprocessor on a user query.

    - Layer 1 runs deterministically in < 1 ms.
    - Layer 2 calls local loopback `llama-server` ONLY when Layer 1 detects missing diacritics/typos,
      ultra-short prompts, polysemous terms, or follow-up references with conversation history.
    - Always degrades gracefully to Layer 1 on offline/timeout/bad JSON.
    """
    t0 = time.perf_counter()
    raw_question = question if isinstance(question, str) else str(question)
    cleaned = _collapse_whitespace_and_punctuation(raw_question)
    if not cleaned:
        elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
        return NormalizedQueryResult(
            raw_question=raw_question,
            normalized_question="",
            web_search_query="",
            query_rewritten=False,
            rewrite_llm_called=False,
            rewrite_reason=None,
            normalize_ms=elapsed_ms,
        )

    # Detect whether Vietnamese expansion is preferred for standalone shorthands
    tokens_before = _WORD_TOKEN_RE.findall(cleaned)
    prefer_vi = (
        _has_vietnamese_diacritics(cleaned)
        or _looks_like_unaccented_vietnamese(cleaned)
        or (len(tokens_before) == 1 and tokens_before[0].casefold() in _SHORTHAND_EXPANSIONS)
    )

    has_context = bool(history) or bool(rolling_summary and rolling_summary.strip())

    # Layer 1 deterministic shorthand expansion + check if Layer 2 is needed
    expanded_l1, shorthand_expanded = _expand_standalone_shorthand(cleaned, prefer_vi=prefer_vi)
    rewrite_reason = _detect_rewrite_reason(cleaned, shorthand_expanded=shorthand_expanded)
    if rewrite_reason is None and has_context and _looks_like_followup_with_history(cleaned):
        rewrite_reason = "followup_context"

    # Fast path (0 LLM calls, < 5 ms) for clear, well-formed standalone queries
    if rewrite_reason is None:
        layer1_question = expanded_l1 if shorthand_expanded else cleaned
        web_q = _safe_web_query(layer1_question, cleaned)
        rewritten = shorthand_expanded and _meaningfully_differs(raw_question, layer1_question)
        elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
        return NormalizedQueryResult(
            raw_question=raw_question,
            normalized_question=layer1_question,
            web_search_query=web_q,
            query_rewritten=rewritten,
            rewrite_llm_called=False,
            rewrite_reason="shorthand_expanded" if rewritten else None,
            normalize_ms=elapsed_ms,
        )

    # Layer 1 fallback candidate (used if Layer 2 is disabled, offline, times out, or returns invalid JSON)
    fallback_question, disambig_l1 = _build_layer1_disambiguation(expanded_l1)
    followup_l1 = False
    fallback_web_raw = _disambiguate_web_query(fallback_question)
    if has_context and (rewrite_reason == "followup_context" or _looks_like_followup_with_history(cleaned)):
        followup_norm, followup_web, followup_l1 = _build_followup_fallback(
            fallback_question,
            history,
            rolling_summary,
        )
        if followup_l1:
            fallback_question = followup_norm
            fallback_web_raw = _disambiguate_web_query(followup_web)

    fallback_web_query = _safe_web_query(fallback_web_raw, cleaned)
    bounded_timeout = max(0.1, min(float(timeout_seconds), DEFAULT_NORMALIZER_TIMEOUT_SECONDS))
    bounded_max_tokens = max(32, min(int(max_tokens), DEFAULT_NORMALIZER_MAX_TOKENS))

    history_block = _format_normalizer_history(history, rolling_summary) if has_context else ""

    llm_called = False
    if enable_llm and (client is not None or (llm_url is not None and llm_url.strip())):
        try:
            if client is not None:
                validate_loopback_url(client.base_url)
                active_client = client
            else:
                validated = validate_loopback_url(llm_url or f"http://{DEFAULT_HOST}:{DEFAULT_PORT}")
                active_client = LlamaServerClient(
                    base_url=validated,
                    timeout_seconds=bounded_timeout,
                )

            history_section = (
                f"<conversation_history>\n{history_block}\n</conversation_history>\n\n"
                if history_block
                else ""
            )
            user_prompt = (
                f"{history_section}"
                f"[RAW_QUERY]\n{cleaned}\n\n"
                f"[DETECTED_SIGNAL]\n{rewrite_reason}\n\n"
                'Return ONLY JSON: {"normalized_question": "...", "web_search_query": "...", "search_keywords": [...]}'
            )
            llm_called = True
            raw_json = active_client.complete_json(
                system_prompt=QUERY_NORMALIZER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                grammar=QUERY_NORMALIZER_GBNF,
                temperature=0.0,
                max_tokens=bounded_max_tokens,
            )
            parsed = json.loads(raw_json)
            validated_payload = _LLMNormalizedPayload.model_validate(parsed)

            final_norm = _collapse_whitespace_and_punctuation(validated_payload.normalized_question)
            if not final_norm:
                final_norm = fallback_question
            if rewrite_reason == "ultra_short" and not _meaningfully_differs(raw_question, final_norm):
                final_norm = _expand_ultra_short_fallback(cleaned)
            final_norm, _ = _build_layer1_disambiguation(final_norm)
            web_candidate = _disambiguate_web_query(
                _collapse_whitespace_and_punctuation(validated_payload.web_search_query)
            )
            # Ring-1 Privacy: ALWAYS sanitize outbound web_search_query so paths/filenames/PII never leak
            final_web = _safe_web_query(web_candidate, _disambiguate_web_query(final_norm))
            if not final_web:
                final_web = fallback_web_query

            final_keywords = _sanitize_search_keywords(
                validated_payload.search_keywords,
                is_casual=_is_casual_zone3_prompt(cleaned),
            )

            elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
            return NormalizedQueryResult(
                raw_question=raw_question,
                normalized_question=final_norm,
                web_search_query=final_web,
                search_keywords=final_keywords,
                query_rewritten=_meaningfully_differs(raw_question, final_norm),
                rewrite_llm_called=True,
                rewrite_reason=rewrite_reason,
                normalize_ms=elapsed_ms,
            )
        except (LlamaRuntimeError, json.JSONDecodeError, ValidationError, ValueError, TimeoutError, OSError):
            pass

    # Graceful Layer-1 degradation when LLM is disabled/offline/timed out/malformed
    elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
    rewritten_l1 = (shorthand_expanded or disambig_l1 or followup_l1) and _meaningfully_differs(
        raw_question, fallback_question
    )
    return NormalizedQueryResult(
        raw_question=raw_question,
        normalized_question=fallback_question,
        web_search_query=fallback_web_query,
        query_rewritten=rewritten_l1,
        rewrite_llm_called=llm_called,
        rewrite_reason=rewrite_reason if rewritten_l1 else None,
        normalize_ms=elapsed_ms,
    )
