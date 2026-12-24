"""Stage 5 Bounded Agentic RAG Orchestrator (Pure Python + Pydantic v2, 100% Offline).

Architecture & Hard Execution Budget (for local Qwen 2.5 3B `-np 1`):
- Zero heavy agent frameworks (no LangChain, CrewAI, or LlamaIndex).
- Fast-Path Router: simple single-concept questions take `"fast"` mode (1 retrieval round,
  0 planner LLM calls) to keep local latency minimal.
- Query Planner: comparative, multi-part, or broad questions take `"agentic"` mode and
  decompose into <= 3 focused sub-queries (with Vietnamese <-> English academic expansion).
- Corrective Retrieval Loop: hard-capped at <= 1 retry (max 2 retrieval rounds total).
  Deduplicates chunks by `chunk_id` keeping the highest score.
- Deterministic Fallback: if local `llama-server` is offline or emits malformed JSON during
  planning/rewriting, falls back safely without raising so `/ask` never crashes.
- Ring-1 Safety: preserves mandatory `subject` filter on every retriever call and leaves
  final synthesis + Lean 4 `GroundingKernel` verification 100% strict.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

from pydantic import Field, ValidationError

from scholardesk.llm_runtime import LlamaRuntimeError, LlamaServerClient
from scholardesk.rag_schemas import (
    MAX_HISTORY_ANSWER_CHARS,
    MAX_HISTORY_QUESTION_CHARS,
    MAX_HISTORY_TURNS,
    AgentMode,
    AgentStepTrace,
    AgentTrace,
    RetrievalHit,
)
from scholardesk.reranker import DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000, score_to_x1000
from scholardesk.schemas import StrictSchema

MAX_SUB_QUERIES = 3
MAX_RETRIEVAL_ROUNDS = 2
DEFAULT_PLANNER_MAX_TOKENS = 192
DEFAULT_MIN_RRF_SCORE = 0.01
DEFAULT_MIN_RERANK_SCORE = DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000 / 1000.0
DEFAULT_SUBQUERY_TIMEOUT_SECONDS = 15.0

# Static KV-cache-safe prompts (zero dynamic timestamps or per-session variables).
QUERY_PLAN_SYSTEM_PROMPT: str = (
    "You are ScholarDesk's offline academic query planner. "
    "Decompose a complex, comparative, or multi-part academic question into 2 to 3 focused "
    "search sub-queries for a bilingual (Vietnamese and English) study vault. "
    "Include key Vietnamese or English academic equivalents when helpful. "
    "Return ONLY a strict JSON object with a single key \"sub_queries\" containing an array of 1 to 3 short strings."
)

QUERY_REWRITE_SYSTEM_PROMPT: str = (
    "You are ScholarDesk's offline academic query rewriter. "
    "The initial search returned insufficient evidence. "
    "Generate 1 to 3 broadened or synonym-expanded search queries (including Vietnamese/English academic terms) "
    "that capture the core concepts without changing the user's intent. "
    "Return ONLY a strict JSON object with a single key \"sub_queries\" containing an array of 1 to 3 short strings."
)

# Single-line GBNF grammar (llama.cpp compatible: no multi-line continuations, no {m,n} quantifiers).
AGENT_QUERY_LIST_GBNF: str = "\n".join(
    [
        r'root ::= "{" ws "\"sub_queries\"" ws ":" ws query-list ws "}"',
        r'query-list ::= "[" ws json-string ( "," ws json-string )? ( "," ws json-string )? ws "]"',
        r'hex ::= [0-9a-fA-F]',
        r'json-string ::= "\"" ( [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex) )* "\""',
        r'ws ::= [ \t\n\r]*',
    ]
)

_COMPARATIVE_RE = re.compile(
    r"(?:\bso\s+sánh\b|\bkhác\s+nhau\b|\bgiống\s+nhau\b|\bưu\s+nhược\s+điểm\b|"
    r"\bđối\s+chiếu\b|\bphân\s+biệt\b|\bcompare\b|\bcontrast\b|\bdifference\b|"
    r"\bversus\b|\bvs\.?\b|\bpros\s+and\s+cons\b|\btrade-?offs?\b)",
    flags=re.IGNORECASE,
)

_MULTIPART_RE = re.compile(
    r"(?:\bđồng\s+thời\b|\bngoài\s+ra\b|\bliệt\s+kê\b|\bphân\s+tích\b|\btổng\s+hợp\b|"
    r"\bmối\s+quan\s+hệ\b|\bnhững\s+điểm\b|\bcác\s+bước\b|\brelationship\s+between\b|"
    r"\bhow\s+does\b.+\brelate\s+to\b|\bboth\b.+\band\b|\bexplain\b.+\band\b|"
    r"\bgiải\s+thích\b.+\bvà\b|\btrình\s+bày\b.+\bvà\b)",
    flags=re.IGNORECASE,
)

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:\?\s+|\s*;\s*|\s+\b(?:vs\.?|versus|và|and)\b\s+)",
    flags=re.IGNORECASE,
)

_FOLLOWUP_REF_RE = re.compile(
    r"(?:\bnó\b|\bcái\s+đó\b|\bđiều\s+đó\b|\bđiều\s+này\b|\bphần\s+trên\b|"
    r"\bvừa\s+nêu\b|\bở\s+trên\b|\bnhư\s+trên\b|\btiếp\s+theo\b|\bthế\s+còn\b|"
    r"\bcòn\b|\bvậy\s+thì\b|\bchi\s+tiết\s+hơn\b|\bgiải\s+thích\s+thêm\b|"
    r"\bthuật\s+toán\s+(?:này|đó)\b|\bphương\s+pháp\s+(?:này|đó)\b|\bkhái\s+niệm\s+(?:này|đó)\b|"
    r"\bit\b|\bits\b|\bthey\b|\bthem\b|\btheir\b|\bthis\b|\bthat\b|\bthese\b|\bthose\b|"
    r"\babove\b|\bprevious\b|\bformer\b|\blatter\b|\bwhat\s+about\b|\bhow\s+about\b|"
    r"\bmore\s+about\b|\belaborate\b|\bexplain\s+more\b)",
    flags=re.IGNORECASE,
)

_INLINE_CITATION_RE = re.compile(r"\[[^\]]+?[-–]\s*Pages?\s+\d+(?:\s*(?:\.\.|-)\s*\d+)?\]", flags=re.IGNORECASE)

_PLANNER_HISTORY_MSG_MAX_CHARS = 240
_FOLLOWUP_CONTEXT_MAX_KEYWORDS = 6

_STOPWORDS: frozenset[str] = frozenset(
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
        "what",
        "is",
        "are",
        "the",
        "a",
        "an",
        "of",
        "in",
        "on",
        "to",
        "for",
        "how",
        "does",
        "do",
        "explain",
        "describe",
        "tell",
        "me",
        "about",
    }
)


class _RetrieverLike(Protocol):
    """Minimal retrieval protocol matching `GroundedQAEngine`'s `RetrieverProtocol`."""

    def search(
        self,
        query: str,
        *,
        subject: str,
        top_k: int = 5,
    ) -> list[RetrievalHit]: ...


class _QueryListPayload(StrictSchema):
    """Strict Pydantic v2 contract for planner/rewriter JSON output."""

    sub_queries: list[str] = Field(min_length=1, max_length=MAX_SUB_QUERIES)


@dataclass(frozen=True)
class AgenticRetrievalResult:
    """Output returned by `BoundedAgenticRetriever.retrieve()`."""

    hits: list[RetrievalHit]
    agent_trace: AgentTrace
    search_calls: int


def _elapsed_ms(started_at: float) -> int:
    return max(0, int(round((time.perf_counter() - started_at) * 1000.0)))


def bound_conversation_history(
    history: Sequence[tuple[str, str]] | None,
    *,
    max_turns: int = MAX_HISTORY_TURNS,
) -> list[tuple[str, str]]:
    """Hard-cap multi-turn history to the last `max_turns` Q&A exchanges and bounded char lengths."""
    if not history or max_turns < 1:
        return []

    cleaned: list[tuple[str, str]] = []
    for role, content in history:
        if not isinstance(role, str) or not isinstance(content, str):
            continue
        clean_role = role.strip() or "user"
        clean_content = " ".join(content.replace("\x00", "").strip().split())
        if not clean_content:
            continue
        limit = (
            MAX_HISTORY_QUESTION_CHARS
            if clean_role.lower() == "user"
            else MAX_HISTORY_ANSWER_CHARS
        )
        if len(clean_content) > limit:
            clean_content = clean_content[:limit].rstrip()
        cleaned.append((clean_role, clean_content))

    max_messages = max_turns * 2
    return cleaned[-max_messages:]


def is_followup_question(question: str) -> bool:
    """Detect whether a question likely references prior conversation context."""
    text = " ".join(question.strip().split())
    if not text:
        return False
    if _FOLLOWUP_REF_RE.search(text):
        return True
    return len(text.split()) <= 8


def _extract_history_keywords(
    history: Sequence[tuple[str, str]],
    *,
    exclude_text: str = "",
    max_keywords: int = _FOLLOWUP_CONTEXT_MAX_KEYWORDS,
) -> list[str]:
    """Extract high-signal topic keywords from recent history turns (newest first)."""
    existing_tokens = {
        tok.casefold()
        for tok in re.findall(r"[0-9A-Za-zÀ-ỹ_+-]+", exclude_text)
    }
    keywords: list[str] = []
    seen: set[str] = set()

    # Prioritize recent user questions, then recent assistant answers.
    ordered_messages = [
        *[msg for role, msg in reversed(history) if role.lower() == "user"],
        *[msg for role, msg in reversed(history) if role.lower() != "user"],
    ]
    for msg in ordered_messages:
        stripped = _INLINE_CITATION_RE.sub(" ", msg)
        for tok in re.findall(r"[0-9A-Za-zÀ-ỹ_+-]+", stripped):
            lower = tok.casefold()
            if len(tok) < 2 or lower in _STOPWORDS or lower in existing_tokens or lower in seen:
                continue
            seen.add(lower)
            keywords.append(tok)
            if len(keywords) >= max_keywords:
                return keywords
    return keywords


def contextualize_followup_query(
    question: str,
    history: Sequence[tuple[str, str]] | None,
) -> str:
    """Enrich a follow-up retrieval query with recent topic keywords from bounded history."""
    clean_q = " ".join(question.strip().split())
    bounded = bound_conversation_history(history)
    if not clean_q or not bounded or not is_followup_question(clean_q):
        return clean_q
    keywords = _extract_history_keywords(bounded, exclude_text=clean_q)
    if not keywords:
        return clean_q
    return f"{clean_q} {' '.join(keywords)}"


def _format_history_for_planner(history: Sequence[tuple[str, str]]) -> str:
    """Render concise bounded recent turns for planner/rewriter LLM prompts."""
    if not history:
        return ""
    lines: list[str] = []
    for role, content in history:
        snippet = content[:_PLANNER_HISTORY_MSG_MAX_CHARS].rstrip()
        lines.append(f"{role}: {snippet}")
    return "\n".join(lines)


def _effective_score(hit: RetrievalHit) -> float:
    if hit.rerank_score is not None and math.isfinite(hit.rerank_score):
        return float(hit.rerank_score)
    return float(hit.rrf_score)


def _normalize_queries(raw_queries: Sequence[str], *, fallback: str) -> list[str]:
    """Strip, deduplicate (case-insensitive), and hard-cap queries to `<= MAX_SUB_QUERIES`."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_queries:
        if not isinstance(item, str):
            continue
        text = " ".join(item.strip().split())
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
        if len(cleaned) >= MAX_SUB_QUERIES:
            break
    if not cleaned:
        fallback_clean = " ".join(fallback.strip().split())
        if fallback_clean:
            cleaned.append(fallback_clean)
    return cleaned


def classify_query_route(question: str) -> tuple[AgentMode, str]:
    """Deterministic zero-LLM router deciding `"fast"` vs `"agentic"` retrieval mode."""
    text = " ".join(question.strip().split())
    if not text:
        return "fast", "Câu hỏi ngắn, dùng đường truy xuất nhanh."

    if _COMPARATIVE_RE.search(text):
        return "agentic", "Phát hiện câu hỏi so sánh / đối chiếu -> tách truy vấn con."

    if text.count("?") >= 2:
        return "agentic", "Phát hiện nhiều câu hỏi con -> tách truy vấn con."

    if _MULTIPART_RE.search(text):
        return "agentic", "Phát hiện câu hỏi đa ý / phân tích -> tách truy vấn con."

    words = text.split()
    if len(words) >= 18 or (len(text) >= 110 and (";" in text or "," in text)):
        return "agentic", "Câu hỏi dài nhiều mệnh đề -> tách truy vấn con."

    return "fast", "Câu hỏi đơn khái niệm -> truy xuất nhanh 1 vòng."


def _heuristic_decompose(
    question: str,
    history: Sequence[tuple[str, str]] | None = None,
) -> list[str]:
    """Deterministic fallback decomposition when local LLM is unavailable or outputs bad JSON."""
    contextualized = contextualize_followup_query(question, history)
    text = " ".join(contextualized.strip().split())
    if not text:
        return []
    parts = [p.strip(" ?;:,.") for p in _CLAUSE_SPLIT_RE.split(text) if p.strip(" ?;:,.")]
    meaningful = [p for p in parts if len(p.split()) >= 2]
    if len(meaningful) >= 2:
        return _normalize_queries(meaningful, fallback=text)
    return [text]


def _heuristic_rewrite(
    question: str,
    previous_queries: Sequence[str],
    history: Sequence[tuple[str, str]] | None = None,
) -> list[str]:
    """Deterministic fallback query broadening when local LLM is offline or emits invalid JSON."""
    text = " ".join(question.strip().split())
    tokens = re.findall(r"[0-9A-Za-zÀ-ỹ_+-]+", text)
    keywords = [tok for tok in tokens if tok.casefold() not in _STOPWORDS and len(tok) >= 2]
    bounded = bound_conversation_history(history)
    if bounded:
        hist_keywords = _extract_history_keywords(bounded, exclude_text=text)
        keywords = [*hist_keywords, *keywords]
    prev_keys = {q.strip().casefold() for q in previous_queries}

    candidates: list[str] = []
    if keywords:
        broad = " ".join(keywords[:8])
        if broad.casefold() not in prev_keys:
            candidates.append(broad)
        if len(keywords) >= 4:
            narrow = " ".join(keywords[:4])
            if narrow.casefold() not in prev_keys and narrow.casefold() != broad.casefold():
                candidates.append(narrow)
    if not candidates and text:
        candidates.append(text)
    return _normalize_queries(candidates, fallback=text)


def _parse_query_list_json(raw_output: str) -> list[str] | None:
    """Strictly parse and validate planner/rewriter JSON output; return None on any error."""
    try:
        parsed = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError):
        return None
    try:
        validated = _QueryListPayload.model_validate(parsed)
    except ValidationError:
        return None
    cleaned = _normalize_queries(validated.sub_queries, fallback="")
    return cleaned if cleaned else None


def deduplicate_hits(
    hit_lists: Sequence[Sequence[RetrievalHit]],
    *,
    top_k: int,
) -> list[RetrievalHit]:
    """Deduplicate retrieved chunks by `chunk_id`, keeping the highest-scoring occurrence."""
    best_by_id: dict[str, RetrievalHit] = {}
    for hits in hit_lists:
        for hit in hits:
            existing = best_by_id.get(hit.chunk_id)
            if existing is None:
                best_by_id[hit.chunk_id] = hit
                continue
            if (_effective_score(hit), hit.rrf_score) > (_effective_score(existing), existing.rrf_score):
                best_by_id[hit.chunk_id] = hit

    ranked = sorted(
        best_by_id.values(),
        key=lambda h: (-_effective_score(h), -h.rrf_score, h.chunk_id),
    )
    return ranked[: max(1, top_k)]


def evaluate_evidence(
    hits: Sequence[RetrievalHit],
    *,
    min_rrf_score: float = DEFAULT_MIN_RRF_SCORE,
    min_rerank_score: float = DEFAULT_MIN_RERANK_SCORE,
    min_threshold_x1000: int | None = None,
) -> tuple[bool, float, str]:
    """Evaluate whether retrieved chunks meet the exact grounding score threshold before synthesis."""
    if not hits:
        return False, 0.0, "Không tìm thấy đoạn tài liệu phù hợp (0 đoạn)."

    top_rrf = max(hit.rrf_score for hit in hits)
    if top_rrf < min_rrf_score:
        return (
            False,
            top_rrf,
            f"Điểm RRF cao nhất ({top_rrf:.4f}) dưới ngưỡng ({min_rrf_score:.4f}).",
        )

    # Align strictly with Lean 4 GroundingKernel integer score_x1000 scale when configured.
    if min_threshold_x1000 is not None:
        top_score_x1000 = max(
            score_to_x1000(hit.rerank_score if hit.rerank_score is not None else hit.rrf_score)
            for hit in hits
        )
        if top_score_x1000 < min_threshold_x1000:
            return (
                False,
                top_score_x1000 / 1000.0,
                (
                    f"Điểm cao nhất ({top_score_x1000}/1000) dưới ngưỡng kiểm chứng "
                    f"({min_threshold_x1000}/1000)."
                ),
            )
        return (
            True,
            top_score_x1000 / 1000.0,
            f"Đủ bằng chứng ({len(hits)} đoạn, điểm cao nhất {top_score_x1000}/1000 >= {min_threshold_x1000}/1000).",
        )

    rerank_scores = [
        hit.rerank_score
        for hit in hits
        if hit.rerank_score is not None and math.isfinite(hit.rerank_score)
    ]
    top_rerank = max(rerank_scores) if rerank_scores else None
    if top_rerank is not None and top_rerank < min_rerank_score:
        return (
            False,
            top_rerank,
            f"Điểm rerank cao nhất ({top_rerank:.3f}) dưới ngưỡng ({min_rerank_score:.3f}).",
        )

    best_score = top_rerank if top_rerank is not None else top_rrf
    return True, best_score, f"Đủ bằng chứng ({len(hits)} đoạn, điểm cao nhất {best_score:.3f})."


class BoundedAgenticRetriever:
    """Bounded Stage 5 Agentic RAG retrieval orchestrator (<= 3 sub-queries, <= 2 rounds)."""

    def __init__(
        self,
        *,
        retriever: _RetrieverLike,
        client: LlamaServerClient | None = None,
        min_rrf_score: float = DEFAULT_MIN_RRF_SCORE,
        min_rerank_score: float = DEFAULT_MIN_RERANK_SCORE,
        min_threshold_x1000: int | None = None,
        planner_max_tokens: int = DEFAULT_PLANNER_MAX_TOKENS,
    ) -> None:
        self.retriever = retriever
        self.client = client
        self.min_rrf_score = float(min_rrf_score)
        self.min_rerank_score = float(min_rerank_score)
        self.min_threshold_x1000 = min_threshold_x1000
        self.planner_max_tokens = max(64, int(planner_max_tokens))

    def _run_subqueries(
        self,
        queries: Sequence[str],
        *,
        subject: str,
        top_k: int,
    ) -> tuple[list[list[RetrievalHit]], int]:
        """Run 1..MAX_SUB_QUERIES searches (concurrently when >1) preserving deterministic order."""
        capped = list(queries[:MAX_SUB_QUERIES])
        if not capped:
            return [], 0
        if len(capped) == 1:
            return [list(self.retriever.search(capped[0], subject=subject, top_k=top_k))], 1

        results: list[list[RetrievalHit]] = [[] for _ in capped]
        with ThreadPoolExecutor(
            max_workers=min(len(capped), MAX_SUB_QUERIES),
            thread_name_prefix="sdesk-subquery",
        ) as pool:
            futures = [
                pool.submit(self.retriever.search, sub_q, subject=subject, top_k=top_k)
                for sub_q in capped
            ]
            for idx, fut in enumerate(futures):
                try:
                    results[idx] = list(fut.result(timeout=DEFAULT_SUBQUERY_TIMEOUT_SECONDS))
                except TimeoutError:
                    results[idx] = []
        return results, len(capped)

    def _plan_sub_queries(
        self,
        question: str,
        *,
        subject: str,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> tuple[list[str], str]:
        """Use local LLM to decompose complex question into 2-3 sub-queries with safe fallback."""
        bounded_history = bound_conversation_history(history)
        if self.client is None:
            fallback = _heuristic_decompose(question, history=bounded_history)
            return fallback, "Chế độ ngoại tuyến -> tách truy vấn bằng quy tắc xác định."

        history_block = _format_history_for_planner(bounded_history)
        history_section = (
            f"Recent conversation context (resolve pronouns/references from this):\n{history_block}\n"
            if history_block
            else ""
        )
        user_prompt = (
            f"Subject scope: {subject}\n"
            f"{history_section}"
            f"Question: {question}\n"
            f"Produce 2 to {MAX_SUB_QUERIES} concise standalone search queries "
            "(include Vietnamese/English academic terms if useful)."
        )
        try:
            raw = self.client.complete_json(
                system_prompt=QUERY_PLAN_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                grammar=AGENT_QUERY_LIST_GBNF,
                max_tokens=self.planner_max_tokens,
            )
        except LlamaRuntimeError:
            fallback = _heuristic_decompose(question, history=bounded_history)
            return fallback, "LLM lập kế hoạch không khả dụng -> quay về truy vấn dự phòng."

        parsed = _parse_query_list_json(raw)
        if parsed is None:
            fallback = _heuristic_decompose(question, history=bounded_history)
            return fallback, "JSON lập kế hoạch không hợp lệ -> quay về truy vấn dự phòng."

        return parsed[:MAX_SUB_QUERIES], f"Đã tách thành {len(parsed[:MAX_SUB_QUERIES])} truy vấn con."

    def _rewrite_queries(
        self,
        question: str,
        *,
        subject: str,
        previous_queries: Sequence[str],
        history: Sequence[tuple[str, str]] | None = None,
    ) -> tuple[list[str], str]:
        """Generate 1 broadened/bilingual retry query set with deterministic fallback."""
        bounded_history = bound_conversation_history(history)
        if self.client is None:
            fallback = _heuristic_rewrite(question, previous_queries, history=bounded_history)
            return fallback, "Mở rộng từ khóa bằng quy tắc xác định."

        prev_block = "; ".join(previous_queries)
        history_block = _format_history_for_planner(bounded_history)
        history_section = (
            f"Recent conversation context (resolve pronouns/references from this):\n{history_block}\n"
            if history_block
            else ""
        )
        user_prompt = (
            f"Subject scope: {subject}\n"
            f"{history_section}"
            f"Original question: {question}\n"
            f"Previous queries with weak/no hits: {prev_block}\n"
            f"Produce 1 to {MAX_SUB_QUERIES} broadened or bilingual standalone academic search queries."
        )
        try:
            raw = self.client.complete_json(
                system_prompt=QUERY_REWRITE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                grammar=AGENT_QUERY_LIST_GBNF,
                max_tokens=self.planner_max_tokens,
            )
        except LlamaRuntimeError:
            fallback = _heuristic_rewrite(question, previous_queries, history=bounded_history)
            return fallback, "LLM viết lại không khả dụng -> mở rộng từ khóa dự phòng."

        parsed = _parse_query_list_json(raw)
        if parsed is None:
            fallback = _heuristic_rewrite(question, previous_queries, history=bounded_history)
            return fallback, "JSON viết lại không hợp lệ -> mở rộng từ khóa dự phòng."

        return parsed[:MAX_SUB_QUERIES], f"Đã viết lại {len(parsed[:MAX_SUB_QUERIES])} truy vấn mở rộng."

    def retrieve(
        self,
        question: str,
        *,
        subject: str,
        top_k: int = 5,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> AgenticRetrievalResult:
        """Execute bounded fast-path or agentic retrieval with at most 1 corrective retry."""
        steps: list[AgentStepTrace] = []
        search_calls = 0
        bounded_history = bound_conversation_history(history)

        # Step 1: Deterministic Fast-Path vs Agentic Routing (0 LLM calls).
        t0 = time.perf_counter()
        mode, route_note = classify_query_route(question)
        contextualized_q = contextualize_followup_query(question, bounded_history)
        if bounded_history and contextualized_q != " ".join(question.strip().split()):
            route_note = f"{route_note} (Đã ghép ngữ cảnh từ lịch sử hội thoại gần nhất.)"
        steps.append(
            AgentStepTrace(
                step_type="route",
                queries=[contextualized_q] if contextualized_q else [],
                chunks_found=0,
                note=route_note,
                elapsed_ms=_elapsed_ms(t0),
            )
        )

        # Step 2: Optional Query Decomposition (only for "agentic" mode).
        if mode == "agentic":
            t_plan = time.perf_counter()
            round1_queries, plan_note = self._plan_sub_queries(
                question,
                subject=subject,
                history=bounded_history,
            )
            round1_queries = _normalize_queries(round1_queries, fallback=contextualized_q or question)
            steps.append(
                AgentStepTrace(
                    step_type="decompose",
                    queries=round1_queries,
                    chunks_found=0,
                    note=plan_note,
                    elapsed_ms=_elapsed_ms(t_plan),
                )
            )
        else:
            round1_queries = _normalize_queries([contextualized_q], fallback=question)

        # Step 3: Retrieval Round 1 (strictly scoped to `subject`).
        t_ret1 = time.perf_counter()
        round1_hit_lists, calls1 = self._run_subqueries(
            round1_queries,
            subject=subject,
            top_k=top_k,
        )
        search_calls += calls1

        merged_hits = deduplicate_hits(round1_hit_lists, top_k=top_k)
        iterations = 1
        steps.append(
            AgentStepTrace(
                step_type="retrieve",
                queries=list(round1_queries[:MAX_SUB_QUERIES]),
                chunks_found=len(merged_hits),
                note=f"Vòng 1: thu được {len(merged_hits)} đoạn duy nhất sau khi gộp.",
                elapsed_ms=_elapsed_ms(t_ret1),
            )
        )

        # Step 4: Evaluate Evidence Sufficiency (exact GroundingKernel score_x1000 alignment).
        t_eval1 = time.perf_counter()
        sufficient, _score, eval_note = evaluate_evidence(
            merged_hits,
            min_rrf_score=self.min_rrf_score,
            min_rerank_score=self.min_rerank_score,
            min_threshold_x1000=self.min_threshold_x1000,
        )
        steps.append(
            AgentStepTrace(
                step_type="evaluate",
                queries=list(round1_queries[:MAX_SUB_QUERIES]),
                chunks_found=len(merged_hits),
                note=eval_note,
                elapsed_ms=_elapsed_ms(t_eval1),
            )
        )

        # Step 5: Bounded Corrective Retry (at most 1 retry -> hard cap MAX_RETRIEVAL_ROUNDS == 2).
        rewritten = False
        if not sufficient and iterations < MAX_RETRIEVAL_ROUNDS:
            t_rew = time.perf_counter()
            retry_queries, rewrite_note = self._rewrite_queries(
                question,
                subject=subject,
                previous_queries=round1_queries,
                history=bounded_history,
            )
            retry_queries = _normalize_queries(retry_queries, fallback=contextualized_q or question)
            rewritten = True
            steps.append(
                AgentStepTrace(
                    step_type="rewrite",
                    queries=retry_queries,
                    chunks_found=0,
                    note=rewrite_note,
                    elapsed_ms=_elapsed_ms(t_rew),
                )
            )

            t_ret2 = time.perf_counter()
            round2_sub_hits, calls2 = self._run_subqueries(
                retry_queries,
                subject=subject,
                top_k=top_k,
            )
            search_calls += calls2
            round2_hit_lists: list[Sequence[RetrievalHit]] = [merged_hits, *round2_sub_hits]

            merged_hits = deduplicate_hits(round2_hit_lists, top_k=top_k)
            iterations = 2
            steps.append(
                AgentStepTrace(
                    step_type="retrieve",
                    queries=list(retry_queries[:MAX_SUB_QUERIES]),
                    chunks_found=len(merged_hits),
                    note=f"Vòng 2 (thử lại): tổng {len(merged_hits)} đoạn duy nhất sau khi gộp.",
                    elapsed_ms=_elapsed_ms(t_ret2),
                )
            )

            t_eval2 = time.perf_counter()
            _sufficient2, _score2, eval_note2 = evaluate_evidence(
                merged_hits,
                min_rrf_score=self.min_rrf_score,
                min_rerank_score=self.min_rerank_score,
                min_threshold_x1000=self.min_threshold_x1000,
            )
            steps.append(
                AgentStepTrace(
                    step_type="evaluate",
                    queries=list(retry_queries[:MAX_SUB_QUERIES]),
                    chunks_found=len(merged_hits),
                    note=eval_note2,
                    elapsed_ms=_elapsed_ms(t_eval2),
                )
            )

        agent_trace = AgentTrace(
            mode=mode,
            iterations=iterations,
            rewritten=rewritten,
            steps=steps,
        )
        return AgenticRetrievalResult(
            hits=merged_hits,
            agent_trace=agent_trace,
            search_calls=search_calls,
        )
