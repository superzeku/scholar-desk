"""Layer-2/3 Grounded QA Engine: Loopback LLM + Mandatory Search-Before-Answer + Citation Enforcement.

Binding contracts:
- docs/ARCHITECTURE.md Sections 4 (KV-Cache), 5 (Bounded Loop max 3 cycles), 6 (Fail-Closed Gate)
- docs/SCHEMAS.md Section 4.2 (GroundedAnswer & inline [filename - Page X] rule)
- .agents/rules/security-and-eval.md Sections 1-2 (SUBJECT_FILTER_REQUIRED, Fail-Closed Grounding Gate)
- plans/milestone-2-local-rag.md Slice 12
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from pydantic import Field, ValidationError

from scholardesk.agentic_rag import (
    BoundedAgenticRetriever,
    bound_conversation_history,
    contextualize_followup_query,
)
from scholardesk.llm_runtime import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    LlamaRuntimeError,
    LlamaServerClient,
    validate_loopback_url,
)
from scholardesk.qa_system_prompt import (
    GROUNDED_ANSWER_GBNF,
    QA_SYSTEM_PROMPT,
    build_qa_user_prompt,
)
from scholardesk.rag_schemas import (
    AgentStepTrace,
    AgentTrace,
    Citation,
    GroundedAnswer,
    LocalSupplementResponse,
    QAMode,
    QATrace,
    RetrievalHit,
    WebSource,
)
from scholardesk.reranker import score_to_x1000
from scholardesk.retrieval import SubjectFilterRequiredError
from scholardesk.schemas import StrictSchema

MAX_QA_CYCLES = 3
DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE_THRESHOLD = 0.01
DEFAULT_QA_MAX_TOKENS = 768
MAX_QUOTE_SPAN_CHARS = 300
REFUSAL_INSUFFICIENT_EVIDENCE = "insufficient_evidence"
HIGH_CONFIDENCE_GROUNDED_THRESHOLD = 0.70

LOCAL_UNVERIFIED_WARNING_VI = (
    "Cảnh báo: Nội dung bổ sung này được tạo từ kiến thức nội tại của AI cục bộ (Qwen · Offline), "
    "chưa được xác minh từ tài liệu trong Vault và có thể chứa sai sót hoặc ảo giác (hallucination)."
)
WEB_EXTERNAL_WARNING_VI = (
    "Nguồn ngoài (Chưa vào Vault): Bản tóm tắt được AI cục bộ tổng hợp từ nguồn học thuật bên ngoài "
    "(chỉ gửi từ khóa đã làm sạch qua HTTP GET). Hãy lưu vào Inbox và kiểm chứng trước khi sử dụng."
)

# Static KV-cache-safe prompts (ZERO dynamic timestamps, dates, or session IDs).
LOCAL_SUPPLEMENT_SYSTEM_PROMPT: str = (
    "You are ScholarDesk's offline local academic tutor running strictly on the user's machine. "
    "Explain ONLY the missing aspects of the user's question that were not covered in their local Vault, "
    "using clear, structured Vietnamese (with standard English academic terms where appropriate). "
    "Be concise, honest about uncertainty, and NEVER pretend to cite Vault files or page numbers."
)

WEB_SUMMARY_SYSTEM_PROMPT: str = (
    "You are ScholarDesk's offline local summarizer. "
    "Summarize the provided external academic web excerpts in clear, concise Vietnamese to answer "
    "the missing parts of the user's question. "
    "Stick strictly to the provided excerpts, mention which source domain each point comes from, "
    "and NEVER claim the information came from the user's local Vault."
)

# External verification hook signature (allows Pure Lean 4 GroundingKernel to plug in cleanly).
ExternalGroundingVerifier = Callable[
    [GroundedAnswer, Sequence[RetrievalHit]], tuple[bool, str | None]
]


class RetrieverProtocol(Protocol):
    """Minimal retrieval interface required by GroundedQAEngine."""

    def search(
        self,
        query: str,
        *,
        subject: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RetrievalHit]: ...


class QAResult(StrictSchema):
    """Structured outcome combining the fail-closed GroundedAnswer and Layer-5 QATrace."""

    answer: GroundedAnswer
    trace: QATrace
    retrieved_hits: list[RetrievalHit] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    agent_trace: AgentTrace | None = None
    mode: QAMode = "strict"
    missing_aspects: list[str] = Field(default_factory=list)
    can_use_local_supplement: bool = False
    can_use_web_supplement: bool = False


def is_high_confidence_grounded(
    answer: GroundedAnswer,
    missing_aspects: Sequence[str],
) -> bool:
    """Return True iff local Vault produced a complete high-confidence Lean-verified GROUNDED answer."""
    return (
        answer.status == "GROUNDED"
        and len(missing_aspects) == 0
        and answer.confidence >= HIGH_CONFIDENCE_GROUNDED_THRESHOLD
    )


def analyze_missing_aspects(
    *,
    question: str,
    answer: GroundedAnswer,
    hits: Sequence[RetrievalHit],
    agent_trace: AgentTrace | None,
    validation_errors: Sequence[str] = (),
) -> list[str]:
    """Deterministically explain what aspects lack verified Vault evidence without altering Lean 4 verdicts."""
    missing: list[str] = []
    clean_q = " ".join(question.strip().split())
    short_q = clean_q[:140] + ("…" if len(clean_q) > 140 else "")

    if answer.status == "REFUSED":
        reason_upper = (answer.refusal_reason or "").upper()
        if not hits or "ZERO MATCHING CHUNKS" in reason_upper or "EMPTY_RETRIEVED_HITS" in reason_upper:
            missing.append(
                f"Không tìm thấy đoạn tài liệu nào trong Vault liên quan đến: \"{short_q}\"."
            )
        elif "SCORE_BELOW_THRESHOLD" in reason_upper or "BELOW THRESHOLD" in reason_upper:
            missing.append(
                "Các đoạn tài liệu hiện có trong Vault có độ liên quan thấp, "
                f"chưa đủ bằng chứng xác minh cho: \"{short_q}\"."
            )
        elif (
            "CITATION" in reason_upper
            or "UNRETRIEVED" in reason_upper
            or "HALLUCINATED" in reason_upper
            or "INLINE" in reason_upper
        ):
            missing.append(
                "Tài liệu hiện có không cung cấp đủ trích dẫn trực tiếp để kiểm chứng "
                "toàn bộ câu trả lời theo cổng Lean 4."
            )
        elif "OFFLINE" in reason_upper or "UNREACHABLE" in reason_upper:
            missing.append(
                "Máy chủ AI cục bộ (llama-server) hiện chưa sẵn sàng để tổng hợp bằng chứng từ Vault."
            )
        else:
            missing.append(
                f"Tài liệu trong Vault chưa đủ bằng chứng đã xác minh cho câu hỏi: \"{short_q}\"."
            )

        # Surface decomposed sub-queries from Agentic trace that remain uncovered.
        if agent_trace is not None:
            for step in agent_trace.steps:
                if step.step_type == "decompose" and len(step.queries) > 1:
                    for sub_q in step.queries[:3]:
                        item = f"Khía cạnh chưa có bằng chứng đủ mạnh: {sub_q}"
                        if item not in missing:
                            missing.append(item)
                    break
        return missing[:5]

    # When GROUNDED, inspect Agentic sub-queries for partial coverage gaps (deterministic lexical check).
    if agent_trace is not None:
        cited_ids = {cit.chunk_id for cit in answer.citations}
        cited_texts = [hit.text.casefold() for hit in hits if hit.chunk_id in cited_ids]
        combined_cited = " ".join(cited_texts)
        for step in agent_trace.steps:
            if step.step_type == "decompose" and len(step.queries) > 1:
                for sub_q in step.queries[:3]:
                    tokens = [
                        tok.casefold()
                        for tok in re.findall(r"[0-9A-Za-zÀ-ỹ]+", sub_q)
                        if len(tok) >= 3
                    ]
                    if not tokens:
                        continue
                    matched_count = sum(1 for tok in set(tokens) if tok in combined_cited)
                    if matched_count / len(set(tokens)) < 0.30:
                        missing.append(
                            f"Khía cạnh \"{sub_q}\" chưa được đề cập rõ trong các đoạn trích dẫn từ Vault."
                        )
                break

    if answer.confidence < HIGH_CONFIDENCE_GROUNDED_THRESHOLD and not missing:
        missing.append(
            f"Tài liệu trong Vault chỉ bao phủ một phần câu hỏi (độ tin cậy {int(round(answer.confidence * 100))}%)."
        )

    return missing[:5]


def generate_local_unverified_supplement(
    *,
    question: str,
    missing_aspects: Sequence[str],
    grounded_summary: str | None = None,
    llm_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
    client: LlamaServerClient | None = None,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    max_tokens: int = 768,
) -> LocalSupplementResponse:
    """Call local loopback llama-server for an opt-in UNVERIFIED_LOCAL_AI explanation of missing aspects."""
    t0 = time.perf_counter()
    if client is not None:
        validate_loopback_url(client.base_url)
        active_client = client
    else:
        validated = validate_loopback_url(llm_url)
        active_client = LlamaServerClient(base_url=validated, timeout_seconds=timeout_seconds)

    missing_block = "\n".join(f"- {item}" for item in missing_aspects if item.strip())
    if not missing_block:
        missing_block = f"- Toàn bộ phần chưa được tài liệu Vault giải đáp của câu hỏi: {question.strip()}"

    grounded_block = (
        f"\n[ALREADY_GROUNDED_IN_VAULT]\n{grounded_summary.strip()[:1200]}\n"
        if grounded_summary and grounded_summary.strip()
        else ""
    )
    user_prompt = (
        f"[QUESTION]\n{question.strip()}\n"
        f"{grounded_block}"
        f"\n[MISSING_ASPECTS_TO_EXPLAIN]\n{missing_block}\n\n"
        "Hãy giải thích ngắn gọn, rõ ràng phần còn thiếu ở trên bằng kiến thức nền tảng. "
        "Không bịa đặt tên tệp hay số trang Vault."
    )

    text = active_client.complete_text(
        system_prompt=LOCAL_SUPPLEMENT_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        max_tokens=max_tokens,
    )
    if not text:
        raise LlamaRuntimeError("Local llama-server returned empty supplement text.")

    elapsed_ms = max(0, int(round((time.perf_counter() - t0) * 1000.0)))
    return LocalSupplementResponse(
        label="UNVERIFIED_LOCAL_AI",
        text=text,
        warning=LOCAL_UNVERIFIED_WARNING_VI,
        elapsed_ms=elapsed_ms,
    )


def summarize_web_sources_locally(
    *,
    question: str,
    missing_aspects: Sequence[str],
    sources: Sequence[WebSource],
    llm_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
    client: LlamaServerClient | None = None,
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    max_tokens: int = 768,
) -> str:
    """Summarize fetched web excerpts locally via loopback llama-server with deterministic offline fallback."""
    if not sources:
        return (
            "Không tìm thấy trích đoạn phù hợp từ các nguồn học thuật được phép "
            "(Wikipedia, arXiv, DuckDuckGo Lite) cho cụm từ khóa đã làm sạch."
        )

    excerpts_block = "\n\n".join(
        f"[{idx}] ({src.domain}) {src.title}\n{src.snippet}"
        for idx, src in enumerate(sources, start=1)
    )
    missing_block = (
        "\n".join(f"- {item}" for item in missing_aspects if item.strip())
        if missing_aspects
        else f"- {question.strip()}"
    )
    user_prompt = (
        f"[QUESTION]\n{question.strip()}\n\n"
        f"[MISSING_ASPECTS]\n{missing_block}\n\n"
        f"[EXTERNAL_WEB_EXCERPTS]\n{excerpts_block}\n\n"
        "Hãy tóm tắt ngắn gọn bằng tiếng Việt những điểm chính từ các trích đoạn trên."
    )

    try:
        if client is not None:
            validate_loopback_url(client.base_url)
            active_client = client
        else:
            validated = validate_loopback_url(llm_url)
            active_client = LlamaServerClient(base_url=validated, timeout_seconds=timeout_seconds)
        summary = active_client.complete_text(
            system_prompt=WEB_SUMMARY_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=max_tokens,
        )
        if summary:
            return summary
    except LlamaRuntimeError:
        pass

    # Deterministic fallback when local llama-server is offline: format clean bullet list from sources.
    bullets = [
        f"- **{src.title}** (`{src.domain}`): {src.snippet}"
        for src in sources
    ]
    return "Tổng hợp nhanh từ các nguồn học thuật bên ngoài (AI cục bộ đang tắt):\n\n" + "\n".join(bullets)


def _validate_non_empty_subject(subject: str) -> str:
    if not isinstance(subject, str) or not subject.strip():
        raise SubjectFilterRequiredError()
    cleaned = subject.strip()
    if "\x00" in cleaned:
        raise SubjectFilterRequiredError("Subject filter must not contain null bytes.")
    return cleaned


def _format_pydantic_errors(exc: ValidationError) -> str:
    """Format Pydantic validation errors into compact 'field: msg' diagnostics."""
    parts: list[str] = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(segment) for segment in err.get("loc", ()))
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{loc}: {msg}" if loc else msg)
    summary = "; ".join(parts) if parts else "validation failed"
    return f"GroundedAnswer schema validation failed ({exc.error_count()} error(s)): {summary}"


def _normalize_raw_answer_payload(parsed: object) -> object:
    """Normalize harmless small-model JSON formatting quirks before strict Pydantic/Lean checks.

    Never relaxes grounding invariants (citations, chunk_id, page bounds, or inline citations).
    """
    if not isinstance(parsed, dict):
        return parsed

    data = dict(parsed)

    # Small models often emit "" instead of null for refusal_reason when status is GROUNDED.
    if (
        data.get("status") == "GROUNDED"
        and isinstance(data.get("refusal_reason"), str)
        and not data["refusal_reason"].strip()
    ):
        data["refusal_reason"] = None

    # Safely cap overly long citation quote_span strings to schema limit (valid UTF-8 code points).
    raw_citations = data.get("citations")
    if isinstance(raw_citations, list):
        normalized_citations: list[object] = []
        for item in raw_citations:
            if isinstance(item, dict):
                raw_quote = item.get("quote_span")
                if isinstance(raw_quote, str) and len(raw_quote) > MAX_QUOTE_SPAN_CHARS:
                    updated = dict(item)
                    truncated = raw_quote[:MAX_QUOTE_SPAN_CHARS].rstrip()
                    updated["quote_span"] = truncated if truncated else raw_quote[:MAX_QUOTE_SPAN_CHARS]
                    normalized_citations.append(updated)
                else:
                    normalized_citations.append(item)
            else:
                normalized_citations.append(item)
        data["citations"] = normalized_citations

    return data


def _build_refusal_answer(*, subject: str, reason: str) -> GroundedAnswer:
    """Construct a schema-valid fail-closed REFUSED GroundedAnswer."""
    clean_reason = reason.strip() if reason.strip() else REFUSAL_INSUFFICIENT_EVIDENCE
    if not clean_reason.startswith(REFUSAL_INSUFFICIENT_EVIDENCE):
        clean_reason = f"{REFUSAL_INSUFFICIENT_EVIDENCE}: {clean_reason}"
    return GroundedAnswer(
        answer_markdown=(
            f"Unable to provide a grounded answer for subject `{subject}` "
            f"({clean_reason})."
        ),
        citations=[],
        confidence=0.0,
        refusal_reason=clean_reason,
        status="REFUSED",
        subject=subject,
    )


def _citation_inline_patterns(citation: Citation) -> tuple[re.Pattern[str], ...]:
    """Build strict regexes matching inline [filename - Page X] / [rel_path - Page X..Y] markers."""
    sources = [re.escape(citation.filename)]
    if citation.rel_path != citation.filename:
        sources.append(re.escape(citation.rel_path))
    source_alt = "|".join(sources)

    if citation.page_start == citation.page_end:
        page_expr = f"{citation.page_start}"
    else:
        page_expr = (
            f"(?:{citation.page_start}"
            f"(?:\\s*(?:\\.\\.|-)\\s*{citation.page_end})?)"
        )
    pattern = re.compile(
        rf"\[\s*(?:{source_alt})\s*[-–]\s*Pages?\s+{page_expr}\s*\]",
        flags=re.IGNORECASE,
    )
    return (pattern,)


def _check_inline_citations(answer_markdown: str, citations: Sequence[Citation]) -> str | None:
    """Ensure every non-empty factual paragraph in answer_markdown contains a verified inline citation."""
    stripped = answer_markdown.strip()
    if not stripped:
        return "answer_markdown must be non-empty when status is 'GROUNDED'."

    patterns: list[re.Pattern[str]] = []
    for citation in citations:
        patterns.extend(_citation_inline_patterns(citation))

    paragraphs = [block.strip() for block in re.split(r"\n\s*\n", stripped) if block.strip()]
    factual_paragraphs = [
        para for para in paragraphs if not re.match(r"^#{1,6}\s+\S", para)
    ]
    if not factual_paragraphs:
        factual_paragraphs = paragraphs

    for idx, para in enumerate(factual_paragraphs, start=1):
        if not any(pat.search(para) for pat in patterns):
            return (
                f"Paragraph {idx} in answer_markdown is missing a verified inline citation "
                "matching [filename - Page X]."
            )
    return None


class GroundingGate:
    """Layer-3 deterministic fail-closed verification gate for GroundedAnswer outputs."""

    def __init__(
        self,
        *,
        min_score_threshold: float = DEFAULT_MIN_SCORE_THRESHOLD,
        external_verifier: ExternalGroundingVerifier | None = None,
    ) -> None:
        if not math.isfinite(min_score_threshold) or min_score_threshold < 0.0:
            raise ValueError(
                f"min_score_threshold must be a finite number >= 0.0; got {min_score_threshold}."
            )
        self.min_score_threshold = float(min_score_threshold)
        self.external_verifier = external_verifier

    def effective_min_threshold_x1000(self) -> int | None:
        """Return integer min_threshold_x1000 from attached external verifier (e.g. LeanGroundingVerifier)."""
        raw = getattr(self.external_verifier, "min_threshold_x1000", None)
        if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw <= 1000:
            return raw
        return None

    def check_retrieval(
        self, hits: Sequence[RetrievalHit]
    ) -> tuple[bool, float, str | None]:
        """Pre-LLM retrieval threshold check (0 LLM synthesis calls when evidence cannot pass gate)."""
        if not hits:
            return False, 0.0, f"{REFUSAL_INSUFFICIENT_EVIDENCE}: zero matching chunks retrieved"

        top_score = max(hit.rrf_score for hit in hits)
        if top_score < self.min_score_threshold:
            return (
                False,
                top_score,
                (
                    f"{REFUSAL_INSUFFICIENT_EVIDENCE}: top retrieval score {top_score:.4f} "
                    f"is below threshold {self.min_score_threshold:.4f}"
                ),
            )

        # Fail-closed pre-synthesis gate matching Lean 4 GroundingKernel's exact integer score_x1000 check.
        # Prevents wasting local llama-server inference cycles on hits guaranteed to fail SCORE_BELOW_THRESHOLD.
        min_threshold_x1000 = self.effective_min_threshold_x1000()
        if min_threshold_x1000 is not None:
            top_score_x1000 = max(
                score_to_x1000(hit.rerank_score if hit.rerank_score is not None else hit.rrf_score)
                for hit in hits
            )
            if top_score_x1000 < min_threshold_x1000:
                return (
                    False,
                    top_score,
                    (
                        f"SCORE_BELOW_THRESHOLD: top retrieval score {top_score_x1000}/1000 "
                        f"is below grounding threshold {min_threshold_x1000}/1000"
                    ),
                )

        return True, top_score, None

    def verify_answer(
        self,
        raw_output: str,
        *,
        requested_subject: str,
        retrieved_hits: Sequence[RetrievalHit],
    ) -> tuple[GroundedAnswer | None, str | None]:
        """Parse and strictly verify LLM JSON output against retrieved chunks and citation rules."""
        try:
            parsed = json.loads(raw_output)
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON output from local llama-server: {exc.msg}"

        normalized = _normalize_raw_answer_payload(parsed)
        try:
            answer = GroundedAnswer.model_validate(normalized)
        except ValidationError as exc:
            return None, _format_pydantic_errors(exc)

        if answer.subject != requested_subject:
            return (
                None,
                f"Answer subject '{answer.subject}' does not match requested subject '{requested_subject}'.",
            )

        if answer.status == "REFUSED":
            return answer, None

        hits_by_id: dict[str, RetrievalHit] = {hit.chunk_id: hit for hit in retrieved_hits}
        if not answer.citations:
            return None, "GROUNDED answer must include at least one verified citation."

        for citation in answer.citations:
            hit = hits_by_id.get(citation.chunk_id)
            if hit is None:
                return (
                    None,
                    f"Hallucinated citation chunk_id '{citation.chunk_id}' not in current-turn retrieved chunks.",
                )
            if citation.rel_path != hit.rel_path:
                return (
                    None,
                    f"Citation rel_path '{citation.rel_path}' does not match retrieved hit '{hit.rel_path}'.",
                )
            if citation.filename != hit.filename:
                return (
                    None,
                    f"Citation filename '{citation.filename}' does not match retrieved hit '{hit.filename}'.",
                )
            if citation.page_start != hit.page_start or citation.page_end != hit.page_end:
                return (
                    None,
                    (
                        f"Citation page span {citation.page_start}..{citation.page_end} does not match "
                        f"retrieved hit {hit.page_start}..{hit.page_end} for chunk '{citation.chunk_id}'."
                    ),
                )
            if citation.page_number != hit.page_start:
                return (
                    None,
                    (
                        f"Citation page_number {citation.page_number} does not match "
                        f"retrieved page_start {hit.page_start}."
                    ),
                )

        inline_error = _check_inline_citations(answer.answer_markdown, answer.citations)
        if inline_error is not None:
            return None, inline_error

        if self.external_verifier is not None:
            ok, ext_reason = self.external_verifier(answer, retrieved_hits)
            if not ok:
                return None, ext_reason or "External grounding verifier rejected answer."

        return answer, None


class GroundedQAEngine:
    """Layer-2/3 offline grounded Q&A engine with loopback-only LLM and fail-closed citation gate."""

    def __init__(
        self,
        *,
        retriever: RetrieverProtocol,
        llm_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
        client: LlamaServerClient | None = None,
        min_score_threshold: float = DEFAULT_MIN_SCORE_THRESHOLD,
        max_cycles: int = MAX_QA_CYCLES,
        top_k: int = DEFAULT_TOP_K,
        max_tokens: int = DEFAULT_QA_MAX_TOKENS,
        request_timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        gate: GroundingGate | None = None,
    ) -> None:
        if max_cycles < 1 or max_cycles > MAX_QA_CYCLES:
            raise ValueError(f"max_cycles must be between 1 and {MAX_QA_CYCLES}; got {max_cycles}.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1; got {top_k}.")
        if max_tokens < 64:
            raise ValueError(f"max_tokens must be >= 64; got {max_tokens}.")

        # Ring-1 Containment: validate loopback URL immediately BEFORE any retrieval or network I/O.
        if client is not None:
            validate_loopback_url(client.base_url)
            self.client = client
        else:
            validated_url = validate_loopback_url(llm_url)
            self.client = LlamaServerClient(
                base_url=validated_url,
                timeout_seconds=request_timeout_seconds,
            )

        self.retriever = retriever
        self.max_cycles = max_cycles
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.gate = (
            gate
            if gate is not None
            else GroundingGate(min_score_threshold=min_score_threshold)
        )

    def ask(
        self,
        question: str,
        *,
        subject: str,
        top_k: int | None = None,
        history: Sequence[tuple[str, str]] | None = None,
        agentic: bool = False,
        mode: QAMode = "strict",
    ) -> QAResult:
        """Execute search-before-answer grounded Q&A; fail closed to REFUSED on any gate failure."""
        def _finalize_result(
            *,
            final_answer: GroundedAnswer,
            final_trace: QATrace,
            final_hits: list[RetrievalHit],
            final_errors: list[str],
            final_agent_trace: AgentTrace | None,
        ) -> QAResult:
            missing = analyze_missing_aspects(
                question=question,
                answer=final_answer,
                hits=final_hits,
                agent_trace=final_agent_trace,
                validation_errors=final_errors,
            )
            can_local = (mode == "hybrid") and (
                final_answer.status == "REFUSED" or len(missing) > 0
            )
            return QAResult(
                answer=final_answer,
                trace=final_trace,
                retrieved_hits=final_hits,
                validation_errors=final_errors,
                agent_trace=final_agent_trace,
                mode=mode,
                missing_aspects=missing,
                can_use_local_supplement=can_local,
                can_use_web_supplement=False,
            )
        # Ring-1 Containment re-check before any retrieval or network I/O.
        validate_loopback_url(self.client.base_url)

        # Ring-1 Mandatory Subject Isolation.
        cleaned_subject = _validate_non_empty_subject(subject)
        effective_top_k = self.top_k if top_k is None else top_k
        if effective_top_k < 1:
            raise ValueError(f"top_k must be >= 1; got {effective_top_k}.")

        events: list[str] = []
        validation_errors: list[str] = []
        agent_trace: AgentTrace | None = None
        bounded_history = bound_conversation_history(history)

        # 1. Mandatory Search-Before-Answer (structurally precedes any synthesis LLM call).
        if agentic:
            orchestrator = BoundedAgenticRetriever(
                retriever=self.retriever,
                client=self.client,
                min_rrf_score=self.gate.min_score_threshold,
                min_threshold_x1000=self.gate.effective_min_threshold_x1000(),
            )
            agentic_result = orchestrator.retrieve(
                question,
                subject=cleaned_subject,
                top_k=effective_top_k,
                history=bounded_history,
            )
            hits = agentic_result.hits
            agent_trace = agentic_result.agent_trace
        else:
            search_query = contextualize_followup_query(question, bounded_history)
            hits = self.retriever.search(search_query, subject=cleaned_subject, top_k=effective_top_k)

        events.append("hybrid_search")
        retrieved_chunk_ids = [hit.chunk_id for hit in hits]

        # 2. Pre-LLM Deterministic Short-Circuit (0 synthesis LLM calls if retrieval fails gate).
        t_gate = time.perf_counter()
        retrieval_ok, top_score, retrieval_reason = self.gate.check_retrieval(hits)
        if not retrieval_ok:
            events.append("grounding_gate")
            if agent_trace is not None:
                gate_ms = max(0, int(round((time.perf_counter() - t_gate) * 1000.0)))
                agent_trace = agent_trace.model_copy(
                    update={
                        "steps": [
                            *agent_trace.steps,
                            AgentStepTrace(
                                step_type="verify",
                                queries=[],
                                chunks_found=len(hits),
                                note=(
                                    f"Chặn trước tổng hợp LLM (0 lượt gọi LLM): "
                                    f"{retrieval_reason or REFUSAL_INSUFFICIENT_EVIDENCE}"
                                ),
                                elapsed_ms=gate_ms,
                            ),
                        ]
                    }
                )
            refusal = _build_refusal_answer(
                subject=cleaned_subject,
                reason=retrieval_reason or REFUSAL_INSUFFICIENT_EVIDENCE,
            )
            trace = QATrace(
                events=events,
                subject=cleaned_subject,
                retrieved_chunk_ids=retrieved_chunk_ids,
                top_rrf_score=top_score,
                cycles_used=0,
                gate_verdict="REFUSED",
            )
            return _finalize_result(
                final_answer=refusal,
                final_trace=trace,
                final_hits=list(hits),
                final_errors=validation_errors,
                final_agent_trace=agent_trace,
            )

        # 3. Bounded Loop (max 3 cycles) with GBNF + Pydantic v2 + deterministic citation verifier.
        t_synth_verify = time.perf_counter()
        cycles_used = 0
        for cycle in range(1, self.max_cycles + 1):
            cycles_used = cycle
            user_prompt = build_qa_user_prompt(
                subject=cleaned_subject,
                question=question,
                hits=hits,
                history=bounded_history or None,
                retry_diagnostics=validation_errors,
            )
            events.append("llm_complete")
            try:
                raw_output = self.client.complete_json(
                    system_prompt=QA_SYSTEM_PROMPT,
                    user_prompt=user_prompt,
                    grammar=GROUNDED_ANSWER_GBNF,
                    max_tokens=self.max_tokens,
                )
            except LlamaRuntimeError as exc:
                err_msg = f"local llama-server offline or unreachable ({exc})"
                validation_errors.append(err_msg)
                events.append("grounding_gate")
                if agent_trace is not None:
                    verify_ms = max(0, int(round((time.perf_counter() - t_synth_verify) * 1000.0)))
                    agent_trace = agent_trace.model_copy(
                        update={
                            "steps": [
                                *agent_trace.steps,
                                AgentStepTrace(
                                    step_type="verify",
                                    queries=[],
                                    chunks_found=len(hits),
                                    note=f"LLM ngoại tuyến ({cycles_used} lượt) -> REFUSED.",
                                    elapsed_ms=verify_ms,
                                ),
                            ]
                        }
                    )
                refusal = _build_refusal_answer(subject=cleaned_subject, reason=err_msg)
                trace = QATrace(
                    events=events,
                    subject=cleaned_subject,
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    top_rrf_score=top_score,
                    cycles_used=cycles_used,
                    gate_verdict="REFUSED",
                )
                return _finalize_result(
                    final_answer=refusal,
                    final_trace=trace,
                    final_hits=list(hits),
                    final_errors=validation_errors,
                    final_agent_trace=agent_trace,
                )

            verified_answer, error = self.gate.verify_answer(
                raw_output,
                requested_subject=cleaned_subject,
                retrieved_hits=hits,
            )
            if verified_answer is not None:
                events.append("grounding_gate")
                if agent_trace is not None:
                    verify_ms = max(0, int(round((time.perf_counter() - t_synth_verify) * 1000.0)))
                    agent_trace = agent_trace.model_copy(
                        update={
                            "steps": [
                                *agent_trace.steps,
                                AgentStepTrace(
                                    step_type="verify",
                                    queries=[],
                                    chunks_found=len(hits),
                                    note=(
                                        f"Tổng hợp + kiểm chứng Lean 4 -> {verified_answer.status} "
                                        f"({cycles_used} lượt gọi LLM)."
                                    ),
                                    elapsed_ms=verify_ms,
                                ),
                            ]
                        }
                    )
                trace = QATrace(
                    events=events,
                    subject=cleaned_subject,
                    retrieved_chunk_ids=retrieved_chunk_ids,
                    top_rrf_score=top_score,
                    cycles_used=cycles_used,
                    gate_verdict=verified_answer.status,
                )
                return _finalize_result(
                    final_answer=verified_answer,
                    final_trace=trace,
                    final_hits=list(hits),
                    final_errors=validation_errors,
                    final_agent_trace=agent_trace,
                )

            if error is not None:
                validation_errors.append(error)

        # 4. Fail-Closed Exhaustion Fallback.
        events.append("grounding_gate")
        final_reason = (
            validation_errors[-1]
            if validation_errors
            else "citation verification failed after maximum retry cycles"
        )
        if agent_trace is not None:
            verify_ms = max(0, int(round((time.perf_counter() - t_synth_verify) * 1000.0)))
            agent_trace = agent_trace.model_copy(
                update={
                    "steps": [
                        *agent_trace.steps,
                        AgentStepTrace(
                            step_type="verify",
                            queries=[],
                            chunks_found=len(hits),
                            note=f"Hết vòng kiểm chứng ({cycles_used} lượt) -> REFUSED: {final_reason}",
                            elapsed_ms=verify_ms,
                        ),
                    ]
                }
            )
        refusal = _build_refusal_answer(subject=cleaned_subject, reason=final_reason)
        trace = QATrace(
            events=events,
            subject=cleaned_subject,
            retrieved_chunk_ids=retrieved_chunk_ids,
            top_rrf_score=top_score,
            cycles_used=cycles_used,
            gate_verdict="REFUSED",
        )
        return _finalize_result(
            final_answer=refusal,
            final_trace=trace,
            final_hits=list(hits),
            final_errors=validation_errors,
            final_agent_trace=agent_trace,
        )
