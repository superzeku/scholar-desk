"""Constrained Pydantic v2 I/O schemas for ScholarDesk Milestone 2 (Local RAG & Study Assistant).

Binding contracts:
- docs/SCHEMAS.md Sections 2, 3, and 4.2 (SQLite WAL, LanceDB document_chunks, GroundedAnswer)
- plans/milestone-2-local-rag.md Slices 10-13
- .agents/rules/python-core.md Section 1 (ConfigDict(extra="forbid"))
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from scholardesk.schemas import SHA256_PATTERN, DocType, StrictSchema

IngestionFileStatus = Literal[
    "indexed",
    "reindexed",
    "skipped_unchanged",
    "unsupported",
    "empty",
]
GroundingStatus = Literal["GROUNDED", "REFUSED"]
QAMode = Literal["strict", "hybrid"]
LocalSupplementLabel = Literal["UNVERIFIED_LOCAL_AI"]
WebSupplementLabel = Literal["WEB_EXTERNAL_UNVERIFIED"]
StudyMessageRole = Literal["user", "assistant", "tool", "compaction_summary"]
GateVerdict = Literal["GROUNDED", "REFUSED", "NA"]
AgentStepType = Literal["route", "decompose", "retrieve", "evaluate", "rewrite", "verify"]
AgentMode = Literal["fast", "agentic"]

MAX_HISTORY_TURNS = 3
MAX_HISTORY_QUESTION_CHARS = 500
MAX_HISTORY_ANSWER_CHARS = 1200


class ConversationTurn(StrictSchema):
    """Single bounded prior Q&A turn passed as optional multi-turn context in POST /ask."""

    question: str = Field(min_length=1, max_length=MAX_HISTORY_QUESTION_CHARS)
    answer: str = Field(min_length=1, max_length=MAX_HISTORY_ANSWER_CHARS)

    @model_validator(mode="after")
    def _validate_non_blank(self) -> ConversationTurn:
        cleaned_q = self.question.strip()
        cleaned_a = self.answer.strip()
        if not cleaned_q:
            raise ValueError("ConversationTurn.question must be non-empty.")
        if not cleaned_a:
            raise ValueError("ConversationTurn.answer must be non-empty.")
        if "\x00" in cleaned_q or "\x00" in cleaned_a:
            raise ValueError("ConversationTurn fields must not contain null bytes.")
        self.question = cleaned_q
        self.answer = cleaned_a
        return self


class DocumentChunk(StrictSchema):
    """Page-aware chunk matching docs/SCHEMAS.md §3 plus Slice 10 span metadata."""

    chunk_id: str = Field(min_length=1)
    file_sha256: str = Field(pattern=SHA256_PATTERN)
    rel_path: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    subject: str = Field(min_length=1, max_length=64)
    doc_type: DocType = "other"
    page_number: int = Field(ge=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    char_offset: int = Field(ge=0)
    text: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_page_bounds(self) -> DocumentChunk:
        if self.page_end < self.page_start:
            raise ValueError(f"page_end ({self.page_end}) must be >= page_start ({self.page_start}).")
        if self.page_number != self.page_start:
            raise ValueError(f"page_number ({self.page_number}) must equal page_start ({self.page_start}).")
        return self

    @property
    def doc_sha256(self) -> str:
        """Canonical alias for file_sha256."""
        return self.file_sha256

    @property
    def course_code(self) -> str:
        """Canonical alias for subject."""
        return self.subject


class SkippedFileError(StrictSchema):
    """Non-fatal per-file warning recorded when a corrupted or unreadable file is skipped."""

    path: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class IngestionFileResult(StrictSchema):
    """Result of ingesting a single Vault document."""

    rel_path: str = Field(min_length=1)
    file_sha256: str = Field(pattern=SHA256_PATTERN)
    previous_sha256: str | None = Field(default=None, pattern=SHA256_PATTERN)
    subject: str = Field(min_length=1, max_length=64)
    doc_type: DocType = "other"
    page_count: int = Field(ge=0)
    status: IngestionFileStatus
    chunks: list[DocumentChunk] = Field(default_factory=list)
    error: str | None = None


class IngestionSummary(StrictSchema):
    """Aggregate summary returned by Vault-wide ingestion."""

    indexed_count: int = Field(ge=0)
    reindexed_count: int = Field(ge=0)
    skipped_count: int = Field(ge=0)
    empty_count: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    pruned_dirs_count: int = Field(default=0, ge=0)
    ignored_unsupported_count: int = Field(default=0, ge=0)
    cancelled: bool = False
    files: list[IngestionFileResult] = Field(default_factory=list)
    skipped_errors: list[SkippedFileError] = Field(default_factory=list)


class RetrievalHit(StrictSchema):
    """Single hybrid retrieval hit combining dense vector, BM25, and RRF scores."""

    chunk_id: str = Field(min_length=1)
    file_sha256: str = Field(pattern=SHA256_PATTERN)
    rel_path: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    subject: str = Field(min_length=1, max_length=64)
    doc_type: DocType = "other"
    page_number: int = Field(ge=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    text: str = Field(min_length=1)
    vector_score: float = Field(allow_inf_nan=False)
    bm25_score: float = Field(allow_inf_nan=False)
    rrf_score: float = Field(ge=0.0, allow_inf_nan=False)
    rerank_score: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_page_bounds(self) -> RetrievalHit:
        if self.page_end < self.page_start:
            raise ValueError(f"page_end ({self.page_end}) must be >= page_start ({self.page_start}).")
        if self.page_number != self.page_start:
            raise ValueError(f"page_number ({self.page_number}) must equal page_start ({self.page_start}).")
        return self


class Citation(StrictSchema):
    """Verified citation pointer matching docs/SCHEMAS.md §4.2 plus page span."""

    chunk_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    rel_path: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    quote_span: str = Field(min_length=1, max_length=300)

    @model_validator(mode="after")
    def _validate_page_bounds(self) -> Citation:
        if self.page_end < self.page_start:
            raise ValueError(f"page_end ({self.page_end}) must be >= page_start ({self.page_start}).")
        if self.page_number != self.page_start:
            raise ValueError(f"page_number ({self.page_number}) must equal page_start ({self.page_start}).")
        return self


class GroundedAnswer(StrictSchema):
    """Fail-closed study answer contract matching docs/SCHEMAS.md §4.2."""

    answer_markdown: str
    citations: list[Citation]
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    refusal_reason: str | None
    status: GroundingStatus
    subject: str = Field(min_length=1, max_length=64)

    @model_validator(mode="after")
    def _validate_grounding_invariants(self) -> GroundedAnswer:
        if self.status == "REFUSED":
            if self.refusal_reason is None or not self.refusal_reason.strip():
                raise ValueError("refusal_reason must be non-empty when status is 'REFUSED'.")
        else:
            if not self.citations:
                raise ValueError("citations must be non-empty when status is 'GROUNDED'.")
            if self.refusal_reason is not None:
                raise ValueError("refusal_reason must be None when status is 'GROUNDED'.")
        return self


class AgentStepTrace(StrictSchema):
    """Single bounded step executed by the Agentic RAG retrieval orchestrator."""

    step_type: AgentStepType
    queries: list[str] = Field(default_factory=list)
    chunks_found: int = Field(default=0, ge=0)
    note: str = ""
    elapsed_ms: int = Field(default=0, ge=0)


class AgentTrace(StrictSchema):
    """Structured execution trace for Stage 5 Bounded Agentic RAG."""

    mode: AgentMode
    iterations: int = Field(ge=1, le=2)
    rewritten: bool = False
    steps: list[AgentStepTrace] = Field(default_factory=list)


class QATrace(StrictSchema):
    """Execution trace for Layer-5 behavioral trace assertions."""

    events: list[str] = Field(default_factory=list)
    subject: str = Field(min_length=1, max_length=64)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    top_rrf_score: float = Field(ge=0.0, allow_inf_nan=False)
    cycles_used: int = Field(ge=0)
    gate_verdict: GroundingStatus


class StudySessionRecord(StrictSchema):
    """SQLite study_sessions row representation."""

    session_id: str = Field(min_length=1)
    subject: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1)
    created_at: str = Field(min_length=1)
    updated_at: str = Field(min_length=1)


class StudyMessageRecord(StrictSchema):
    """SQLite study_messages row representation with parsed citations."""

    message_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    turn_index: int = Field(ge=0)
    role: StudyMessageRole
    content: str
    citations: list[Citation] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    gate_verdict: GateVerdict = "NA"
    created_at: str = Field(min_length=1)


class GroundingRetrievedHit(StrictSchema):
    """Single retrieved hit entry sent to Lean 4 GroundingKernel (integer score_x1000)."""

    chunk_id: str = Field(min_length=1)
    rel_path: str = Field(min_length=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    score_x1000: int = Field(ge=0, le=1000)

    @model_validator(mode="after")
    def _validate_page_bounds(self) -> GroundingRetrievedHit:
        if self.page_end < self.page_start:
            raise ValueError(f"page_end ({self.page_end}) must be >= page_start ({self.page_start}).")
        return self


class GroundingCitedChunk(StrictSchema):
    """Single cited chunk pointer sent to Lean 4 GroundingKernel."""

    chunk_id: str = Field(min_length=1)
    rel_path: str = Field(min_length=1)
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)

    @model_validator(mode="after")
    def _validate_page_bounds(self) -> GroundingCitedChunk:
        if self.page_end < self.page_start:
            raise ValueError(f"page_end ({self.page_end}) must be >= page_start ({self.page_start}).")
        return self


class GroundingKernelInput(StrictSchema):
    """Input JSON contract for Lean 4 GroundingKernel (formal-spec/GroundingKernel.lean)."""

    search_executed: bool
    subject_matched: bool
    has_inline_citations: bool
    min_threshold_x1000: int = Field(default=650, ge=0, le=1000)
    retrieved_hits: list[GroundingRetrievedHit] = Field(default_factory=list)
    citations: list[GroundingCitedChunk] = Field(default_factory=list)


class GroundingKernelVerdict(StrictSchema):
    """Output JSON contract from Lean 4 GroundingKernel (docs/TOOLS_SPEC.md Section 4.2)."""

    reasons: list[str] = Field(default_factory=list)
    verdict: GroundingStatus


class QAResponse(StrictSchema):
    """Dual-mode Q&A HTTP response contract preserving strict Lean 4 Zone 1 semantics."""

    ok: Literal[True] = True
    answer: GroundedAnswer
    retrieved_count: int = Field(ge=0)
    session_id: str | None = None
    trace: QATrace
    agent_trace: AgentTrace | None = None
    mode: QAMode = "strict"
    missing_aspects: list[str] = Field(default_factory=list)
    can_use_local_supplement: bool = False
    can_use_web_supplement: bool = False
    remaining_web_quota: int | None = Field(default=None, ge=0)
    web_supplement: WebSupplementResponse | None = None
    local_supplement: LocalSupplementResponse | None = None
    zone3_source: Literal["none", "web", "local_offline_fallback"] = "none"
    zone3_fallback_reason: str | None = None
    cache_hit: bool = False
    cached: bool = False
    elapsed_ms: int = Field(default=0, ge=0)
    raw_question: str | None = None
    normalized_question: str | None = None
    query_rewritten: bool = False
    normalize_ms: int = Field(default=0, ge=0)
    stage_timings: dict[str, int] | None = None


class LocalSupplementRequest(StrictSchema):
    """Strict request contract for opt-in offline local Qwen unverified explanation."""

    question: str = Field(min_length=1, max_length=2000)
    missing_aspects: list[str] = Field(default_factory=list, max_length=10)
    grounded_summary: str | None = Field(default=None, max_length=3000)
    llm_url: str | None = None


class LocalSupplementResponse(StrictSchema):
    """Strict response contract for offline unverified local AI explanation (never GROUNDED)."""

    ok: Literal[True] = True
    label: LocalSupplementLabel = "UNVERIFIED_LOCAL_AI"
    text: str = Field(min_length=1)
    warning: str = Field(min_length=1)
    elapsed_ms: int = Field(ge=0)


class WebSource(StrictSchema):
    """Single read-only academic/reference web source returned by web search & deep reader."""

    title: str = Field(min_length=1, max_length=300)
    domain: str = Field(min_length=1, max_length=128)
    url: str = Field(min_length=1, max_length=1000)
    snippet: str = Field(min_length=1, max_length=1200)
    content: str | None = Field(default=None, max_length=2000)
    deep_fetched: bool = False


class WebPreviewRequest(StrictSchema):
    """Strict zero-network preview request for human-in-the-loop outbound keyword approval."""

    question: str = Field(min_length=1, max_length=2000)
    missing_aspects: list[str] = Field(default_factory=list, max_length=10)
    session_id: str | None = None
    local_satisfied: bool = False


class WebPreviewResponse(StrictSchema):
    """Zero-network HITL preview response displaying exact sanitized keywords and target domains."""

    ok: Literal[True] = True
    allowed: bool
    sanitized_query: str = ""
    target_domains: list[str] = Field(default_factory=list)
    remaining_quota: int | None = Field(default=None, ge=0)
    reason: str = ""


class WebSupplementRequest(StrictSchema):
    """Confirmed one-way outbound-sanitized web fetch request."""

    sanitized_query: str = Field(min_length=1, max_length=200)
    confirmed: bool = False
    session_id: str | None = None
    question: str = Field(min_length=1, max_length=2000)
    missing_aspects: list[str] = Field(default_factory=list, max_length=10)
    llm_url: str | None = None


class WebSupplementResponse(StrictSchema):
    """Strict response contract for locally summarized web excerpts (never Vault GROUNDED)."""

    ok: Literal[True] = True
    label: WebSupplementLabel = "WEB_EXTERNAL_UNVERIFIED"
    sanitized_query: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    sources: list[WebSource] = Field(default_factory=list)
    deep_fetched_count: int = Field(default=0, ge=0)
    remaining_quota: int | None = Field(default=None, ge=0)
    warning: str = Field(min_length=1)
    elapsed_ms: int = Field(ge=0)
    search_ms: int | None = Field(default=None, ge=0)
    deep_fetch_ms: int | None = Field(default=None, ge=0)
    llm_ms: int | None = Field(default=None, ge=0)


class SaveInboxNoteRequest(StrictSchema):
    """Strict request contract for saving a web supplement note as a .md file in Inbox."""

    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=100_000)
    inbox_dir: str | None = None


class SaveInboxNoteResponse(StrictSchema):
    """Response confirming collision-free Markdown note saved into Inbox."""

    ok: Literal[True] = True
    filename: str = Field(min_length=1)
    saved_path: str = Field(min_length=1)
    inbox_dir: str = Field(min_length=1)


QAResponse.model_rebuild()
