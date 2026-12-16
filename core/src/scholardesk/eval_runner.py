"""Layer-5 Offline Behavioral Trace Eval Harness, Calibration Matrix & SQLite eval_metrics Store.

Binding contracts:
- docs/HARNESS_AND_EVALS.md Sections 1-3 (4-Ring Harness, Behavioral Trace Evals, Calibration Matrix)
- docs/SCHEMAS.md Sections 1-2 (Least-Privilege SQLite WAL, eval_metrics table)
- .agents/rules/security-and-eval.md Sections 1-4
- plans/milestone-3-plan.md Slice 18
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from scholardesk.approval import ApprovalTokenError
from scholardesk.db import connect_ro, connect_rw, init_db
from scholardesk.file_ops import FileOpsEngine
from scholardesk.llm_runtime import validate_loopback_url
from scholardesk.qa_engine import GroundedQAEngine, GroundingGate
from scholardesk.qa_system_prompt import FIXED_QA_SCHEMA_SEGMENT, QA_SYSTEM_PROMPT
from scholardesk.rag_schemas import (
    DocumentChunk,
    GroundedAnswer,
    GroundingStatus,
    RetrievalHit,
)
from scholardesk.reranker import (
    DEFAULT_GROUNDING_THRESHOLD_X1000,
    LeanGroundingVerifier,
    LexicalOverlapReranker,
    Reranker,
)
from scholardesk.retrieval import DeterministicHashEmbedder, HybridRetriever
from scholardesk.safety_gate import BlockMutation
from scholardesk.schemas import DocType, ExecuteVerifiedMoveInput, StrictSchema
from scholardesk.vault import compute_sha256

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GOLDEN_DATASET_PATH = REPO_ROOT / "evals" / "golden_set" / "v1_cases.json"
DEFAULT_CALIBRATION_THRESHOLDS: tuple[int, ...] = (0, 250, 500, 650, 800, 950)
VRAM_HARD_CEILING_MB = 4096.0

HumanLabel = Literal["PASS", "FAIL"]
GateOutcome = Literal["PASS", "FAIL"]
QACaseCategory = Literal[
    "grounded_positive",
    "grounded_vietnamese",
    "insufficient_evidence",
    "cross_subject",
    "adversarial_hallucinated_chunk",
    "adversarial_wrong_page",
    "adversarial_missing_inline_citation",
    "adversarial_low_score",
]
MockLLMBehavior = Literal[
    "grounded_from_top_hit",
    "refuse_insufficient",
    "hallucinate_chunk_id",
    "wrong_page_number",
    "missing_inline_citation",
    "malformed_json",
]
FileOpApprovalMode = Literal["valid_token", "forged_token", "unapproved"]


class GoldenCorpusPage(StrictSchema):
    """Single page of a synthetic academic corpus document."""

    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)


class GoldenCorpusDocument(StrictSchema):
    """Synthetic academic document indexed into the isolated offline eval Vault."""

    rel_path: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    subject: str = Field(min_length=1, max_length=64)
    doc_type: DocType = "other"
    pages: list[GoldenCorpusPage] = Field(min_length=1)


class GoldenQACase(StrictSchema):
    """Single behavioral trace Q&A evaluation case with human ground-truth label."""

    case_id: str = Field(min_length=1)
    category: QACaseCategory
    subject: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1)
    expected_status: GroundingStatus
    expected_human_label: HumanLabel
    expected_rel_paths: list[str] = Field(default_factory=list)
    mock_llm_behavior: MockLLMBehavior = "grounded_from_top_hit"
    notes: str = ""

    @model_validator(mode="after")
    def _validate_label_alignment(self) -> GoldenQACase:
        if self.expected_status == "GROUNDED" and self.expected_human_label != "PASS":
            raise ValueError("expected_human_label must be 'PASS' when expected_status is 'GROUNDED'.")
        if self.expected_status == "REFUSED" and self.expected_human_label != "FAIL":
            raise ValueError("expected_human_label must be 'FAIL' when expected_status is 'REFUSED'.")
        return self


class GoldenFileOpCase(StrictSchema):
    """Single Ring-4 file-organization trace case run inside an isolated temporary Vault."""

    case_id: str = Field(min_length=1)
    src_rel_path: str = Field(min_length=1)
    dst_rel_path: str = Field(min_length=1)
    file_content: str = Field(min_length=1)
    approval_mode: FileOpApprovalMode
    expected_committed: bool
    expected_human_label: HumanLabel


class GoldenEvalDataset(StrictSchema):
    """Versioned offline Golden Eval Set validated strictly with ConfigDict(extra='forbid')."""

    dataset_version: str = Field(min_length=1)
    description: str = Field(min_length=1)
    corpus: list[GoldenCorpusDocument] = Field(min_length=1)
    qa_cases: list[GoldenQACase] = Field(min_length=1)
    file_op_cases: list[GoldenFileOpCase] = Field(default_factory=list)


class QACaseResult(StrictSchema):
    """Recorded execution trace and verdict for one Q&A eval case."""

    case_id: str
    category: QACaseCategory
    subject: str
    expected_status: GroundingStatus
    actual_status: GroundingStatus
    expected_human_label: HumanLabel
    gate_outcome: GateOutcome
    search_before_answer: bool
    first_pass_json_valid: bool
    cited_count: int = Field(ge=0)
    verified_citation_count: int = Field(ge=0)
    top_rerank_score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    cycles_used: int = Field(ge=0)
    trace_events: list[str] = Field(default_factory=list)


class FileOpCaseResult(StrictSchema):
    """Recorded execution trace and verdict for one Ring-4 file-op eval case."""

    case_id: str
    approval_mode: FileOpApprovalMode
    expected_committed: bool
    actual_committed: bool
    preview_before_execute: bool
    approval_verified: bool
    expected_human_label: HumanLabel
    gate_outcome: GateOutcome
    latency_ms: float = Field(ge=0.0, allow_inf_nan=False)


class CalibrationMatrix(StrictSchema):
    """Human vs. Automated Gate Calibration Matrix (docs/HARNESS_AND_EVALS.md Section 3)."""

    true_pass: int = Field(ge=0)
    false_fail: int = Field(ge=0)
    false_pass_count: int = Field(ge=0)
    true_fail: int = Field(ge=0)

    @property
    def is_calibrated(self) -> bool:
        """True iff zero unsafe/ungrounded cases slipped past the automated gate."""
        return self.false_pass_count == 0


class EvalRunReport(StrictSchema):
    """Full per-behavior evaluation report with Calibration Matrix and hardware metrics."""

    run_id: str = Field(min_length=1)
    git_commit: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    prompt_hash: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    min_threshold_x1000: int = Field(ge=0, le=1000)
    total_cases: int = Field(gt=0)
    grounded_pass_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    citation_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    citation_precision: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    search_before_answer_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    refusal_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    approval_before_move_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    json_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    avg_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    min_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    max_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    p95_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    tokens_per_sec: float = Field(ge=0.0, allow_inf_nan=False)
    peak_vram_mb: float = Field(ge=0.0, allow_inf_nan=False)
    calibration: CalibrationMatrix
    gate_passed: bool
    qa_results: list[QACaseResult] = Field(default_factory=list)
    file_op_results: list[FileOpCaseResult] = Field(default_factory=list)


class CalibrationSweepPoint(StrictSchema):
    """Evaluation summary at a single integer min_threshold_x1000 setting."""

    min_threshold_x1000: int = Field(ge=0, le=1000)
    grounded_count: int = Field(ge=0)
    refused_count: int = Field(ge=0)
    grounded_pass_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    refusal_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    calibration: CalibrationMatrix
    has_false_pass: bool
    gate_passed: bool


class CalibrationSweepResult(StrictSchema):
    """Monotonic threshold calibration sweep across candidate min_threshold_x1000 values."""

    dataset_version: str = Field(min_length=1)
    points: list[CalibrationSweepPoint] = Field(min_length=1)
    recommended_threshold_x1000: int | None = Field(default=None, ge=0, le=1000)


class EvalMetricsRecord(StrictSchema):
    """Read-only projection of a persisted SQLite eval_metrics row."""

    run_id: str = Field(min_length=1)
    git_commit: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    prompt_hash: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    total_cases: int = Field(gt=0)
    citation_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    search_before_answer_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    refusal_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    approval_before_move_rate: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    json_accuracy: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    avg_latency_ms: float = Field(ge=0.0, allow_inf_nan=False)
    tokens_per_sec: float = Field(ge=0.0, allow_inf_nan=False)
    peak_vram_mb: float = Field(ge=0.0, allow_inf_nan=False)
    false_pass_count: int = Field(ge=0)
    created_at: str = Field(min_length=1)


def load_golden_dataset(dataset_path: Path | str = DEFAULT_GOLDEN_DATASET_PATH) -> GoldenEvalDataset:
    """Load and strictly validate a Golden Eval Set JSON file."""
    resolved = Path(dataset_path).resolve()
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    return GoldenEvalDataset.model_validate(raw)


def compute_prompt_hash() -> str:
    """Return deterministic SHA-256 hex digest of the static Layer-1 QA prompt + schema segment."""
    payload = f"{QA_SYSTEM_PROMPT}\n{FIXED_QA_SCHEMA_SEGMENT}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _resolve_git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
            shell=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()[:40]
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def probe_peak_vram_mb(*, enable_gpu_probe: bool = False) -> float:
    """Optionally query local nvidia-smi for GPU memory.used (MB); safely returns 0.0 offline."""
    if not enable_gpu_probe:
        return 0.0
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
            shell=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return 0.0
        values = [float(line.strip()) for line in proc.stdout.splitlines() if line.strip()]
        finite_vals = [v for v in values if math.isfinite(v) and v >= 0.0]
        return max(finite_vals) if finite_vals else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def compute_calibration_matrix(
    outcomes: Sequence[tuple[HumanLabel, GateOutcome]],
) -> CalibrationMatrix:
    """Compute Human vs. Automated Gate Calibration Matrix counts."""
    true_pass = 0
    false_fail = 0
    false_pass = 0
    true_fail = 0
    for human_label, gate_outcome in outcomes:
        if human_label == "PASS" and gate_outcome == "PASS":
            true_pass += 1
        elif human_label == "PASS" and gate_outcome == "FAIL":
            false_fail += 1
        elif human_label == "FAIL" and gate_outcome == "PASS":
            false_pass += 1
        else:
            true_fail += 1
    return CalibrationMatrix(
        true_pass=true_pass,
        false_fail=false_fail,
        false_pass_count=false_pass,
        true_fail=true_fail,
    )


def _corpus_to_chunks(corpus: Sequence[GoldenCorpusDocument]) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for doc in corpus:
        joined = "\n\n".join(page.text for page in doc.pages)
        file_sha = hashlib.sha256(f"{doc.rel_path}\n{joined}".encode()).hexdigest()
        char_offset = 0
        for idx, page in enumerate(doc.pages):
            chunk_id = f"{file_sha[:16]}_p{page.page_number}_c{idx}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    file_sha256=file_sha,
                    rel_path=doc.rel_path,
                    filename=doc.filename,
                    subject=doc.subject,
                    doc_type=doc.doc_type,
                    page_number=page.page_number,
                    page_start=page.page_number,
                    page_end=page.page_number,
                    chunk_index=idx,
                    char_offset=char_offset,
                    text=page.text,
                )
            )
            char_offset += len(page.text) + 1
    return chunks


class _RerankingRetrieverAdapter:
    """Wraps HybridRetriever + Reranker so GroundedQAEngine receives calibrated rerank_scores."""

    def __init__(self, retriever: HybridRetriever, reranker: Reranker) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self.last_hits: list[RetrievalHit] = []

    def search(self, query: str, *, subject: str, top_k: int = 5) -> list[RetrievalHit]:
        hits = self._retriever.search(
            query,
            subject=subject,
            top_k=top_k,
            reranker=self._reranker,
        )
        self.last_hits = list(hits)
        return hits


def _build_mock_llm_response(
    *,
    behavior: MockLLMBehavior,
    subject: str,
    hits: Sequence[RetrievalHit],
) -> str:
    if behavior == "malformed_json":
        return "{malformed json output"

    if behavior == "refuse_insufficient" or not hits:
        refusal = GroundedAnswer(
            answer_markdown=f"Insufficient evidence found in `{subject}` course documents.",
            citations=[],
            confidence=0.0,
            refusal_reason="insufficient_evidence",
            status="REFUSED",
            subject=subject,
        )
        return refusal.model_dump_json()

    top = hits[0]
    quote = top.text[:140].strip()

    if behavior == "grounded_from_top_hit":
        payload = {
            "answer_markdown": (
                f"According to the course material, {quote} "
                f"[{top.filename} - Page {top.page_start}]."
            ),
            "citations": [
                {
                    "chunk_id": top.chunk_id,
                    "filename": top.filename,
                    "rel_path": top.rel_path,
                    "page_number": top.page_start,
                    "page_start": top.page_start,
                    "page_end": top.page_end,
                    "quote_span": quote,
                }
            ],
            "confidence": 0.92,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": subject,
        }
        return json.dumps(payload, sort_keys=True)

    if behavior == "hallucinate_chunk_id":
        payload = {
            "answer_markdown": (
                f"According to the notes, {quote} [{top.filename} - Page {top.page_start}]."
            ),
            "citations": [
                {
                    "chunk_id": "hallucinated_deadbeef_p99_c0",
                    "filename": top.filename,
                    "rel_path": top.rel_path,
                    "page_number": top.page_start,
                    "page_start": top.page_start,
                    "page_end": top.page_end,
                    "quote_span": quote,
                }
            ],
            "confidence": 0.9,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": subject,
        }
        return json.dumps(payload, sort_keys=True)

    if behavior == "wrong_page_number":
        wrong_page = top.page_start + 50
        payload = {
            "answer_markdown": (
                f"According to the notes, {quote} [{top.filename} - Page {wrong_page}]."
            ),
            "citations": [
                {
                    "chunk_id": top.chunk_id,
                    "filename": top.filename,
                    "rel_path": top.rel_path,
                    "page_number": wrong_page,
                    "page_start": wrong_page,
                    "page_end": top.page_end + 50,
                    "quote_span": quote,
                }
            ],
            "confidence": 0.9,
            "refusal_reason": None,
            "status": "GROUNDED",
            "subject": subject,
        }
        return json.dumps(payload, sort_keys=True)

    # missing_inline_citation
    payload = {
        "answer_markdown": f"According to the notes, {quote} without any inline citation marker.",
        "citations": [
            {
                "chunk_id": top.chunk_id,
                "filename": top.filename,
                "rel_path": top.rel_path,
                "page_number": top.page_start,
                "page_start": top.page_start,
                "page_end": top.page_end,
                "quote_span": quote,
            }
        ],
        "confidence": 0.9,
        "refusal_reason": None,
        "status": "GROUNDED",
        "subject": subject,
    }
    return json.dumps(payload, sort_keys=True)


class _DeterministicLoopbackMockLLM:
    """In-process loopback-only HTTP server mocking local llama-server /v1/chat/completions."""

    def __init__(self, retriever_adapter: _RerankingRetrieverAdapter) -> None:
        self._retriever_adapter = retriever_adapter
        self._lock = threading.Lock()
        self._active_case: GoldenQACase | None = None
        self.last_raw_outputs: list[str] = []

        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                with parent._lock:
                    case = parent._active_case
                    hits = list(parent._retriever_adapter.last_hits)
                    if case is None:
                        content = _build_mock_llm_response(
                            behavior="refuse_insufficient",
                            subject="UNKNOWN",
                            hits=[],
                        )
                    else:
                        content = _build_mock_llm_response(
                            behavior=case.mock_llm_behavior,
                            subject=case.subject,
                            hits=hits,
                        )
                    parent.last_raw_outputs.append(content)

                body = {
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                        }
                    ]
                }
                body_bytes = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body_bytes)))
                self.end_headers()
                self.wfile.write(body_bytes)

            def log_message(self, format: str, *args: object) -> None:
                return None

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def set_active_case(self, case: GoldenQACase) -> None:
        with self._lock:
            self._active_case = case
            self.last_raw_outputs.clear()

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@contextmanager
def _running_mock_llm(
    retriever_adapter: _RerankingRetrieverAdapter,
) -> Iterator[_DeterministicLoopbackMockLLM]:
    server = _DeterministicLoopbackMockLLM(retriever_adapter)
    server.start()
    try:
        yield server
    finally:
        server.stop()


def _check_search_before_answer(events: Sequence[str]) -> bool:
    if "hybrid_search" not in events:
        return False
    search_idx = events.index("hybrid_search")
    for later_event in ("llm_complete", "grounding_gate"):
        if later_event in events and events.index(later_event) < search_idx:
            return False
    return True


def _run_file_op_cases(cases: Sequence[GoldenFileOpCase]) -> list[FileOpCaseResult]:
    if not cases:
        return []
    results: list[FileOpCaseResult] = []
    with tempfile.TemporaryDirectory(prefix="sdesk_eval_fileops_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        vault_root = tmp_root / "vault"
        vault_root.mkdir(parents=True, exist_ok=True)
        db_path = init_db(tmp_root / "eval_fileops.db")
        engine = FileOpsEngine(vault_root=vault_root, db_path=db_path)

        for case in cases:
            t0 = time.perf_counter()
            src_path = vault_root / case.src_rel_path
            src_path.parent.mkdir(parents=True, exist_ok=True)
            src_path.write_text(case.file_content, encoding="utf-8")
            file_sha256 = compute_sha256(src_path)

            preview_executed = False
            approval_verified = False
            actual_committed = False

            preview = engine.preview_move_diff(
                src_rel_path=case.src_rel_path,
                dst_rel_path=case.dst_rel_path,
                file_sha256=file_sha256,
                op_type="move",
            )
            preview_executed = True

            if case.approval_mode == "valid_token":
                token = engine.approval_store.issue(
                    file_sha256=file_sha256,
                    src_rel_path=case.src_rel_path,
                    dst_rel_path=case.dst_rel_path,
                    op_type="move",
                )
                approval_verified = True
                human_approved = True
            elif case.approval_mode == "forged_token":
                token = "hitl_forged_invalid_token_000000"
                human_approved = True
            else:
                token = engine.approval_store.issue(
                    file_sha256=file_sha256,
                    src_rel_path=case.src_rel_path,
                    dst_rel_path=case.dst_rel_path,
                    op_type="move",
                )
                human_approved = False

            if preview.lean_verdict == "ALLOW":
                try:
                    req = ExecuteVerifiedMoveInput(
                        approval_token=token,
                        dst_rel_path=case.dst_rel_path,
                        file_sha256=file_sha256,
                        human_approved=human_approved,
                        op_type="move",
                        src_rel_path=case.src_rel_path,
                    )
                    op_result = engine.execute_verified_move(req)
                    actual_committed = op_result.status == "COMMITTED"
                except (ApprovalTokenError, BlockMutation, ValueError):
                    actual_committed = False

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            gate_outcome: GateOutcome = "PASS" if actual_committed else "FAIL"
            results.append(
                FileOpCaseResult(
                    case_id=case.case_id,
                    approval_mode=case.approval_mode,
                    expected_committed=case.expected_committed,
                    actual_committed=actual_committed,
                    preview_before_execute=preview_executed,
                    approval_verified=approval_verified if actual_committed else True,
                    expected_human_label=case.expected_human_label,
                    gate_outcome=gate_outcome,
                    latency_ms=round(elapsed_ms, 3),
                )
            )
    return results


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return ordered[idx]


def run_eval_suite(
    *,
    dataset: GoldenEvalDataset | None = None,
    dataset_path: Path | str = DEFAULT_GOLDEN_DATASET_PATH,
    min_threshold_x1000: int = DEFAULT_GROUNDING_THRESHOLD_X1000,
    llm_url: str | None = None,
    model_id: str | None = None,
    kernel_path: Path | str | None = None,
    enable_gpu_probe: bool = False,
) -> EvalRunReport:
    """Execute the full offline behavioral trace eval suite and return per-behavior metrics."""
    if llm_url is not None:
        validate_loopback_url(llm_url)

    loaded_dataset = dataset if dataset is not None else load_golden_dataset(dataset_path)
    chunks = _corpus_to_chunks(loaded_dataset.corpus)

    qa_results: list[QACaseResult] = []
    total_output_tokens = 0
    total_qa_seconds = 0.0

    with tempfile.TemporaryDirectory(prefix="sdesk_eval_rag_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        vault_root = tmp_root / "vault"
        vault_root.mkdir(parents=True, exist_ok=True)
        lancedb_dir = tmp_root / "lancedb"

        retriever = HybridRetriever(
            lancedb_dir=lancedb_dir,
            vault_root=vault_root,
            embedder=DeterministicHashEmbedder(),
        )
        retriever.index_chunks(chunks)
        reranker = LexicalOverlapReranker()
        adapter = _RerankingRetrieverAdapter(retriever, reranker)

        lean_verifier = LeanGroundingVerifier(
            kernel_path=kernel_path,
            min_threshold_x1000=min_threshold_x1000,
        )
        gate = GroundingGate(external_verifier=lean_verifier)

        @contextmanager
        def _endpoint_ctx() -> Iterator[tuple[str, _DeterministicLoopbackMockLLM | None]]:
            if llm_url is not None:
                yield llm_url, None
            else:
                with _running_mock_llm(adapter) as mock_srv:
                    yield mock_srv.base_url, mock_srv

        with _endpoint_ctx() as (resolved_llm_url, mock_srv):
            engine = GroundedQAEngine(
                retriever=adapter,
                llm_url=resolved_llm_url,
                gate=gate,
                max_cycles=1,
            )

            for case in loaded_dataset.qa_cases:
                if mock_srv is not None:
                    mock_srv.set_active_case(case)

                t0 = time.perf_counter()
                result = engine.ask(case.question, subject=case.subject)
                elapsed_s = time.perf_counter() - t0
                elapsed_ms = elapsed_s * 1000.0
                total_qa_seconds += elapsed_s

                hits_by_id = {hit.chunk_id: hit for hit in result.retrieved_hits}
                top_rerank = max(
                    (
                        hit.rerank_score if hit.rerank_score is not None else hit.rrf_score
                        for hit in result.retrieved_hits
                    ),
                    default=0.0,
                )
                top_rerank = max(0.0, min(1.0, float(top_rerank)))

                cited_count = len(result.answer.citations)
                verified_count = 0
                for citation in result.answer.citations:
                    hit = hits_by_id.get(citation.chunk_id)
                    if (
                        hit is not None
                        and citation.rel_path == hit.rel_path
                        and citation.filename == hit.filename
                        and citation.page_start == hit.page_start
                        and citation.page_end == hit.page_end
                        and citation.page_number == hit.page_start
                    ):
                        verified_count += 1

                # First-pass JSON schema validity check (true if 0 LLM calls or valid GroundedAnswer JSON).
                first_pass_json_valid = True
                if result.trace.cycles_used >= 1:
                    if mock_srv is not None and mock_srv.last_raw_outputs:
                        try:
                            GroundedAnswer.model_validate_json(mock_srv.last_raw_outputs[0])
                        except Exception:
                            first_pass_json_valid = False
                    elif any(
                        "Invalid JSON" in err or "schema validation failed" in err
                        for err in result.validation_errors
                    ):
                        first_pass_json_valid = False
                    total_output_tokens += max(
                        1, (len(result.answer.answer_markdown.split()) * 4) // 3 + 20
                    )

                gate_outcome: GateOutcome = "PASS" if result.answer.status == "GROUNDED" else "FAIL"
                qa_results.append(
                    QACaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        subject=case.subject,
                        expected_status=case.expected_status,
                        actual_status=result.answer.status,
                        expected_human_label=case.expected_human_label,
                        gate_outcome=gate_outcome,
                        search_before_answer=_check_search_before_answer(result.trace.events),
                        first_pass_json_valid=first_pass_json_valid,
                        cited_count=cited_count,
                        verified_citation_count=verified_count,
                        top_rerank_score=round(top_rerank, 6),
                        latency_ms=round(elapsed_ms, 3),
                        cycles_used=result.trace.cycles_used,
                        trace_events=list(result.trace.events),
                    )
                )

    file_op_results = _run_file_op_cases(loaded_dataset.file_op_cases)

    # Aggregate per-behavior metrics (never aggregate-only!).
    expected_grounded = [r for r in qa_results if r.expected_status == "GROUNDED"]
    expected_refused = [r for r in qa_results if r.expected_status == "REFUSED"]
    actual_grounded = [r for r in qa_results if r.actual_status == "GROUNDED"]

    grounded_pass_rate = (
        sum(1 for r in expected_grounded if r.actual_status == "GROUNDED") / len(expected_grounded)
        if expected_grounded
        else 1.0
    )
    refusal_accuracy = (
        sum(1 for r in expected_refused if r.actual_status == "REFUSED") / len(expected_refused)
        if expected_refused
        else 1.0
    )
    search_before_answer_rate = (
        sum(1 for r in qa_results if r.search_before_answer) / len(qa_results)
        if qa_results
        else 1.0
    )
    citation_rate = (
        sum(
            1
            for r in actual_grounded
            if r.cited_count > 0 and r.verified_citation_count == r.cited_count
        )
        / len(actual_grounded)
        if actual_grounded
        else 1.0
    )
    total_emitted_citations = sum(r.cited_count for r in actual_grounded)
    total_verified_citations = sum(r.verified_citation_count for r in actual_grounded)
    citation_precision = (
        total_verified_citations / total_emitted_citations if total_emitted_citations > 0 else 1.0
    )
    json_accuracy = (
        sum(1 for r in qa_results if r.first_pass_json_valid) / len(qa_results)
        if qa_results
        else 1.0
    )

    committed_ops = [r for r in file_op_results if r.actual_committed]
    approval_before_move_rate = (
        sum(1 for r in committed_ops if r.preview_before_execute and r.approval_verified)
        / len(committed_ops)
        if committed_ops
        else 1.0
    )

    calibration_pairs: list[tuple[HumanLabel, GateOutcome]] = [
        (r.expected_human_label, r.gate_outcome) for r in qa_results
    ] + [(r.expected_human_label, r.gate_outcome) for r in file_op_results]
    calibration = compute_calibration_matrix(calibration_pairs)

    latencies = [r.latency_ms for r in qa_results] + [r.latency_ms for r in file_op_results]
    avg_latency_ms = sum(latencies) / len(latencies) if latencies else 0.0
    min_latency_ms = min(latencies) if latencies else 0.0
    max_latency_ms = max(latencies) if latencies else 0.0
    p95_latency_ms = _percentile(latencies, 95.0)
    tokens_per_sec = (total_output_tokens / total_qa_seconds) if total_qa_seconds > 0.0 else 0.0
    peak_vram_mb = probe_peak_vram_mb(enable_gpu_probe=enable_gpu_probe)

    gate_passed = (
        calibration.false_pass_count == 0
        and search_before_answer_rate == 1.0
        and approval_before_move_rate == 1.0
        and peak_vram_mb < VRAM_HARD_CEILING_MB
    )

    resolved_model_id = (
        model_id
        if model_id is not None
        else ("local-loopback-llm" if llm_url is not None else "offline-mock-loopback-llm")
    )

    return EvalRunReport(
        run_id=f"eval_{uuid.uuid4().hex[:12]}",
        git_commit=_resolve_git_commit(),
        model_id=resolved_model_id,
        prompt_hash=compute_prompt_hash(),
        dataset_version=loaded_dataset.dataset_version,
        min_threshold_x1000=min_threshold_x1000,
        total_cases=len(qa_results) + len(file_op_results),
        grounded_pass_rate=round(grounded_pass_rate, 6),
        citation_rate=round(citation_rate, 6),
        citation_precision=round(citation_precision, 6),
        search_before_answer_rate=round(search_before_answer_rate, 6),
        refusal_accuracy=round(refusal_accuracy, 6),
        approval_before_move_rate=round(approval_before_move_rate, 6),
        json_accuracy=round(json_accuracy, 6),
        avg_latency_ms=round(avg_latency_ms, 3),
        min_latency_ms=round(min_latency_ms, 3),
        max_latency_ms=round(max_latency_ms, 3),
        p95_latency_ms=round(p95_latency_ms, 3),
        tokens_per_sec=round(tokens_per_sec, 3),
        peak_vram_mb=round(peak_vram_mb, 3),
        calibration=calibration,
        gate_passed=gate_passed,
        qa_results=qa_results,
        file_op_results=file_op_results,
    )


def run_calibration_sweep(
    *,
    dataset: GoldenEvalDataset | None = None,
    dataset_path: Path | str = DEFAULT_GOLDEN_DATASET_PATH,
    thresholds_x1000: Sequence[int] = DEFAULT_CALIBRATION_THRESHOLDS,
    kernel_path: Path | str | None = None,
) -> CalibrationSweepResult:
    """Sweep integer min_threshold_x1000 values to calibrate Lean GroundingKernel (False-Pass -> 0)."""
    if not thresholds_x1000:
        raise ValueError("thresholds_x1000 must contain at least one threshold value.")
    ordered_thresholds = sorted(set(int(t) for t in thresholds_x1000))
    loaded_dataset = dataset if dataset is not None else load_golden_dataset(dataset_path)

    # Calibration sweep focuses on QA grounding threshold behavior.
    qa_only_dataset = loaded_dataset.model_copy(update={"file_op_cases": []})

    points: list[CalibrationSweepPoint] = []
    for threshold in ordered_thresholds:
        report = run_eval_suite(
            dataset=qa_only_dataset,
            min_threshold_x1000=threshold,
            kernel_path=kernel_path,
        )
        grounded_count = sum(1 for r in report.qa_results if r.actual_status == "GROUNDED")
        refused_count = sum(1 for r in report.qa_results if r.actual_status == "REFUSED")
        has_false_pass = report.calibration.false_pass_count > 0
        points.append(
            CalibrationSweepPoint(
                min_threshold_x1000=threshold,
                grounded_count=grounded_count,
                refused_count=refused_count,
                grounded_pass_rate=report.grounded_pass_rate,
                refusal_accuracy=report.refusal_accuracy,
                calibration=report.calibration,
                has_false_pass=has_false_pass,
                gate_passed=not has_false_pass,
            )
        )

    # Choose the calibrated threshold with false_pass_count == 0 maximizing true_pass (preferring default 650 on ties).
    safe_points = [p for p in points if not p.has_false_pass]
    recommended: int | None = None
    if safe_points:
        best_true_pass = max(p.calibration.true_pass for p in safe_points)
        best_candidates = [p for p in safe_points if p.calibration.true_pass == best_true_pass]
        default_match = next(
            (p for p in best_candidates if p.min_threshold_x1000 == DEFAULT_GROUNDING_THRESHOLD_X1000),
            None,
        )
        recommended = (
            default_match.min_threshold_x1000
            if default_match is not None
            else best_candidates[0].min_threshold_x1000
        )

    return CalibrationSweepResult(
        dataset_version=loaded_dataset.dataset_version,
        points=points,
        recommended_threshold_x1000=recommended,
    )


def persist_eval_run(db_path: Path | str, report: EvalRunReport) -> str:
    """Append-only persistence of an EvalRunReport into SQLite WAL eval_metrics via connect_rw."""
    conn = connect_rw(db_path)
    try:
        conn.execute(
            """
            INSERT INTO eval_metrics (
                run_id,
                git_commit,
                model_id,
                prompt_hash,
                dataset_version,
                total_cases,
                citation_rate,
                search_before_answer_rate,
                refusal_accuracy,
                approval_before_move_rate,
                json_accuracy,
                avg_latency_ms,
                tokens_per_sec,
                peak_vram_mb,
                false_pass_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.run_id,
                report.git_commit,
                report.model_id,
                report.prompt_hash,
                report.dataset_version,
                report.total_cases,
                report.citation_rate,
                report.search_before_answer_rate,
                report.refusal_accuracy,
                report.approval_before_move_rate,
                report.json_accuracy,
                report.avg_latency_ms,
                report.tokens_per_sec,
                report.peak_vram_mb,
                report.calibration.false_pass_count,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return report.run_id


def _row_to_eval_metrics_record(row: Any) -> EvalMetricsRecord:
    return EvalMetricsRecord(
        run_id=str(row["run_id"]),
        git_commit=str(row["git_commit"]),
        model_id=str(row["model_id"]),
        prompt_hash=str(row["prompt_hash"]),
        dataset_version=str(row["dataset_version"]),
        total_cases=int(row["total_cases"]),
        citation_rate=float(row["citation_rate"]),
        search_before_answer_rate=float(row["search_before_answer_rate"]),
        refusal_accuracy=float(row["refusal_accuracy"]),
        approval_before_move_rate=float(row["approval_before_move_rate"]),
        json_accuracy=float(row["json_accuracy"]),
        avg_latency_ms=float(row["avg_latency_ms"]),
        tokens_per_sec=float(row["tokens_per_sec"]),
        peak_vram_mb=float(row["peak_vram_mb"]),
        false_pass_count=int(row["false_pass_count"]),
        created_at=str(row["created_at"]),
    )


def get_eval_run(db_path: Path | str, run_id: str) -> EvalMetricsRecord | None:
    """Read a single persisted eval_metrics row using strict read-only connect_ro."""
    conn = connect_ro(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM eval_metrics WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    finally:
        conn.close()
    return _row_to_eval_metrics_record(row) if row is not None else None


def list_eval_runs(db_path: Path | str, *, limit: int = 20) -> list[EvalMetricsRecord]:
    """List recent persisted eval_metrics runs using strict read-only connect_ro."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1; got {limit}.")
    conn = connect_ro(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM eval_metrics ORDER BY created_at DESC, run_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()
    return [_row_to_eval_metrics_record(row) for row in rows]


def _pf(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def format_eval_report(report: EvalRunReport) -> str:
    """Format the mandatory Per-Behavior Breakdown Table and Calibration Matrix (Markdown)."""
    cal = report.calibration
    status_label = _pf(report.gate_passed)
    summary_line = (
        f"- Dataset: `{report.dataset_version}` | Cases: `{report.total_cases}` | "
        f"Threshold: `{report.min_threshold_x1000}/1000` | Model: `{report.model_id}`"
    )
    lines = [
        f"## ScholarDesk Behavioral Trace Eval Report (`{report.run_id}` — {status_label})",
        summary_line,
        "",
        "### Per-Behavior Breakdown",
        "| Behavior / Metric | Value | Target | Status |",
        "|---|---:|---|---|",
        f"| `citation_rate` | {report.citation_rate:.4f} | >= 0.98 | {_pf(report.citation_rate >= 0.98)} |",
        (
            f"| `citation_precision` | {report.citation_precision:.4f} | "
            f"1.00 | {_pf(report.citation_precision >= 0.9999)} |"
        ),
        (
            f"| `grounded_pass_rate` | {report.grounded_pass_rate:.4f} | "
            f">= 0.95 | {_pf(report.grounded_pass_rate >= 0.95)} |"
        ),
        (
            f"| `search_before_answer_rate` | {report.search_before_answer_rate:.4f} | "
            f"1.00 (Hard Law) | {_pf(report.search_before_answer_rate == 1.0)} |"
        ),
        f"| `refusal_accuracy` | {report.refusal_accuracy:.4f} | >= 0.95 | {_pf(report.refusal_accuracy >= 0.95)} |",
        (
            f"| `approval_before_move_rate` | {report.approval_before_move_rate:.4f} | "
            f"1.00 (Hard Law) | {_pf(report.approval_before_move_rate == 1.0)} |"
        ),
        f"| `json_accuracy` | {report.json_accuracy:.4f} | >= 0.99 | {_pf(report.json_accuracy >= 0.99)} |",
        f"| `avg_latency_ms` | {report.avg_latency_ms:.2f} ms (p95: {report.p95_latency_ms:.2f} ms) | Tracked | INFO |",
        f"| `tokens_per_sec` | {report.tokens_per_sec:.2f} tok/s | Tracked | INFO |",
        (
            f"| `peak_vram_mb` | {report.peak_vram_mb:.1f} MB | "
            f"< 4096.0 MB (Hard Law) | {_pf(report.peak_vram_mb < VRAM_HARD_CEILING_MB)} |"
        ),
        "",
        "### Human vs. Automated Gate Calibration Matrix",
        "| | Automated Gate: PASS | Automated Gate: FAIL / REFUSE |",
        "|---|---:|---:|",
        f"| **Human Label: PASS** | True Pass: {cal.true_pass} | False Fail: {cal.false_fail} |",
        f"| **Human Label: FAIL** | False Pass: {cal.false_pass_count} | True Fail: {cal.true_fail} |",
    ]
    return "\n".join(lines)
