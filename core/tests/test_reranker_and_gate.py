"""TDD & Ring-1 containment tests for Slice 16: Offline Reranker, Local-Only Adapters & LeanGroundingVerifier.

Binding contracts:
- docs/TOOLS_SPEC.md Sections 3.1 & 4.2 (rerank_score & GroundingKernel JSON contract)
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment & Fail-Closed Grounding)
- .agents/rules/security-and-eval.md Section 2 (Fail-Closed Grounding Gate)
- plans/milestone-3-plan.md Slice 16
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from scholardesk.llm_runtime import LlamaServerClient
from scholardesk.qa_engine import GroundedQAEngine, GroundingGate
from scholardesk.rag_schemas import (
    Citation,
    GroundedAnswer,
    GroundingCitedChunk,
    GroundingKernelInput,
    GroundingKernelVerdict,
    GroundingRetrievedHit,
    RetrievalHit,
)
from scholardesk.reranker import (
    DEFAULT_GROUNDING_THRESHOLD_X1000,
    DeterministicLexicalReranker,
    FlashRankReranker,
    LeanGroundingVerifier,
    LexicalOverlapReranker,
    LocalModelNotFoundError,
    LocalOnnxEmbedder,
    OfflineBackendUnavailableError,
    OnnxEmbedder,
    OnnxReranker,
    Reranker,
    default_grounding_kernel_path,
    score_to_x1000,
)

SHA_A = "a" * 64
SHA_B = "b" * 64


def _make_hit(
    *,
    chunk_id: str = "a1b2c3d4e5f60001_p14_c2",
    rel_path: str = "CS201/CS201_Lecture05_Graphs.pdf",
    filename: str = "CS201_Lecture05_Graphs.pdf",
    subject: str = "CS201",
    page_start: int = 14,
    page_end: int = 14,
    text: str = "The Bellman-Ford algorithm relaxes all edges V-1 times, yielding O(VE) time complexity.",
    vector_score: float = 0.85,
    bm25_score: float = 4.2,
    rrf_score: float = 0.032,
    rerank_score: float | None = None,
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        file_sha256=SHA_A,
        rel_path=rel_path,
        filename=filename,
        subject=subject,
        doc_type="lecture",
        page_number=page_start,
        page_start=page_start,
        page_end=page_end,
        text=text,
        vector_score=vector_score,
        bm25_score=bm25_score,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
    )


def _make_grounded_answer(
    *,
    subject: str = "CS201",
    chunk_id: str = "a1b2c3d4e5f60001_p14_c2",
    rel_path: str = "CS201/CS201_Lecture05_Graphs.pdf",
    filename: str = "CS201_Lecture05_Graphs.pdf",
    page_start: int = 14,
    page_end: int = 14,
    answer_markdown: str = (
        "Bellman-Ford runs in O(VE) time by relaxing all edges V-1 times "
        "[CS201_Lecture05_Graphs.pdf - Page 14]."
    ),
) -> GroundedAnswer:
    return GroundedAnswer(
        answer_markdown=answer_markdown,
        citations=[
            Citation(
                chunk_id=chunk_id,
                filename=filename,
                rel_path=rel_path,
                page_number=page_start,
                page_start=page_start,
                page_end=page_end,
                quote_span="Bellman-Ford algorithm relaxes all edges V-1 times",
            )
        ],
        confidence=0.92,
        refusal_reason=None,
        status="GROUNDED",
        subject=subject,
    )


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _StaticRetriever:
    def __init__(self, hits: Sequence[RetrievalHit]) -> None:
        self._hits = list(hits)

    def search(self, query: str, *, subject: str, top_k: int = 5) -> list[RetrievalHit]:
        return [hit for hit in self._hits if hit.subject == subject][:top_k]


# ---------------------------------------------------------------------------
# 1. Schema Contracts (rag_schemas.py)
# ---------------------------------------------------------------------------


def test_retrieval_hit_rerank_score_is_optional_and_bounded() -> None:
    hit_default = _make_hit()
    assert hit_default.rerank_score is None

    hit_scored = _make_hit(rerank_score=0.94)
    assert hit_scored.rerank_score == pytest.approx(0.94)

    with pytest.raises(ValidationError):
        _make_hit(rerank_score=1.01)

    with pytest.raises(ValidationError):
        _make_hit(rerank_score=-0.01)

    with pytest.raises(ValidationError):
        _make_hit(rerank_score=math.nan)


def test_grounding_kernel_schemas_forbid_extra_fields_and_invalid_spans() -> None:
    kernel_input = GroundingKernelInput(
        search_executed=True,
        subject_matched=True,
        has_inline_citations=True,
        min_threshold_x1000=650,
        retrieved_hits=[
            GroundingRetrievedHit(
                chunk_id="c1",
                rel_path="CS201/lec.pdf",
                page_start=2,
                page_end=3,
                score_x1000=850,
            )
        ],
        citations=[
            GroundingCitedChunk(
                chunk_id="c1",
                rel_path="CS201/lec.pdf",
                page_start=2,
                page_end=3,
            )
        ],
    )
    assert kernel_input.min_threshold_x1000 == 650

    with pytest.raises(ValidationError):
        GroundingKernelInput.model_validate(
            {**kernel_input.model_dump(), "unexpected_field": 1}
        )

    with pytest.raises(ValidationError):
        GroundingRetrievedHit(
            chunk_id="c1",
            rel_path="CS201/lec.pdf",
            page_start=5,
            page_end=3,
            score_x1000=850,
        )

    verdict = GroundingKernelVerdict(verdict="GROUNDED", reasons=[])
    assert verdict.verdict == "GROUNDED"


# ---------------------------------------------------------------------------
# 2. Deterministic Offline Reranker (LexicalOverlapReranker)
# ---------------------------------------------------------------------------


def test_lexical_overlap_reranker_promotes_exact_match_and_bounds_scores() -> None:
    reranker: Reranker = LexicalOverlapReranker()
    assert DeterministicLexicalReranker is LexicalOverlapReranker

    weak_hit = _make_hit(
        chunk_id="chunk_weak",
        text="Graphs consist of vertices and edges in discrete mathematics.",
        rrf_score=0.05,
    )
    exact_hit = _make_hit(
        chunk_id="chunk_exact",
        text="The Bellman-Ford algorithm has O(VE) time complexity for shortest paths.",
        rrf_score=0.02,
    )
    unrelated_hit = _make_hit(
        chunk_id="chunk_unrelated",
        text="Quantum harmonic oscillator eigenvalues depend on Planck constant.",
        rrf_score=0.04,
    )

    ranked = reranker.rerank(
        "Bellman-Ford algorithm time complexity",
        [weak_hit, unrelated_hit, exact_hit],
        top_k=3,
    )

    assert [h.chunk_id for h in ranked] == ["chunk_exact", "chunk_weak", "chunk_unrelated"]
    for h in ranked:
        assert h.rerank_score is not None
        assert 0.0 <= h.rerank_score <= 1.0
        assert math.isfinite(h.rerank_score)
    assert ranked[0].rerank_score is not None and ranked[0].rerank_score >= 0.65
    assert ranked[-1].rerank_score is not None and ranked[-1].rerank_score < 0.65
    # Original hits are not mutated.
    assert exact_hit.rerank_score is None


def test_lexical_overlap_reranker_tie_breaks_deterministically_by_chunk_id() -> None:
    reranker = LexicalOverlapReranker()
    hit_b = _make_hit(chunk_id="chunk_b", text="Bellman-Ford shortest path", rrf_score=0.03)
    hit_a = _make_hit(chunk_id="chunk_a", text="Bellman-Ford shortest path", rrf_score=0.03)
    hit_c = _make_hit(chunk_id="chunk_c", text="Bellman-Ford shortest path", rrf_score=0.03)

    ranked = reranker.rerank("Bellman-Ford shortest path", [hit_c, hit_a, hit_b], top_k=3)
    assert [h.chunk_id for h in ranked] == ["chunk_a", "chunk_b", "chunk_c"]
    assert ranked[0].rerank_score == ranked[1].rerank_score == ranked[2].rerank_score


@settings(max_examples=40, deadline=None)
@given(
    query=st.text(min_size=0, max_size=80),
    texts=st.lists(st.text(min_size=1, max_size=120), min_size=0, max_size=8),
    top_k=st.integers(min_value=1, max_value=10),
)
def test_property_lexical_reranker_bounds_order_and_subset(
    query: str,
    texts: list[str],
    top_k: int,
) -> None:
    reranker = LexicalOverlapReranker()
    hits = [
        _make_hit(
            chunk_id=f"c_{idx:02d}",
            text=txt if txt.strip() else "x",
            rrf_score=0.01 * (idx + 1),
        )
        for idx, txt in enumerate(texts)
    ]
    ranked = reranker.rerank(query, hits, top_k=top_k)

    assert len(ranked) <= min(len(hits), top_k)
    input_ids = {h.chunk_id for h in hits}
    assert {h.chunk_id for h in ranked}.issubset(input_ids)
    for h in ranked:
        assert h.rerank_score is not None
        assert 0.0 <= h.rerank_score <= 1.0
        assert math.isfinite(h.rerank_score)

    scores = [h.rerank_score for h in ranked if h.rerank_score is not None]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# 3. Ring-1 Local-Only ONNX / FlashRank Containment (Zero Network Downloads)
# ---------------------------------------------------------------------------


def test_local_only_adapters_reject_missing_or_remote_model_dir(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    assert OnnxEmbedder is LocalOnnxEmbedder

    with pytest.raises(LocalModelNotFoundError):
        FlashRankReranker(model_dir=missing_dir)

    with pytest.raises(LocalModelNotFoundError):
        LocalOnnxEmbedder(model_dir=missing_dir)

    with pytest.raises(LocalModelNotFoundError):
        OnnxReranker(model_dir=missing_dir)

    # Remote HuggingFace / HTTP URLs must be rejected immediately.
    for remote_ref in (
        "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B",
        "hf://Qwen/Qwen3-Embedding-0.6B",
    ):
        with pytest.raises(LocalModelNotFoundError):
            FlashRankReranker(model_dir=remote_ref)
        with pytest.raises(LocalModelNotFoundError):
            LocalOnnxEmbedder(model_dir=remote_ref)
        with pytest.raises(LocalModelNotFoundError):
            OnnxReranker(model_dir=remote_ref)


def test_local_only_adapters_reject_empty_dir_missing_weights_and_missing_pkg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_dir = tmp_path / "empty_model_dir"
    empty_dir.mkdir()

    # Existing directory without local .onnx weights must fail closed before importing anything.
    with pytest.raises(LocalModelNotFoundError):
        FlashRankReranker(model_dir=empty_dir)
    with pytest.raises(LocalModelNotFoundError):
        LocalOnnxEmbedder(model_dir=empty_dir)
    with pytest.raises(LocalModelNotFoundError):
        OnnxReranker(model_dir=empty_dir)

    # Create a dummy local weight file and simulate missing optional packages.
    (empty_dir / "model.onnx").write_bytes(b"fake-onnx")
    monkeypatch.setitem(sys.modules, "flashrank", None)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)

    with pytest.raises(OfflineBackendUnavailableError):
        FlashRankReranker(model_dir=empty_dir)
    with pytest.raises(OfflineBackendUnavailableError):
        LocalOnnxEmbedder(model_dir=empty_dir)
    with pytest.raises(OfflineBackendUnavailableError):
        OnnxReranker(model_dir=empty_dir)


# ---------------------------------------------------------------------------
# 4. Real End-to-End LeanGroundingVerifier Against Compiled grounding_kernel.exe
# ---------------------------------------------------------------------------


def test_score_to_x1000_deterministic_conversion() -> None:
    assert score_to_x1000(0.65) == 650
    assert score_to_x1000(0.649) == 649
    assert score_to_x1000(0.0) == 0
    assert score_to_x1000(1.0) == 1000
    assert score_to_x1000(-0.5) == 0
    assert score_to_x1000(1.5) == 1000
    assert score_to_x1000(math.nan) == 0


def test_lean_grounding_verifier_end_to_end_grounded_and_refused() -> None:
    kernel_path = default_grounding_kernel_path()
    assert kernel_path.is_file(), f"Compiled Lean binary missing at {kernel_path}"

    verifier = LeanGroundingVerifier(
        kernel_path=kernel_path,
        min_threshold_x1000=DEFAULT_GROUNDING_THRESHOLD_X1000,
    )

    # Boundary >= 650 -> GROUNDED.
    hit_ok = _make_hit(rerank_score=0.65)
    answer = _make_grounded_answer()
    ok, reason = verifier(answer, [hit_ok])
    assert ok is True
    assert reason is None

    # Below threshold 649 < 650 -> REFUSED.
    hit_low = _make_hit(rerank_score=0.649)
    ok_low, reason_low = verifier(answer, [hit_low])
    assert ok_low is False
    assert reason_low is not None
    assert "SCORE_BELOW_THRESHOLD" in reason_low

    # Hallucinated citation not in retrieved hits -> REFUSED.
    hallucinated_answer = _make_grounded_answer(chunk_id="hallucinated_chunk_999")
    ok_hal, reason_hal = verifier(hallucinated_answer, [hit_ok])
    assert ok_hal is False
    assert reason_hal is not None
    assert "UNRETRIEVED_OR_MISMATCHED_CITATION" in reason_hal


def test_lean_grounding_verifier_fails_closed_on_missing_timeout_exit_and_corrupt_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hit = _make_hit(rerank_score=0.94)
    answer = _make_grounded_answer()

    # 1. Missing binary -> REFUSED.
    missing_verifier = LeanGroundingVerifier(kernel_path=tmp_path / "missing_kernel.exe")
    ok, reason = missing_verifier(answer, [hit])
    assert ok is False
    assert reason is not None
    assert "KERNEL_BINARY_NOT_FOUND" in reason

    # Use a real dummy file path so is_file() passes for monkeypatched subprocess tests.
    dummy_bin = tmp_path / "dummy_kernel.exe"
    dummy_bin.write_bytes(b"stub")
    verifier = LeanGroundingVerifier(kernel_path=dummy_bin, timeout_seconds=0.5)

    # 2. Subprocess timeout -> REFUSED.
    def _raise_timeout(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=[str(dummy_bin)], timeout=0.5)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    ok_t, reason_t = verifier(answer, [hit])
    assert ok_t is False
    assert reason_t is not None
    assert "KERNEL_TIMEOUT" in reason_t

    # 3. Non-zero exit code -> REFUSED.
    def _nonzero_exit(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[str(dummy_bin)],
            returncode=1,
            stdout='{"reasons":[],"verdict":"GROUNDED"}',
            stderr="fatal error",
        )

    monkeypatch.setattr(subprocess, "run", _nonzero_exit)
    ok_nz, reason_nz = verifier(answer, [hit])
    assert ok_nz is False
    assert reason_nz is not None
    assert "KERNEL_NONZERO_EXIT" in reason_nz

    # 4. Corrupted / malformed stdout JSON -> REFUSED.
    def _corrupt_stdout(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=[str(dummy_bin)],
            returncode=0,
            stdout="{not-valid-json",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _corrupt_stdout)
    ok_bad, reason_bad = verifier(answer, [hit])
    assert ok_bad is False
    assert reason_bad is not None
    assert "KERNEL_INVALID_OUTPUT" in reason_bad


# ---------------------------------------------------------------------------
# 5. Integration: GroundedQAEngine + GroundingGate(external_verifier=LeanGroundingVerifier)
# ---------------------------------------------------------------------------


def test_grounded_qa_engine_with_lean_grounding_verifier_pass_and_refusal() -> None:
    verifier = LeanGroundingVerifier(min_threshold_x1000=650)
    gate = GroundingGate(min_score_threshold=0.01, external_verifier=verifier)

    grounded_payload = _make_grounded_answer().model_dump()

    def _fake_urlopen(req: object, timeout: float = 30.0) -> _FakeHTTPResponse:
        return _FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(grounded_payload, sort_keys=True),
                        }
                    }
                ]
            }
        )

    client = LlamaServerClient(
        base_url="http://127.0.0.1:8080",
        urlopen_fn=_fake_urlopen,
    )

    # Case A: rerank_score = 0.94 (>= 650) -> passes Lean GroundingKernel -> GROUNDED.
    high_hit = _make_hit(rerank_score=0.94)
    engine_pass = GroundedQAEngine(
        retriever=_StaticRetriever([high_hit]),
        client=client,
        gate=gate,
        max_cycles=1,
    )
    res_pass = engine_pass.ask("What is Bellman-Ford complexity?", subject="CS201")
    assert res_pass.answer.status == "GROUNDED"
    assert res_pass.trace.gate_verdict == "GROUNDED"
    assert res_pass.trace.events == ["hybrid_search", "llm_complete", "grounding_gate"]

    # Case B: rerank_score = 0.40 (< 650) -> Lean GroundingKernel refuses -> fail-closed REFUSED.
    low_hit = _make_hit(rerank_score=0.40)
    engine_fail = GroundedQAEngine(
        retriever=_StaticRetriever([low_hit]),
        client=client,
        gate=gate,
        max_cycles=1,
    )
    res_fail = engine_fail.ask("What is Bellman-Ford complexity?", subject="CS201")
    assert res_fail.answer.status == "REFUSED"
    assert res_fail.trace.gate_verdict == "REFUSED"
    assert res_fail.answer.refusal_reason is not None
    assert "SCORE_BELOW_THRESHOLD" in res_fail.answer.refusal_reason
