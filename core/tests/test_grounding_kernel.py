"""End-to-end tests for the compiled Pure Lean 4 Core GroundingKernel binary.

Binding contracts:
- docs/TOOLS_SPEC.md Section 4.2 (GroundingKernel stdin/stdout JSON contract)
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment & Fail-Closed Grounding)
- plans/milestone-3-plan.md Slice 15
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNEL_BIN = REPO_ROOT / "formal-spec" / ".lake" / "build" / "bin" / "grounding_kernel.exe"


def _run_kernel(raw_stdin: str) -> dict[str, Any]:
    assert KERNEL_BIN.is_file(), f"Compiled Lean binary not found at {KERNEL_BIN}"
    proc = subprocess.run(
        [str(KERNEL_BIN)],
        input=raw_stdin,
        text=True,
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert proc.returncode == 0, f"Kernel exited {proc.returncode}: stderr={proc.stderr!r}"
    payload = json.loads(proc.stdout.strip())
    assert isinstance(payload, dict)
    assert set(payload.keys()) == {"reasons", "verdict"}
    assert payload["verdict"] in ("GROUNDED", "REFUSED")
    assert isinstance(payload["reasons"], list)
    return payload


def _make_hit(
    *,
    chunk_id: str = "a1b2c3d4e5f60001_p14_c2",
    rel_path: str = "CS201/CS201_Lecture05_Graphs.pdf",
    page_start: int = 14,
    page_end: int = 14,
    score_x1000: int = 940,
) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "page_end": page_end,
        "page_start": page_start,
        "rel_path": rel_path,
        "score_x1000": score_x1000,
    }


def _make_citation(
    *,
    chunk_id: str = "a1b2c3d4e5f60001_p14_c2",
    rel_path: str = "CS201/CS201_Lecture05_Graphs.pdf",
    page_start: int = 14,
    page_end: int = 14,
) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "page_end": page_end,
        "page_start": page_start,
        "rel_path": rel_path,
    }


def _valid_payload(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "citations": [_make_citation()],
        "has_inline_citations": True,
        "min_threshold_x1000": 650,
        "retrieved_hits": [
            _make_hit(score_x1000=940),
            _make_hit(
                chunk_id="a1b2c3d4e5f60001_p15_c1",
                rel_path="CS201/CS201_Lecture05_Graphs.pdf",
                page_start=15,
                page_end=16,
                score_x1000=720,
            ),
        ],
        "search_executed": True,
        "subject_matched": True,
    }
    base.update(overrides)
    return base


def test_valid_grounded_payload_returns_grounded() -> None:
    payload = _valid_payload()
    result = _run_kernel(json.dumps(payload, sort_keys=True))
    assert result["verdict"] == "GROUNDED"
    assert result["reasons"] == []


def test_boundary_score_650_returns_grounded_and_default_threshold_is_650() -> None:
    payload = _valid_payload(retrieved_hits=[_make_hit(score_x1000=650)])
    payload.pop("min_threshold_x1000")
    result = _run_kernel(json.dumps(payload, sort_keys=True))
    assert result["verdict"] == "GROUNDED"
    assert result["reasons"] == []


def test_below_threshold_score_649_returns_refused() -> None:
    payload = _valid_payload(
        retrieved_hits=[_make_hit(score_x1000=649)],
        min_threshold_x1000=650,
    )
    result = _run_kernel(json.dumps(payload, sort_keys=True))
    assert result["verdict"] == "REFUSED"
    assert result["reasons"] == ["SCORE_BELOW_THRESHOLD"]


@pytest.mark.parametrize(
    ("field", "expected_reason"),
    [
        ("search_executed", "SEARCH_NOT_EXECUTED"),
        ("subject_matched", "SUBJECT_MISMATCH"),
        ("has_inline_citations", "MISSING_INLINE_CITATIONS"),
    ],
)
def test_single_violated_boolean_precondition_refuses_with_reason(
    field: str, expected_reason: str
) -> None:
    payload = _valid_payload(**{field: False})
    result = _run_kernel(json.dumps(payload, sort_keys=True))
    assert result["verdict"] == "REFUSED"
    assert result["reasons"] == [expected_reason]


def test_hallucinated_chunk_id_returns_refused() -> None:
    payload = _valid_payload(citations=[_make_citation(chunk_id="hallucinated_chunk_99")])
    result = _run_kernel(json.dumps(payload, sort_keys=True))
    assert result["verdict"] == "REFUSED"
    assert "UNRETRIEVED_OR_MISMATCHED_CITATION" in result["reasons"]


def test_mismatched_rel_path_returns_refused() -> None:
    payload = _valid_payload(citations=[_make_citation(rel_path="PHYS101/WrongCourse.pdf")])
    result = _run_kernel(json.dumps(payload, sort_keys=True))
    assert result["verdict"] == "REFUSED"
    assert "UNRETRIEVED_OR_MISMATCHED_CITATION" in result["reasons"]


@pytest.mark.parametrize(
    ("page_start", "page_end"),
    [
        (13, 14),
        (14, 15),
        (15, 15),
    ],
)
def test_wrong_page_bounds_return_refused(page_start: int, page_end: int) -> None:
    payload = _valid_payload(
        citations=[_make_citation(page_start=page_start, page_end=page_end)]
    )
    result = _run_kernel(json.dumps(payload, sort_keys=True))
    assert result["verdict"] == "REFUSED"
    assert "UNRETRIEVED_OR_MISMATCHED_CITATION" in result["reasons"]


def test_invalid_page_span_zero_or_inverted_returns_refused() -> None:
    bad_hit = _make_hit(page_start=0, page_end=0, score_x1000=900)
    bad_cit = _make_citation(page_start=0, page_end=0)
    payload = _valid_payload(retrieved_hits=[bad_hit], citations=[bad_cit])
    result = _run_kernel(json.dumps(payload, sort_keys=True))
    assert result["verdict"] == "REFUSED"
    assert "INVALID_PAGE_SPAN" in result["reasons"]

    inv_hit = _make_hit(page_start=15, page_end=14, score_x1000=900)
    inv_cit = _make_citation(page_start=15, page_end=14)
    payload_inv = _valid_payload(retrieved_hits=[inv_hit], citations=[inv_cit])
    result_inv = _run_kernel(json.dumps(payload_inv, sort_keys=True))
    assert result_inv["verdict"] == "REFUSED"
    assert "INVALID_PAGE_SPAN" in result_inv["reasons"]


def test_empty_retrieved_hits_or_empty_citations_return_refused() -> None:
    empty_hits = _valid_payload(retrieved_hits=[])
    res_hits = _run_kernel(json.dumps(empty_hits, sort_keys=True))
    assert res_hits["verdict"] == "REFUSED"
    assert "EMPTY_RETRIEVED_HITS" in res_hits["reasons"]

    empty_cits = _valid_payload(citations=[])
    res_cits = _run_kernel(json.dumps(empty_cits, sort_keys=True))
    assert res_cits["verdict"] == "REFUSED"
    assert res_cits["reasons"] == ["EMPTY_CITATIONS"]


@pytest.mark.parametrize(
    "malformed_input",
    [
        "",
        "   \n\t ",
        "not json at all",
        "{",
        "[]",
        "{}",
        json.dumps({"search_executed": True}),
        json.dumps(_valid_payload(extra_unknown_key=123)),
        json.dumps(_valid_payload(min_threshold_x1000=-1)),
        json.dumps(_valid_payload(min_threshold_x1000=0.65)),
        json.dumps(_valid_payload(min_threshold_x1000="650")),
        json.dumps(_valid_payload(search_executed="true")),
        json.dumps(_valid_payload(citations="not-a-list")),
        json.dumps(_valid_payload(retrieved_hits=[{"chunk_id": "only_id"}])),
        json.dumps(_valid_payload(), sort_keys=True) + " trailing",
    ],
)
def test_malformed_or_invalid_json_fails_closed_to_refused(malformed_input: str) -> None:
    result = _run_kernel(malformed_input)
    assert result["verdict"] == "REFUSED"
    assert len(result["reasons"]) >= 1


@settings(max_examples=30, deadline=None)
@given(
    search_executed=st.booleans(),
    subject_matched=st.booleans(),
    has_inline_citations=st.booleans(),
    score_x1000=st.integers(min_value=0, max_value=1000),
    min_threshold_x1000=st.integers(min_value=0, max_value=1000),
    citation_matches=st.booleans(),
    has_citation=st.booleans(),
)
def test_property_verdict_matches_grounding_invariants(
    search_executed: bool,
    subject_matched: bool,
    has_inline_citations: bool,
    score_x1000: int,
    min_threshold_x1000: int,
    citation_matches: bool,
    has_citation: bool,
) -> None:
    hit = _make_hit(score_x1000=score_x1000)
    citation = (
        _make_citation()
        if citation_matches
        else _make_citation(chunk_id="other_chunk_id")
    )
    payload = {
        "citations": [citation] if has_citation else [],
        "has_inline_citations": has_inline_citations,
        "min_threshold_x1000": min_threshold_x1000,
        "retrieved_hits": [hit],
        "search_executed": search_executed,
        "subject_matched": subject_matched,
    }
    result = _run_kernel(json.dumps(payload, sort_keys=True))
    expected_grounded = (
        search_executed
        and subject_matched
        and has_inline_citations
        and has_citation
        and citation_matches
        and (score_x1000 >= min_threshold_x1000)
    )
    if expected_grounded:
        assert result["verdict"] == "GROUNDED"
        assert result["reasons"] == []
    else:
        assert result["verdict"] == "REFUSED"
        assert len(result["reasons"]) >= 1
