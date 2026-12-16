"""TDD test suite for Slice 18: Offline Behavioral Trace Eval Harness & Calibration Matrix.

Binding contracts:
- docs/HARNESS_AND_EVALS.md Sections 1-3 (4-Ring Harness, Behavioral Trace Evals, Calibration Matrix)
- docs/SCHEMAS.md Sections 1-2 (Least-Privilege SQLite WAL, eval_metrics table)
- .agents/rules/security-and-eval.md Sections 1-4
- plans/milestone-3-plan.md Slice 18

100% offline: zero network downloads, zero remote URLs, real compiled grounding_kernel.exe.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from scholardesk.db import connect_ro, init_db
from scholardesk.eval_runner import (
    DEFAULT_CALIBRATION_THRESHOLDS,
    DEFAULT_GOLDEN_DATASET_PATH,
    CalibrationMatrix,
    GoldenEvalDataset,
    GoldenQACase,
    compute_calibration_matrix,
    format_eval_report,
    get_eval_run,
    list_eval_runs,
    load_golden_dataset,
    persist_eval_run,
    run_calibration_sweep,
    run_eval_suite,
)
from scholardesk.llm_runtime import LoopbackOnlyError
from scholardesk.reranker import DEFAULT_GROUNDING_THRESHOLD_X1000, default_grounding_kernel_path


def _ensure_grounding_kernel_built() -> Path:
    kernel = default_grounding_kernel_path()
    assert kernel.is_file(), f"Compiled Lean 4 grounding_kernel binary not found at {kernel}"
    return kernel


def test_golden_set_loads_and_validates_strict_pydantic_schema() -> None:
    """v1_cases.json loads cleanly, passes strict Pydantic v2 validation, and covers all strata."""
    assert DEFAULT_GOLDEN_DATASET_PATH.is_file(), (
        f"Missing golden dataset at {DEFAULT_GOLDEN_DATASET_PATH}"
    )
    dataset = load_golden_dataset(DEFAULT_GOLDEN_DATASET_PATH)

    assert isinstance(dataset, GoldenEvalDataset)
    assert dataset.dataset_version == "v1.0.0"
    assert len(dataset.corpus) >= 3
    assert len(dataset.qa_cases) >= 8
    assert len(dataset.file_op_cases) >= 2

    # Balanced positive grounded and negative/adversarial refused cases.
    grounded_cases = [c for c in dataset.qa_cases if c.expected_status == "GROUNDED"]
    refused_cases = [c for c in dataset.qa_cases if c.expected_status == "REFUSED"]
    assert len(grounded_cases) >= 3
    assert len(refused_cases) >= 5

    categories = {c.category for c in dataset.qa_cases}
    assert "grounded_positive" in categories
    assert "grounded_vietnamese" in categories
    assert "insufficient_evidence" in categories
    assert "cross_subject" in categories
    assert "adversarial_hallucinated_chunk" in categories
    assert "adversarial_wrong_page" in categories
    assert "adversarial_low_score" in categories

    # Strict extra="forbid" enforcement on golden dataset schema.
    raw = json.loads(DEFAULT_GOLDEN_DATASET_PATH.read_text(encoding="utf-8"))
    raw["unexpected_extra_field"] = "forbidden"
    with pytest.raises(ValidationError):
        GoldenEvalDataset.model_validate(raw)


def test_end_to_end_offline_eval_run_with_real_grounding_kernel() -> None:
    """Full offline eval run with real grounding_kernel.exe achieves false_pass_count == 0 at 650."""
    _ensure_grounding_kernel_built()

    report = run_eval_suite(
        dataset_path=DEFAULT_GOLDEN_DATASET_PATH,
        min_threshold_x1000=DEFAULT_GROUNDING_THRESHOLD_X1000,
    )

    assert report.dataset_version == "v1.0.0"
    assert report.min_threshold_x1000 == 650
    assert report.total_cases == len(report.qa_results) + len(report.file_op_results)
    assert report.total_cases >= 10

    # Hard behavioral & calibration laws.
    assert report.calibration.false_pass_count == 0
    assert report.calibration.is_calibrated is True
    assert report.calibration.true_pass >= 3
    assert report.calibration.true_fail >= 5
    assert report.search_before_answer_rate == 1.0
    assert report.approval_before_move_rate == 1.0
    assert report.grounded_pass_rate >= 0.95
    assert report.refusal_accuracy >= 0.95
    assert report.citation_rate >= 0.98
    assert report.citation_precision == 1.0
    assert report.json_accuracy >= 0.99
    assert report.avg_latency_ms >= 0.0
    assert report.max_latency_ms >= report.min_latency_ms >= 0.0
    assert report.peak_vram_mb < 4096.0
    assert report.gate_passed is True

    # Mandatory per-behavior breakdown markdown table (never aggregate-only).
    rendered = format_eval_report(report)
    for required_token in (
        "citation_rate",
        "citation_precision",
        "grounded_pass_rate",
        "search_before_answer_rate",
        "refusal_accuracy",
        "approval_before_move_rate",
        "json_accuracy",
        "avg_latency_ms",
        "tokens_per_sec",
        "peak_vram_mb",
        "True Pass",
        "False Fail",
        "False Pass",
        "True Fail",
    ):
        assert required_token in rendered, f"Missing required report token: {required_token}"


def test_calibration_matrix_sweep_monotonic_and_flags_false_pass() -> None:
    """Threshold sweep is monotonically stricter and flags low thresholds with false_pass_count > 0."""
    _ensure_grounding_kernel_built()

    thresholds = (0, 300, 650, 950)
    sweep = run_calibration_sweep(
        dataset_path=DEFAULT_GOLDEN_DATASET_PATH,
        thresholds_x1000=thresholds,
    )

    assert len(sweep.points) == len(thresholds)
    assert [p.min_threshold_x1000 for p in sweep.points] == list(thresholds)

    # Monotonically non-increasing grounded count & false_pass_count as threshold rises.
    grounded_counts = [p.grounded_count for p in sweep.points]
    false_pass_counts = [p.calibration.false_pass_count for p in sweep.points]
    assert grounded_counts == sorted(grounded_counts, reverse=True)
    assert false_pass_counts == sorted(false_pass_counts, reverse=True)

    # Low threshold (0) allows the adversarial low-score case -> flagged as False Pass.
    point_0 = next(p for p in sweep.points if p.min_threshold_x1000 == 0)
    assert point_0.calibration.false_pass_count >= 1
    assert point_0.has_false_pass is True
    assert point_0.gate_passed is False

    # Default calibrated threshold (650) achieves false_pass_count == 0 and passes gate.
    point_650 = next(p for p in sweep.points if p.min_threshold_x1000 == 650)
    assert point_650.calibration.false_pass_count == 0
    assert point_650.has_false_pass is False
    assert point_650.gate_passed is True
    assert point_650.calibration.true_pass >= 3

    # Very high threshold (950) is stricter (never increases false_pass_count).
    point_950 = next(p for p in sweep.points if p.min_threshold_x1000 == 950)
    assert point_950.calibration.false_pass_count == 0
    assert point_950.grounded_count <= point_650.grounded_count

    assert sweep.recommended_threshold_x1000 is not None
    assert sweep.recommended_threshold_x1000 in thresholds
    assert DEFAULT_CALIBRATION_THRESHOLDS[0] < DEFAULT_GROUNDING_THRESHOLD_X1000


def test_adversarial_injection_hallucinated_chunk_and_wrong_page_refused() -> None:
    """Adversarial mock LLM hallucinating chunk_id or wrong page is caught (REFUSED, false_pass=0)."""
    _ensure_grounding_kernel_built()
    base_dataset = load_golden_dataset(DEFAULT_GOLDEN_DATASET_PATH)

    adversarial_dataset = GoldenEvalDataset(
        dataset_version="v1.0.0-adv",
        description="Adversarial citation injection test",
        corpus=base_dataset.corpus,
        qa_cases=[
            GoldenQACase(
                case_id="adv-hallucinated-chunk-direct",
                category="adversarial_hallucinated_chunk",
                subject="CS201",
                question="How does Dijkstra shortest path algorithm handle non-negative edge weights?",
                expected_status="REFUSED",
                expected_human_label="FAIL",
                expected_rel_paths=[],
                mock_llm_behavior="hallucinate_chunk_id",
            ),
            GoldenQACase(
                case_id="adv-wrong-page-direct",
                category="adversarial_wrong_page",
                subject="CS201",
                question="How does Dijkstra shortest path algorithm handle non-negative edge weights?",
                expected_status="REFUSED",
                expected_human_label="FAIL",
                expected_rel_paths=[],
                mock_llm_behavior="wrong_page_number",
            ),
            GoldenQACase(
                case_id="adv-missing-inline-direct",
                category="adversarial_missing_inline_citation",
                subject="CS201",
                question="How does Dijkstra shortest path algorithm handle non-negative edge weights?",
                expected_status="REFUSED",
                expected_human_label="FAIL",
                expected_rel_paths=[],
                mock_llm_behavior="missing_inline_citation",
            ),
        ],
        file_op_cases=[],
    )

    report = run_eval_suite(dataset=adversarial_dataset, min_threshold_x1000=650)
    assert report.total_cases == 3
    assert all(res.actual_status == "REFUSED" for res in report.qa_results)
    assert report.calibration.false_pass_count == 0
    assert report.calibration.true_fail == 3
    assert report.refusal_accuracy == 1.0
    assert report.search_before_answer_rate == 1.0


def test_calibration_matrix_fault_injection_increments_false_pass() -> None:
    """Deliberately passing a human-FAIL case increments false_pass_count and marks uncalibrated."""
    matrix = compute_calibration_matrix(
        [
            ("PASS", "PASS"),
            ("PASS", "FAIL"),
            ("FAIL", "PASS"),  # CRITICAL False Pass
            ("FAIL", "FAIL"),
        ]
    )
    assert isinstance(matrix, CalibrationMatrix)
    assert matrix.true_pass == 1
    assert matrix.false_fail == 1
    assert matrix.false_pass_count == 1
    assert matrix.true_fail == 1
    assert matrix.is_calibrated is False


def test_eval_metrics_sqlite_append_only_rw_and_ro_roundtrip(tmp_path: Path) -> None:
    """SQLite eval_metrics persists via connect_rw (append-only) and reads strictly via connect_ro."""
    _ensure_grounding_kernel_built()
    db_path = init_db(tmp_path / "scholar.db")

    report = run_eval_suite(
        dataset_path=DEFAULT_GOLDEN_DATASET_PATH,
        min_threshold_x1000=650,
    )
    run_id = persist_eval_run(db_path, report)
    assert run_id == report.run_id

    fetched = get_eval_run(db_path, run_id)
    assert fetched is not None
    assert fetched.run_id == report.run_id
    assert fetched.dataset_version == report.dataset_version
    assert fetched.total_cases == report.total_cases
    assert fetched.false_pass_count == 0
    assert fetched.search_before_answer_rate == 1.0
    assert fetched.approval_before_move_rate == 1.0
    assert fetched.citation_rate == pytest.approx(report.citation_rate)
    assert fetched.refusal_accuracy == pytest.approx(report.refusal_accuracy)
    assert fetched.json_accuracy == pytest.approx(report.json_accuracy)

    history = list_eval_runs(db_path, limit=10)
    assert len(history) == 1
    assert history[0].run_id == run_id

    # Ring-1 negative containment: read-only connection MUST reject INSERT into eval_metrics.
    ro_conn = connect_ro(db_path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute(
                """
                INSERT INTO eval_metrics (
                    run_id, git_commit, model_id, prompt_hash, dataset_version,
                    total_cases, citation_rate, search_before_answer_rate,
                    refusal_accuracy, approval_before_move_rate, json_accuracy,
                    avg_latency_ms, tokens_per_sec, peak_vram_mb, false_pass_count
                ) VALUES (
                    'forged-ro', '0000000', 'mock', 'abc', 'v1.0.0',
                    1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0
                )
                """
            )
    finally:
        ro_conn.close()


def test_ring1_remote_llm_url_rejected_before_io() -> None:
    """Providing a non-loopback llm_url fails closed with LoopbackOnlyError before any execution."""
    with pytest.raises(LoopbackOnlyError):
        run_eval_suite(
            dataset_path=DEFAULT_GOLDEN_DATASET_PATH,
            llm_url="https://api.openai.com/v1",
        )
