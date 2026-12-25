"""Offline Rerankers, Local-Only ONNX/FlashRank Adapters, and Lean 4 GroundingKernel Bridge.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1.2, 5, 6 (100% offline, CPU-only < 2 GB RAM, fail-closed gate)
- docs/TOOLS_SPEC.md Sections 3.1 & 4.2 (rerank_score & GroundingKernel stdin/stdout JSON contract)
- .agents/rules/security-and-eval.md Section 2 (Fail-Closed Grounding Gate)
- plans/milestone-3-plan.md Slice 16
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from scholardesk.rag_schemas import (
    Citation,
    GroundedAnswer,
    GroundingCitedChunk,
    GroundingKernelInput,
    GroundingKernelVerdict,
    GroundingRetrievedHit,
    RetrievalHit,
)
from scholardesk.retrieval import (
    DEFAULT_EMBEDDING_DIM,
    _l2_normalize,
    strip_vietnamese_diacritics,
    tokenize_text,
)
from scholardesk.safety_gate import resolve_kernel_binary

DEFAULT_GROUNDING_THRESHOLD_X1000 = 650
# Calibrated live API/CLI default for Vietnamese/bilingual academic documents where valid
# top-5 LexicalOverlapReranker hits typically score ~0.50-0.60 while weak/off-topic hits fall < 0.45.
DEFAULT_LIVE_GROUNDING_THRESHOLD_X1000 = 450
DEFAULT_EARLY_REFUSAL_THRESHOLD = 0.35
DEFAULT_GROUNDING_TIMEOUT_SECONDS = 5.0
DEFAULT_RERANK_TOP_K = 5

_REMOTE_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


class LocalModelNotFoundError(FileNotFoundError):
    """Ring-1 offline containment error raised when local model directory or weights are missing."""

    code: str = "LOCAL_MODEL_NOT_FOUND"

    def __init__(self, message: str) -> None:
        super().__init__(message)


class OfflineBackendUnavailableError(RuntimeError):
    """Raised when an optional local CPU inference backend (flashrank/onnxruntime) is not installed."""

    code: str = "OFFLINE_BACKEND_UNAVAILABLE"

    def __init__(self, message: str) -> None:
        super().__init__(message)


class Reranker(Protocol):
    """Offline reranking interface producing calibrated [0.0, 1.0] rerank_score values."""

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        top_k: int = DEFAULT_RERANK_TOP_K,
    ) -> list[RetrievalHit]: ...


def default_grounding_kernel_path() -> Path:
    """Return the expected compiled Lean 4 GroundingKernel executable path."""
    return resolve_kernel_binary("grounding_kernel")


def score_to_x1000(score: float) -> int:
    """Convert a floating-point relevance score in [0.0, 1.0] into deterministic integer [0, 1000]."""
    if not isinstance(score, (int, float)) or not math.isfinite(score):
        return 0
    if score <= 0.0:
        return 0
    if score >= 1.0:
        return 1000
    scaled = int(round(float(score) * 1000.0))
    return max(0, min(1000, scaled))


def _clamp_unit_score(value: float) -> float:
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return round(float(value), 6)


def _contains_contiguous_subsequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    n_len = len(needle)
    h_len = len(haystack)
    if n_len == 0 or n_len > h_len:
        return False
    for start in range(h_len - n_len + 1):
        if list(haystack[start : start + n_len]) == list(needle):
            return True
    return False


class LexicalOverlapReranker:
    """Zero-download, deterministic CPU reranker using lexical overlap, bigram match, and RRF prior."""

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        top_k: int = DEFAULT_RERANK_TOP_K,
    ) -> list[RetrievalHit]:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1; got {top_k}.")
        if not hits:
            return []

        q_tokens = tokenize_text(query)
        q_unique = set(q_tokens)
        q_bigrams = {(q_tokens[idx], q_tokens[idx + 1]) for idx in range(len(q_tokens) - 1)}
        q_folded = tokenize_text(strip_vietnamese_diacritics(query))
        q_folded_unique = set(q_folded)
        q_folded_bigrams = {(q_folded[idx], q_folded[idx + 1]) for idx in range(len(q_folded) - 1)}
        max_rrf = max((hit.rrf_score for hit in hits), default=0.0)

        scored: list[tuple[float, str, RetrievalHit]] = []
        for hit in hits:
            d_tokens = tokenize_text(hit.text)
            d_unique = set(d_tokens)
            d_bigrams = {(d_tokens[idx], d_tokens[idx + 1]) for idx in range(len(d_tokens) - 1)}
            d_folded = tokenize_text(strip_vietnamese_diacritics(hit.text))
            d_folded_unique = set(d_folded)
            d_folded_bigrams = {(d_folded[idx], d_folded[idx + 1]) for idx in range(len(d_folded) - 1)}

            if q_unique:
                acc_uni = len(q_unique & d_unique) / len(q_unique)
                fold_uni = (
                    len(q_folded_unique & d_folded_unique) / len(q_folded_unique)
                    if q_folded_unique
                    else 0.0
                )
                unigram_overlap = max(acc_uni, fold_uni * 0.96)
            else:
                unigram_overlap = 0.0

            if q_bigrams:
                acc_bi = len(q_bigrams & d_bigrams) / len(q_bigrams)
                fold_bi = (
                    len(q_folded_bigrams & d_folded_bigrams) / len(q_folded_bigrams)
                    if q_folded_bigrams
                    else 0.0
                )
                bigram_overlap = max(acc_bi, fold_bi * 0.96)
            else:
                bigram_overlap = unigram_overlap

            if len(q_tokens) >= 2:
                phrase_boost = (
                    1.0
                    if (
                        _contains_contiguous_subsequence(d_tokens, q_tokens)
                        or _contains_contiguous_subsequence(d_folded, q_folded)
                    )
                    else 0.0
                )
            elif len(q_tokens) == 1:
                phrase_boost = (
                    1.0
                    if (q_tokens[0] in d_unique or (q_folded and q_folded[0] in d_folded_unique))
                    else 0.0
                )
            else:
                phrase_boost = 0.0

            rrf_norm = (hit.rrf_score / max_rrf) if max_rrf > 0.0 else 0.0
            raw_score = (
                0.55 * unigram_overlap
                + 0.25 * bigram_overlap
                + 0.10 * phrase_boost
                + 0.10 * rrf_norm
            )
            calibrated = _clamp_unit_score(raw_score)
            updated_hit = hit.model_copy(update={"rerank_score": calibrated})
            scored.append((calibrated, hit.chunk_id, updated_hit))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_k]]


# Canonical alias matching plans/milestone-3-plan.md Slice 16.
DeterministicLexicalReranker = LexicalOverlapReranker


def _validate_local_model_dir(
    model_dir: Path | str,
    *,
    required_filename: str | None = None,
    require_onnx_artifact: bool = True,
) -> Path:
    """Strictly verify a pre-existing local model directory & weight files (zero remote downloads)."""
    raw_str = str(model_dir).strip()
    if not raw_str:
        raise LocalModelNotFoundError("model_dir must be a non-empty local filesystem path.")
    if _REMOTE_SCHEME_RE.match(raw_str):
        raise LocalModelNotFoundError(
            f"Remote model URLs are forbidden in offline mode: '{raw_str}'."
        )

    resolved = Path(raw_str).expanduser().resolve()
    if not resolved.is_dir():
        raise LocalModelNotFoundError(
            f"Local model directory does not exist: '{resolved}'. "
            "Pre-download model weights locally; runtime downloads are disabled."
        )

    if required_filename is not None:
        target = resolved / required_filename
        if not target.is_file():
            raise LocalModelNotFoundError(
                f"Required local model file '{required_filename}' not found in '{resolved}'."
            )
    elif require_onnx_artifact:
        has_onnx = any(resolved.rglob("*.onnx"))
        if not has_onnx:
            raise LocalModelNotFoundError(
                f"No local .onnx weight files found under '{resolved}'. "
                "Pre-populate local model weights before initializing."
            )

    return resolved


def _import_optional_backend(module_name: str, extra_hint: str) -> Any:
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise OfflineBackendUnavailableError(
            f"Optional local backend '{module_name}' is not installed. "
            f"Install offline extras ({extra_hint}) or use LexicalOverlapReranker / DeterministicHashEmbedder."
        ) from exc


class FlashRankReranker:
    """Strict local-only FlashRank CPU reranker adapter (zero runtime downloads)."""

    def __init__(
        self,
        *,
        model_dir: Path | str,
        model_name: str = "ms-marco-MiniLM-L-12-v2",
        max_length: int = 512,
    ) -> None:
        self.model_dir = _validate_local_model_dir(model_dir, require_onnx_artifact=True)
        self.model_name = model_name
        self.max_length = max_length

        flashrank_mod = _import_optional_backend("flashrank", "scholardesk[onnx-rag]")
        self._ranker_cls = flashrank_mod.Ranker
        self._rerank_request_cls = flashrank_mod.RerankRequest
        self._ranker = self._ranker_cls(
            model_name=self.model_name,
            cache_dir=str(self.model_dir),
            max_length=self.max_length,
        )

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        top_k: int = DEFAULT_RERANK_TOP_K,
    ) -> list[RetrievalHit]:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1; got {top_k}.")
        if not hits:
            return []

        passages = [{"id": hit.chunk_id, "text": hit.text} for hit in hits]
        request = self._rerank_request_cls(query=query, passages=passages)
        results = self._ranker.rerank(request)

        scores_by_id: dict[str, float] = {}
        for item in results:
            cid = str(item.get("id", ""))
            raw_score = float(item.get("score", 0.0))
            scores_by_id[cid] = _clamp_unit_score(raw_score)

        scored: list[tuple[float, str, RetrievalHit]] = []
        for hit in hits:
            calibrated = scores_by_id.get(hit.chunk_id, 0.0)
            scored.append((calibrated, hit.chunk_id, hit.model_copy(update={"rerank_score": calibrated})))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_k]]


def _load_optional_local_tokenizer(model_dir: Path) -> Any | None:
    """Load local `tokenizer.json` via HuggingFace `tokenizers` if installed & present locally (zero network)."""
    tok_file = model_dir / "tokenizer.json"
    if not tok_file.is_file():
        return None
    try:
        tok_mod = importlib.import_module("tokenizers")
        return tok_mod.Tokenizer.from_file(str(tok_file))
    except Exception:
        return None


class LocalOnnxEmbedder:
    """Strict local-only ONNX Runtime CPU embedder (supports Qwen3-Embedding & multilingual-e5 prefixes)."""

    def __init__(
        self,
        *,
        model_dir: Path | str,
        model_filename: str = "model.onnx",
        dim: int = DEFAULT_EMBEDDING_DIM,
        use_e5_prefixes: bool | None = None,
    ) -> None:
        if dim < 1:
            raise ValueError(f"Embedding dimension must be >= 1; got {dim}.")
        self.dim = dim
        self.model_dir = _validate_local_model_dir(model_dir, required_filename=model_filename)
        self.model_path = self.model_dir / model_filename
        self.use_e5_prefixes: bool = (
            bool(use_e5_prefixes)
            if use_e5_prefixes is not None
            else ("e5" in self.model_dir.name.lower())
        )
        self._tokenizer = _load_optional_local_tokenizer(self.model_dir)

        ort = _import_optional_backend("onnxruntime", "scholardesk[onnx-rag]")
        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )

    def _encode_tokens(self, text: str, max_length: int = 256) -> tuple[list[int], list[int]]:
        if self._tokenizer is not None:
            enc = self._tokenizer.encode(text)
            ids = list(enc.ids[:max_length])
            mask = list(enc.attention_mask[:max_length])
            if ids:
                return ids, mask
        tokens = tokenize_text(text)[:max_length]
        if not tokens:
            return [0], [1]
        input_ids = [1 + (sum(ord(ch) for ch in tok) % 30000) for tok in tokens]
        attention_mask = [1] * len(input_ids)
        return input_ids, attention_mask

    def _normalize_output_row(self, row: Any) -> list[float]:
        if hasattr(row, "tolist"):
            row = row.tolist()
        if isinstance(row, list) and row and isinstance(row[0], list):
            # Mean-pool token embeddings if 3D [batch, seq, dim].
            seq_len = len(row)
            width = len(row[0])
            flat = [sum(float(row[t][j]) for t in range(seq_len)) / seq_len for j in range(width)]
        else:
            flat = [float(v) for v in row]

        if len(flat) < self.dim:
            flat.extend([0.0] * (self.dim - len(flat)))
        elif len(flat) > self.dim:
            flat = flat[: self.dim]
        return _l2_normalize(flat)

    def _embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        encoded = [self._encode_tokens(text) for text in texts]
        max_len = max(len(ids) for ids, _ in encoded)
        batch_ids = [ids + [0] * (max_len - len(ids)) for ids, _ in encoded]
        batch_mask = [mask + [0] * (max_len - len(mask)) for _, mask in encoded]
        batch_type_ids = [[0] * max_len for _ in encoded]

        inputs: dict[str, Any] = {}
        for inp in self._session.get_inputs():
            name_low = inp.name.lower()
            if "mask" in name_low:
                inputs[inp.name] = batch_mask
            elif "type" in name_low:
                inputs[inp.name] = batch_type_ids
            else:
                inputs[inp.name] = batch_ids
        outputs = self._session.run(None, inputs)
        raw = outputs[0]
        return [self._normalize_output_row(raw[idx]) for idx in range(len(texts))]

    def _embed_one(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]

    def embed_documents(self, texts: Sequence[str], *, batch_size: int = 64) -> list[list[float]]:
        if not texts:
            return []
        if self.use_e5_prefixes:
            text_list = [
                t if t.startswith("passage: ") else f"passage: {t}"
                for t in texts
            ]
        else:
            text_list = list(texts)
        vectors: list[list[float]] = []
        step = max(1, batch_size)
        for start in range(0, len(text_list), step):
            vectors.extend(self._embed_batch(text_list[start : start + step]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        formatted = text if (not self.use_e5_prefixes or text.startswith("query: ")) else f"query: {text}"
        return self._embed_one(formatted)


# Aliases for callers referencing OnnxEmbedder / MultilingualOnnxEmbedder.
OnnxEmbedder = LocalOnnxEmbedder
MultilingualOnnxEmbedder = LocalOnnxEmbedder


class OnnxReranker:
    """Strict local-only ONNX Runtime CPU cross-encoder reranker (zero runtime downloads)."""

    def __init__(
        self,
        *,
        model_dir: Path | str,
        model_filename: str = "model.onnx",
    ) -> None:
        self.model_dir = _validate_local_model_dir(model_dir, required_filename=model_filename)
        self.model_path = self.model_dir / model_filename
        self._tokenizer = _load_optional_local_tokenizer(self.model_dir)

        ort = _import_optional_backend("onnxruntime", "scholardesk[onnx-rag]")
        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )

    def _score_pair(self, query: str, text: str) -> float:
        if self._tokenizer is not None:
            enc = self._tokenizer.encode(query, text)
            pair_ids = list(enc.ids[:384]) or [0]
            attention_mask = list(enc.attention_mask[:384]) or [1]
            type_ids = list(enc.type_ids[:384]) if getattr(enc, "type_ids", None) else [0] * len(pair_ids)
        else:
            q_tokens = tokenize_text(query)[:64]
            d_tokens = tokenize_text(text)[:192]
            pair_ids = [1 + (sum(ord(ch) for ch in tok) % 30000) for tok in (q_tokens + d_tokens)]
            if not pair_ids:
                pair_ids = [0]
            attention_mask = [1] * len(pair_ids)
            type_ids = [0] * len(pair_ids)

        inputs: dict[str, Any] = {}
        for inp in self._session.get_inputs():
            name_low = inp.name.lower()
            if "mask" in name_low:
                inputs[inp.name] = [attention_mask]
            elif "type" in name_low:
                inputs[inp.name] = [type_ids]
            else:
                inputs[inp.name] = [pair_ids]
        outputs = self._session.run(None, inputs)
        logit = outputs[0][0]
        if hasattr(logit, "tolist"):
            logit = logit.tolist()
        while isinstance(logit, list) and logit:
            logit = logit[0]
        val = float(logit)
        if not math.isfinite(val):
            return 0.0
        # Logistic sigmoid maps unbounded logits to calibrated [0.0, 1.0].
        prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, val))))
        return _clamp_unit_score(prob)

    def rerank(
        self,
        query: str,
        hits: Sequence[RetrievalHit],
        top_k: int = DEFAULT_RERANK_TOP_K,
    ) -> list[RetrievalHit]:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1; got {top_k}.")
        if not hits:
            return []

        scored: list[tuple[float, str, RetrievalHit]] = []
        for hit in hits:
            calibrated = self._score_pair(query, hit.text)
            scored.append((calibrated, hit.chunk_id, hit.model_copy(update={"rerank_score": calibrated})))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:top_k]]


def build_best_available_reranker(models_dir: Path | str | None = None) -> Reranker:
    """Return local ONNX Cross-Encoder reranker when weights exist on disk; degrade cleanly otherwise."""
    candidates: list[Path] = []
    env_dir = os.environ.get("SCHOLARDESK_RERANKER_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    if models_dir is not None:
        base = Path(models_dir).expanduser()
        candidates.extend(
            [
                base / "reranker",
                base / "cross-encoder",
                base / "bge-reranker-v2-m3-onnx",
                base / "ms-marco-MiniLM-L-6-v2-onnx",
            ]
        )

    for candidate in candidates:
        if not candidate.is_dir():
            continue
        onnx_file = candidate / "model.onnx"
        if not onnx_file.is_file():
            continue
        try:
            return OnnxReranker(model_dir=candidate, model_filename="model.onnx")
        except (LocalModelNotFoundError, OfflineBackendUnavailableError, OSError, RuntimeError, ValueError):
            continue

    return LexicalOverlapReranker()


def _has_inline_citations(answer_markdown: str, citations: Sequence[Citation]) -> bool:
    stripped = answer_markdown.strip()
    if not stripped or not citations:
        return False
    for citation in citations:
        sources = [re.escape(citation.filename)]
        if citation.rel_path != citation.filename:
            sources.append(re.escape(citation.rel_path))
        source_alt = "|".join(sources)
        if citation.page_start == citation.page_end:
            page_expr = f"{citation.page_start}"
        else:
            page_expr = f"(?:{citation.page_start}(?:\\s*(?:\\.\\.|-)\\s*{citation.page_end})?)"
        pattern = re.compile(
            rf"\[\s*(?:{source_alt})\s*[-–]\s*(?:Pages?|Trang)\s+{page_expr}\s*\]",
            flags=re.IGNORECASE,
        )
        if pattern.search(stripped):
            return True
    return False


def _refuse(reason: str) -> GroundingKernelVerdict:
    return GroundingKernelVerdict(verdict="REFUSED", reasons=[reason])


class LeanGroundingVerifier:
    """Layer-3 fail-closed subprocess bridge to the compiled Pure Lean 4 GroundingKernel binary.

    Implements GroundingGate's ExternalGroundingVerifier callable protocol:
        (GroundedAnswer, Sequence[RetrievalHit]) -> tuple[bool, str | None]
    """

    def __init__(
        self,
        *,
        kernel_path: Path | str | None = None,
        min_threshold_x1000: int = DEFAULT_GROUNDING_THRESHOLD_X1000,
        timeout_seconds: float = DEFAULT_GROUNDING_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(min_threshold_x1000, int) or not (0 <= min_threshold_x1000 <= 1000):
            raise ValueError(
                f"min_threshold_x1000 must be an integer in [0, 1000]; got {min_threshold_x1000}."
            )
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
            raise ValueError(f"timeout_seconds must be finite and > 0; got {timeout_seconds}.")
        self.kernel_path: Path = (
            Path(kernel_path) if kernel_path is not None else default_grounding_kernel_path()
        )
        self.min_threshold_x1000: int = min_threshold_x1000
        self.timeout_seconds: float = float(timeout_seconds)

    def evaluate(
        self,
        grounding_input: GroundingKernelInput | dict[str, object],
    ) -> GroundingKernelVerdict:
        """Invoke GroundingKernel via subprocess.run(shell=False) and fail closed on any error."""
        if isinstance(grounding_input, GroundingKernelInput):
            validated = grounding_input
        else:
            try:
                validated = GroundingKernelInput.model_validate(grounding_input)
            except ValidationError:
                return _refuse("INVALID_GROUNDING_INPUT")

        if not self.kernel_path.is_file():
            return _refuse("KERNEL_BINARY_NOT_FOUND")

        raw_stdin = json.dumps(validated.model_dump(), sort_keys=True)
        run_kwargs: dict[str, object] = {}
        if sys.platform == "win32":
            run_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.run(
                [str(self.kernel_path)],
                input=raw_stdin,
                text=True,
                capture_output=True,
                timeout=self.timeout_seconds,
                check=False,
                shell=False,
                **run_kwargs,  # type: ignore[arg-type]
            )
        except subprocess.TimeoutExpired:
            return _refuse("KERNEL_TIMEOUT")
        except OSError:
            return _refuse("KERNEL_EXECUTION_ERROR")

        if proc.returncode != 0:
            return _refuse("KERNEL_NONZERO_EXIT")

        stdout_text = proc.stdout.strip()
        if not stdout_text:
            return _refuse("KERNEL_INVALID_OUTPUT")

        try:
            parsed = json.loads(stdout_text)
            verdict = GroundingKernelVerdict.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError, ValueError):
            return _refuse("KERNEL_INVALID_OUTPUT")

        if verdict.verdict != "GROUNDED":
            reasons = verdict.reasons if verdict.reasons else ["KERNEL_REFUSED"]
            return GroundingKernelVerdict(verdict="REFUSED", reasons=reasons)

        return verdict

    def build_kernel_input(
        self,
        answer: GroundedAnswer,
        retrieved_hits: Sequence[RetrievalHit],
        *,
        search_executed: bool = True,
        subject_matched: bool | None = None,
        has_inline_citations: bool | None = None,
    ) -> GroundingKernelInput:
        """Convert Python GroundedAnswer + RetrievalHits into the integer Lean GroundingKernel payload."""
        kernel_hits = [
            GroundingRetrievedHit(
                chunk_id=hit.chunk_id,
                rel_path=hit.rel_path,
                page_start=hit.page_start,
                page_end=hit.page_end,
                score_x1000=score_to_x1000(
                    hit.rerank_score if hit.rerank_score is not None else hit.rrf_score
                ),
            )
            for hit in retrieved_hits
        ]
        kernel_citations = [
            GroundingCitedChunk(
                chunk_id=citation.chunk_id,
                rel_path=citation.rel_path,
                page_start=citation.page_start,
                page_end=citation.page_end,
            )
            for citation in answer.citations
        ]
        is_all_vault = answer.subject.strip().casefold() == "all"
        resolved_subject_matched = (
            subject_matched
            if subject_matched is not None
            else (
                bool(retrieved_hits)
                if is_all_vault
                else (bool(retrieved_hits) and all(hit.subject == answer.subject for hit in retrieved_hits))
            )
        )
        resolved_inline = (
            has_inline_citations
            if has_inline_citations is not None
            else _has_inline_citations(answer.answer_markdown, answer.citations)
        )
        return GroundingKernelInput(
            search_executed=search_executed,
            subject_matched=resolved_subject_matched,
            has_inline_citations=resolved_inline,
            min_threshold_x1000=self.min_threshold_x1000,
            retrieved_hits=kernel_hits,
            citations=kernel_citations,
        )

    def __call__(
        self,
        answer: GroundedAnswer,
        retrieved_hits: Sequence[RetrievalHit],
    ) -> tuple[bool, str | None]:
        """Verify answer against retrieved_hits using the compiled Lean 4 GroundingKernel."""
        try:
            kernel_input = self.build_kernel_input(answer, retrieved_hits)
        except ValidationError:
            return False, "Lean GroundingKernel refused: INVALID_GROUNDING_INPUT"

        verdict = self.evaluate(kernel_input)
        if verdict.verdict == "GROUNDED":
            return True, None
        reason_summary = ", ".join(verdict.reasons) if verdict.reasons else "KERNEL_REFUSED"
        return False, f"Lean GroundingKernel refused: {reason_summary}"
