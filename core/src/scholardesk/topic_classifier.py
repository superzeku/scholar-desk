"""Slice 21: Content-Aware Topic Classifier & Smart Filename Normalizer.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1-6 (100% offline, VaultJail read-only, deterministic-first, loopback-only LLM)
- docs/SCHEMAS.md Section 4 (Pydantic v2 extra='forbid' constrained JSON contracts)
- Zero Vault mutations: only produces immutable TopicProposal records; file moves stay gated by HITL + Lean 4.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from scholardesk.ingestion import (
    SUPPORTED_EXTENSIONS,
    UNREADABLE_DOCUMENT_ERRORS,
    extract_pages,
    format_unreadable_file_reason,
)
from scholardesk.llm_runtime import LlamaRuntimeError, LlamaServerClient, validate_loopback_url
from scholardesk.schemas import TopicLLMRefinement, TopicProposal
from scholardesk.vault import VaultJail

logger = logging.getLogger(__name__)

DEFAULT_MAX_SNIPPET_PAGES = 3
DEFAULT_MAX_SNIPPET_CHARS = 2500
DEFAULT_MAX_FILENAME_LENGTH = 80
DEFAULT_LLM_CONFIDENCE_THRESHOLD = 0.65
DEFAULT_LLM_TIMEOUT_SECONDS = 15.0
DEFAULT_FALLBACK_TOPIC = "general"

WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

_SAFE_EXTENSION_RE = re.compile(r"^\.[a-z0-9]{1,16}$")
_PAREN_NOISE_RE = re.compile(
    r"\(\s*(?:\d+|copy|compress(?:ed)?|v\d+)\s*\)",
    re.IGNORECASE,
)
_NOISE_TOKEN_RE = re.compile(
    r"(?:^|[\s_\-\.]+)(?:copy|compress|compressed)(?=$|[\s_\-\.]+)",
    re.IGNORECASE,
)
_LONG_NUMERIC_ID_RE = re.compile(r"(?<![a-z0-9])\d{9,}(?![a-z0-9])")
_LONG_HEX_HASH_RE = re.compile(r"(?<![a-z0-9])(?=[a-f0-9]{10,}(?![a-z0-9]))(?=.*\d)(?=.*[a-f])[a-f0-9]+(?![a-z0-9])")
_SQL_QUERY_STRUCTURE_RE = re.compile(r"\bselect\b.{1,100}\bfrom\b.{1,100}\bwhere\b", re.IGNORECASE | re.DOTALL)
_CPP_LANG_TOKEN_RE = re.compile(r"(?<![a-z0-9])c\+\+(?![a-z0-9+])", re.IGNORECASE)
_CSHARP_LANG_TOKEN_RE = re.compile(r"(?<![a-z0-9])c#(?![a-z0-9#])", re.IGNORECASE)
_FILENAME_SEPARATOR_RE = re.compile(r"[_\-\.]+")

FILENAME_KEYWORD_WEIGHT_MULTIPLIER = 2.2

TopicTaxonomyInput = Mapping[str, Mapping[str, float] | Sequence[str]]

DEFAULT_TOPIC_TAXONOMY: dict[str, dict[str, float]] = {
    "python": {
        "python": 3.5,
        "numpy": 3.5,
        "pandas": 3.5,
        "matplotlib": 3.0,
        "scikit-learn": 3.0,
        "sklearn": 3.0,
        "pytest": 3.5,
        "pydantic": 3.5,
        "asyncio": 3.0,
        "dataframe": 2.8,
        "import numpy": 4.0,
        "import pandas": 4.0,
        "pip install": 3.0,
        "virtualenv": 2.5,
        "jupyter": 2.5,
        "lập trình python": 4.0,
        "thư viện python": 3.5,
    },
    "cpp": {
        "c++": 4.0,
        "cpp": 3.5,
        "std::": 4.0,
        "#include": 3.5,
        "iostream": 3.5,
        "nullptr": 3.5,
        "pointers": 2.8,
        "con trỏ": 3.0,
        "vector<": 3.5,
        "malloc": 2.5,
        "memory management": 2.5,
        "memory allocation": 2.5,
        "stl": 2.5,
        "cmake": 2.5,
        "g++": 3.0,
        "clang++": 3.0,
        "lập trình c++": 4.0,
    },
    "machine-learning": {
        "machine learning": 4.0,
        "học máy": 4.0,
        "supervised learning": 3.5,
        "unsupervised learning": 3.5,
        "random forest": 3.5,
        "gradient boosting": 3.5,
        "xgboost": 3.5,
        "logistic regression": 3.0,
        "linear regression": 2.8,
        "support vector machine": 3.5,
        "svm": 2.5,
        "k-means": 3.0,
        "cross-validation": 3.0,
        "overfitting": 2.8,
        "regularization": 2.5,
        "decision tree": 3.0,
        "feature engineering": 3.0,
        "k-nearest neighbors": 3.0,
    },
    "deep-learning": {
        "deep learning": 4.0,
        "học sâu": 4.0,
        "transformer": 3.5,
        "large language model": 4.0,
        "large language models": 4.0,
        "llm": 3.0,
        "llms": 3.0,
        "attention mechanism": 3.5,
        "self-attention": 3.5,
        "backpropagation": 3.5,
        "neural network": 3.0,
        "mạng nơ-ron": 3.5,
        "pytorch": 3.5,
        "tensorflow": 3.5,
        "keras": 3.0,
        "fine-tuning": 3.0,
        "lora": 2.8,
        "diffusion model": 3.5,
        "autoencoder": 3.0,
        "lstm": 3.0,
        "bert": 2.8,
    },
    "computer-vision": {
        "computer vision": 4.0,
        "thị giác máy tính": 4.0,
        "opencv": 3.5,
        "convolutional neural network": 3.5,
        "object detection": 3.5,
        "yolo": 3.5,
        "image segmentation": 3.5,
        "semantic segmentation": 3.5,
        "resnet": 3.0,
        "vision transformer": 3.5,
        "image classification": 3.0,
        "edge detection": 3.0,
        "bounding box": 3.0,
    },
    "reinforcement-learning": {
        "reinforcement learning": 4.0,
        "học tăng cường": 4.0,
        "markov decision process": 4.0,
        "q-learning": 3.5,
        "policy gradient": 3.5,
        "bellman equation": 3.5,
        "actor-critic": 3.5,
        "ppo": 2.8,
        "dqn": 3.0,
        "reward function": 3.0,
        "multi-armed bandit": 3.5,
        "monte carlo tree search": 3.5,
    },
    "algorithms": {
        "algorithms": 3.5,
        "algorithm": 2.8,
        "thuật toán": 3.5,
        "dynamic programming": 4.0,
        "quy hoạch động": 4.5,
        "giải thuật": 3.5,
        "data structures": 3.5,
        "cấu trúc dữ liệu": 3.5,
        "binary search": 3.0,
        "dijkstra": 3.5,
        "breadth-first search": 3.5,
        "depth-first search": 3.5,
        "graph traversal": 3.0,
        "greedy algorithm": 3.5,
        "divide and conquer": 3.5,
        "chia để trị": 3.5,
        "quicksort": 3.5,
        "mergesort": 3.5,
        "big-o": 3.0,
        "time complexity": 3.0,
        "độ phức tạp": 3.0,
        "knapsack": 3.5,
        "segment tree": 3.5,
    },
    "calculus": {
        "calculus": 4.0,
        "giải tích": 4.0,
        "derivative": 3.0,
        "đạo hàm": 3.5,
        "integral": 3.0,
        "tích phân": 3.5,
        "partial derivative": 3.5,
        "vi phân": 3.5,
        "taylor series": 3.5,
        "chuỗi taylor": 3.5,
        "multivariable calculus": 4.0,
        "differential equation": 3.5,
        "phương trình vi phân": 4.0,
        "jacobian": 3.0,
        "hessian": 3.0,
        "laplace transform": 3.5,
    },
    "statistics": {
        "statistics": 3.5,
        "xác suất thống kê": 4.5,
        "xác suất": 3.5,
        "thống kê": 3.0,
        "probability": 3.0,
        "bayes theorem": 3.5,
        "định lý bayes": 3.5,
        "hypothesis testing": 3.5,
        "kiểm định giả thuyết": 4.0,
        "p-value": 3.5,
        "confidence interval": 3.5,
        "khoảng tin cậy": 3.5,
        "normal distribution": 3.5,
        "phân phối chuẩn": 3.5,
        "variance": 2.5,
        "phương sai": 3.0,
        "standard deviation": 3.0,
        "anova": 3.5,
        "chi-square": 3.5,
        "maximum likelihood": 3.5,
    },
    "sql": {
        "sql": 4.0,
        "select from where": 4.0,
        "inner join": 3.5,
        "left join": 3.5,
        "group by": 3.0,
        "order by": 2.5,
        "postgresql": 4.0,
        "postgres": 3.5,
        "mysql": 3.5,
        "sqlite": 3.5,
        "relational database": 3.5,
        "cơ sở dữ liệu": 3.5,
        "primary key": 3.0,
        "foreign key": 3.0,
        "truy vấn sql": 4.0,
        "window function": 3.0,
        "subquery": 3.0,
    },
    "cloud-devops": {
        "devops": 3.5,
        "kubernetes": 4.0,
        "k8s": 3.5,
        "docker": 3.5,
        "dockerfile": 4.0,
        "terraform": 4.0,
        "ci/cd": 3.5,
        "github actions": 3.5,
        "aws": 3.0,
        "gcp": 3.0,
        "azure": 3.0,
        "helm": 3.0,
        "prometheus": 3.5,
        "grafana": 3.5,
        "ansible": 3.5,
        "microservices": 3.0,
    },
    "general": {},
}

# Layer-1 Static System Prompt: immutable, ZERO timestamps or UUIDs for KV-cache prefix reuse.
TOPIC_REFINEMENT_SYSTEM_PROMPT = (
    "You are ScholarDesk's offline content-aware topic classifier and filename normalizer. "
    "Analyze the provided file metadata and read-only content snippet, then output a single strict JSON object "
    "with keys: confidence, proposed_filename, reason, topic_slug. "
    "topic_slug must be a concise lowercase kebab-case ASCII slug (e.g., python, machine-learning, quantum-computing). "
    "proposed_filename must be a clean lowercase kebab-case filename preserving the original file extension, "
    "with no directory separators, no path traversal, and no Windows reserved device names."
)

_FIXED_REFINEMENT_SCHEMA_SEGMENT = json.dumps(
    {
        "additionalProperties": False,
        "properties": {
            "confidence": "number in [0.0, 1.0]",
            "proposed_filename": "clean kebab-case filename preserving original extension",
            "reason": "concise explanation (5..500 chars)",
            "topic_slug": "lowercase kebab-case ASCII slug (1..64 chars)",
        },
        "required": ["confidence", "proposed_filename", "reason", "topic_slug"],
        "title": "TopicLLMRefinement",
    },
    sort_keys=True,
)

TOPIC_REFINEMENT_GBNF = "\n".join(
    [
        (
            r'root ::= "{" ws "\"confidence\"" ws ":" ws probability "," ws '
            r'"\"proposed_filename\"" ws ":" ws json-string "," ws '
            r'"\"reason\"" ws ":" ws json-string "," ws '
            r'"\"topic_slug\"" ws ":" ws json-string ws "}"'
        ),
        r'probability ::= ("0" ("." [0-9] [0-9]? [0-9]? [0-9]?)?) | ("1" (".0" "0"*)?)',
        r'hex ::= [0-9a-fA-F]',
        r'json-string ::= "\"" ( [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex) )* "\""',
        r'ws ::= [ \t\n\r]*',
    ]
)


def _fold_diacritics(text: str) -> str:
    """Normalize Unicode and fold Vietnamese/Latin diacritics to ASCII lowercase."""
    replaced = text.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFKD", replaced)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return stripped.lower()


def _normalize_topic_slug(raw_slug: str) -> str:
    """Normalize a topic name into a strict lowercase kebab-case ASCII slug (1..64 chars)."""
    if not isinstance(raw_slug, str) or not raw_slug.strip():
        raise ValueError("Topic slug must be a non-empty string.")
    if any(bad in raw_slug for bad in ("/", "\\", "..", "\x00", ":")):
        raise ValueError(f"Unsafe characters in topic slug: '{raw_slug}'.")
    folded = _fold_diacritics(raw_slug)
    slug = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")[:64].strip("-")
    if not slug or slug in WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Invalid or reserved topic slug: '{raw_slug}'.")
    return slug


def _normalize_taxonomy(
    taxonomy: TopicTaxonomyInput | None,
) -> dict[str, dict[str, float]]:
    """Normalize default or custom taxonomy into folded keyword -> positive weight maps."""
    source: TopicTaxonomyInput = DEFAULT_TOPIC_TAXONOMY if taxonomy is None else taxonomy
    normalized: dict[str, dict[str, float]] = {}
    for raw_slug, entries in source.items():
        slug = _normalize_topic_slug(raw_slug)
        weighted: dict[str, float] = {}
        if isinstance(entries, Mapping):
            for kw, weight in entries.items():
                folded_kw = _fold_diacritics(str(kw)).strip()
                if folded_kw and float(weight) > 0.0:
                    weighted[folded_kw] = float(weight)
        else:
            for kw in entries:
                folded_kw = _fold_diacritics(str(kw)).strip()
                if folded_kw:
                    weighted[folded_kw] = 2.0
        normalized[slug] = weighted
    return normalized


def _compile_keyword_pattern(folded_keyword: str) -> re.Pattern[str]:
    """Compile a boundary-aware regex that handles both word and symbol keywords (e.g., c++, std::)."""
    escaped = re.escape(folded_keyword)
    prefix = r"(?<![a-z0-9])"
    suffix = r"(?![a-z0-9])" if folded_keyword[-1].isalnum() else r"(?=$|\s|[,.;:!?()\[\]{}/\"'<>_])"
    return re.compile(f"{prefix}{escaped}{suffix}")


def _is_windows_reserved_stem(stem: str) -> bool:
    """Return True if a filename stem (before any dot/whitespace noise) is a Windows reserved device name."""
    base = stem.strip().rstrip(".").lower()
    if not base:
        return False
    first_dot = base.split(".", 1)[0].strip()
    return base in WINDOWS_RESERVED_NAMES or first_dot in WINDOWS_RESERVED_NAMES


def propose_clean_filename(
    filename: str,
    *,
    max_length: int = DEFAULT_MAX_FILENAME_LENGTH,
    fallback_stem: str = "document",
) -> str:
    """Normalize a noisy filename into a safe kebab-case ASCII filename preserving original extension."""
    if max_length < 8:
        raise ValueError(f"max_length must be >= 8; got {max_length}.")
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename must be a non-empty string.")
    if "\x00" in filename or "/" in filename or "\\" in filename or ".." in filename or ":" in filename:
        raise ValueError(f"Path traversal or forbidden characters in filename: '{filename}'.")

    cleaned_input = filename.strip()
    if cleaned_input in (".", "..") or cleaned_input.startswith("."):
        raise ValueError(f"Hidden or dot-only filename is not allowed: '{filename}'.")

    path_obj = PurePosixPath(cleaned_input)
    ext = path_obj.suffix.lower()
    raw_stem = path_obj.stem.strip()

    if ext and not _SAFE_EXTENSION_RE.match(ext):
        raise ValueError(f"Unsafe or unsupported file extension: '{ext}'.")
    if not raw_stem:
        raise ValueError(f"Filename must have a non-empty stem: '{filename}'.")
    if _is_windows_reserved_stem(raw_stem):
        raise ValueError(f"Windows reserved device name is forbidden: '{filename}'.")

    # Strip noisy suffixes, parenthesized counters, and long ISBN/hash tokens.
    folded = _fold_diacritics(raw_stem)
    folded = _CPP_LANG_TOKEN_RE.sub("cpp", folded)
    folded = _CSHARP_LANG_TOKEN_RE.sub("csharp", folded)
    folded = _PAREN_NOISE_RE.sub(" ", folded)
    folded = _LONG_NUMERIC_ID_RE.sub(" ", folded)
    folded = _LONG_HEX_HASH_RE.sub(" ", folded)
    # Remove noisy copy/compress tokens iteratively (e.g. "_compress-Copy").
    previous = None
    while previous != folded:
        previous = folded
        folded = _NOISE_TOKEN_RE.sub(" ", folded)

    normalized_stem = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")

    if normalized_stem and _is_windows_reserved_stem(normalized_stem):
        raise ValueError(f"Normalized stem resolves to Windows reserved device name: '{filename}'.")

    if not normalized_stem:
        safe_fallback = re.sub(r"[^a-z0-9]+", "-", _fold_diacritics(fallback_stem)).strip("-")
        if not safe_fallback or _is_windows_reserved_stem(safe_fallback):
            raise ValueError(f"Invalid fallback_stem: '{fallback_stem}'.")
        normalized_stem = safe_fallback

    max_stem_len = max_length - len(ext)
    if max_stem_len < 1:
        raise ValueError(f"max_length ({max_length}) too short for extension '{ext}'.")

    if len(normalized_stem) > max_stem_len:
        normalized_stem = normalized_stem[:max_stem_len].rstrip("-")
        if not normalized_stem:
            normalized_stem = "doc"[:max_stem_len]

    if _is_windows_reserved_stem(normalized_stem):
        raise ValueError(f"Truncated stem resolves to Windows reserved device name: '{filename}'.")

    return f"{normalized_stem}{ext}"


def extract_content_snippet(
    vault: VaultJail | Path | str,
    rel_path: str,
    *,
    max_pages: int = DEFAULT_MAX_SNIPPET_PAGES,
    max_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    parse_warnings: list[str] | None = None,
) -> str:
    """Extract a bounded read-only text snippet from a Vault-jailed file using ingestion.py extractors."""
    if max_pages < 1:
        raise ValueError(f"max_pages must be >= 1; got {max_pages}.")
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1; got {max_chars}.")

    jail = vault if isinstance(vault, VaultJail) else VaultJail(vault)
    resolved = jail.resolve_path(rel_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Vault file not found: {rel_path}")

    suffix = resolved.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return ""

    try:
        pages = extract_pages(resolved)
    except UNREADABLE_DOCUMENT_ERRORS as exc:
        reason = format_unreadable_file_reason(exc)
        logger.warning("Read-only snippet extraction skipped for '%s': %s", resolved.name, reason)
        if parse_warnings is not None:
            parse_warnings.append(reason)
        return ""

    selected_texts = [text.strip() for _, text in pages[:max_pages] if text and text.strip()]
    joined = "\n\n".join(selected_texts).strip()
    return joined[:max_chars]


def _score_taxonomy(
    *,
    content_snippet: str,
    filename_stem: str,
    taxonomy: Mapping[str, Mapping[str, float]],
) -> tuple[str, float, list[str]]:
    """Score folded content + filename against weighted taxonomy keywords."""
    folded_content = _fold_diacritics(content_snippet)
    folded_filename = _fold_diacritics(filename_stem)
    folded_filename_spaced = _FILENAME_SEPARATOR_RE.sub(" ", folded_filename)

    scores: dict[str, float] = {}
    matched_terms: dict[str, list[str]] = {}

    has_sql_structure = bool(_SQL_QUERY_STRUCTURE_RE.search(folded_content))

    for slug, keywords in taxonomy.items():
        if not keywords:
            continue
        total_score = 0.0
        hits: list[str] = []

        if slug == "sql" and has_sql_structure:
            total_score += 4.5
            hits.append("select..from..where")

        for kw, weight in keywords.items():
            pattern = _compile_keyword_pattern(kw)
            content_count = len(pattern.findall(folded_content))
            filename_hit = bool(pattern.search(folded_filename) or pattern.search(folded_filename_spaced))

            if content_count > 0:
                # Diminishing returns for repeated occurrences of the same keyword.
                total_score += weight * (1.0 + 0.25 * min(content_count - 1, 4))
                hits.append(kw)
            if filename_hit:
                total_score += weight * FILENAME_KEYWORD_WEIGHT_MULTIPLIER
                if kw not in hits:
                    hits.append(kw)

        if total_score > 0.0:
            scores[slug] = total_score
            matched_terms[slug] = hits

    if not scores:
        return DEFAULT_FALLBACK_TOPIC, 0.25, []

    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    best_slug, best_score = ranked[0]
    runner_up_score = ranked[1][1] if len(ranked) > 1 else 0.0

    if best_score < 2.0:
        return DEFAULT_FALLBACK_TOPIC, 0.30, matched_terms.get(best_slug, [])

    strength = best_score / (best_score + 3.5)
    margin = (best_score - runner_up_score) / best_score if best_score > 0.0 else 0.0
    confidence = min(0.98, max(0.35, round(0.45 + 0.40 * strength + 0.13 * margin, 4)))
    return best_slug, confidence, matched_terms[best_slug][:6]


def _build_refinement_user_prompt(
    *,
    proposal: TopicProposal,
    content_snippet: str,
    allowed_topics: Sequence[str] | None,
) -> str:
    """Assemble Segments 2-5 in KV-cache-safe append-only order with sorted JSON keys."""
    metadata: dict[str, object] = {
        "current_confidence": proposal.confidence,
        "current_filename": proposal.proposed_filename,
        "current_topic_slug": proposal.topic_slug,
        "original_extension": PurePosixPath(proposal.source_rel_path).suffix.lower(),
        "source_rel_path": proposal.source_rel_path,
    }
    if allowed_topics:
        metadata["suggested_topics"] = sorted({str(t) for t in allowed_topics})

    sections = [
        f"[SCHEMA]\n{_FIXED_REFINEMENT_SCHEMA_SEGMENT}",
        f"[FILE_METADATA]\n{json.dumps(metadata, sort_keys=True)}",
        f"[CONTENT_SNIPPET]\n{content_snippet[:DEFAULT_MAX_SNIPPET_CHARS]}",
        "[GOAL]\nReturn a single valid TopicLLMRefinement JSON object.",
    ]
    return "\n\n".join(sections)


def _build_fallback_proposal(proposal: TopicProposal, *, detail: str) -> TopicProposal:
    """Fail closed gracefully back to the deterministic proposal."""
    reason = f"{proposal.reason} (LLM fallback: {detail})"
    if len(reason) > 500:
        reason = reason[:497] + "..."
    return proposal.model_copy(
        update={
            "reason": reason,
            "source_stage": "fallback",
        }
    )


def refine_with_local_llm(
    proposal: TopicProposal,
    *,
    content_snippet: str,
    llm_url: str,
    allowed_topics: Sequence[str] | None = None,
    min_confidence: float = DEFAULT_LLM_CONFIDENCE_THRESHOLD,
    force: bool = False,
    timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
    client: LlamaServerClient | None = None,
) -> TopicProposal:
    """Optionally refine a low-confidence TopicProposal via loopback-only local llama-server.

    Ring-1 Containment:
    - Always validates llm_url via validate_loopback_url before any short-circuit or I/O.
    - Fails closed gracefully back to the deterministic proposal if llama-server is offline
      or returns malformed/unsafe JSON.
    """
    validated_url = validate_loopback_url(llm_url)
    if client is not None:
        validate_loopback_url(client.base_url)

    if not force and proposal.confidence >= min_confidence:
        return proposal

    active_client = client or LlamaServerClient(
        base_url=validated_url,
        timeout_seconds=timeout_seconds,
    )
    user_prompt = _build_refinement_user_prompt(
        proposal=proposal,
        content_snippet=content_snippet,
        allowed_topics=allowed_topics,
    )

    try:
        raw_output = active_client.complete_json(
            system_prompt=TOPIC_REFINEMENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            grammar=TOPIC_REFINEMENT_GBNF,
        )
        parsed = json.loads(raw_output)
        refinement = TopicLLMRefinement.model_validate(parsed)

        clean_slug = _normalize_topic_slug(refinement.topic_slug)
        clean_filename = propose_clean_filename(refinement.proposed_filename)

        orig_ext = PurePosixPath(proposal.source_rel_path).suffix.lower()
        new_ext = PurePosixPath(clean_filename).suffix.lower()
        if orig_ext != new_ext:
            raise ValueError(f"LLM altered file extension from '{orig_ext}' to '{new_ext}'.")

        target_rel_path = f"{clean_slug}/{clean_filename}"
        return TopicProposal(
            confidence=refinement.confidence,
            proposed_filename=clean_filename,
            reason=refinement.reason,
            source_rel_path=proposal.source_rel_path,
            source_stage="local_llm",
            target_rel_path=target_rel_path,
            topic_slug=clean_slug,
        )
    except (LlamaRuntimeError, json.JSONDecodeError, ValidationError, ValueError) as exc:
        return _build_fallback_proposal(proposal, detail=str(exc))


def classify_file_topic(
    vault: VaultJail | Path | str,
    rel_path: str,
    *,
    taxonomy: TopicTaxonomyInput | None = None,
    max_pages: int = DEFAULT_MAX_SNIPPET_PAGES,
    max_chars: int = DEFAULT_MAX_SNIPPET_CHARS,
    max_filename_length: int = DEFAULT_MAX_FILENAME_LENGTH,
    llm_url: str | None = None,
    llm_confidence_threshold: float = DEFAULT_LLM_CONFIDENCE_THRESHOLD,
    force_llm: bool = False,
    llm_timeout_seconds: float = DEFAULT_LLM_TIMEOUT_SECONDS,
    parse_warnings: list[str] | None = None,
) -> TopicProposal:
    """Classify a Vault-jailed file by actual content + filename without mutating the Vault."""
    if llm_url is not None:
        validate_loopback_url(llm_url)

    jail = vault if isinstance(vault, VaultJail) else VaultJail(vault)
    resolved = jail.resolve_path(rel_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Vault file not found: {rel_path}")

    source_rel_path = jail.to_rel_path(resolved)
    snippet = extract_content_snippet(
        jail,
        source_rel_path,
        max_pages=max_pages,
        max_chars=max_chars,
        parse_warnings=parse_warnings,
    )
    normalized_taxonomy = _normalize_taxonomy(taxonomy)
    topic_slug, confidence, matched = _score_taxonomy(
        content_snippet=snippet,
        filename_stem=resolved.stem,
        taxonomy=normalized_taxonomy,
    )
    proposed_filename = propose_clean_filename(resolved.name, max_length=max_filename_length)
    target_rel_path = f"{topic_slug}/{proposed_filename}"

    # Verify target_rel_path stays strictly inside VaultJail (Ring-1 invariant).
    jail.resolve_path(target_rel_path)

    if matched:
        reason = f"Deterministic content/filename match for '{topic_slug}': {', '.join(matched)}."
    else:
        reason = f"No strong deterministic topic keywords matched; defaulted to '{topic_slug}'."

    proposal = TopicProposal(
        confidence=confidence,
        proposed_filename=proposed_filename,
        reason=reason[:500],
        source_rel_path=source_rel_path,
        source_stage="deterministic",
        target_rel_path=target_rel_path,
        topic_slug=topic_slug,
    )

    if llm_url is not None and (force_llm or proposal.confidence < llm_confidence_threshold):
        return refine_with_local_llm(
            proposal,
            content_snippet=snippet,
            llm_url=llm_url,
            allowed_topics=list(normalized_taxonomy.keys()),
            min_confidence=llm_confidence_threshold,
            force=force_llm,
            timeout_seconds=llm_timeout_seconds,
        )

    return proposal
