"""Layer-1 Static KV-Cache-Safe System Prompt and GBNF Grammar for Grounded Q&A.

Binding contracts:
- docs/ARCHITECTURE.md Section 4 (KV-Cache Static Prefix; append-only prompt segments)
- docs/SCHEMAS.md Section 4.2 (GroundedAnswer JSON Schema & inline citation rule)
- .agents/rules/python-core.md Section 5 (zero dynamic timestamps in *system_prompt*)
- plans/milestone-2-local-rag.md Slice 12
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from scholardesk.rag_schemas import RetrievalHit

# Layer-1 Static System Prompt: 100% immutable across all queries and turns.
# Contains ZERO dynamic timestamps, dates, UUIDs, or per-query variables so
# local llama-server KV-cache prefix reuse remains intact.
QA_SYSTEM_PROMPT: str = (
    "You are ScholarDesk's offline grounded academic study assistant. "
    "Answer the user's question strictly using ONLY the provided retrieved document chunks "
    "for the requested academic subject. "
    "Return a single strict JSON GroundedAnswer object matching the provided schema and grammar. "
    "CRITICAL CITATION RULE: Every retrieved chunk includes an exact pre-formatted `citation_tag` "
    "such as [filename - Page X]. You MUST copy that exact `citation_tag` verbatim into EVERY "
    "paragraph of answer_markdown (including the very first paragraph). Never omit the extension "
    "or translate 'Page' into another word. "
    "Every object in the citations array MUST copy the exact chunk_id, filename, rel_path, "
    "page_number (equal to page_start), page_start, page_end, and a verbatim quote_span "
    "(1..300 characters) from the retrieved chunks provided in this turn. "
    "NEVER invent, extrapolate, or alter chunk_id, rel_path, filename, or page numbers. "
    "If the retrieved chunks do not contain sufficient evidence to answer the question accurately, "
    "fail closed by setting status to 'REFUSED', citations to [], confidence to 0.0, "
    "refusal_reason to 'insufficient_evidence', and explaining the refusal clearly in answer_markdown."
)

# Segment 2: Fixed, canonically sorted schema reference (immutable prefix segment).
FIXED_QA_SCHEMA_SEGMENT: str = json.dumps(
    {
        "additionalProperties": False,
        "properties": {
            "answer_markdown": "string with inline [filename - Page X] citations on every claim",
            "citations": [
                {
                    "chunk_id": "exact chunk_id from retrieved chunks",
                    "filename": "exact filename from retrieved chunks",
                    "page_end": "integer >= page_start matching retrieved chunk",
                    "page_number": "integer == page_start matching retrieved chunk",
                    "page_start": "integer >= 1 matching retrieved chunk",
                    "quote_span": "verbatim excerpt (1..300 chars) from chunk text",
                    "rel_path": "exact POSIX vault-relative path from retrieved chunks",
                }
            ],
            "confidence": "number in [0.0, 1.0]",
            "refusal_reason": "null when status=='GROUNDED', non-empty string when status=='REFUSED'",
            "status": ["GROUNDED", "REFUSED"],
            "subject": "exact requested subject code (1..64 chars)",
        },
        "required": [
            "answer_markdown",
            "citations",
            "confidence",
            "refusal_reason",
            "status",
            "subject",
        ],
        "title": "GroundedAnswer",
    },
    sort_keys=True,
)

# Strict llama.cpp GBNF grammar constraining JSON output to match GroundedAnswer
# (core/src/scholardesk/rag_schemas.py and docs/SCHEMAS.md Section 4.2).
# Each non-empty line MUST be a complete single-line `name ::= body` rule for llama.cpp GBNF.
GROUNDED_ANSWER_GBNF: str = "\n".join(
    [
        (
            r'root ::= "{" ws "\"answer_markdown\"" ws ":" ws json-string "," ws '
            r'"\"citations\"" ws ":" ws citation-list "," ws '
            r'"\"confidence\"" ws ":" ws probability "," ws '
            r'"\"refusal_reason\"" ws ":" ws nullable-string "," ws '
            r'"\"status\"" ws ":" ws grounding-status "," ws '
            r'"\"subject\"" ws ":" ws json-string ws "}"'
        ),
        r'citation-list ::= "[" ws "]" | "[" ws citation ( "," ws citation )* ws "]"',
        (
            r'citation ::= "{" ws "\"chunk_id\"" ws ":" ws json-string "," ws '
            r'"\"filename\"" ws ":" ws json-string "," ws '
            r'"\"page_end\"" ws ":" ws pos-int "," ws '
            r'"\"page_number\"" ws ":" ws pos-int "," ws '
            r'"\"page_start\"" ws ":" ws pos-int "," ws '
            r'"\"quote_span\"" ws ":" ws json-string "," ws '
            r'"\"rel_path\"" ws ":" ws json-string ws "}"'
        ),
        r'grounding-status ::= "\"GROUNDED\"" | "\"REFUSED\""',
        r'nullable-string ::= "null" | json-string',
        r'probability ::= ("0" ("." [0-9] [0-9]? [0-9]? [0-9]?)?) | ("1" (".0" "0"*)?)',
        r'pos-int ::= [1-9] [0-9]*',
        r'hex ::= [0-9a-fA-F]',
        r'json-string ::= "\"" ( [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" hex hex hex hex) )* "\""',
        r'ws ::= [ \t\n\r]*',
    ]
)


def build_qa_user_prompt(
    *,
    subject: str,
    question: str,
    hits: Sequence[RetrievalHit],
    history: Sequence[tuple[str, str]] | None = None,
    retry_diagnostics: Sequence[str] = (),
) -> str:
    """Assemble Segments 2-5 in strict KV-cache-safe append-only order.

    Order:
    - Segment 2: [SCHEMA] (fixed canonically sorted schema)
    - Segment 3: [HISTORY] (optional append-only prior turns)
    - Segment 4: [RETRIEVED_CHUNKS] (+ optional [VALIDATION_DIAGNOSTICS] on retry)
    - Segment 5: [GOAL] (current subject + question at the tail)
    """
    sections: list[str] = [f"[SCHEMA]\n{FIXED_QA_SCHEMA_SEGMENT}"]

    if history:
        history_lines = [f"{role}: {content}" for role, content in history]
        sections.append("[HISTORY]\n" + "\n".join(history_lines))

    chunk_payloads = [
        {
            "chunk_id": hit.chunk_id,
            "citation_tag": f"[{hit.filename} - Page {hit.page_start}]",
            "filename": hit.filename,
            "page_end": hit.page_end,
            "page_number": hit.page_number,
            "page_start": hit.page_start,
            "rel_path": hit.rel_path,
            "rrf_score": round(hit.rrf_score, 6),
            "subject": hit.subject,
            "text": hit.text,
        }
        for hit in hits
    ]
    sections.append(
        "[RETRIEVED_CHUNKS]\n" + json.dumps(chunk_payloads, sort_keys=True, ensure_ascii=False)
    )

    if retry_diagnostics:
        diag_lines = "\n".join(
            f"- Cycle {idx}: {err}" for idx, err in enumerate(retry_diagnostics, start=1)
        )
        sections.append(f"[VALIDATION_DIAGNOSTICS]\n{diag_lines}")

    sections.append(
        f"[GOAL]\nSubject: {subject}\nQuestion: {question}\n"
        "Return a single valid GroundedAnswer JSON object grounded strictly in [RETRIEVED_CHUNKS]."
    )
    return "\n\n".join(sections)
