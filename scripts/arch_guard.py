"""ScholarDesk Ring-3 Static Architecture Guard.

Zero-dependency Python 3.11+ static audit enforcing ScholarDesk's non-negotiable
offline, safety, Lean 4 purity, and KV-cache prefix laws.

Exits with code 0 when clean, or code 1 printing file + line on any violation.
"""

from __future__ import annotations

import ast
import re
import sys
import tokenize
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_CLOUD_ROOTS = frozenset({"openai", "anthropic", "litellm"})
FORBIDDEN_HTTP_CLIENT_ROOTS = frozenset({"httpx", "requests"})
LOOPBACK_URLLIB_ALLOWLIST = frozenset(
    {
        "core/src/scholardesk/llm_runtime.py",
        "core/src/scholardesk/local_api.py",
        "core/src/scholardesk/retrieval.py",
    }
)
ISOLATED_WEB_FETCH_REL_PATH = "core/src/scholardesk/web_fetch.py"
FORBIDDEN_WEB_FETCH_METHODS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HTTP POST", re.compile(r"""method\s*=\s*["']POST["']""", re.IGNORECASE)),
    ("HTTP PUT", re.compile(r"""method\s*=\s*["']PUT["']""", re.IGNORECASE)),
    ("HTTP PATCH", re.compile(r"""method\s*=\s*["']PATCH["']""", re.IGNORECASE)),
    ("HTTP DELETE", re.compile(r"""method\s*=\s*["']DELETE["']""", re.IGNORECASE)),
    ("urllib Request data=", re.compile(r"""urllib\.request\.Request\s*\([^)]*\bdata\s*=""", re.DOTALL)),
)
DESTRUCTIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("os.remove", re.compile(r"\bos\.remove\s*\(")),
    ("os.unlink", re.compile(r"\bos\.unlink\s*\(")),
    ("shutil.rmtree", re.compile(r"\bshutil\.rmtree\s*\(")),
    (".unlink(", re.compile(r"\.unlink\s*\(")),
)
DYNAMIC_TIMESTAMP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("datetime.now", re.compile(r"\bdatetime\.now\b")),
    ("time.time", re.compile(r"\btime\.time\b")),
    ("date.today", re.compile(r"\bdate\.today\b")),
)
LEAN_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("axiom", re.compile(r"\baxiom\b")),
)


@dataclass(frozen=True)
class Violation:
    path: Path
    line: int
    rule: str
    detail: str

    def format(self) -> str:
        try:
            rel = self.path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel = self.path.as_posix()
        return f"[VIOLATION] {rel}:{self.line}: [{self.rule}] {self.detail}"


def _iter_files(base: Path, pattern: str) -> list[Path]:
    if not base.exists():
        return []
    return sorted(p for p in base.rglob(pattern) if p.is_file())


def _strip_python_comments(source: str) -> dict[int, str]:
    """Return mapping of 1-based line number -> code text without '#' comments."""
    lines_tokens: dict[int, list[str]] = {}
    try:
        tokens = tokenize.generate_tokens(StringIO(source).readline)
        for tok in tokens:
            if tok.type in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.ENDMARKER):
                continue
            line_no = tok.start[0]
            lines_tokens.setdefault(line_no, []).append(tok.string)
    except tokenize.TokenError:
        return {
            idx: line.split("#", 1)[0]
            for idx, line in enumerate(source.splitlines(), start=1)
        }
    return {line_no: " ".join(parts) for line_no, parts in lines_tokens.items()}


def _check_cloud_imports(py_file: Path, source: str) -> list[Violation]:
    violations: list[Violation] = []
    try:
        tree = ast.parse(source, filename=str(py_file))
    except SyntaxError as exc:
        violations.append(
            Violation(
                path=py_file,
                line=exc.lineno or 1,
                rule="PYTHON_SYNTAX",
                detail=f"Unable to parse Python file: {exc.msg}",
            )
        )
        return violations

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                root = name.split(".", 1)[0]
                if root in FORBIDDEN_CLOUD_ROOTS or name == "google.genai" or name.startswith("google.genai."):
                    violations.append(
                        Violation(
                            path=py_file,
                            line=node.lineno,
                            rule="NO_CLOUD_LLM",
                            detail=f"Forbidden cloud LLM import: '{name}'",
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".", 1)[0]
            if root in FORBIDDEN_CLOUD_ROOTS or module == "google.genai" or module.startswith("google.genai."):
                violations.append(
                    Violation(
                        path=py_file,
                        line=node.lineno,
                        rule="NO_CLOUD_LLM",
                        detail=f"Forbidden cloud LLM import from '{module}'",
                    )
                )
            elif module == "google":
                for alias in node.names:
                    if alias.name == "genai":
                        violations.append(
                            Violation(
                                path=py_file,
                                line=node.lineno,
                                rule="NO_CLOUD_LLM",
                                detail="Forbidden cloud LLM import: 'from google import genai'",
                            )
                        )
    return violations


def _check_destructive_deletes(py_file: Path, source: str) -> list[Violation]:
    violations: list[Violation] = []
    code_lines = _strip_python_comments(source)

    for line_no, raw_line in enumerate(source.splitlines(), start=1):
        code_only = code_lines.get(line_no, "")
        if not code_only:
            continue
        # Check raw line without trailing comment for exact substring match
        stripped = raw_line.split("#", 1)[0]
        for label, pattern in DESTRUCTIVE_PATTERNS:
            if pattern.search(stripped):
                violations.append(
                    Violation(
                        path=py_file,
                        line=line_no,
                        rule="NO_HARD_DELETE",
                        detail=f"Forbidden destructive deletion call '{label}'",
                    )
                )

    # Also catch aliased imports: `from os import remove, unlink` / `from shutil import rmtree`
    try:
        tree = ast.parse(source, filename=str(py_file))
    except SyntaxError:
        return violations

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.module == "os":
                for alias in node.names:
                    if alias.name in ("remove", "unlink"):
                        violations.append(
                            Violation(
                                path=py_file,
                                line=node.lineno,
                                rule="NO_HARD_DELETE",
                                detail=f"Forbidden destructive import: 'from os import {alias.name}'",
                            )
                        )
            elif node.module == "shutil":
                for alias in node.names:
                    if alias.name == "rmtree":
                        violations.append(
                            Violation(
                                path=py_file,
                                line=node.lineno,
                                rule="NO_HARD_DELETE",
                                detail="Forbidden destructive import: 'from shutil import rmtree'",
                            )
                        )
    return violations


def _check_outbound_http_isolation(py_file: Path, source: str) -> list[Violation]:
    """Enforce outbound HTTP isolation: only web_fetch.py may contact external allowlisted hosts (GET-only)."""
    violations: list[Violation] = []
    try:
        rel_posix = py_file.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel_posix = py_file.as_posix()

    try:
        tree = ast.parse(source, filename=str(py_file))
    except SyntaxError:
        return violations

    is_web_fetch = rel_posix == ISOLATED_WEB_FETCH_REL_PATH
    is_loopback_allowed = rel_posix in LOOPBACK_URLLIB_ALLOWLIST

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                root = name.split(".", 1)[0]
                if root in FORBIDDEN_HTTP_CLIENT_ROOTS and not is_web_fetch:
                    violations.append(
                        Violation(
                            path=py_file,
                            line=node.lineno,
                            rule="OUTBOUND_HTTP_ISOLATION",
                            detail=f"Forbidden HTTP library '{name}' outside isolated web_fetch.py",
                        )
                    )
                if (name == "urllib.request" or name.startswith("urllib.request.")) and not (
                    is_web_fetch or is_loopback_allowed
                ):
                    violations.append(
                        Violation(
                            path=py_file,
                            line=node.lineno,
                            rule="OUTBOUND_HTTP_ISOLATION",
                            detail="Forbidden 'urllib.request' import outside loopback-validated or web_fetch modules",
                        )
                    )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".", 1)[0]
            if root in FORBIDDEN_HTTP_CLIENT_ROOTS and not is_web_fetch:
                violations.append(
                    Violation(
                        path=py_file,
                        line=node.lineno,
                        rule="OUTBOUND_HTTP_ISOLATION",
                        detail=f"Forbidden HTTP import from '{module}' outside isolated web_fetch.py",
                    )
                )
            if (
                module == "urllib.request"
                or module.startswith("urllib.request.")
                or (module == "urllib" and any(a.name == "request" for a in node.names))
            ) and not (is_web_fetch or is_loopback_allowed):
                violations.append(
                    Violation(
                        path=py_file,
                        line=node.lineno,
                        rule="OUTBOUND_HTTP_ISOLATION",
                        detail=f"Forbidden 'urllib.request' import from '{module}' outside allowed modules",
                    )
                )

    if is_web_fetch:
        code_lines = _strip_python_comments(source)
        code_body = "\n".join(code_lines.get(i, "") for i in range(1, len(source.splitlines()) + 1))
        for label, pattern in FORBIDDEN_WEB_FETCH_METHODS:
            match = pattern.search(code_body)
            if match:
                line_no = code_body[: match.start()].count("\n") + 1
                violations.append(
                    Violation(
                        path=py_file,
                        line=line_no,
                        rule="WEB_FETCH_GET_ONLY",
                        detail=f"Forbidden non-GET outbound call ({label}) in web_fetch.py",
                    )
                )
    return violations


def _audit_python_runtime_dirs() -> list[Violation]:
    violations: list[Violation] = []
    target_dirs = [REPO_ROOT / "core" / "src", REPO_ROOT / "mcp-servers"]
    for directory in target_dirs:
        for py_file in _iter_files(directory, "*.py"):
            source = py_file.read_text(encoding="utf-8")
            violations.extend(_check_cloud_imports(py_file, source))
            violations.extend(_check_destructive_deletes(py_file, source))
            violations.extend(_check_outbound_http_isolation(py_file, source))
    return violations


def _strip_lean_comments(source: str) -> list[tuple[int, str]]:
    """Strip Lean '--' line comments and '/- ... -/' block comments preserving line numbers."""
    result: list[tuple[int, str]] = []
    block_depth = 0
    for line_no, line in enumerate(source.splitlines(), start=1):
        out_chars: list[str] = []
        i = 0
        n = len(line)
        while i < n:
            if block_depth > 0:
                if line[i : i + 2] == "/-":
                    block_depth += 1
                    i += 2
                elif line[i : i + 2] == "-/":
                    block_depth -= 1
                    i += 2
                else:
                    i += 1
            else:
                if line[i : i + 2] == "/-":
                    block_depth += 1
                    i += 2
                elif line[i : i + 2] == "--":
                    break
                else:
                    out_chars.append(line[i])
                    i += 1
        result.append((line_no, "".join(out_chars)))
    return result


def _audit_lean_formal_spec() -> list[Violation]:
    violations: list[Violation] = []
    formal_dir = REPO_ROOT / "formal-spec"
    if not formal_dir.exists():
        return violations

    for lakefile in sorted(formal_dir.glob("lakefile.*")):
        if not lakefile.is_file():
            continue
        for line_no, line in enumerate(lakefile.read_text(encoding="utf-8").splitlines(), start=1):
            if "mathlib" in line.lower():
                violations.append(
                    Violation(
                        path=lakefile,
                        line=line_no,
                        rule="NO_MATHLIB",
                        detail="Forbidden 'mathlib' reference in Lean 4 lakefile",
                    )
                )

    for lean_file in _iter_files(formal_dir, "*.lean"):
        source = lean_file.read_text(encoding="utf-8")
        for line_no, code in _strip_lean_comments(source):
            for label, pattern in LEAN_FORBIDDEN_PATTERNS:
                if pattern.search(code):
                    violations.append(
                        Violation(
                            path=lean_file,
                            line=line_no,
                            rule="NO_LEAN_ESCAPE_HATCH",
                            detail=f"Forbidden '{label}' in formal-spec Lean file",
                        )
                    )
    return violations


def _audit_system_prompt_files() -> list[Violation]:
    violations: list[Violation] = []
    ignored_dirs = {".git", ".venv", "node_modules", "__pycache__", "target"}

    for path in sorted(REPO_ROOT.rglob("*system_prompt*")):
        if not path.is_file():
            continue
        if any(part in ignored_dirs for part in path.parts):
            continue
        try:
            source = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        code_lines = _strip_python_comments(source) if path.suffix == ".py" else None
        for line_no, raw_line in enumerate(source.splitlines(), start=1):
            text = raw_line.split("#", 1)[0] if code_lines is not None else raw_line
            if code_lines is not None and not code_lines.get(line_no, ""):
                continue
            for label, pattern in DYNAMIC_TIMESTAMP_PATTERNS:
                if pattern.search(text):
                    violations.append(
                        Violation(
                            path=path,
                            line=line_no,
                            rule="KV_CACHE_STATIC_PREFIX",
                            detail=f"Dynamic timestamp '{label}' forbidden inside system prompt file",
                        )
                    )
    return violations


def main() -> int:
    violations: list[Violation] = []
    violations.extend(_audit_python_runtime_dirs())
    violations.extend(_audit_lean_formal_spec())
    violations.extend(_audit_system_prompt_files())

    if violations:
        print(f"[FAIL] arch_guard: {len(violations)} violation(s) detected:")
        for v in violations:
            print(f"  {v.format()}")
        return 1

    print("[PASS] arch_guard: 0 architecture violations found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
