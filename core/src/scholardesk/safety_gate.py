"""Layer-3 Fail-Closed MutationGate wrapping the Lean 4 FileSafetyKernel binary.

Binding contracts:
- docs/ARCHITECTURE.md Section 6 (Layer 3 Fail-Closed Gate -> BlockMutation)
- docs/TOOLS_SPEC.md Section 4.1 (FileSafetyKernel stdin/stdout JSON contract)
- plans/milestone-1-core-organizer.md Slice 4
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from pydantic import ValidationError

from scholardesk.schemas import FileSafetyInput, FileSafetyVerdict
from scholardesk.vault import VaultJail, VaultJailViolation

DEFAULT_KERNEL_TIMEOUT_SECONDS = 5.0


KERNEL_BIN_DIR_ENV = "SCHOLARDESK_BIN_DIR"


def resolve_kernel_binary(binary_stem: str) -> Path:
    """Resolve a compiled Lean 4 kernel binary across env, frozen bundle, and dev paths.

    Resolution order:
    1. ``SCHOLARDESK_BIN_DIR`` environment variable (if set and non-empty).
    2. Sibling ``bin/`` directory when running as a frozen PyInstaller bundle
       (``<exe_dir>/bin/<binary>``, falling back to ``<exe_dir.parent>/bin/<binary>``
       for ``backend-bundle/sdesk-server/sdesk-server.exe`` + ``backend-bundle/bin/``).
    3. Repository dev path: ``formal-spec/.lake/build/bin/<binary>``.
    """
    binary_name = f"{binary_stem}.exe" if sys.platform == "win32" else binary_stem

    env_dir = os.environ.get(KERNEL_BIN_DIR_ENV, "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve() / binary_name

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        direct_bin = exe_dir / "bin" / binary_name
        if direct_bin.is_file():
            return direct_bin
        sibling_bundle_bin = exe_dir.parent / "bin" / binary_name
        if sibling_bundle_bin.is_file():
            return sibling_bundle_bin
        return direct_bin

    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "formal-spec" / ".lake" / "build" / "bin" / binary_name


def default_kernel_path() -> Path:
    """Return the expected compiled Lean 4 FileSafetyKernel executable path."""
    return resolve_kernel_binary("file_safety_kernel")


class BlockMutation(RuntimeError):
    """Exception raised when Layer-3 MutationGate fails closed and blocks a filesystem mutation."""

    def __init__(self, verdict: FileSafetyVerdict) -> None:
        self.verdict = verdict
        self.reasons = list(verdict.reasons)
        reason_summary = ", ".join(self.reasons) if self.reasons else "KERNEL_BLOCKED"
        super().__init__(f"Mutation blocked by Fail-Closed Gate: {reason_summary}")


def _block(reason: str) -> FileSafetyVerdict:
    return FileSafetyVerdict(verdict="BLOCK", reasons=[reason])


class MutationGate:
    """Fail-closed subprocess wrapper around the compiled Pure Lean 4 FileSafetyKernel."""

    def __init__(
        self,
        kernel_path: Path | str | None = None,
        timeout_seconds: float = DEFAULT_KERNEL_TIMEOUT_SECONDS,
    ) -> None:
        self.kernel_path: Path = Path(kernel_path) if kernel_path is not None else default_kernel_path()
        self.timeout_seconds: float = timeout_seconds

    def evaluate(self, safety_input: FileSafetyInput | dict[str, object]) -> FileSafetyVerdict:
        """Invoke FileSafetyKernel and fail closed on any error, timeout, or invalid output."""
        if isinstance(safety_input, FileSafetyInput):
            validated = safety_input
        else:
            try:
                validated = FileSafetyInput.model_validate(safety_input)
            except ValidationError:
                return _block("INVALID_SAFETY_INPUT")

        if not self.kernel_path.is_file():
            return _block("KERNEL_BINARY_NOT_FOUND")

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
                **run_kwargs,  # type: ignore[arg-type]
            )
        except subprocess.TimeoutExpired:
            return _block("KERNEL_TIMEOUT")
        except OSError:
            return _block("KERNEL_EXECUTION_ERROR")

        if proc.returncode != 0:
            return _block("KERNEL_NONZERO_EXIT")

        stdout_text = proc.stdout.strip()
        if not stdout_text:
            return _block("KERNEL_INVALID_OUTPUT")

        try:
            parsed = json.loads(stdout_text)
            verdict = FileSafetyVerdict.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError, ValueError):
            return _block("KERNEL_INVALID_OUTPUT")

        if verdict.verdict != "ALLOW":
            reasons = verdict.reasons if verdict.reasons else ["KERNEL_BLOCKED"]
            return FileSafetyVerdict(verdict="BLOCK", reasons=reasons)

        return verdict

    def require_allow(self, safety_input: FileSafetyInput | dict[str, object]) -> FileSafetyVerdict:
        """Evaluate safety_input and raise BlockMutation unless verdict is strictly ALLOW."""
        verdict = self.evaluate(safety_input)
        if verdict.verdict != "ALLOW":
            raise BlockMutation(verdict)
        return verdict

    def evaluate_move(
        self,
        *,
        vault: VaultJail,
        src_rel_path: str,
        dst_rel_path: str,
        op_type: str,
        rollback_logged: bool,
        human_approved: bool,
    ) -> FileSafetyVerdict:
        """Check Vault containment & collisions, then delegate final verdict to FileSafetyKernel."""
        try:
            src_resolved = vault.resolve_path(src_rel_path)
            src_inside_vault = True
            src_exists = src_resolved.is_file()
        except VaultJailViolation:
            src_inside_vault = False
            src_exists = False

        try:
            dst_resolved = vault.resolve_path(dst_rel_path)
            dst_inside_vault = True
            dst_exists = dst_resolved.exists() or dst_resolved.is_symlink()
        except VaultJailViolation:
            dst_inside_vault = False
            dst_exists = False

        try:
            safety_input = FileSafetyInput.model_validate(
                {
                    "dst_exists": dst_exists,
                    "dst_inside_vault": dst_inside_vault,
                    "human_approved": human_approved,
                    "op_type": op_type,
                    "rollback_logged": rollback_logged,
                    "src_exists": src_exists,
                    "src_inside_vault": src_inside_vault,
                }
            )
        except ValidationError:
            return _block("UNSUPPORTED_OP_TYPE")

        return self.evaluate(safety_input)
