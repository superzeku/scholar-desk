"""Local llama-server lifecycle manager, idle unload watchdog, and loopback-only GBNF client.

Binding contracts:
- docs/ARCHITECTURE.md Sections 1.2 (< 4.0 GB VRAM, -fa, -ctk q8_0 -ctv q8_0, 5-min Idle Unload)
- docs/HARNESS_AND_EVALS.md Section 1 (Ring-1 Containment: 100% offline, loopback-only)
- plans/milestone-1-core-organizer.md Slice 9
"""

from __future__ import annotations

import ipaddress
import json
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

from pydantic import Field, field_validator

from scholardesk.schemas import StrictSchema

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_IDLE_TIMEOUT_SECONDS = 300.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS = 20.0
DEFAULT_STREAM_MAX_TOTAL_SECONDS = 300.0
DEFAULT_TERMINATE_WAIT_SECONDS = 5.0


class LoopbackOnlyError(PermissionError):
    """Ring-1 containment error raised when a non-loopback endpoint or host is supplied."""

    code: str = "NON_LOOPBACK_ENDPOINT"

    def __init__(self, message: str = "Only loopback endpoints (127.0.0.1 / localhost / ::1) are permitted.") -> None:
        super().__init__(message)


class LlamaRuntimeError(RuntimeError):
    """Raised when local llama-server is unreachable, times out, or returns a malformed response."""


class ManagedProcess(Protocol):
    """Minimal subprocess protocol for llama-server lifecycle management."""

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def kill(self) -> None: ...


class HTTPResponseLike(Protocol):
    """Minimal HTTP response context-manager protocol for loopback requests."""

    def read(self) -> bytes: ...

    def __enter__(self) -> HTTPResponseLike: ...

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None: ...


PopenFactory = Callable[..., ManagedProcess]
UrlopenCallable = Callable[..., HTTPResponseLike]


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower()
    if not normalized:
        return False
    if normalized == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return ip.is_loopback


def validate_loopback_host(host: str) -> str:
    """Validate that a bind/target host is strictly loopback (127.0.0.1, localhost, or ::1)."""
    if not isinstance(host, str) or not _is_loopback_host(host):
        raise LoopbackOnlyError(f"Rejected non-loopback host '{host}'. ScholarDesk is 100% offline.")
    return host.strip()


def validate_loopback_url(base_url: str) -> str:
    """Validate that an HTTP endpoint targets strictly a loopback interface with no credentials."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise LoopbackOnlyError("Endpoint URL must be a non-empty loopback HTTP URL.")

    parsed = urllib.parse.urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https"):
        raise LoopbackOnlyError(f"Forbidden URL scheme '{parsed.scheme}'; only local HTTP loopback is allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise LoopbackOnlyError("Embedded credentials are forbidden in loopback URLs.")
    if parsed.hostname is None or not _is_loopback_host(parsed.hostname):
        raise LoopbackOnlyError(f"Rejected non-loopback endpoint '{base_url}'. Outbound network calls are forbidden.")

    return base_url.strip().rstrip("/")


def _default_popen(cmd: list[str], **kwargs: Any) -> ManagedProcess:
    return subprocess.Popen(cmd, **kwargs)


def _default_urlopen(req: urllib.request.Request, timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS) -> HTTPResponseLike:
    # Bypass system HTTP proxies so loopback traffic can never leak to external proxies.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(req, timeout=timeout)  # type: ignore[return-value]


class LlamaServerConfig(StrictSchema):
    """Configuration for the local llama-server subprocess (< 4.0 GB VRAM budget)."""

    cache_type_k: str = Field(default="q8_0", min_length=1)
    cache_type_v: str = Field(default="q8_0", min_length=1)
    ctx_size: int = Field(default=4096, ge=512, le=32768)
    executable_path: str = Field(default="llama-server", min_length=1)
    flash_attn: bool = True
    gpu_layers: int = Field(default=99, ge=0)
    host: str = DEFAULT_HOST
    idle_timeout_seconds: float = Field(default=DEFAULT_IDLE_TIMEOUT_SECONDS, gt=0.0)
    model_path: str = ""
    port: int = Field(default=DEFAULT_PORT, ge=1, le=65535)
    request_timeout_seconds: float = Field(default=DEFAULT_REQUEST_TIMEOUT_SECONDS, gt=0.0)

    @field_validator("host")
    @classmethod
    def _validate_host_loopback(cls, value: str) -> str:
        return validate_loopback_host(value)

    @property
    def base_url(self) -> str:
        formatted_host = f"[{self.host}]" if ":" in self.host else self.host
        return validate_loopback_url(f"http://{formatted_host}:{self.port}")

    def build_command(self) -> list[str]:
        """Build the llama-server CLI command honoring < 4.0 GB VRAM flags (-fa, q8_0 KV cache)."""
        cmd = [
            self.executable_path,
            "-m",
            self.model_path,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "-c",
            str(self.ctx_size),
            "-ngl",
            str(self.gpu_layers),
            "-ctk",
            self.cache_type_k,
            "-ctv",
            self.cache_type_v,
        ]
        if self.flash_attn:
            cmd.append("-fa")
        return cmd


class LlamaServerManager:
    """Manages local llama-server subprocess lifecycle with automatic Idle Unload Watchdog."""

    def __init__(
        self,
        config: LlamaServerConfig,
        *,
        popen_factory: PopenFactory = _default_popen,
        terminate_wait_seconds: float = DEFAULT_TERMINATE_WAIT_SECONDS,
    ) -> None:
        validate_loopback_host(config.host)
        self.config = config
        self._popen_factory = popen_factory
        self._terminate_wait_seconds = terminate_wait_seconds
        self._lock = threading.RLock()
        self._process: ManagedProcess | None = None
        self._watchdog_timer: threading.Timer | None = None
        self._last_activity: float = 0.0

    def is_running(self) -> bool:
        """Return True iff the managed llama-server subprocess is currently alive."""
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        """Start llama-server if not already running and arm the idle unload watchdog."""
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                self.touch()
                return
            cmd = self.config.build_command()
            self._process = self._popen_factory(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._last_activity = time.monotonic()
            self._arm_watchdog_locked()

    def touch(self) -> None:
        """Record inference activity and reset the idle unload watchdog timer."""
        with self._lock:
            self._last_activity = time.monotonic()
            if self._process is not None and self._process.poll() is None:
                self._arm_watchdog_locked()

    def unload(self) -> bool:
        """Terminate the managed llama-server subprocess to release GPU VRAM."""
        with self._lock:
            self._cancel_watchdog_locked()
            proc = self._process
            self._process = None

        if proc is None or proc.poll() is not None:
            return False

        try:
            proc.terminate()
            proc.wait(timeout=self._terminate_wait_seconds)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        return True

    def stop(self) -> bool:
        """Alias for unload() to cleanly stop the managed subprocess."""
        return self.unload()

    def _cancel_watchdog_locked(self) -> None:
        if self._watchdog_timer is not None:
            self._watchdog_timer.cancel()
            self._watchdog_timer = None

    def _arm_watchdog_locked(self) -> None:
        self._cancel_watchdog_locked()
        timer = threading.Timer(self.config.idle_timeout_seconds, self._on_idle_timeout)
        timer.daemon = True
        self._watchdog_timer = timer
        timer.start()

    def _on_idle_timeout(self) -> None:
        with self._lock:
            if self._process is None or self._process.poll() is not None:
                self._watchdog_timer = None
                return
            elapsed = time.monotonic() - self._last_activity
            remaining = self.config.idle_timeout_seconds - elapsed
            if remaining > 0.005:
                timer = threading.Timer(remaining, self._on_idle_timeout)
                timer.daemon = True
                self._watchdog_timer = timer
                timer.start()
                return
        self.unload()

    def __enter__(self) -> LlamaServerManager:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.unload()


class LlamaServerClient:
    """Loopback-only HTTP client for GBNF-constrained JSON completion via local llama-server."""

    def __init__(
        self,
        base_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
        *,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        manager: LlamaServerManager | None = None,
        urlopen_fn: UrlopenCallable = _default_urlopen,
    ) -> None:
        self.base_url = validate_loopback_url(base_url)
        self.timeout_seconds = timeout_seconds
        self.manager = manager
        self._urlopen = urlopen_fn
        if self.manager is not None:
            validate_loopback_url(self.manager.config.base_url)

    def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        grammar: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int = 42,
    ) -> str:
        """Send a GBNF-constrained completion request to local 127.0.0.1 llama-server."""
        endpoint = f"{validate_loopback_url(self.base_url)}/v1/chat/completions"

        if self.manager is not None:
            if not self.manager.is_running():
                self.manager.start()
            else:
                self.manager.touch()

        payload = {
            "cache_prompt": True,
            "grammar": grammar,
            "max_tokens": max_tokens,
            "messages": [
                {"content": system_prompt, "role": "system"},
                {"content": user_prompt, "role": "user"},
            ],
            "seed": seed,
            "temperature": temperature,
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with self._urlopen(request, timeout=self.timeout_seconds) as response:
                raw_bytes = response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LlamaRuntimeError(f"Local llama-server request failed: {exc}") from exc
        finally:
            if self.manager is not None and self.manager.is_running():
                self.manager.touch()

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
            choices = parsed["choices"]
            content = choices[0]["message"]["content"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LlamaRuntimeError(f"Malformed response from local llama-server: {exc}") from exc

        if not isinstance(content, str):
            raise LlamaRuntimeError("Local llama-server returned non-string completion content.")
        return content

    def complete_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: Sequence[tuple[str, str]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 768,
        seed: int = 42,
    ) -> str:
        """Send a plain-text completion request to local 127.0.0.1 llama-server (strictly loopback)."""
        endpoint = f"{validate_loopback_url(self.base_url)}/v1/chat/completions"

        if self.manager is not None:
            if not self.manager.is_running():
                self.manager.start()
            else:
                self.manager.touch()

        messages: list[dict[str, str]] = [{"content": system_prompt, "role": "system"}]
        if history:
            for role, content in history:
                cleaned_content = str(content).replace("\x00", "").strip()
                if not cleaned_content:
                    continue
                norm_role = "assistant" if str(role).strip().lower() == "assistant" else "user"
                messages.append({"content": cleaned_content, "role": norm_role})
        messages.append({"content": user_prompt, "role": "user"})

        payload = {
            "cache_prompt": True,
            "max_tokens": max_tokens,
            "messages": messages,
            "repeat_penalty": 1.1,
            "seed": seed,
            "temperature": temperature,
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with self._urlopen(request, timeout=self.timeout_seconds) as response:
                raw_bytes = response.read()
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LlamaRuntimeError(f"Local llama-server request failed: {exc}") from exc
        finally:
            if self.manager is not None and self.manager.is_running():
                self.manager.touch()

        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
            choices = parsed["choices"]
            content = choices[0]["message"]["content"]
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise LlamaRuntimeError(f"Malformed response from local llama-server: {exc}") from exc

        if not isinstance(content, str):
            raise LlamaRuntimeError("Local llama-server returned non-string completion content.")
        return content.strip()

    def stream_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        history: Sequence[tuple[str, str]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        seed: int = 42,
        idle_timeout_seconds: float = DEFAULT_STREAM_IDLE_TIMEOUT_SECONDS,
        max_total_seconds: float = DEFAULT_STREAM_MAX_TOTAL_SECONDS,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[str]:
        """Stream token deltas from local 127.0.0.1 llama-server with CAG (`cache_prompt: true`) and idle timeout.

        Aborts only if no new token arrives within `idle_timeout_seconds` (default 20s)
        or if overall streaming exceeds the generous `max_total_seconds` safety cap (default 300s).
        """
        endpoint = f"{validate_loopback_url(self.base_url)}/v1/chat/completions"
        effective_idle = max(0.05, float(idle_timeout_seconds))
        effective_total = max(effective_idle, float(max_total_seconds))

        if self.manager is not None:
            if not self.manager.is_running():
                self.manager.start()
            else:
                self.manager.touch()

        messages: list[dict[str, str]] = [{"content": system_prompt, "role": "system"}]
        if history:
            for role, content in history:
                cleaned_content = str(content).replace("\x00", "").strip()
                if not cleaned_content:
                    continue
                norm_role = "assistant" if str(role).strip().lower() == "assistant" else "user"
                messages.append({"content": cleaned_content, "role": norm_role})
        messages.append({"content": user_prompt, "role": "user"})

        payload = {
            "cache_prompt": True,
            "max_tokens": max_tokens,
            "messages": messages,
            "repeat_penalty": 1.1,
            "seed": seed,
            "stream": True,
            "temperature": temperature,
        }
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        request = urllib.request.Request(
            endpoint,
            data=encoded,
            headers={
                "Accept": "text/event-stream",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        started_at = time.monotonic()
        try:
            with self._urlopen(request, timeout=effective_idle) as response:
                last_activity = time.monotonic()
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if (time.monotonic() - started_at) > effective_total:
                        raise LlamaRuntimeError(
                            f"Local llama-server stream exceeded overall safety cap ({effective_total:.1f}s)."
                        )
                    readline_fn = getattr(response, "readline", None)
                    if callable(readline_fn):
                        raw_line = readline_fn()
                    else:
                        raw_line = response.read()
                    if not raw_line:
                        break
                    now = time.monotonic()
                    if (now - last_activity) > effective_idle:
                        raise LlamaRuntimeError(
                            f"Local llama-server stream idle timeout ({effective_idle:.1f}s without tokens)."
                        )
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk_obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk_obj.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue
                    delta_obj = choices[0].get("delta") if isinstance(choices[0], dict) else None
                    if not isinstance(delta_obj, dict):
                        continue
                    token_text = delta_obj.get("content")
                    if isinstance(token_text, str) and token_text:
                        last_activity = time.monotonic()
                        yield token_text
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LlamaRuntimeError(f"Local llama-server stream failed or timed out: {exc}") from exc
        finally:
            if self.manager is not None and self.manager.is_running():
                self.manager.touch()
