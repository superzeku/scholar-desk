"""Hardware-aware local GGUF model catalog and deterministic tier recommendation.

100% offline inspection:
- Detects system RAM via Win32 `GlobalMemoryStatusEx` (zero WMI/CIM permissions needed)
  with POSIX `os.sysconf` fallback.
- Detects discrete NVIDIA GPU name & VRAM via hidden-console `nvidia-smi` probe (3s timeout)
  with safe CPU-only fallback.
- Scans configured local model directories case-insensitively for installed Qwen 2.5 GGUF presets.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from pydantic import Field

from scholardesk.schemas import StrictSchema

ModelPresetId = Literal["qwen2.5-3b", "qwen2.5-7b", "qwen2.5-14b"]

_NVIDIA_SMI_TIMEOUT_SECONDS = 3.0
_HARDWARE_CACHE_TTL_SECONDS = 60.0

_hardware_cache_lock = threading.Lock()
_cached_hardware_profile: HardwareProfile | None = None
_cached_hardware_at: float = 0.0


class HardwareProfile(StrictSchema):
    """Detected local host RAM and discrete GPU capabilities."""

    ram_gb: float = Field(gt=0.0)
    gpu_detected: bool = False
    gpu_name: str | None = None
    gpu_vram_gb: float | None = Field(default=None, ge=0.0)


class ModelPreset(StrictSchema):
    """Single downloadable/selectable Qwen 2.5 GGUF preset in the catalog."""

    id: ModelPresetId
    name: str = Field(min_length=1)
    quant: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    size_gb: float = Field(gt=0.0)
    min_ram_gb: int = Field(ge=1)
    min_vram_gb: int = Field(ge=0)
    tier_label_en: str = Field(min_length=1)
    tier_label_vi: str = Field(min_length=1)
    hardware_note_en: str = Field(min_length=1)
    hardware_note_vi: str = Field(min_length=1)
    installed: bool = False
    active: bool = False
    recommended: bool = False
    local_path: str | None = None


class ModelCatalogResponse(StrictSchema):
    """Response payload for `GET /models/catalog`."""

    ok: Literal[True] = True
    hardware: HardwareProfile
    recommended_model_id: ModelPresetId
    active_model_path: str | None = None
    models_dir: str
    models: list[ModelPreset]


_BASE_MODEL_PRESETS: tuple[dict[str, object], ...] = (
    {
        "id": "qwen2.5-3b",
        "name": "Qwen 2.5 3B Instruct",
        "quant": "Q4_K_M",
        "filename": "qwen2.5-3b-instruct-q4_k_m.gguf",
        "size_gb": 2.1,
        "min_ram_gb": 8,
        "min_vram_gb": 0,
        "tier_label_en": "Lightweight",
        "tier_label_vi": "Nhẹ nhàng",
        "hardware_note_en": "8 GB RAM / CPU-only laptops",
        "hardware_note_vi": "8 GB RAM / Laptop chỉ có CPU",
    },
    {
        "id": "qwen2.5-7b",
        "name": "Qwen 2.5 7B Instruct",
        "quant": "Q4_K_M",
        "filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "size_gb": 4.7,
        "min_ram_gb": 16,
        "min_vram_gb": 6,
        "tier_label_en": "Balanced",
        "tier_label_vi": "Cân bằng",
        "hardware_note_en": "16 GB RAM or 6–8 GB VRAM GPU (e.g., RTX 5060)",
        "hardware_note_vi": "16 GB RAM hoặc GPU 6–8 GB VRAM (vd: RTX 5060)",
    },
    {
        "id": "qwen2.5-14b",
        "name": "Qwen 2.5 14B Instruct",
        "quant": "Q4_K_M",
        "filename": "Qwen2.5-14B-Instruct-Q4_K_M.gguf",
        "size_gb": 9.0,
        "min_ram_gb": 24,
        "min_vram_gb": 12,
        "tier_label_en": "High Accuracy",
        "tier_label_vi": "Độ chính xác cao",
        "hardware_note_en": "24–32 GB RAM and 12+ GB VRAM GPU",
        "hardware_note_vi": "24–32 GB RAM và GPU 12+ GB VRAM",
    },
)

_PRESET_MATCH_TOKENS: dict[ModelPresetId, tuple[str, ...]] = {
    "qwen2.5-3b": ("qwen2.5-3b", "qwen2.5_3b"),
    "qwen2.5-7b": ("qwen2.5-7b", "qwen2.5_7b"),
    "qwen2.5-14b": ("qwen2.5-14b", "qwen2.5_14b"),
}


def recommend_model_tier(
    ram_gb: float,
    gpu_vram_gb: float | None = None,
) -> ModelPresetId:
    """Deterministically recommend the best Qwen 2.5 tier for the host hardware.

    Rules:
    - >= 24 GB RAM (or >= 23.0 GiB usable physical) AND GPU >= 12 GB VRAM -> `qwen2.5-14b`
    - >= 16 GB RAM (or >= 15.0 GiB usable physical) OR GPU >= 6 GB VRAM -> `qwen2.5-7b`
    - Otherwise (e.g., 8 GB RAM / CPU-only) -> `qwen2.5-3b`
    """
    effective_ram = max(0.0, float(ram_gb))
    effective_vram = max(0.0, float(gpu_vram_gb)) if gpu_vram_gb is not None else 0.0

    if effective_ram >= 23.0 and effective_vram >= 11.5:
        return "qwen2.5-14b"
    if effective_ram >= 15.0 or effective_vram >= 5.8:
        return "qwen2.5-7b"
    return "qwen2.5-3b"


def detect_system_ram_gb() -> float:
    """Detect total physical system RAM in GiB without external dependencies."""
    if sys.platform == "win32":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                total_gb = float(stat.ullTotalPhys) / float(1024**3)
                if total_gb > 0:
                    return round(total_gb, 1)
        except Exception:
            pass
    else:
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            total_gb = (float(page_size) * float(phys_pages)) / float(1024**3)
            if total_gb > 0:
                return round(total_gb, 1)
        except (AttributeError, ValueError, OSError):
            pass

    return 8.0


def detect_nvidia_gpu() -> tuple[bool, str | None, float | None]:
    """Detect discrete NVIDIA GPU name and total VRAM (GiB) via hidden-console `nvidia-smi`."""
    candidates: tuple[str, ...] = (
        (
            "nvidia-smi",
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        )
        if sys.platform == "win32"
        else ("nvidia-smi",)
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0

    for exe in candidates:
        try:
            proc = subprocess.run(
                [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=_NVIDIA_SMI_TIMEOUT_SECONDS,
                check=False,
                creationflags=creationflags,
            )
        except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode != 0 or not proc.stdout.strip():
            continue

        best_name: str | None = None
        best_vram_gb: float = -1.0
        for raw_line in proc.stdout.splitlines():
            line = raw_line.strip()
            if not line or "," not in line:
                continue
            name_part, mem_part = line.rsplit(",", 1)
            gpu_name = name_part.strip()
            try:
                mem_mib = float(mem_part.strip())
            except ValueError:
                continue
            vram_gb = round(mem_mib / 1024.0, 1)
            if gpu_name and vram_gb > best_vram_gb:
                best_name = gpu_name
                best_vram_gb = vram_gb

        if best_name is not None:
            return True, best_name, max(0.0, best_vram_gb)

    return False, None, None


def detect_hardware_profile(*, force_refresh: bool = False) -> HardwareProfile:
    """Return cached local hardware profile (RAM GiB + optional NVIDIA GPU name/VRAM)."""
    global _cached_hardware_profile, _cached_hardware_at

    now = time.monotonic()
    with _hardware_cache_lock:
        if (
            not force_refresh
            and _cached_hardware_profile is not None
            and (now - _cached_hardware_at) < _HARDWARE_CACHE_TTL_SECONDS
        ):
            return _cached_hardware_profile

    ram_gb = detect_system_ram_gb()
    gpu_detected, gpu_name, gpu_vram_gb = detect_nvidia_gpu()
    profile = HardwareProfile(
        ram_gb=ram_gb,
        gpu_detected=gpu_detected,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
    )

    with _hardware_cache_lock:
        _cached_hardware_profile = profile
        _cached_hardware_at = time.monotonic()
    return profile


def default_user_models_dir() -> Path:
    """Resolve the default per-user ScholarDesk models directory."""
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA", "").strip()
        if appdata:
            return (Path(appdata) / "ScholarDesk" / "models").resolve(strict=False)
    return (Path.home() / ".scholardesk" / "models").resolve(strict=False)


def _scan_installed_gguf_files(search_dirs: Sequence[Path]) -> list[Path]:
    """Return unique existing `.gguf` files across candidate local model directories."""
    found: list[Path] = []
    seen: set[str] = set()
    for raw_dir in search_dirs:
        try:
            directory = raw_dir.expanduser().resolve(strict=False)
            if not directory.is_dir():
                continue
            entries = sorted(directory.iterdir(), key=lambda p: p.name.casefold())
        except OSError:
            continue
        for entry in entries:
            if not entry.is_file():
                continue
            if entry.suffix.casefold() != ".gguf":
                continue
            key = str(entry).casefold()
            if key not in seen:
                seen.add(key)
                found.append(entry)
    return found


def _match_installed_preset(
    preset_id: ModelPresetId,
    expected_filename: str,
    gguf_files: Sequence[Path],
) -> Path | None:
    expected_lower = expected_filename.casefold()
    for path in gguf_files:
        if path.name.casefold() == expected_lower:
            return path
    tokens = _PRESET_MATCH_TOKENS[preset_id]
    for path in gguf_files:
        lower = path.name.casefold()
        if any(tok in lower for tok in tokens) and "q4_k_m" in lower:
            return path
    return None


def _is_active_model(
    *,
    preset_id: ModelPresetId,
    expected_filename: str,
    local_path: Path | None,
    active_model_path: str | None,
) -> bool:
    if not active_model_path or not active_model_path.strip():
        return False
    active_path = Path(active_model_path.strip()).expanduser().resolve(strict=False)
    if local_path is not None:
        if str(active_path).casefold() == str(local_path.resolve(strict=False)).casefold():
            return True
    active_name = active_path.name.casefold()
    if active_name == expected_filename.casefold():
        return True
    tokens = _PRESET_MATCH_TOKENS[preset_id]
    return any(tok in active_name for tok in tokens)


def build_model_catalog(
    *,
    models_dir: Path | str | None = None,
    extra_search_dirs: Sequence[Path | str] = (),
    active_model_path: str | None = None,
    hardware: HardwareProfile | None = None,
) -> ModelCatalogResponse:
    """Build the full hardware-aware Qwen 2.5 model catalog response."""
    profile = hardware if hardware is not None else detect_hardware_profile()
    recommended_id = recommend_model_tier(profile.ram_gb, profile.gpu_vram_gb)

    primary_dir = (
        Path(models_dir).expanduser().resolve(strict=False)
        if models_dir is not None and str(models_dir).strip()
        else default_user_models_dir()
    )
    search_dirs: list[Path] = [primary_dir]
    for extra in extra_search_dirs:
        if extra is not None and str(extra).strip():
            search_dirs.append(Path(extra).expanduser().resolve(strict=False))
    if active_model_path and active_model_path.strip():
        active_parent = Path(active_model_path.strip()).expanduser().resolve(strict=False).parent
        search_dirs.append(active_parent)

    installed_files = _scan_installed_gguf_files(search_dirs)
    presets: list[ModelPreset] = []
    for raw in _BASE_MODEL_PRESETS:
        preset_id: ModelPresetId = raw["id"]  # type: ignore[assignment]
        expected_filename = str(raw["filename"])
        matched = _match_installed_preset(preset_id, expected_filename, installed_files)
        active = _is_active_model(
            preset_id=preset_id,
            expected_filename=expected_filename,
            local_path=matched,
            active_model_path=active_model_path,
        )
        presets.append(
            ModelPreset(
                id=preset_id,
                name=str(raw["name"]),
                quant=str(raw["quant"]),
                filename=expected_filename,
                size_gb=float(raw["size_gb"]),  # type: ignore[arg-type]
                min_ram_gb=int(raw["min_ram_gb"]),  # type: ignore[arg-type]
                min_vram_gb=int(raw["min_vram_gb"]),  # type: ignore[arg-type]
                tier_label_en=str(raw["tier_label_en"]),
                tier_label_vi=str(raw["tier_label_vi"]),
                hardware_note_en=str(raw["hardware_note_en"]),
                hardware_note_vi=str(raw["hardware_note_vi"]),
                installed=matched is not None,
                active=active,
                recommended=(preset_id == recommended_id),
                local_path=str(matched) if matched is not None else None,
            )
        )

    cleaned_active = active_model_path.strip() if active_model_path and active_model_path.strip() else None
    return ModelCatalogResponse(
        hardware=profile,
        recommended_model_id=recommended_id,
        active_model_path=cleaned_active,
        models_dir=str(primary_dir),
        models=presets,
    )
