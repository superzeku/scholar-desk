# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir specification for ScholarDesk standalone backend (`sdesk-server.exe`).

Packages `core/src/scholardesk/server_entry.py` and verified dependencies from
`pyproject.toml` (`lancedb`, `pyarrow`, `pydantic`, `pymupdf`) into a fast-starting,
lean --onedir bundle suitable for Stage 4 Tauri v2 sidecar wrapping.
"""

from __future__ import annotations

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

SPEC_DIR = Path(SPECPATH).resolve()
REPO_ROOT = SPEC_DIR.parent
SRC_DIR = REPO_ROOT / "core" / "src"
ENTRY_SCRIPT = SRC_DIR / "scholardesk" / "server_entry.py"

datas: list[tuple[str, str]] = []
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = []

# Collect all ScholarDesk internal modules and ddgs metasearch engines
hiddenimports.extend(collect_submodules("scholardesk"))
hiddenimports.extend(collect_submodules("ddgs"))

# ddgs discovers engines dynamically via pkgutil.iter_modules(ddgs.engines.__path__),
# so its .py engine files MUST be co-located on disk inside the frozen bundle.
datas.extend(collect_data_files("ddgs", include_py_files=True))
binaries.extend(collect_dynamic_libs("ddgs"))

# Collect native libraries and data files for verified pyproject.toml dependencies
# without triggering optional ML/cloud integration submodules (pandas, datasets, botocore, etc.)
for pkg_name in ("primp", "lxml", "click", "lancedb", "pyarrow", "pydantic", "pydantic_core", "pymupdf"):
    datas.extend(collect_data_files(pkg_name, include_py_files=False))
    binaries.extend(collect_dynamic_libs(pkg_name))

hiddenimports.extend(
    [
        "click",
        "ddgs",
        "ddgs.ddgs",
        "ddgs.exceptions",
        "lxml",
        "lxml.etree",
        "lxml.html",
        "primp",
        "lancedb",
        "lancedb._lancedb",
        "lancedb.db",
        "lancedb.table",
        "lancedb.query",
        "lancedb.pydantic",
        "pyarrow",
        "pyarrow._compute",
        "pyarrow.compute",
        "pyarrow.ipc",
        "pydantic",
        "pydantic_core",
        "pydantic_core._pydantic_core",
        "pymupdf",
        "pymupdf._mupdf",
        "fitz",
    ]
)

# Exclude dev/test tools, GUI toolkits, unused optional integrations, and forbidden cloud LLM SDKs
EXCLUDES = [
    "pytest",
    "hypothesis",
    "ruff",
    "tkinter",
    "_tkinter",
    "matplotlib",
    "scipy",
    "pandas",
    "polars",
    "duckdb",
    "datasets",
    "torch",
    "transformers",
    "huggingface_hub",
    "tokenizers",
    "onnxruntime",
    "sklearn",
    "cv2",
    "PIL",
    "pygame",
    "botocore",
    "boto3",
    "s3fs",
    "fsspec",
    "zmq",
    "cryptography",
    "bcrypt",
    "nacl",
    "rich",
    "pygments",
    "sqlalchemy",
    "tensorflow",
    "jax",
    "ray",
    "IPython",
    "jupyter",
    "notebook",
    "PyQt5",
    "PyQt6",
    "PySide6",
    "openai",
    "anthropic",
    "litellm",
    "google.genai",
]

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="sdesk-server",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="sdesk-server",
)
