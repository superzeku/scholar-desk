$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

function Write-Banner {
    param(
        [string]$Status,
        [string]$Message
    )
    Write-Host "[$Status] $Message"
}

try {
    Write-Host "============================================================"
    Write-Host " ScholarDesk Ring-3 Verification Gate (.\scripts\verify.ps1)"
    Write-Host "============================================================"

    # 1. Static Architecture Guard (mandatory)
    Write-Host "`n--- Step 1/4: Static Architecture Guard ---"
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCmd) {
        Write-Banner "FAIL" "python executable not found in PATH."
        exit 1
    }
    & python ".\scripts\arch_guard.py"
    if ($LASTEXITCODE -ne 0) {
        Write-Banner "FAIL" "arch_guard.py failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }
    Write-Banner "PASS" "arch_guard.py"

    # 2. Ruff Linter (if installed and .py files exist)
    Write-Host "`n--- Step 2/4: Ruff Lint Check ---"
    $pyFiles = Get-ChildItem -Path $RepoRoot -Recurse -Filter "*.py" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -notmatch "\\(\.git|\.venv|venv|node_modules|__pycache__|target)\\" }
    $ruffCmd = Get-Command ruff -ErrorAction SilentlyContinue
    if ($pyFiles -and $ruffCmd) {
        & ruff check .
        if ($LASTEXITCODE -ne 0) {
            Write-Banner "FAIL" "ruff check failed with exit code $LASTEXITCODE."
            exit $LASTEXITCODE
        }
        Write-Banner "PASS" "ruff check"
    } elseif (-not $pyFiles) {
        Write-Banner "SKIP" "ruff check (no .py files found)"
    } else {
        Write-Banner "SKIP" "ruff check (ruff not installed in PATH)"
    }

    # 3. Pytest Suite (if test files exist)
    Write-Host "`n--- Step 3/4: Pytest Test Suite ---"
    $testFiles = Get-ChildItem -Path $RepoRoot -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object {
            ($_.Name -like "test_*.py" -or $_.Name -like "*_test.py") -and
            ($_.FullName -notmatch "\\(\.git|\.venv|venv|node_modules|__pycache__|target)\\")
        }
    if ($testFiles) {
        $pytestCmd = Get-Command pytest -ErrorAction SilentlyContinue
        if ($pytestCmd) {
            & pytest -q
        } else {
            & python -m pytest -q
        }
        if ($LASTEXITCODE -ne 0) {
            Write-Banner "FAIL" "pytest failed with exit code $LASTEXITCODE."
            exit $LASTEXITCODE
        }
        Write-Banner "PASS" "pytest"
    } else {
        Write-Banner "SKIP" "pytest (no test files found yet)"
    }

    # 4. Lean 4 Formal Spec Build (if lakefile exists in formal-spec/)
    Write-Host "`n--- Step 4/4: Lean 4 Formal Spec Build ---"
    $formalDir = Join-Path $RepoRoot "formal-spec"
    $hasLakefile = (Test-Path (Join-Path $formalDir "lakefile.lean")) -or (Test-Path (Join-Path $formalDir "lakefile.toml"))
    if ($hasLakefile) {
        $lakeCmd = Get-Command lake -ErrorAction SilentlyContinue
        if (-not $lakeCmd) {
            Write-Banner "FAIL" "lakefile found in formal-spec/, but 'lake' is not installed in PATH."
            exit 1
        }
        Push-Location $formalDir
        try {
            & lake build
            if ($LASTEXITCODE -ne 0) {
                Write-Banner "FAIL" "lake build failed with exit code $LASTEXITCODE."
                exit $LASTEXITCODE
            }
        } finally {
            Pop-Location
        }
        Write-Banner "PASS" "lake build (formal-spec)"
    } else {
        Write-Banner "SKIP" "lake build (no lakefile in formal-spec/ yet)"
    }

    Write-Host "`n============================================================"
    Write-Banner "PASS" "All ScholarDesk verification gates passed (Exit Code 0)."
    Write-Host "============================================================"
    exit 0
} catch {
    Write-Banner "FAIL" "Unhandled error in verify.ps1: $_"
    exit 1
} finally {
    Pop-Location
}
