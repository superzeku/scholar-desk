param(
    [string]$LlamaDir = "",
    [switch]$RebuildBackend
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BundleRoot = Join-Path $RepoRoot "dist\backend-bundle"
$ServerExe = Join-Path $BundleRoot "sdesk-server\sdesk-server.exe"
$BinOutDir = Join-Path $BundleRoot "bin"
$DesktopUiDir = Join-Path $RepoRoot "desktop-ui"
$NsisOutDir = Join-Path $DesktopUiDir "src-tauri\target\release\bundle\nsis"

function Write-Banner {
    param(
        [string]$Status,
        [string]$Message
    )
    Write-Host "[$Status] $Message"
}

function Format-SizeMB {
    param([long]$Bytes)
    return ("{0:N2} MB" -f ($Bytes / 1MB))
}

# Ensure Rust/Cargo is on PATH when installed via rustup
$CargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if ((Test-Path -LiteralPath $CargoBin) -and ($env:PATH -notlike "*$CargoBin*")) {
    $env:PATH = "$CargoBin;$env:PATH"
}

Push-Location $RepoRoot
try {
    Write-Host "============================================================"
    Write-Host " ScholarDesk Stage 4 Desktop Installer Build (Tauri v2 NSIS)"
    Write-Host "============================================================"

    # Step 1: Ensure Stage 3 backend bundle exists (or rebuild on request)
    Write-Host "`n--- Step 1/3: Verify Backend Bundle ---"
    if ($RebuildBackend -or -not (Test-Path -LiteralPath $ServerExe)) {
        Write-Host "Building standalone Python backend bundle via .\scripts\build_backend.ps1 ..."
        & (Join-Path $PSScriptRoot "build_backend.ps1")
        if ($LASTEXITCODE -ne 0) {
            Write-Banner "FAIL" "build_backend.ps1 failed with exit code $LASTEXITCODE."
            exit $LASTEXITCODE
        }
    } else {
        Write-Banner "PASS" "Using existing backend bundle: $ServerExe"
    }

    # Step 2: Co-locate llama-server.exe + sibling *.dll if -LlamaDir or PATH provides it
    Write-Host "`n--- Step 2/3: Co-locate llama-server Runtime (Optional) ---"
    if (-not (Test-Path -LiteralPath $BinOutDir)) {
        New-Item -ItemType Directory -Path $BinOutDir -Force | Out-Null
    }

    $ResolvedLlamaDir = ""
    if ($LlamaDir -and (Test-Path -LiteralPath $LlamaDir)) {
        $candidate = Join-Path $LlamaDir "llama-server.exe"
        if (Test-Path -LiteralPath $candidate) {
            $ResolvedLlamaDir = (Resolve-Path -LiteralPath $LlamaDir).Path
        } else {
            Write-Banner "WARN" "llama-server.exe not found inside -LlamaDir '$LlamaDir'."
        }
    } else {
        $llamaCmd = Get-Command llama-server -ErrorAction SilentlyContinue
        if ($llamaCmd -and (Test-Path -LiteralPath $llamaCmd.Source)) {
            $ResolvedLlamaDir = Split-Path -Parent $llamaCmd.Source
        }
    }

    if ($ResolvedLlamaDir) {
        $srcLlama = Join-Path $ResolvedLlamaDir "llama-server.exe"
        Copy-Item -LiteralPath $srcLlama -Destination (Join-Path $BinOutDir "llama-server.exe") -Force
        $dlls = Get-ChildItem -LiteralPath $ResolvedLlamaDir -Filter "*.dll" -File -ErrorAction SilentlyContinue
        $dllCount = 0
        foreach ($dll in $dlls) {
            Copy-Item -LiteralPath $dll.FullName -Destination (Join-Path $BinOutDir $dll.Name) -Force
            $dllCount++
        }
        Write-Banner "PASS" "Co-located llama-server.exe + $dllCount DLL(s) from $ResolvedLlamaDir"
    } elseif (Test-Path -LiteralPath (Join-Path $BinOutDir "llama-server.exe")) {
        Write-Banner "PASS" "Using previously bundled llama-server.exe in $BinOutDir"
    } else {
        Write-Banner "WARN" "llama-server.exe not found (pass -LlamaDir <path> or add to PATH to bundle it)."
    }

    # Step 3: Build Tauri v2 desktop app + NSIS installer
    Write-Host "`n--- Step 3/3: Build Tauri v2 Windows NSIS Installer ---"
    $cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
    if (-not $cargoCmd) {
        Write-Banner "FAIL" "cargo not found in PATH (checked $CargoBin)."
        exit 1
    }

    Push-Location $DesktopUiDir
    try {
        & npm run tauri build
        if ($LASTEXITCODE -ne 0) {
            Write-Banner "FAIL" "npm run tauri build failed with exit code $LASTEXITCODE."
            exit $LASTEXITCODE
        }
    } finally {
        Pop-Location
    }

    $installers = Get-ChildItem -LiteralPath $NsisOutDir -Filter "*-setup.exe" -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending
    if (-not $installers -or $installers.Count -eq 0) {
        Write-Banner "FAIL" "NSIS installer .exe not found under $NsisOutDir"
        exit 1
    }

    $installer = $installers[0]
    Write-Host "`n============================================================"
    Write-Banner "PASS" "Windows NSIS Installer built successfully!"
    Write-Host "  Installer Path : $($installer.FullName)"
    Write-Host "  Installer Size : $(Format-SizeMB $installer.Length) ($($installer.Length) bytes)"
    Write-Host "============================================================"
    exit 0
} catch {
    Write-Banner "FAIL" "Unhandled error in build_desktop.ps1: $_"
    exit 1
} finally {
    Pop-Location
}
