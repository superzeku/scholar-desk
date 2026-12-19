$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BundleRoot = Join-Path $RepoRoot "dist\backend-bundle"
$ServerOutDir = Join-Path $BundleRoot "sdesk-server"
$BinOutDir = Join-Path $BundleRoot "bin"
$WorkDir = Join-Path $RepoRoot "packaging\build"
$SpecFile = Join-Path $RepoRoot "packaging\sdesk-server.spec"
$LeanBinDir = Join-Path $RepoRoot "formal-spec\.lake\build\bin"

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

Push-Location $RepoRoot
try {
    Write-Host "============================================================"
    Write-Host " ScholarDesk Stage 3 Backend Packager (build_backend.ps1)"
    Write-Host "============================================================"

    # Step 1: Build standalone --onedir Python backend via PyInstaller
    Write-Host "`n--- Step 1/3: PyInstaller --onedir Build (sdesk-server) ---"
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCmd) {
        Write-Banner "FAIL" "python executable not found in PATH."
        exit 1
    }
    if (-not (Test-Path -LiteralPath $SpecFile)) {
        Write-Banner "FAIL" "PyInstaller spec not found: $SpecFile"
        exit 1
    }

    if (-not (Test-Path -LiteralPath $BundleRoot)) {
        New-Item -ItemType Directory -Path $BundleRoot -Force | Out-Null
    }
    if (-not (Test-Path -LiteralPath $WorkDir)) {
        New-Item -ItemType Directory -Path $WorkDir -Force | Out-Null
    }

    & python -m PyInstaller --clean --noconfirm --distpath $BundleRoot --workpath $WorkDir $SpecFile
    if ($LASTEXITCODE -ne 0) {
        Write-Banner "FAIL" "PyInstaller build failed with exit code $LASTEXITCODE."
        exit $LASTEXITCODE
    }

    $ServerExe = Join-Path $ServerOutDir "sdesk-server.exe"
    if (-not (Test-Path -LiteralPath $ServerExe)) {
        Write-Banner "FAIL" "Expected compiled server binary not found: $ServerExe"
        exit 1
    }
    Write-Banner "PASS" "Built standalone backend: $ServerExe"

    # Step 2: Copy compiled Lean 4 safety & grounding kernel binaries
    Write-Host "`n--- Step 2/3: Co-locate Lean 4 Formal Kernel Binaries ---"
    if (-not (Test-Path -LiteralPath $BinOutDir)) {
        New-Item -ItemType Directory -Path $BinOutDir -Force | Out-Null
    }

    $LeanKernels = @("file_safety_kernel.exe", "grounding_kernel.exe")
    foreach ($kernelName in $LeanKernels) {
        $srcKernel = Join-Path $LeanBinDir $kernelName
        if (-not (Test-Path -LiteralPath $srcKernel)) {
            Write-Banner "FAIL" "Missing Lean 4 kernel binary: $srcKernel (run 'lake build' in formal-spec/)."
            exit 1
        }
        $dstKernel = Join-Path $BinOutDir $kernelName
        Copy-Item -LiteralPath $srcKernel -Destination $dstKernel -Force
        Write-Banner "PASS" "Bundled Lean 4 kernel: $kernelName ($(Format-SizeMB (Get-Item -LiteralPath $dstKernel).Length))"
    }

    # Step 3: Locate llama-server.exe on PATH and co-locate with sibling DLLs
    Write-Host "`n--- Step 3/3: Co-locate llama-server Runtime (if on PATH) ---"
    $llamaCmd = Get-Command llama-server -ErrorAction SilentlyContinue
    if ($llamaCmd -and (Test-Path -LiteralPath $llamaCmd.Source)) {
        $llamaExePath = $llamaCmd.Source
        $llamaDir = Split-Path -Parent $llamaExePath
        Copy-Item -LiteralPath $llamaExePath -Destination (Join-Path $BinOutDir "llama-server.exe") -Force
        Write-Banner "PASS" "Bundled llama-server.exe from $llamaDir"

        $siblingDlls = Get-ChildItem -LiteralPath $llamaDir -Filter "*.dll" -File -ErrorAction SilentlyContinue
        $dllCount = 0
        foreach ($dll in $siblingDlls) {
            Copy-Item -LiteralPath $dll.FullName -Destination (Join-Path $BinOutDir $dll.Name) -Force
            $dllCount++
        }
        Write-Banner "PASS" "Bundled $dllCount sibling DLL(s) from $llamaDir"
    } else {
        Write-Banner "WARN" "llama-server not found on PATH; skipped bundling llama-server.exe and sibling DLLs."
    }

    # Print bundle summary
    Write-Host "`n--- Bundle Summary ($BundleRoot) ---"
    $binFiles = Get-ChildItem -LiteralPath $BinOutDir -File | Sort-Object Name
    foreach ($bf in $binFiles) {
        Write-Host ("  bin/{0,-32} {1,10}" -f $bf.Name, (Format-SizeMB $bf.Length))
    }

    $serverBytes = (Get-ChildItem -LiteralPath $ServerOutDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
    $binBytes = (Get-ChildItem -LiteralPath $BinOutDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
    $totalBytes = $serverBytes + $binBytes

    Write-Host ""
    Write-Host ("  sdesk-server/ total : {0}" -f (Format-SizeMB $serverBytes))
    Write-Host ("  bin/ total          : {0}" -f (Format-SizeMB $binBytes))
    Write-Host ("  backend-bundle total: {0}" -f (Format-SizeMB $totalBytes))
    Write-Host "`n============================================================"
    Write-Banner "PASS" "ScholarDesk backend bundle ready at $BundleRoot"
    Write-Host "============================================================"
    exit 0
} catch {
    Write-Banner "FAIL" "Unhandled error in build_backend.ps1: $_"
    exit 1
} finally {
    Pop-Location
}
