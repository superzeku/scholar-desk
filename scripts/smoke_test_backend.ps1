$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
$BundleRoot = Join-Path $RepoRoot "dist\backend-bundle"
$ServerExe = Join-Path $BundleRoot "sdesk-server\sdesk-server.exe"
$BinDir = Join-Path $BundleRoot "bin"

function Write-Banner {
    param(
        [string]$Status,
        [string]$Message
    )
    Write-Host "[$Status] $Message"
}

function Get-FreeLoopbackPort {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
    $listener.Start()
    try {
        return ([System.Net.IPEndPoint]$listener.LocalEndpoint).Port
    } finally {
        $listener.Stop()
    }
}

Write-Host "============================================================"
Write-Host " ScholarDesk Standalone Backend Smoke Test"
Write-Host "============================================================"

if (-not (Test-Path -LiteralPath $ServerExe)) {
    Write-Banner "FAIL" "Standalone executable not found: $ServerExe (run .\scripts\build_backend.ps1 first)."
    exit 1
}

foreach ($kernelName in @("file_safety_kernel.exe", "grounding_kernel.exe")) {
    $kernelPath = Join-Path $BinDir $kernelName
    if (-not (Test-Path -LiteralPath $kernelPath)) {
        Write-Banner "FAIL" "Co-located Lean 4 kernel not found: $kernelPath"
        exit 1
    }
}

$TempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("sdesk-smoke-" + [System.Guid]::NewGuid().ToString("N"))
$TempVault = Join-Path $TempRoot "vault"
$TempDb = Join-Path $TempRoot "data\scholardesk.db"
$StdoutLog = Join-Path $TempRoot "server-stdout.log"
$StderrLog = Join-Path $TempRoot "server-stderr.log"

$Port = Get-FreeLoopbackPort
$BaseUrl = "http://127.0.0.1:$Port"

$OldBinDirEnv = $env:SCHOLARDESK_BIN_DIR
$ServerProc = $null

try {
    New-Item -ItemType Directory -Path $TempVault -Force | Out-Null
    New-Item -ItemType Directory -Path (Split-Path -Parent $TempDb) -Force | Out-Null

    $env:SCHOLARDESK_BIN_DIR = $BinDir

    Write-Host "Launching standalone binary: $ServerExe"
    Write-Host "  Endpoint          : $BaseUrl"
    Write-Host "  SCHOLARDESK_BIN_DIR: $BinDir"
    Write-Host "  Temp Vault        : $TempVault"
    Write-Host "  Temp DB           : $TempDb"

    $argList = @(
        "--host", "127.0.0.1",
        "--port", "$Port",
        "--vault", $TempVault,
        "--db", $TempDb
    )

    $ServerProc = Start-Process `
        -FilePath $ServerExe `
        -ArgumentList $argList `
        -NoNewWindow `
        -PassThru `
        -RedirectStandardOutput $StdoutLog `
        -RedirectStandardError $StderrLog

    # Wait for /health to return HTTP 200 (up to 30 seconds)
    $deadline = (Get-Date).AddSeconds(30)
    $healthResp = $null
    while ((Get-Date) -lt $deadline) {
        if ($ServerProc.HasExited) {
            $errText = if (Test-Path -LiteralPath $StderrLog) { Get-Content -LiteralPath $StderrLog -Raw } else { "" }
            Write-Banner "FAIL" "sdesk-server.exe exited prematurely (code $($ServerProc.ExitCode)). Stderr: $errText"
            exit 1
        }
        try {
            $resp = Invoke-WebRequest -Uri "$BaseUrl/health" -Method Get -UseBasicParsing -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $healthResp = $resp
                break
            }
        } catch {
            Start-Sleep -Milliseconds 300
        }
    }

    if (-not $healthResp) {
        $errText = if (Test-Path -LiteralPath $StderrLog) { Get-Content -LiteralPath $StderrLog -Raw } else { "" }
        Write-Banner "FAIL" "Timed out waiting for GET /health on $BaseUrl. Stderr: $errText"
        exit 1
    }

    # 1. Verify GET /health
    $healthJson = $healthResp.Content | ConvertFrom-Json
    if (-not $healthJson.ok -or -not $healthJson.vault_root -or -not $healthJson.db_path -or -not $healthJson.lancedb_dir) {
        Write-Banner "FAIL" "GET /health JSON missing required fields: $($healthResp.Content)"
        exit 1
    }
    Write-Banner "PASS" "GET /health -> HTTP 200 (status=$($healthJson.status), vault_root=$($healthJson.vault_root))"

    # 2. Verify GET /topics
    $topicsResp = Invoke-WebRequest -Uri "$BaseUrl/topics" -Method Get -UseBasicParsing -TimeoutSec 5
    if ($topicsResp.StatusCode -ne 200) {
        Write-Banner "FAIL" "GET /topics returned HTTP $($topicsResp.StatusCode)"
        exit 1
    }
    $topicsJson = $topicsResp.Content | ConvertFrom-Json
    if (-not $topicsJson.ok) {
        Write-Banner "FAIL" "GET /topics returned ok=false: $($topicsResp.Content)"
        exit 1
    }
    Write-Banner "PASS" "GET /topics -> HTTP 200 (topics count=$($topicsJson.topics.Count))"

    # 3. Verify POST /search
    $searchBody = '{"query":"algorithms","subject":"CS101","top_k":3}'
    $searchResp = Invoke-WebRequest `
        -Uri "$BaseUrl/search" `
        -Method Post `
        -ContentType "application/json" `
        -Body $searchBody `
        -UseBasicParsing `
        -TimeoutSec 10
    if ($searchResp.StatusCode -ne 200) {
        Write-Banner "FAIL" "POST /search returned HTTP $($searchResp.StatusCode)"
        exit 1
    }
    $searchJson = $searchResp.Content | ConvertFrom-Json
    if (-not $searchJson.ok -or $searchJson.subject -ne "CS101") {
        Write-Banner "FAIL" "POST /search returned unexpected payload: $($searchResp.Content)"
        exit 1
    }
    Write-Banner "PASS" "POST /search -> HTTP 200 (subject=$($searchJson.subject), hits=$($searchJson.hits.Count))"

    Write-Host "`n============================================================"
    Write-Banner "PASS" "Standalone backend smoke test passed (Exit Code 0)."
    Write-Host "============================================================"
    exit 0
} catch {
    Write-Banner "FAIL" "Smoke test error: $_"
    if (Test-Path -LiteralPath $StderrLog) {
        $errText = Get-Content -LiteralPath $StderrLog -Raw
        if ($errText) {
            Write-Host "--- Server stderr ---"
            Write-Host $errText
        }
    }
    exit 1
} finally {
    if ($null -eq $OldBinDirEnv) {
        Remove-Item Env:SCHOLARDESK_BIN_DIR -ErrorAction SilentlyContinue
    } else {
        $env:SCHOLARDESK_BIN_DIR = $OldBinDirEnv
    }

    if ($ServerProc -and -not $ServerProc.HasExited) {
        try {
            Stop-Process -Id $ServerProc.Id -ErrorAction SilentlyContinue
            $ServerProc.WaitForExit(5000) | Out-Null
        } catch {
            # Ignore cleanup errors
        }
        if (-not $ServerProc.HasExited) {
            Stop-Process -Id $ServerProc.Id -Force -ErrorAction SilentlyContinue
            $ServerProc.WaitForExit(3000) | Out-Null
        }
    }

    if (Test-Path -LiteralPath $TempRoot) {
        Remove-Item -LiteralPath $TempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}
