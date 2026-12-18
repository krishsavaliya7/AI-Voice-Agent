param(
    [switch]$Gpu,
    [switch]$Hash,
    [switch]$Structure
)

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$script:failed = 0

function Pass($msg) { Write-Host "[ OK ] $msg" -ForegroundColor Green }
function Warn($msg) { Write-Host "[WARN] $msg" -ForegroundColor Yellow }
function Fail($msg, $fix) {
    Write-Host "[FAIL] $msg" -ForegroundColor Red
    if ($fix) { Write-Host "       Fix: $fix" -ForegroundColor Cyan }
    $script:failed++
}
function Has($name) { [bool](Get-Command $name -ErrorAction SilentlyContinue) }
function Run($exe, $cmdArgs) { & $exe @cmdArgs *> $null; return ($LASTEXITCODE -eq 0) }
function Finish {
    if ($script:failed -gt 0) {
        Write-Host "$($script:failed) check(s) failed. Run the Fix command shown under each one, then rerun this script." -ForegroundColor Red
        exit 1
    }
    Write-Host "All checks passed." -ForegroundColor Green
    exit 0
}

$required = @(
    "docker-compose.yml", "docker-compose.gpu.yml", "start.ps1", ".env.example",
    "client\live.py", "client\requirements.txt",
    "services\api\Dockerfile", "services\api\main.py", "services\api\agent.py", "services\api\tts_text.py",
    "config\agent.toml",
    "services\asr\Dockerfile", "services\asr\entrypoint.sh",
    "services\tts\Dockerfile", "services\tts\server.py",
    "scripts\download-models.sh"
)
$missing = $required | Where-Object { -not (Test-Path (Join-Path $root $_)) }
if ($missing) {
    foreach ($f in $missing) { Fail "project file missing: $f" "extract the full project zip again into this folder" }
} else {
    Pass "project files present"
}
if ($Structure) { Finish }

if (-not (Has docker)) {
    Fail "docker not found" "install Docker Desktop (WSL 2 backend): winget install -e --id Docker.DockerDesktop"
} else {
    if (Run docker @("info")) { Pass "Docker daemon running" } else { Fail "Docker daemon not running" "Start-Process 'C:\Program Files\Docker\Docker\Docker Desktop.exe'  (wait until it says running)" }
    if (Run docker @("compose", "version")) { Pass "docker compose available" } else { Fail "docker compose plugin missing" "update Docker Desktop" }
}

if ($Gpu) {
    if ((Has nvidia-smi) -and (Run nvidia-smi @("-L"))) { Pass "NVIDIA GPU visible on host" } else { Fail "nvidia-smi failed" "install the NVIDIA driver from nvidia.com, then reboot" }
    if (Has docker) {
        if (Run docker @("run", "--rm", "--gpus", "all", "nvidia/cuda:12.4.1-base-ubuntu22.04", "nvidia-smi", "-L")) { Pass "Docker GPU passthrough works" } else { Fail "Docker cannot access the GPU" "Docker Desktop > Settings > Resources > enable WSL 2 GPU support, then restart Docker" }
    }
}

if (-not (Has uv)) { Warn "uv not found. Fix: powershell -ExecutionPolicy ByPass -c `"irm https://astral.sh/uv/install.ps1 | iex`"" }
$py = Join-Path $root ".venv\Scripts\python.exe"
if (Test-Path $py) {
    $ver = ((& $py -c "import sys; print('%d.%d' % sys.version_info[:2])") | Out-String).Trim()
    if ($ver -eq "3.12") { Pass ".venv uses Python 3.12" } else { Fail ".venv uses Python $ver, need 3.12" "Remove-Item -Recurse -Force .venv; .\scripts\setup.ps1" }
    if (Run $py @("-c", "import numpy, sounddevice, requests")) { Pass "client packages import" } else { Fail "client packages missing" "uv pip install --python .venv\Scripts\python.exe -r client\requirements.txt" }
} else {
    Fail ".venv missing" ".\scripts\setup.ps1"
}

$llmFile = $env:LLM_MODEL_FILE
if (-not $llmFile -and (Test-Path ".env")) {
    $m = Select-String -Path ".env" -Pattern '^\s*LLM_MODEL_FILE=(\S+)' | Select-Object -First 1
    if ($m) { $llmFile = $m.Matches[0].Groups[1].Value }
}
if (-not $llmFile) {
    $m = Select-String -Path "docker-compose.yml" -Pattern 'LLM_MODEL_FILE:-([^}]+)\}' | Select-Object -First 1
    $llmFile = $m.Matches[0].Groups[1].Value
}
Write-Host "Active LLM file: $llmFile"

$entries = Get-Content (Join-Path $root "scripts\download-models.sh") |
    Where-Object { $_ -match '^(asr|llm|tts)/[^|]+\|[^|]+\|[0-9a-f]{64}\|' }
$llmListed = $false
foreach ($line in $entries) {
    $parts = $line -split '\|'
    $rel = $parts[0]
    $sha = $parts[2]
    if ($rel -like "llm/*") {
        if ($rel -ne "llm/$llmFile") { continue }
        $llmListed = $true
    }
    $winRel = "models\" + $rel.Replace("/", "\")
    $path = Join-Path $root $winRel
    if (-not (Test-Path $path)) { Fail "missing $winRel" ".\scripts\setup.ps1"; continue }
    if ((Get-Item $path).Length -eq 0) { Fail "empty file $winRel" "Remove-Item $winRel; .\scripts\setup.ps1"; continue }
    if ($Hash) {
        $actual = (Get-FileHash $path -Algorithm SHA256).Hash.ToLower()
        if ($actual -eq $sha) { Pass "sha256 ok  $rel" } else { Fail "sha256 mismatch  $rel" "Remove-Item $winRel; .\scripts\setup.ps1" }
    } else {
        Pass "present    $rel"
    }
}
if (-not $llmListed) {
    if (Test-Path (Join-Path $root "models\llm\$llmFile")) { Warn "models\llm\$llmFile exists but has no hash in download-models.sh" } else { Fail "missing models\llm\$llmFile" "put the file in models\llm or set LLM_MODEL_FILE in .env to a file that exists" }
}

foreach ($p in 8000, 9001, 9002, 9003) {
    if (Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue) {
        Warn "port $p in use (fine if the stack is already running). To see what uses it: Get-NetTCPConnection -LocalPort $p -State Listen"
    } else {
        Pass "port $p free"
    }
}

Finish
