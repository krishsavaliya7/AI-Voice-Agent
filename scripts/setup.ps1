param(
    [switch]$Gpu,
    [switch]$AllModels,
    [switch]$SkipBuild,
    [switch]$Rebuild
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$script:results = @()

function Step($msg) { Write-Host ""; Write-Host "== $msg" -ForegroundColor Cyan }
function Done($msg) { Write-Host "[ OK ] $msg" -ForegroundColor Green; $script:results += $msg }
function Ok($exe, $cmdArgs) {
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $exe @cmdArgs *> $null
    $success = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $old
    return $success
}
function Need($name, $hint) {
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) { throw "$name not found.`nFix: $hint" }
}
function Sha($path) { (Get-FileHash $path -Algorithm SHA256).Hash.ToLower() }

try {
    Step "1/6 Prerequisites"
    & (Join-Path $PSScriptRoot "check.ps1") -Structure
    if ($LASTEXITCODE -ne 0) { throw "Project files are missing.`nFix: extract the full project zip again into this folder, then rerun .\scripts\setup.ps1" }
    Need docker "winget install -e --id Docker.DockerDesktop   (then restart and rerun .\scripts\setup.ps1)"
    if (-not (Ok docker @("info"))) { throw "Docker daemon is not running.`nFix: Start-Process 'C:\Program Files\Docker\Docker\Docker Desktop.exe'   (wait until it says running, then rerun .\scripts\setup.ps1)" }
    if (-not (Ok docker @("compose", "version"))) { throw "docker compose plugin is missing.`nFix: update Docker Desktop." }
    Need uv 'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   (then open a new terminal and rerun .\scripts\setup.ps1)'
    Need curl.exe "curl.exe ships with Windows 10 1803 and later. Update Windows."
    if ($Gpu) {
        if (-not (Ok nvidia-smi @("-L"))) { throw "nvidia-smi failed.`nFix: install the NVIDIA driver from nvidia.com, reboot, rerun with -Gpu." }
        if (-not (Ok docker @("run", "--rm", "--gpus", "all", "nvidia/cuda:12.4.1-base-ubuntu22.04", "nvidia-smi", "-L"))) { throw "Docker cannot access the GPU.`nFix: Docker Desktop > Settings > Resources > enable WSL 2 GPU support, restart Docker, rerun with -Gpu." }
        Done "NVIDIA GPU visible to host and Docker"
    }
    Done "Docker, docker compose, uv and curl.exe available"

    Step "2/6 Settings file"
    if (Test-Path ".env") { Done ".env already exists, left unchanged" }
    else { Copy-Item ".env.example" ".env"; Done ".env created from .env.example" }
    New-Item -ItemType Directory -Force -Path (Join-Path $root "data") | Out-Null
    Done "data directory ready for leads"

    Step "3/6 Client environment (Python 3.12)"
    $py = Join-Path $root ".venv\Scripts\python.exe"
    if (-not (Test-Path $py)) {
        & uv venv .venv --python 3.12
        if ($LASTEXITCODE -ne 0) { throw "uv venv failed.`nFix: uv python install 3.12   then rerun .\scripts\setup.ps1" }
    }
    & uv pip install --python $py -r client\requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "client dependency install failed.`nFix: check your internet connection, then rerun .\scripts\setup.ps1" }
    if (-not (Ok $py @("-c", "import numpy, sounddevice, requests"))) { throw "client packages do not import.`nFix: Remove-Item -Recurse -Force .venv; .\scripts\setup.ps1" }
    Done ".venv ready with numpy, sounddevice, requests"

    Step "4/6 Model files"
    foreach ($d in "asr", "llm", "tts") { New-Item -ItemType Directory -Force -Path (Join-Path $root "models\$d") | Out-Null }
    $llmFile = $env:LLM_MODEL_FILE
    if (-not $llmFile) {
        $m = Select-String -Path ".env" -Pattern '^\s*LLM_MODEL_FILE=(\S+)' | Select-Object -First 1
        if ($m) { $llmFile = $m.Matches[0].Groups[1].Value }
    }
    if (-not $llmFile) {
        $m = Select-String -Path "docker-compose.yml" -Pattern 'LLM_MODEL_FILE:-([^}]+)\}' | Select-Object -First 1
        $llmFile = $m.Matches[0].Groups[1].Value
    }
    $entries = Get-Content (Join-Path $root "scripts\download-models.sh") |
        Where-Object { $_ -match '^(asr|llm|tts)/[^|]+\|[^|]+\|[0-9a-f]{64}\|' }
    if (-not $entries) { throw "No model entries found in scripts\download-models.sh." }
    foreach ($line in $entries) {
        $parts = $line -split '\|'
        $rel = $parts[0]
        $url = $parts[1].Replace('$HF', 'https://huggingface.co')
        $sha = $parts[2]
        $size = $parts[3]
        if (($rel -like "llm/*") -and (-not $AllModels) -and ($rel -ne "llm/$llmFile")) { continue }
        $dest = Join-Path $root ("models\" + $rel.Replace("/", "\"))
        New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
        if ((Test-Path $dest) -and ((Sha $dest) -eq $sha)) { Done "model verified  $rel"; continue }
        if (Test-Path $dest) { Write-Host "Bad hash, downloading again: $rel" -ForegroundColor Yellow; Remove-Item $dest }
        $part = "$dest.part"
        if (-not ((Test-Path $part) -and ((Sha $part) -eq $sha))) {
            Write-Host "Downloading $rel ($size)"
            & curl.exe -fL --retry 3 --retry-delay 2 -C - --progress-bar $url -o $part
            if ($LASTEXITCODE -ne 0) { throw "Download failed for $rel.`nFix: check your internet connection and rerun .\scripts\setup.ps1 (the download resumes)." }
            if ((Sha $part) -ne $sha) { Remove-Item $part; throw "SHA-256 mismatch for $rel. The partial file was deleted.`nFix: rerun .\scripts\setup.ps1" }
        }
        Move-Item $part $dest
        Done "model downloaded and verified  $rel"
    }
    if (-not (Test-Path (Join-Path $root "models\llm\$llmFile"))) { throw "Active LLM file models\llm\$llmFile is missing and not listed in download-models.sh.`nFix: set LLM_MODEL_FILE in .env to a file that exists in models\llm, or remove that line." }

    Step "5/6 Docker images"
    $asrTag = "hinglish-voice-agent-asr:cpu"
    if ($Gpu) { $asrTag = "hinglish-voice-agent-asr:gpu" }
    $images = @($asrTag, "hinglish-voice-agent-tts:cpu", "hinglish-voice-agent-api:latest")
    $absent = $images | Where-Object { -not (Ok docker @("image", "inspect", $_)) }
    if ($SkipBuild) { Write-Host "Skipped (-SkipBuild)" }
    elseif ((-not $absent) -and (-not $Rebuild)) { Done "Docker images already built, nothing to download (use -Rebuild to force)" }
    else {
        if ($absent) { Write-Host "Building missing images: $($absent -join ', ')" }
        $ca = @("compose", "-f", "docker-compose.yml")
        if ($Gpu) { $ca += @("-f", "docker-compose.gpu.yml") }
        & docker @ca build
        if ($LASTEXITCODE -ne 0) { throw "docker compose build failed.`nFix: read the error above; to see the last log lines run: docker compose logs --tail 40" }
        Done "Docker images built"
    }

    Step "6/6 Final check"
    if ($Gpu) { & (Join-Path $PSScriptRoot "check.ps1") -Gpu } else { & (Join-Path $PSScriptRoot "check.ps1") }
    if ($LASTEXITCODE -ne 0) { throw "Final check reported failures.`nFix: run the Fix command shown under each [FAIL] line above, then rerun .\scripts\setup.ps1" }
    Done "scripts\check.ps1 passed"
}
catch {
    Write-Host ""
    Write-Host "SETUP FAILED: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "SETUP COMPLETE. Everything below succeeded:" -ForegroundColor Green
$script:results | ForEach-Object { Write-Host "  - $_" }
if ($Gpu) { Write-Host "Next: .\start.ps1 -Gpu" } else { Write-Host "Next: .\start.ps1" }
exit 0
