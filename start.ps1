param(
    [switch]$Gpu,
    [int]$TimeoutSeconds = 900
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root

$composeArgs = @("compose", "-f", "docker-compose.yml")
if ($Gpu) {
    $composeArgs += @("-f", "docker-compose.gpu.yml")
    Write-Host "Starting hybrid GPU mode (GPU ASR/LLM, CPU TTS)..." -ForegroundColor Cyan
} else {
    Write-Host "Starting CPU mode..." -ForegroundColor Cyan
}

& docker @composeArgs up --build -d
if ($LASTEXITCODE -ne 0) {
    throw "Docker Compose failed to build or start the services."
}

$started = Get-Date
$deadline = (Get-Date).AddSeconds($TimeoutSeconds)
$ready = $false
$lastReason = "Waiting for API, ASR, LLM, and TTS..."

while ((Get-Date) -lt $deadline) {
    try {
        $apiHealth = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 5
        $ttsHealth = Invoke-RestMethod -Uri "http://127.0.0.1:9003/health" -TimeoutSec 5

        $allApiServicesReady = (
            $apiHealth.status -eq "ok" -and
            $apiHealth.services.asr.ok -eq $true -and
            $apiHealth.services.llm.ok -eq $true -and
            $apiHealth.services.tts.ok -eq $true
        )
        if ($allApiServicesReady -and $ttsHealth.status -eq "ok") {
            $ready = $true
            break
        }
        $lastReason = "API status: $($apiHealth.status); TTS status: $($ttsHealth.status). Waiting for model startup..."
    } catch {
        $elapsed = [int]((Get-Date) - $started).TotalSeconds
        $lastReason = "Models are still loading, this is normal ($elapsed s of $TimeoutSeconds s). Slow? Run: docker compose logs --tail 20"
    }

    Write-Host $lastReason -ForegroundColor DarkYellow
    Start-Sleep -Seconds 5
}

if (-not $ready) {
    Write-Host "Timed out waiting for services. Recent Compose logs:" -ForegroundColor Red
    & docker @composeArgs logs --tail 40
    throw "Services did not all become ready within $TimeoutSeconds seconds."
}

Write-Host "" 
Write-Host "ALL SERVICES READY" -ForegroundColor Green
Write-Host "API:  http://127.0.0.1:8000"
Write-Host "ASR:  http://127.0.0.1:9001"
Write-Host "LLM:  http://127.0.0.1:9002"
Write-Host "TTS:  http://127.0.0.1:9003"
Write-Host "You can now run: python client/live.py --file .\samples\sample-6.mp4 --no-play"
