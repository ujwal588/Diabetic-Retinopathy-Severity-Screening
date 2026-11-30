$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = (Get-Command python -ErrorAction Stop).Source
$cloudflared = (Get-Command cloudflared -ErrorAction Stop).Source
$checkpoint = Join-Path $root "artifacts\checkpoints\best_model.pt"
if (-not (Test-Path $checkpoint)) { throw "The trained model is missing at $checkpoint" }

& $python -c "import fastapi, uvicorn"
if ($LASTEXITCODE -ne 0) {
    & $python -m pip install -r (Join-Path $root "requirements-api.txt")
    if ($LASTEXITCODE -ne 0) { throw "Could not install the small API dependencies." }
}

$tempRoot = Join-Path $env:TEMP "retinascreen-local"
New-Item -ItemType Directory -Force -Path $tempRoot | Out-Null
$apiOut = Join-Path $tempRoot "api.out.log"
$apiErr = Join-Path $tempRoot "api.err.log"
$tunnelOut = Join-Path $tempRoot "tunnel.out.log"
$tunnelErr = Join-Path $tempRoot "tunnel.err.log"
$apiKey = [Convert]::ToBase64String([Security.Cryptography.RandomNumberGenerator]::GetBytes(32)).TrimEnd('=').Replace('+','-').Replace('/','_')
$env:RETINASCREEN_API_KEY = $apiKey
$apiProcess = Start-Process -FilePath $python -ArgumentList @("-m","uvicorn","local_api:app","--host","127.0.0.1","--port","8765") -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $apiOut -RedirectStandardError $apiErr
Remove-Item Env:RETINASCREEN_API_KEY
$ready = $false
for ($i = 0; $i -lt 45; $i++) {
    Start-Sleep -Seconds 1
    try {
        $health = Invoke-RestMethod "http://127.0.0.1:8765/health" -TimeoutSec 2
        if ($health.status -eq "ready") { $ready = $true; break }
    } catch {}
    if ($apiProcess.HasExited) { break }
}
if (-not $ready) {
    if (-not $apiProcess.HasExited) { Stop-Process -Id $apiProcess.Id -Force }
    $detail = if (Test-Path $apiErr) { Get-Content $apiErr -Tail 15 | Out-String } else { "No API log was created." }
    throw "The local model API did not start. $detail"
}
$tunnelProcess = Start-Process -FilePath $cloudflared -ArgumentList @("tunnel","--no-autoupdate","--url","http://127.0.0.1:8765") -WindowStyle Hidden -PassThru -RedirectStandardOutput $tunnelOut -RedirectStandardError $tunnelErr
$tunnelUrl = $null
for ($i = 0; $i -lt 45; $i++) {
    Start-Sleep -Seconds 1
    $logs = ((Get-Content $tunnelOut -Raw -ErrorAction SilentlyContinue) + [Environment]::NewLine + (Get-Content $tunnelErr -Raw -ErrorAction SilentlyContinue))
    if ($logs -match "https://[a-z0-9-]+\.trycloudflare\.com") { $tunnelUrl = $Matches[0]; break }
    if ($tunnelProcess.HasExited) { break }
}
if (-not $tunnelUrl) {
    Stop-Process -Id $tunnelProcess.Id -Force -ErrorAction SilentlyContinue
    Stop-Process -Id $apiProcess.Id -Force -ErrorAction SilentlyContinue
    $detail = if (Test-Path $tunnelErr) { Get-Content $tunnelErr -Tail 15 | Out-String } else { "No tunnel log was created." }
    throw "Could not create a Cloudflare Quick Tunnel. $detail"
}
@{ apiProcessId = $apiProcess.Id; tunnelProcessId = $tunnelProcess.Id; apiKey = $apiKey; tunnelUrl = $tunnelUrl } | ConvertTo-Json | Set-Content (Join-Path $tempRoot "session.json")
$page = "https://ujwal588.github.io/Diabetic-Retinopathy-Severity-Screening/"
$openUrl = $page + "?api=" + [Uri]::EscapeDataString($tunnelUrl) + "&key=" + [Uri]::EscapeDataString($apiKey)
Write-Host "RetinaScreen local model is ready." -ForegroundColor Green
Write-Host "Cloudflare temporary connection: $tunnelUrl"
Write-Host "Opening the GitHub Pages website with this session connected."
Write-Host "Keep this computer online while screening is in use."
Start-Process $openUrl
