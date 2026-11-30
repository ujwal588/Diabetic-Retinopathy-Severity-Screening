$sessionFile = Join-Path (Join-Path $env:TEMP "retinascreen-local") "session.json"
if (-not (Test-Path $sessionFile)) { Write-Host "No RetinaScreen session was found."; exit 0 }
$session = Get-Content $sessionFile -Raw | ConvertFrom-Json
foreach ($processId in @($session.tunnelProcessId, $session.apiProcessId)) {
    if ($processId) { Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue }
}
Remove-Item $sessionFile -Force
Write-Host "Stopped the RetinaScreen API and tunnel."
