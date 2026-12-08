# Setup + smoke test + full size-ladder readout, logged to results\run.log.
# Launch: powershell -ExecutionPolicy Bypass -File .\run-all.ps1
$root = $PSScriptRoot
New-Item -ItemType Directory -Force "$root\results" | Out-Null
$log = "$root\results\run.log"
Start-Transcript -Path $log -Append
try {
    & powershell -ExecutionPolicy Bypass -File "$root\setup.ps1"
    if ($LASTEXITCODE -ne 0) { throw "setup failed (exit $LASTEXITCODE)" }
    $env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'therock' }) -join ';'
    $vpy = "$root\venv\Scripts\python.exe"
    Set-Location $root
    & $vpy -u readout.py --smoke 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$root\results\python.log" -Append
    if ($LASTEXITCODE -ne 0) { throw "smoke test failed (exit $LASTEXITCODE)" }
    & $vpy -u readout.py 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$root\results\python.log" -Append
    if ($LASTEXITCODE -ne 0) { throw "full run failed (exit $LASTEXITCODE)" }
    Write-Host "`nALL DONE"
} catch {
    Write-Host "`nSTOPPED: $_"
} finally {
    Stop-Transcript
}
