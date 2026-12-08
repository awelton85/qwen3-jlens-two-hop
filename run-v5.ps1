# J-lens v5: attention heads at the hand-off.
# Launch: powershell -ExecutionPolicy Bypass -File .\run-v5.ps1
# Output: .\results_v5\ (report.txt is the headline table)
$root = $PSScriptRoot
Set-Location $root
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'therock' }) -join ';'
& "$root\venv\Scripts\python.exe" -u heads_v5.py 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$root\results_v5_console.log"
