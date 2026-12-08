# J-lens v4: edits at the landmark token, early layers.
# Launch: powershell -ExecutionPolicy Bypass -File .\run-v4.ps1
# Output: .\results_v4\ (report.txt is the headline table)
$root = $PSScriptRoot
Set-Location $root
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'therock' }) -join ';'
& "$root\venv\Scripts\python.exe" -u patch_v4.py 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$root\results_v4_console.log"
