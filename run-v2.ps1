# J-lens v2: 31 two-hop prompts + 12 one-hop controls on Qwen3 1.7B/4B/8B/14B.
# Launch: powershell -ExecutionPolicy Bypass -File .\run-v2.ps1
# Output: .\results_v2\ (report.txt is the headline table)
$root = $PSScriptRoot
Set-Location $root
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'therock' }) -join ';'
& "$root\venv\Scripts\python.exe" -u readout_v2.py 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$root\results_v2_console.log"
