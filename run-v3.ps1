# J-lens v3: causal test of the bridge concept (activation patching / lens-direction steering).
# Launch: powershell -ExecutionPolicy Bypass -File .\run-v3.ps1
# Output: .\results_v3\ (report.txt is the headline table)
$root = $PSScriptRoot
Set-Location $root
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'therock' }) -join ';'
& "$root\venv\Scripts\python.exe" -u patch_v3.py 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath "$root\results_v3_console.log"
