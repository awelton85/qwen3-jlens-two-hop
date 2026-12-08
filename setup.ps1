# J-lens lab setup. Run from PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
# Creates a venv, installs ROCm PyTorch for the RX 7800 XT (gfx1101), the jlens
# library and transformers, then checks the GPU. Safe to re-run.
$ErrorActionPreference = 'Continue'  # native-command stderr must not abort; exit codes are checked explicitly
$root = $PSScriptRoot
Set-Location $root

# 1. Find Python 3.12 (AMD's Windows torch wheels target 3.12)
$py = $null
$cands = @('py -3.12', 'python3.12', 'python')
foreach ($p in @("$env:LOCALAPPDATA\Programs\Python\Python312\python.exe", 'C:\Python312\python.exe')) {
    if ((Test-Path $p) -and ($p -notmatch ' ')) { $cands = @($p) + $cands }
}
foreach ($c in $cands) {
    try {
        $v = & cmd /c "$c --version 2>&1"
        if ($v -match 'Python 3\.12') { $py = $c; break }
    } catch {}
}
if (-not $py) { Write-Host 'Python 3.12 not found.'; exit 1 }
Write-Host "Using $py ($v)"

# 2. venv
if (-not (Test-Path "$root\venv\Scripts\python.exe")) { cmd /c "$py -m venv `"$root\venv`"" }
$vpy = "$root\venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip

# 3. ROCm PyTorch: AMD release index first, TheRock nightlies as fallback
cmd /c "`"$vpy`" -c `"import torch`" >nul 2>&1"
if ($LASTEXITCODE -ne 0) {
    & $vpy -m pip install --index-url https://repo.amd.com/rocm/whl/gfx110X-dgpu/ torch
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'Release index failed; trying TheRock nightlies.'
        & $vpy -m pip install --pre --index-url https://rocm.nightlies.amd.com/v2/gfx110X-all/ torch
    }
    if ($LASTEXITCODE -ne 0) { Write-Host 'Could not install ROCm torch. Send me the output.'; exit 1 }
}

# 4. jlens library + deps (unzip the downloaded repo once)
# Uses a local copy if present (jacobian-lens-main.zip from github.com/anthropics/jacobian-lens), else installs from GitHub.
if ((-not (Test-Path "$root\jacobian-lens-main")) -and (Test-Path "$root\jacobian-lens-main.zip")) { Expand-Archive "$root\jacobian-lens-main.zip" -DestinationPath $root }
if (Test-Path "$root\jacobian-lens-main") { & $vpy -m pip install -e "$root\jacobian-lens-main" accelerate safetensors } else { & $vpy -m pip install "git+https://github.com/anthropics/jacobian-lens" accelerate safetensors }
if ($LASTEXITCODE -ne 0) { Write-Host 'jlens install failed.'; exit 1 }

# 5. Check (keeps TheRock's llama.cpp runtime off PATH so it can't collide)
$env:PATH = ($env:PATH -split ';' | Where-Object { $_ -notmatch 'therock' }) -join ';'
& $vpy -c "import torch, transformers, jlens; print('torch', torch.__version__, '| transformers', transformers.__version__); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE (will run on CPU)')"
Write-Host "`nDone. Next: venv\Scripts\python.exe readout.py --smoke"
