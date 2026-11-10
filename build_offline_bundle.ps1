# Build a folder you can copy (USB drive, network share) to a computer with NO internet.
# Run this on a computer that has internet and a working cubic.ai install.
#
#   powershell -ExecutionPolicy Bypass -File .\build_offline_bundle.ps1
#   powershell -ExecutionPolicy Bypass -File .\build_offline_bundle.ps1 -OllamaInstaller "C:\path\OllamaSetup.exe" -PythonInstaller "C:\path\python-3.12.7-amd64.exe"
#
# The bundle holds: the app, every Python package as an installable wheel, the AI models (~9 GB),
# and optionally the Ollama and Python installers. On the other computer, run install_offline.ps1.
param(
    [string]$Out = "offline_bundle",
    [string]$OllamaInstaller = "",
    [string]$PythonInstaller = "",
    [switch]$SkipWheels,    # do not download the Python packages (they need internet)
    [switch]$SkipModels     # do not copy the AI models (~9 GB)
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = @(".venv\Scripts\python.exe", "docvqa_env\Scripts\python.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $python) { Write-Host "No Python environment found next to this script." -ForegroundColor Red; exit 1 }

New-Item -ItemType Directory -Force $Out | Out-Null
$appFiles = @(
    "app_backend.py", "agentic_graph.py", "qdrant_vault.py", "process_backend.py", "process_audio.py", "process_office.py",
    "speech.py", "auth.py", "manage_users.py", "make_cert.py", "offline.py", "hardware_profile.py", "package_models.py",
    "verify_install.py", "metrics.py", "evaluate.py", "build_eval_set.py", "check_qa.py", "e2e_server.py", "e2e_browser.py",
    "frontend_quietly.html", "start_all.ps1", "stop_all.ps1", "start_ollama_lowpower.ps1", "install_offline.ps1",
    "requirements.txt", "requirements-dev.txt", "requirements.lock.txt", "DEPLOY.md", "Modelfile.sovereign", "sample_invoice.pdf"
)
Write-Host "1/4  Copying the app" -ForegroundColor Cyan
foreach ($f in $appFiles) {
    if (Test-Path $f) { Copy-Item $f $Out -Force } else { Write-Host "     (skipped, not found: $f)" -ForegroundColor DarkYellow }
}
if (Test-Path "qa_checks") { Copy-Item "qa_checks" $Out -Recurse -Force }
if (Test-Path "assets") { Copy-Item "assets" $Out -Recurse -Force }   # the cubic.ai logo files the web page needs

if (-not $SkipWheels) {
    Write-Host "2/4  Downloading Python packages (needs internet)" -ForegroundColor Cyan
    & $python -m pip download -r requirements.txt -d "$Out\wheels" --no-cache-dir
    if ($LASTEXITCODE -ne 0) { Write-Host "pip download failed." -ForegroundColor Red; exit 1 }
} else { Write-Host "2/4  Skipping Python packages" -ForegroundColor DarkYellow }
(& $python -c "import sys; print('%d.%d' % sys.version_info[:2])") | Set-Content "$Out\PYTHON_VERSION.txt"

if (-not $SkipModels) {
    Write-Host "3/4  Copying the AI models (about 9 GB, a few minutes)" -ForegroundColor Cyan
    & $python package_models.py export --out "$Out\models"
    if ($LASTEXITCODE -ne 0) { Write-Host "Model export failed." -ForegroundColor Red; exit 1 }
} else { Write-Host "3/4  Skipping AI models" -ForegroundColor DarkYellow }

Write-Host "4/4  Installers and checksums" -ForegroundColor Cyan
if ($OllamaInstaller -and (Test-Path $OllamaInstaller)) { Copy-Item $OllamaInstaller "$Out\OllamaSetup.exe" -Force }
elseif ($OllamaInstaller) { Write-Host "     Ollama installer not found: $OllamaInstaller" -ForegroundColor DarkYellow }
if ($PythonInstaller -and (Test-Path $PythonInstaller)) { Copy-Item $PythonInstaller "$Out\$(Split-Path $PythonInstaller -Leaf)" -Force }
elseif ($PythonInstaller) { Write-Host "     Python installer not found: $PythonInstaller" -ForegroundColor DarkYellow }

# Checksums for everything except the models (those are verified with: package_models.py import --verify)
$root = (Resolve-Path $Out).Path
Get-ChildItem $root -Recurse -File | Where-Object { $_.FullName -notlike "*\models\*" -and $_.Name -ne "SHA256SUMS.txt" } | ForEach-Object {
    "{0}  {1}" -f (Get-FileHash $_.FullName -Algorithm SHA256).Hash, $_.FullName.Substring($root.Length + 1)
} | Set-Content "$root\SHA256SUMS.txt"

$size = (Get-ChildItem $root -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
Write-Host ""
Write-Host ("Bundle ready: {0}  ({1:N1} GB)" -f $root, $size) -ForegroundColor Green
Write-Host "Copy that whole folder to the other computer, then run install_offline.ps1 inside it."
