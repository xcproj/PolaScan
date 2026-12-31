# Build the standalone Windows app into dist\PolaScan\, with its licences, and zip it for a release
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python -m pip install -q -e .[dev]
if ($LASTEXITCODE) { throw "pip install failed" }
# via python -m: the venv's pyinstaller.exe launcher stops working when the folder is moved
.\.venv\Scripts\python -m PyInstaller --noconfirm --clean PolaScan.spec
if ($LASTEXITCODE) { throw "PyInstaller failed" }
.\.venv\Scripts\python tools\package.py
if ($LASTEXITCODE) { throw "Packaging failed" }
Write-Host "Built: $PSScriptRoot\dist\PolaScan\PolaScan.exe"
