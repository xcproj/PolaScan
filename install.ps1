# Install the built app (dist\PolaScan) for this user: %LOCALAPPDATA%\Programs\PolaScan + Start-menu and
# Desktop shortcuts. Run .\build_exe.ps1 first. Re-running updates the installed copy in place.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$src = Join-Path $PSScriptRoot "dist\PolaScan"
if (-not (Test-Path (Join-Path $src "PolaScan.exe"))) { throw "Build first: .\build_exe.ps1" }
$dest = Join-Path $env:LOCALAPPDATA "Programs\PolaScan"

Get-Process PolaScan -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$dest*" } |
    Stop-Process -Force -Confirm:$false
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
Copy-Item -Recurse $src $dest

$shell = New-Object -ComObject WScript.Shell
$exe = Join-Path $dest "PolaScan.exe"
$places = @((Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"), [Environment]::GetFolderPath("Desktop"))
foreach ($dir in $places) {
    $lnk = $shell.CreateShortcut((Join-Path $dir "PolaScan.lnk"))
    $lnk.TargetPath = $exe
    $lnk.WorkingDirectory = $dest
    $lnk.IconLocation = "$exe,0"
    $lnk.Description = "Scans a handful of Polaroids at once"
    $lnk.Save()
}
Write-Host "Installed: $exe (Start menu + Desktop shortcuts)"
