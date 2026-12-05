<#
Uninstall llama-tui on Windows.

  .\uninstall.ps1            remove pip/pipx copies, keep settings
  .\uninstall.ps1 -Purge     also delete the settings folder

The single-file llama-tui.exe install is just one file: delete the exe
itself and nothing else is left.
#>
param([switch]$Purge)

$ErrorActionPreference = "SilentlyContinue"

$cfg = Join-Path $env:USERPROFILE ".config\llama-tui"

if (Get-Command pipx -ErrorAction SilentlyContinue) {
    pipx uninstall llama-tui 2>$null | Out-Null
}
python -m pip uninstall -y llama-tui 2>$null | Out-Null

if ($Purge) {
    if (Test-Path $cfg) {
        Remove-Item -Recurse -Force $cfg
        Write-Host "removed settings: $cfg"
    }
} elseif (Test-Path $cfg) {
    Write-Host "settings kept at $cfg (rerun with -Purge to delete)"
}

Write-Host "uninstalled. If you use the single-file llama-tui.exe, delete that file too."