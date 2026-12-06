# Build llama-tui.exe for Windows x64. Run from the repo root.
# Needs Python 3.9+ (as `python`) and internet access for pip.
$ErrorActionPreference = "Stop"

python -m pip install --upgrade pip pyinstaller
python -m PyInstaller --noconfirm --onefile --name llama-tui `
    --paths . --collect-all textual --collect-all rich `
    run_llama_tui.py

Write-Host "built: dist\llama-tui.exe"
Write-Host "run it with:  .\dist\llama-tui.exe [backend_url]"