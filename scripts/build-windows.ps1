$ErrorActionPreference = 'Stop'
# Run from a Windows Python environment. PyInstaller does not cross-compile a Windows executable from Linux.
py -3 -m pip install --upgrade pyinstaller
py -3 -m pip install .
py -3 -m PyInstaller --noconfirm --clean --onefile --windowed --name NetGPU scripts/gui_entry.py
Write-Host 'Built dist\NetGPU.exe. This script is provided for Windows; a signed binary is not included in this source release.'
