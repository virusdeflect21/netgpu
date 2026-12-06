$ErrorActionPreference = 'Stop'
py -3 -m pip install --upgrade pip
py -3 -m pip install .
Write-Host 'NetGPU installed. The remote client does not require local CUDA. GUI: py -3 -m netgpu.gui'
