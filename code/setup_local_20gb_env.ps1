[CmdletBinding()]
param(
    [switch]$Recreate
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root ".venv"
$pythonLauncher = Get-Command python -ErrorAction Stop

if ($Recreate -and (Test-Path -LiteralPath $venv)) {
    throw "Refusing to delete existing $venv automatically. Remove it manually only after verifying it is disposable."
}

if (-not (Test-Path -LiteralPath $venv)) {
    & $pythonLauncher.Source -m venv $venv
}

$python = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Virtual environment Python was not created: $python"
}

& $python -m pip install --upgrade pip setuptools wheel

# Match the server protocol's CUDA/PyTorch family. The local RTX 4060 uses the
# same CUDA 12.1 wheel family; the NVIDIA driver is backward compatible.
& $python -m pip install `
    "torch==2.3.1+cu121" `
    "torchvision==0.18.1+cu121" `
    "torchaudio==2.3.1+cu121" `
    --index-url https://download.pytorch.org/whl/cu121

& $python -m pip install -r (Join-Path $root "requirements-local-20gb.txt")

& $python -c "import torch, numpy, pandas, sklearn, einops, focal_loss; print('python=', __import__('sys').executable); print('torch=', torch.__version__); print('cuda=', torch.cuda.is_available()); print('cuda_version=', torch.version.cuda); print('gpu=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('bf16=', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

Write-Host "PASS: local R1 environment is ready at $venv"
