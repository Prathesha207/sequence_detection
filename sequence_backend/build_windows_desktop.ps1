[CmdletBinding()]
param(
  [ValidateSet('cpu', 'cuda', 'auto')]
  [string]$Acceleration = 'auto',
  [switch]$SkipPyInstaller
)

# Produces a self-contained 64-bit Windows NSIS installer. Run this on a
# 64-bit Windows machine: PyInstaller and PyTorch must be built natively.
$ErrorActionPreference = 'Continue'
$BackendDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FrontendDir = Join-Path (Split-Path -Parent $BackendDir) 'sequence_frontend'
$ReleaseVenv = if (Test-Path (Join-Path $BackendDir '.venv')) {
  Join-Path $BackendDir '.venv'
} else {
  Join-Path $BackendDir '.venv-release'
}
$Python = $null
$ExistingVenvPy = Join-Path $ReleaseVenv 'Scripts\python.exe'
if (Test-Path $ExistingVenvPy) {
  $Python = $ExistingVenvPy
}
if (-not $Python) {
  foreach ($cand in @("$env:LocalAppData\Programs\Python\Python310\python.exe", "$env:LocalAppData\Programs\Python\Python312\python.exe", "C:\Python310\python.exe")) {
    if (Test-Path $cand) { $Python = $cand; break }
  }
}
if (-not $Python) {
  $pyCmd = Get-Command py -ErrorAction SilentlyContinue
  if ($pyCmd) {
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
      foreach ($mv in @('3.10', '3.11', '3.12')) {
        $p = & $pyCmd.Source "-$mv" -c "import sys; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $p -and (Test-Path ($p | Select-Object -First 1).ToString().Trim())) {
          $Python = ($p | Select-Object -First 1).ToString().Trim()
          break
        }
      }
    } finally { $ErrorActionPreference = $prevEap }
  }
}
if (-not $Python) {
  $PythonCmd = Get-Command python -ErrorAction SilentlyContinue
  if ($PythonCmd) { $Python = $PythonCmd.Source }
}
if (-not $Python) { throw 'Python was not found in PATH. Please install Python 3.10 and add it to PATH.' }

if (-not [Environment]::Is64BitOperatingSystem) { throw 'A 64-bit Windows host is required.' }
if (-not (Test-Path (Join-Path $FrontendDir 'package.json'))) { throw 'sequence_frontend must be beside sequence_backend.' }

$IsFreshVenv = $false
if (-not (Test-Path $ReleaseVenv)) {
  & $Python -m venv $ReleaseVenv
  $IsFreshVenv = $true
}
$VenvPython = Join-Path $ReleaseVenv 'Scripts\python.exe'
if ($IsFreshVenv) {
  & $VenvPython -m pip install --quiet --upgrade pip setuptools wheel
}

# Auto-detect acceleration if 'auto' is specified
if ($Acceleration -eq 'auto') {
  $HasNvidia = $false
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try {
    $SmiOutput = & nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>$null
    if ($LASTEXITCODE -eq 0 -and $null -ne $SmiOutput) {
      $HasNvidia = $true
      Write-Host "nvidia-smi detected NVIDIA GPU(s): $SmiOutput"
    }
  } finally { $ErrorActionPreference = $prevEap }
  if (-not $HasNvidia) {
    $NvidiaGpus = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object { $_.Name -match "NVIDIA" }
    if ($null -ne $NvidiaGpus -and @($NvidiaGpus).Count -gt 0) {
      $HasNvidia = $true
      Write-Host "WMI detected NVIDIA GPU: $(($NvidiaGpus | Select-Object -First 1).Name)"
    }
  }
  $Acceleration = if ($HasNvidia) { 'cuda' } else { 'cpu' }
}

# 1. Verify / Install PyTorch 2.11.0 + TorchVision 0.26.0 FIRST
$TorchCudaOk = try {
  & $VenvPython -c "import torch, torchvision, importlib.metadata as md; _=md.version('torchvision'); assert torch.__version__.startswith('2.11.0') and torch.cuda.is_available(); t=torch.ones((1,), device='cuda:0'); assert (t+1).item()==2; torch.cuda.synchronize(0); print('CUDA_OK:' + torch.__version__)" 2>$null
} catch { $null }

$TorchCpuOk = try {
  & $VenvPython -c "import torch, torchvision, importlib.metadata as md; _=md.version('torchvision'); assert torch.__version__.startswith('2.11.0'); print('CPU_OK:' + torch.__version__)" 2>$null
} catch { $null }

if ($Acceleration -eq 'cuda') {
  if ($TorchCudaOk -like 'CUDA_OK:*') {
    Write-Host "Operational CUDA PyTorch 2.11.0 already installed: $($TorchCudaOk.Substring(8))"
  } else {
    $TorchIndex = if ($env:PYTORCH_CUDA_INDEX) { $env:PYTORCH_CUDA_INDEX } else { 'https://download.pytorch.org/whl/cu128' }
    Write-Host "Installing CUDA PyTorch (torch==2.11.0+cu128, torchvision==0.26.0+cu128) from $TorchIndex..."
    & $VenvPython -m pip install --prefer-binary --index-url $TorchIndex torch==2.11.0+cu128 torchvision==0.26.0+cu128
    if ($LASTEXITCODE -ne 0) {
      & $VenvPython -m pip install --prefer-binary --index-url $TorchIndex torch==2.11.0 torchvision==0.26.0
    }
    if ($LASTEXITCODE -ne 0) { throw 'Failed to install CUDA PyTorch 2.11.0+cu128.' }
    $VerifyCuda = & $VenvPython -c "import torch; assert torch.cuda.is_available(); t=torch.ones((1,), device='cuda:0'); assert (t+1).item()==2; torch.cuda.synchronize(0); print('OK')" 2>$null
    if ($VerifyCuda -ne 'OK') { throw 'Installed CUDA PyTorch 2.11.0+cu128, but CUDA kernel verification failed.' }
  }
} elseif ($Acceleration -eq 'cpu') {
  if ($TorchCpuOk -like 'CPU_OK:*' -and $TorchCpuOk -notmatch 'cu') {
    Write-Host "CPU PyTorch 2.11.0 already installed: $($TorchCpuOk.Substring(7))"
  } else {
    Write-Host 'Installing CPU-only PyTorch 2.11.0 & TorchVision 0.26.0 for CPU bundle...'
    & $VenvPython -m pip install --prefer-binary --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0 --upgrade --force-reinstall
    if ($LASTEXITCODE -ne 0) { throw 'Could not install CPU PyTorch 2.11.0 from PyTorch CPU index.' }
  }
}

# 2. Install backend + unified ML requirements + SAM2 (only when missing)
$DepsOk = try {
  & $VenvPython -c "
import importlib.util as u
pkgs = [
    'fastapi', 'uvicorn', 'sqlalchemy', 'depthai', 'imageio_ffmpeg', 'PyInstaller',
    'ultralytics', 'cv2', 'mediapipe', 'yaml', 'timm', 'transformers', 'tokenizers',
    'accelerate', 'qwen_vl_utils', 'av', 'safetensors', 'huggingface_hub',
    'scipy', 'sklearn', 'openpyxl', 'PIL'
]
print('OK' if all(u.find_spec(p) is not None for p in pkgs) else 'MISSING')
" 2>$null
} catch { 'MISSING' }

$ReqFile = Join-Path $BackendDir 'requirements.txt'
if ($DepsOk -ne 'OK' -and (Test-Path $ReqFile)) {
  if ($Acceleration -eq 'cuda') {
    & $VenvPython -m pip install --prefer-binary -r $ReqFile
  } else {
    $FilteredReq = Join-Path $env:TEMP 'sop_build_req_cpu.txt'
    Get-Content $ReqFile | Where-Object { $_ -notmatch '^\s*(--extra-index-url|torch==|torchvision==)' } | Set-Content -Path $FilteredReq -Encoding UTF8
    & $VenvPython -m pip install --prefer-binary -r $FilteredReq
    Remove-Item -LiteralPath $FilteredReq -Force -ErrorAction SilentlyContinue
  }
  if ($LASTEXITCODE -ne 0) { throw 'Failed to install backend requirements.txt.' }
} else {
  Write-Host 'Backend and ML dependencies already installed.'
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
  throw 'git is required to install sam2.'
}
& $VenvPython -c "import sam2" 2>$null
if ($LASTEXITCODE -ne 0) {
  $env:SAM2_BUILD_CUDA = '0'
  & $VenvPython -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
  if ($LASTEXITCODE -ne 0) { throw 'Failed to install sam2.' }
} else {
  Write-Host 'sam2 already installed.'
}
$OcvOk = & $VenvPython -c "import cv2, importlib.metadata as md; names = {d.metadata.get('Name','').lower(): d.version for d in md.distributions()}; print('OK' if ('opencv-contrib-python' not in names and names.get('opencv-python')=='4.13.0.92') else 'FIX')" 2>$null
if ($OcvOk -ne 'OK') {
  & $VenvPython -m pip uninstall -y opencv-contrib-python 2>$null | Out-Null
  & $VenvPython -m pip install --force-reinstall --no-deps opencv-python==4.13.0.92
  if ($LASTEXITCODE -ne 0) { throw 'Failed to install opencv-python==4.13.0.92.' }
}

# 3. Install bundled sop_sequence wheel
$WhlDir = Join-Path $BackendDir 'app\ml\whl'
$SearchRoot = if (Test-Path $WhlDir) { $WhlDir } else { Join-Path $BackendDir 'app\ml' }
$SopWheel = Get-ChildItem -Path $SearchRoot -Filter 'sop_sequence-*.whl' -Recurse |
  Sort-Object {
    if ($_.Name -match 'sop_sequence-([0-9]+(\.[0-9]+)*)') {
      try { [System.Version]$matches[1] } catch { [System.Version]'0.0.0' }
    } else {
      [System.Version]'0.0.0'
    }
  } -Descending | Select-Object -First 1
if (-not $SopWheel) { throw 'The bundled sop_sequence wheel is missing from app\ml\whl.' }

$TargetWhlVer = if ($SopWheel.Name -match 'sop_sequence-([0-9]+(\.[0-9]+)*)') { $matches[1] } else { '' }
$InstalledSopVer = try { & $VenvPython -c "import importlib.metadata as md, sop_sequence; from sop_sequence import infer, train; print(md.version('sop-sequence'))" 2>$null } catch { '' }
if (-not $TargetWhlVer -or ($InstalledSopVer -ne $TargetWhlVer)) {
  & $VenvPython -m pip install --prefer-binary --no-deps --force-reinstall --no-cache-dir $SopWheel.FullName
  if ($LASTEXITCODE -ne 0) { throw "Failed to install $($SopWheel.Name)." }
} else {
  Write-Host "Bundled sop_sequence ($InstalledSopVer) already installed."
}

if (-not $SkipPyInstaller -or -not (Test-Path (Join-Path $BackendDir 'dist\backend\backend.exe'))) {
  Push-Location $BackendDir
  try {
    Remove-Item -LiteralPath (Join-Path $BackendDir 'build') -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath (Join-Path $BackendDir 'dist') -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath (Join-Path $BackendDir 'backend.spec') -Force -ErrorAction SilentlyContinue

    $PyInstallerArgs = @(
      '--noconfirm', '--clean', '--onedir', '--name', 'backend', 'run.py'
    )
    foreach ($dataFolder in @('app/ml/config', 'app/ml/weights', 'app/ml/model')) {
      if (Test-Path (Join-Path $BackendDir $dataFolder)) {
        $PyInstallerArgs += @('--add-data', "$dataFolder;$dataFolder")
      }
    }
    $PyInstallerArgs += @(
      '--copy-metadata', 'torchvision',
      '--copy-metadata', 'ultralytics',
      '--copy-metadata', 'timm',
      '--copy-metadata', 'transformers',
      '--copy-metadata', 'tokenizers',
      '--copy-metadata', 'accelerate',
      '--copy-metadata', 'safetensors',
      '--copy-metadata', 'huggingface_hub',
      '--copy-metadata', 'scikit-learn',
      '--copy-metadata', 'sop-sequence',
      '--collect-all', 'app', '--collect-all', 'fastapi', '--collect-all', 'starlette', '--collect-all', 'uvicorn',
      '--collect-all', 'sqlalchemy', '--collect-all', 'cv2', '--collect-all', 'torch', '--collect-all', 'torchvision',
      '--collect-all', 'ultralytics', '--collect-all', 'depthai',
      '--collect-all', 'av', '--collect-all', 'mediapipe',
      '--collect-all', 'scipy', '--collect-all', 'sklearn', '--collect-all', 'imageio_ffmpeg',
      '--collect-all', 'timm', '--collect-all', 'transformers', '--collect-all', 'tokenizers', '--collect-all', 'accelerate',
      '--collect-all', 'qwen_vl_utils', '--collect-all', 'safetensors', '--collect-all', 'huggingface_hub',
      '--collect-all', 'sam2', '--collect-all', 'hydra', '--collect-all', 'omegaconf', '--collect-all', 'iopath',
      '--collect-all', 'supervision', '--collect-all', 'pycocotools',
      '--collect-all', 'openpyxl', '--collect-all', 'sop_sequence'
    )
    $env:YOLO_AUTOINSTALL = 'false'
    & $VenvPython -m PyInstaller @PyInstallerArgs
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }
  } finally { Pop-Location }
} else {
  Write-Host 'Reusing existing dist\backend...'
}

$IconIco = Join-Path $FrontendDir 'public\icon.ico'
if (-not (Test-Path $IconIco)) {
  & $VenvPython (Join-Path $FrontendDir 'public\generate_icons.py')
}

$BackendDist = Join-Path $BackendDir 'dist\backend'
if (Test-Path $BackendDist) {
  Write-Host 'Optimizing dist\backend by removing non-runtime development files...'
  Get-ChildItem -Path $BackendDist -Recurse -Include *.lib, *.pdb, *.exp, *.a -File | Remove-Item -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\torch\include') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\torch\testing') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\torch\test') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\torch\bin') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\jaxlib') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\psycopg2_binary.libs') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\hf_xet') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\_polars_runtime_32') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\app\ml\output') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -LiteralPath (Join-Path $BackendDist '_internal\app\unused') -Recurse -Force -ErrorAction SilentlyContinue
}

Push-Location $FrontendDir
try {
  Remove-Item -LiteralPath (Join-Path $FrontendDir 'dist_app\win-unpacked') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\*.nsis.7z*') -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\Sequence-Detection*') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\Sequence-AI*') -Recurse -Force -ErrorAction SilentlyContinue

  if (-not (Test-Path (Join-Path $FrontendDir 'node_modules'))) {
    & npm.cmd ci --include=optional
    if ($LASTEXITCODE -ne 0) {
      Write-Host 'npm ci failed, falling back to npm install...'
      & npm.cmd install --include=optional
    }
  }
  & npm.cmd run package:win:x64
  if ($LASTEXITCODE -ne 0) { throw 'electron-builder NSIS packaging failed.' }
} finally { Pop-Location }

Write-Host "Installer ready in $FrontendDir\dist_app"
