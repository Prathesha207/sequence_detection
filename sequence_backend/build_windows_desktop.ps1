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
$DepsOk = try { (& $VenvPython (Join-Path $BackendDir 'build_pyinstaller.py') --check-deps 2>$null) } catch { 'MISSING' }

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
  & $VenvPython (Join-Path $BackendDir 'build_pyinstaller.py') --build
  if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }
} else {
  Write-Host 'Reusing existing dist\backend...'
  & $VenvPython (Join-Path $BackendDir 'build_pyinstaller.py') --optimize-only
}

$IconIco = Join-Path $FrontendDir 'public\icon.ico'
if (-not (Test-Path $IconIco)) {
  & $VenvPython (Join-Path $FrontendDir 'public\generate_icons.py')
}

$RepoRoot = Split-Path -Parent $BackendDir
$AppConfigPath = Join-Path $RepoRoot 'app.config.json'
$AppCfg = if (Test-Path $AppConfigPath) {
  try { Get-Content $AppConfigPath -Raw | ConvertFrom-Json } catch { $null }
} else { $null }
$AppName = if ($AppCfg -and $AppCfg.appName) { [string]$AppCfg.appName } else { 'Sequence Detection' }
$AppVersion = if ($AppCfg -and $AppCfg.version) { [string]$AppCfg.version } else { '1.0.0' }
$AppPublisher = if ($AppCfg -and $AppCfg.publisher) { [string]$AppCfg.publisher } else { 'Sequence-Detection' }
$AppSlug = (($AppName.ToLower() -replace '[^a-z0-9]+', '-').Trim('-'))
if (-not $AppSlug) { $AppSlug = 'sequence-detection' }

Push-Location $FrontendDir
try {
  Remove-Item -LiteralPath (Join-Path $FrontendDir 'dist_app\win-unpacked') -Recurse -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\*.nsis.7z*') -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\*.exe') -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\*.bin') -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\*.zip') -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\*.blockmap') -Force -ErrorAction SilentlyContinue
  Remove-Item -Path (Join-Path $FrontendDir 'dist_app\*.yml') -Force -ErrorAction SilentlyContinue

  if (-not (Test-Path (Join-Path $FrontendDir 'node_modules'))) {
    & npm.cmd ci --include=optional
    if ($LASTEXITCODE -ne 0) {
      Write-Host 'npm ci failed, falling back to npm install...'
      & npm.cmd install --include=optional
    }
  }

  if ($Acceleration -eq 'cuda') {
    # 32-bit makensis.exe cannot mmap single >2 GiB CUDA archives; use Inno Setup (DiskSpanning) or portable ZIP64.
    $IsccExe = $null
    $isccCmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($isccCmd) { $IsccExe = $isccCmd.Source }
    if (-not $IsccExe) {
      foreach ($cand in @(
        'C:\Program Files (x86)\Inno Setup 6\ISCC.exe',
        'C:\Program Files\Inno Setup 6\ISCC.exe',
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
      )) {
        if (Test-Path $cand) { $IsccExe = $cand; break }
      }
    }

    if ($IsccExe) {
      Write-Host "CUDA build exceeds NSIS 2 GiB mmap limit; packaging win-unpacked + Inno Setup ($IsccExe)..."
      & npm.cmd run package:win:dir:x64
      if ($LASTEXITCODE -ne 0) { throw 'electron-builder win-unpacked packaging failed.' }
      $OutputBase = "$AppName-$AppVersion-win-x64-cuda-setup"
      & $IsccExe `
        "/DMyAppName=$AppName" `
        "/DMyAppVersion=$AppVersion" `
        "/DMyAppPublisher=$AppPublisher" `
        "/DMyAppExeName=$AppSlug.exe" `
        "/DMyOutputBase=$OutputBase" `
        (Join-Path $FrontendDir 'installer.iss')
      if ($LASTEXITCODE -ne 0) { throw 'Inno Setup CUDA installer compilation failed.' }
    } else {
      Write-Host 'CUDA build exceeds NSIS 2 GiB mmap limit and Inno Setup 6 (ISCC.exe) was not found.'
      Write-Host 'Packaging portable ZIP64 + win-unpacked instead (install Inno Setup 6 for setup.exe)...'
      & npm.cmd run package:win:zip:x64
      if ($LASTEXITCODE -ne 0) { throw 'electron-builder Windows ZIP packaging failed.' }
    }
  } else {
    & npm.cmd run package:win:x64
    if ($LASTEXITCODE -ne 0) { throw 'electron-builder NSIS packaging failed.' }
  }
} finally { Pop-Location }

Write-Host "Artifacts ready in $FrontendDir\dist_app"
