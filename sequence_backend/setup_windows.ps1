[CmdletBinding()]
param(
    [switch]$Clean
)

# ==============================================================================
# Sequence Detection - Windows Environment Setup Script
# Configures single unified Python 3.10 .venv, CUDA 12.8 PyTorch,
# unified ML training + inference dependencies, SAM2, and frontend.
# ==============================================================================
$ErrorActionPreference = 'Continue'

# Determine directories
$BackendDir = if ($MyInvocation.MyCommand.Path) {
    Split-Path -Parent $MyInvocation.MyCommand.Path
} else {
    Get-Location
}
$ProjectRoot = Split-Path -Parent $BackendDir
$FrontendDir = Join-Path $ProjectRoot 'sequence_frontend'
$AppName = try { ((Get-Content (Join-Path $ProjectRoot 'app.config.json') -Raw | ConvertFrom-Json).appName) } catch { 'Sequence Detection' }
if (-not $AppName) { $AppName = 'Sequence Detection' }

Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "     $AppName - Automated Setup (Windows)" -ForegroundColor Cyan
Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "[SETUP] Backend Directory : $BackendDir"
Write-Host "[SETUP] Frontend Directory: $FrontendDir"
Write-Host ""

# ------------------------------------------------------------------------------
# 1. Locate and Validate Python (>= 3.10)
# ------------------------------------------------------------------------------
Write-Host "[1/7] Validating Python installation..." -ForegroundColor Yellow

function Find-ValidPython {
    # Prefer Python 3.10 first (target for unified torch 2.11.0+cu128 & ML pins)
    $preferredPaths = @(
        "$env:LocalAppData\Programs\Python\Python310\python.exe",
        "C:\Python310\python.exe"
    )
    foreach ($p in $preferredPaths) {
        if (Test-Path $p) {
            $verOut = & $p -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $verOut -match '^3\.10$') {
                return $p
            }
        }
    }

    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        foreach ($minorVer in @('3.10', '3.11', '3.12')) {
            $exeOut = & $pyLauncher.Source "-$minorVer" -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $exeOut -and (Test-Path $exeOut.Trim())) {
                return $exeOut.Trim()
            }
        }
    }

    $candidates = @('python3.10', 'python', 'python3')
    foreach ($cmdName in $candidates) {
        $cmd = Get-Command $cmdName -ErrorAction SilentlyContinue
        if ($cmd) {
            $verOut = & $cmd.Source -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $verOut -match '^(\d+)\.(\d+)') {
                $major = [int]$matches[1]
                $minor = [int]$matches[2]
                if ($major -eq 3 -and $minor -ge 10 -and $minor -le 12) {
                    return $cmd.Source
                }
            }
        }
    }

    $defaultPaths = @(
        "$env:LocalAppData\Programs\Python\Python310\python.exe",
        "$env:LocalAppData\Programs\Python\Python311\python.exe",
        "$env:LocalAppData\Programs\Python\Python312\python.exe",
        "C:\Python310\python.exe",
        "C:\Python311\python.exe",
        "C:\Python312\python.exe"
    )
    foreach ($p in $defaultPaths) {
        if (Test-Path $p) {
            $verOut = & $p -c "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $verOut -match '^(\d+)\.(\d+)') {
                $major = [int]$matches[1]
                $minor = [int]$matches[2]
                if ($major -eq 3 -and $minor -ge 10 -and $minor -le 12) {
                    return $p
                }
            }
        }
    }
    return $null
}

$Python = Find-ValidPython
if (-not $Python) {
    Write-Host "[ERROR] Python 3.10 (3.10-3.12) was not found on your system." -ForegroundColor Red
    Write-Host "Please download and install Python 3.10 from https://www.python.org/downloads/" -ForegroundColor Red
    Write-Host "Be sure to check 'Add Python to PATH' during installation." -ForegroundColor Red
    throw "Python 3.10+ not found."
}

$PyVersion = & $Python --version 2>&1
if ($PyVersion -notmatch '3\.10\.') {
    Write-Host "[WARN] Using $PyVersion ($Python). Python 3.10 is strongly recommended for the unified ML pins." -ForegroundColor Yellow
} else {
    Write-Host "[OK] Using Python: $PyVersion ($Python)" -ForegroundColor Green
}

# ------------------------------------------------------------------------------
# 2. Locate and Validate Node.js / npm
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[2/7] Validating Node.js and npm..." -ForegroundColor Yellow

$NpmCmd = (Get-Command npm.cmd -ErrorAction SilentlyContinue)
if (-not $NpmCmd) {
    $NpmCmd = (Get-Command npm -ErrorAction SilentlyContinue)
}
if (-not $NpmCmd) {
    $nodePaths = @(
        "$env:ProgramFiles\nodejs\npm.cmd",
        "${env:ProgramFiles(x86)}\nodejs\npm.cmd"
    )
    foreach ($np in $nodePaths) {
        if (Test-Path $np) {
            $NpmCmd = Get-Item $np
            break
        }
    }
}

if (-not $NpmCmd) {
    Write-Host "[ERROR] Node.js / npm was not found on your system." -ForegroundColor Red
    Write-Host "Please download and install Node.js LTS (v20+/22+) from https://nodejs.org/" -ForegroundColor Red
    throw "Node.js / npm not found."
}

$NpmExecutable = if ($NpmCmd.Source) { $NpmCmd.Source } else { $NpmCmd.FullName }
$NpmVersion = & $NpmExecutable --version 2>&1
Write-Host "[OK] Using npm: v$NpmVersion ($NpmExecutable)" -ForegroundColor Green

# ------------------------------------------------------------------------------
# 3. Configure Python Virtual Environment (.venv) & Clean Reset
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[3/7] Setting up Python virtual environment..." -ForegroundColor Yellow

$VenvDir = Join-Path $BackendDir '.venv'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'

if ($Clean) {
    Write-Host "[CLEAN] Clean setup requested. Terminating any running backend processes..." -ForegroundColor Yellow

    # 1. Stop any process listening on backend port 8000
    try {
        $PortPids = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique
        foreach ($ppid in $PortPids) {
            if ($ppid -and $ppid -gt 0) {
                Write-Host "[CLEAN] Stopping process listening on port 8000 (PID $ppid)..." -ForegroundColor Yellow
                Stop-Process -Id $ppid -Force -ErrorAction SilentlyContinue
            }
        }
    } catch {}

    # 2. Stop any Python process matching CommandLine/Path OR with loaded DLLs/PYDs from .venv
    # (catches uvicorn --reload child workers spawned via multiprocessing.spawn)
    $LockingPids = New-Object System.Collections.Generic.HashSet[int]
    $CimProcs = Get-CimInstance Win32_Process -Filter "Name like 'python%.exe' or Name='uvicorn.exe'" -ErrorAction SilentlyContinue
    foreach ($lp in $CimProcs) {
        if (($lp.ExecutablePath -like "*$BackendDir*") -or ($lp.CommandLine -like "*$BackendDir*") -or ($lp.CommandLine -like "*app.main:app*")) {
            [void]$LockingPids.Add([int]$lp.ProcessId)
        }
    }
    foreach ($proc in (Get-Process -Name "python", "pythonw", "uvicorn" -ErrorAction SilentlyContinue)) {
        try {
            if ($proc.Path -like "*$BackendDir*") {
                [void]$LockingPids.Add($proc.Id)
            } elseif ($proc.Modules | Where-Object { $_.FileName -like "*$VenvDir*" }) {
                [void]$LockingPids.Add($proc.Id)
            }
        } catch {}
    }
    foreach ($lpid in $LockingPids) {
        Write-Host "[CLEAN] Stopping locking Python process (PID $lpid)..." -ForegroundColor Yellow
        Stop-Process -Id $lpid -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 1000

    if (Test-Path $VenvDir) {
        Write-Host "[CLEAN] Removing existing virtual environment at $VenvDir..." -ForegroundColor Yellow
        Remove-Item -LiteralPath $VenvDir -Recurse -Force -ErrorAction SilentlyContinue
        if (Test-Path $VenvDir) {
            Start-Sleep -Seconds 1
            Remove-Item -LiteralPath $VenvDir -Recurse -Force -ErrorAction SilentlyContinue
        }
        if (Test-Path $VenvDir) {
            Write-Host "[ERROR] Could not fully delete $VenvDir because a file is still locked by another process." -ForegroundColor Red
            Write-Host "Please run 'taskkill /F /IM python.exe' or close any running backend terminal / IDE Python server, then re-run." -ForegroundColor Yellow
            throw "Failed to remove locked .venv directory."
        }
    }
    foreach ($oldVenvName in @('.venv-release', '.venv-linux-build', 'venv', 'env')) {
        $oldVenvPath = Join-Path $BackendDir $oldVenvName
        if (Test-Path $oldVenvPath) {
            Write-Host "[CLEAN] Removing legacy environment $oldVenvPath..." -ForegroundColor Yellow
            Remove-Item -LiteralPath $oldVenvPath -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    $FrontendDist = Join-Path $FrontendDir 'dist'
    if (Test-Path $FrontendDist) {
        Write-Host "[CLEAN] Removing existing frontend build artifacts at $FrontendDist..." -ForegroundColor Yellow
        Remove-Item -LiteralPath $FrontendDist -Recurse -Force -ErrorAction SilentlyContinue
    }
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating fresh virtual environment in $VenvDir..."
    & $Python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
        throw "Failed to create Python virtual environment."
    }
    Write-Host "Upgrading pip, setuptools, and wheel..."
    & $VenvPython -m pip install --quiet --upgrade pip setuptools wheel
} else {
    Write-Host "Reusing existing virtual environment at $VenvDir."
}

# ------------------------------------------------------------------------------
# 4. Install & Verify PyTorch + TorchVision (CUDA FIRST before requirements.txt)
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[4/7] Verifying PyTorch, torchvision, and CUDA GPU acceleration..." -ForegroundColor Yellow

$HasNvidia = $false
$ComputeCap = 0.0
$NvidiaGpus = $null

$SmiPath = "nvidia-smi"
if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $SmiCandidates = @(
        "$env:SystemRoot\System32\nvidia-smi.exe",
        "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        "${env:ProgramFiles(x86)}\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
    )
    foreach ($cand in $SmiCandidates) {
        if (Test-Path $cand) { $SmiPath = $cand; break }
    }
}
if ($SmiPath -ne "nvidia-smi" -or (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $SmiOutput = & $SmiPath --query-gpu=name,compute_cap --format=csv,noheader 2>$null
    if ($LASTEXITCODE -eq 0 -and $null -ne $SmiOutput) {
        $HasNvidia = $true
        $ComputeCaps = $SmiOutput | ForEach-Object {
            $parts = $_ -split ','
            if ($parts.Count -ge 2) { [float]$parts[1].Trim() } else { 0.0 }
        }
        if ($ComputeCaps) { $ComputeCap = ($ComputeCaps | Measure-Object -Maximum).Maximum }
        Write-Host "[GPU INFO] nvidia-smi detected NVIDIA GPU(s) with max Compute Capability: $ComputeCap" -ForegroundColor Cyan
    }
}

if (-not $HasNvidia) {
    $AllVideoControllers = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue
    $NvidiaGpus = @($AllVideoControllers) | Where-Object {
        ($_.Name -match 'NVIDIA|GeForce|Quadro|Tesla|RTX') -or
        ($_.Caption -match 'NVIDIA|GeForce|Quadro|Tesla|RTX') -or
        ($_.Description -match 'NVIDIA|GeForce|Quadro|Tesla|RTX') -or
        ($_.VideoProcessor -match 'NVIDIA|GeForce|RTX') -or
        ($_.AdapterCompatibility -match 'NVIDIA') -or
        ($_.PNPDeviceID -match 'VEN_10DE')
    }
    if ($null -ne $NvidiaGpus -and @($NvidiaGpus).Count -gt 0) {
        $HasNvidia = $true
    } else {
        $NvidiaDriverFiles = @(
            "$env:SystemRoot\System32\nvcuda.dll",
            "$env:SystemRoot\System32\nvapi64.dll"
        )
        foreach ($ndf in $NvidiaDriverFiles) {
            if (Test-Path $ndf) { $HasNvidia = $true; break }
        }
    }
}

$TorchCheck = try {
    & $VenvPython -c "
try:
    import torch
    ver = torch.__version__
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        torch.cuda.init()
        t = torch.zeros((1, 1), device='cuda:0')
        _ = t + 1.0
        torch.cuda.synchronize(0)
        del t
        print(f'CUDA_OPERATIONAL:{ver}|' + torch.cuda.get_device_name(0))
    else:
        print(f'CPU_OPERATIONAL:{ver}')
except Exception as e:
    print('CUDA_ERROR:' + str(e))
" 2>$null
} catch { $null }

$TorchVisionCheck = try {
    & $VenvPython -c "
try:
    import torchvision, importlib.metadata
    _ = importlib.metadata.version('torchvision')
    print('TV_OK')
except Exception:
    pass
" 2>$null
} catch { $null }

$GpuName = if ($NvidiaGpus) { ($NvidiaGpus | Select-Object -First 1).Name } else { 'NVIDIA GPU' }

if ($TorchCheck -like 'CUDA_OPERATIONAL:2.11.0*' -and $TorchVisionCheck -eq 'TV_OK') {
    Write-Host "[OK] PyTorch 2.11.0 CUDA and torchvision are already installed and verified operational ($($TorchCheck.Split('|')[-1]))." -ForegroundColor Green
} elseif ($HasNvidia) {
    Write-Host "[INFO] NVIDIA GPU detected ($GpuName). Installing PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128 first..." -ForegroundColor Cyan
    $TorchIndex = if ($env:PYTORCH_CUDA_INDEX) { $env:PYTORCH_CUDA_INDEX } else { 'https://download.pytorch.org/whl/cu128' }
    Write-Host "Installing CUDA PyTorch (torch==2.11.0+cu128, torchvision==0.26.0+cu128) from $TorchIndex..." -ForegroundColor Cyan
    & $VenvPython -m pip install --prefer-binary --index-url $TorchIndex torch==2.11.0+cu128 torchvision==0.26.0+cu128
    if ($LASTEXITCODE -ne 0) {
        & $VenvPython -m pip install --prefer-binary --index-url $TorchIndex torch==2.11.0 torchvision==0.26.0
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install CUDA PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128."
    }
    $KernelOk = & $VenvPython -c "import torch; assert torch.cuda.is_available(); t=torch.ones((1,), device='cuda:0'); assert (t+1).item()==2; torch.cuda.synchronize(0); print('OK')" 2>$null
    if ($KernelOk -ne 'OK') {
        throw "Installed PyTorch cu128, but CUDA kernel verification failed. Ensure NVIDIA driver supports CUDA 12.8."
    }
    Write-Host "[OK] Verified CUDA PyTorch 2.11.0+cu128 on GPU." -ForegroundColor Green
} elseif ($TorchCheck -like 'CPU_OPERATIONAL:2.11.0*' -and $TorchVisionCheck -eq 'TV_OK') {
    Write-Host "[OK] CPU PyTorch 2.11.0 and torchvision are installed. (Note: SOP Sequence training & inference recommend an NVIDIA CUDA GPU)." -ForegroundColor Yellow
} else {
    Write-Host "[WARN] No NVIDIA GPU detected. Installing CPU-only PyTorch 2.11.0 (SOP Sequence training/inference recommends CUDA 12.8 GPU)..." -ForegroundColor Yellow
    & $VenvPython -m pip install --prefer-binary --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install CPU PyTorch 2.11.0 and torchvision 0.26.0."
    }
}

# Install backend + unified ML requirements (and post-torch SAM2 + opencv-python fix)
$BackendCheck = try {
    & $VenvPython -c "
import importlib.util as u
pkgs = [
    'fastapi', 'uvicorn', 'ultralytics', 'cv2', 'mediapipe', 'yaml', 'timm',
    'transformers', 'tokenizers', 'accelerate', 'qwen_vl_utils', 'av',
    'safetensors', 'huggingface_hub', 'scipy', 'sklearn', 'torchvision',
    'openpyxl', 'PIL', 'sam2'
]
if all(u.find_spec(p) is not None for p in pkgs):
    print('INSTALLED')
else:
    print('MISSING')
" 2>$null
} catch { 'MISSING' }

if ($BackendCheck -eq 'INSTALLED' -and -not $Clean) {
    Write-Host "[OK] Backend and unified ML dependencies are already installed." -ForegroundColor Green
} else {
    $ReqFile = Join-Path $BackendDir 'requirements.txt'
    if (Test-Path $ReqFile) {
        Write-Host "Installing backend and unified ML requirements from $ReqFile..."
        if ($HasNvidia) {
            & $VenvPython -m pip install --prefer-binary -r $ReqFile
        } else {
            $FilteredReq = Join-Path $env:TEMP 'sop_req_cpu.txt'
            Get-Content $ReqFile | Where-Object { $_ -notmatch '^\s*(--extra-index-url|torch==|torchvision==)' } | Set-Content -Path $FilteredReq -Encoding UTF8
            & $VenvPython -m pip install --prefer-binary -r $FilteredReq
            Remove-Item -LiteralPath $FilteredReq -Force -ErrorAction SilentlyContinue
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install Python requirements from $ReqFile."
        }
    }

    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "git is required to install sam2. Please install Git for Windows and re-run setup."
    }
    Write-Host "Installing SAM2 (SAM2_BUILD_CUDA=0, --no-build-isolation)..." -ForegroundColor Cyan
    $env:SAM2_BUILD_CUDA = '0'
    & $VenvPython -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install sam2 from GitHub."
    }
    Write-Host "Ensuring clean opencv-python==4.13.0.92 (removing opencv-contrib-python if pulled)..." -ForegroundColor Cyan
    & $VenvPython -m pip uninstall -y opencv-contrib-python 2>$null | Out-Null
    & $VenvPython -m pip install --force-reinstall --no-deps opencv-python==4.13.0.92
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to enforce opencv-python==4.13.0.92."
    }
}

# Verify torchvision metadata & CUDA status
$TorchVisionVerify = try {
    & $VenvPython -c "
import torch, torchvision, importlib.metadata
_ = importlib.metadata.version('torchvision')
print('VERIFIED')
" 2>$null
} catch { 'FAILED' }
if ($TorchVisionVerify -ne 'VERIFIED') {
    throw "PyTorch / torchvision verification failed: 'torchvision' package metadata is missing or corrupted."
}

$CudaFinalCheck = try {
    & $VenvPython -c "
import torch
if torch.cuda.is_available() and torch.cuda.device_count() > 0:
    print('CUDA_ACTIVE:' + torch.cuda.get_device_name(0))
else:
    print('CPU_ONLY')
" 2>$null
} catch { 'UNKNOWN' }

if ($CudaFinalCheck -like 'CUDA_ACTIVE:*') {
    $activeGpu = $CudaFinalCheck.Substring(12)
    Write-Host "[GPU SUCCESS] Hardware Acceleration Confirmed: $activeGpu is ready for ML inference!" -ForegroundColor Green
} elseif ($HasNvidia) {
    Write-Host "[WARNING] NVIDIA GPU hardware was detected, but PyTorch is in CPU mode. Verify NVIDIA driver is up to date." -ForegroundColor Yellow
} else {
    Write-Host "[INFO] ML Inference configured for CPU mode (NVIDIA CUDA GPU recommended for full speed)." -ForegroundColor Cyan
}

# ------------------------------------------------------------------------------
# 5. Install Bundled SOP Sequence Wheel (sop_sequence)
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[5/7] Verifying SOP Sequence (sop_sequence) ML package..." -ForegroundColor Yellow

$WhlDir = Join-Path $BackendDir 'app\ml\whl'
$SearchRoot = if (Test-Path $WhlDir) { $WhlDir } else { Join-Path $BackendDir 'app\ml' }
$SopWheel = Get-ChildItem -Path $SearchRoot -Filter 'sop_sequence-*.whl' -Recurse -ErrorAction SilentlyContinue |
    Sort-Object {
        if ($_.Name -match 'sop_sequence-([0-9]+(\.[0-9]+)*)') {
            try { [System.Version]$matches[1] } catch { [System.Version]'0.0.0' }
        } else {
            [System.Version]'0.0.0'
        }
    } -Descending |
    Select-Object -First 1

if (-not $SopWheel) {
    throw "The bundled sop_sequence wheel is missing from app\ml\whl."
}

$TargetWhlVer = if ($SopWheel.Name -match 'sop_sequence-([0-9]+(\.[0-9]+)*)') { $matches[1] } else { '' }
$InstalledSopVer = try {
    & $VenvPython -c "import importlib.metadata as md, sop_sequence; from sop_sequence import infer, train; print(md.version('sop-sequence'))" 2>$null
} catch { $null }
if ($LASTEXITCODE -ne 0) { $InstalledSopVer = $null }
$InstalledSopVer = if ($InstalledSopVer) { $InstalledSopVer.Trim() } else { $null }

if ($InstalledSopVer -and ($InstalledSopVer -eq $TargetWhlVer -or -not $TargetWhlVer) -and -not $Clean) {
    Write-Host "[OK] sop_sequence package v$InstalledSopVer is already installed." -ForegroundColor Green
} else {
    Write-Host "Installing $($SopWheel.Name)..."
    & $VenvPython -m pip install --prefer-binary --no-deps --force-reinstall --no-cache-dir $SopWheel.FullName
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install $($SopWheel.Name)."
    }
}

# ------------------------------------------------------------------------------
# 6. Install Frontend Dependencies & Build Verification
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[6/7] Verifying frontend dependencies..." -ForegroundColor Yellow

$NodeModulesDir = Join-Path $FrontendDir 'node_modules'
$DistHtml = Join-Path $FrontendDir 'dist\index.html'

if ((Test-Path $NodeModulesDir) -and (Test-Path $DistHtml)) {
    Write-Host "[OK] Frontend packages and production build are already up-to-date." -ForegroundColor Green
} else {
    Push-Location $FrontendDir
    try {
        Write-Host "Installing frontend dependencies..."
        & $NpmExecutable install --include=optional
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[WARN] npm install failed (e.g. electron postinstall requires Node >= 22). Retrying with --ignore-scripts for web/dev build..." -ForegroundColor Yellow
            & $NpmExecutable install --include=optional --ignore-scripts
            if ($LASTEXITCODE -ne 0) {
                throw "npm install failed in $FrontendDir."
            }
        }

        Write-Host "Building frontend assets..."
        & $NpmExecutable run build
        if ($LASTEXITCODE -ne 0) {
            throw "Frontend build verification failed."
        }
        Write-Host "[OK] Frontend build verified successfully." -ForegroundColor Green
    }
    finally {
        Pop-Location
    }
}

# ------------------------------------------------------------------------------
# 7. End-to-End Pre-Flight Smoke Test (Model & Inference Readiness)
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "[7/7] Verifying inference engine and model components..." -ForegroundColor Yellow

$SmokeTestResult = & $VenvPython -c "
import sys
try:
    import torch
    import torchvision
    import importlib.metadata
    import timm
    import transformers
    import tokenizers
    import accelerate
    import safetensors
    import huggingface_hub
    import qwen_vl_utils
    import av
    import mediapipe
    import openpyxl
    import yaml
    import sklearn
    import sam2
    from ultralytics import YOLO
    import sop_sequence
    from sop_sequence import infer, train
    tv = importlib.metadata.version('torchvision')
    sv = importlib.metadata.version('sop-sequence')
    print(f'PASS|{torch.__version__}|{tv}|{sv}')
except Exception as e:
    print(f'FAIL|{e}', file=sys.stderr)
    sys.exit(1)
" 2>&1

if ($LASTEXITCODE -ne 0 -or -not ($SmokeTestResult -match '^PASS\|')) {
    throw "Pre-flight verification failed: $SmokeTestResult. Training/inference would fail at runtime."
}
Write-Host "[OK] Pre-flight unified ML smoke test PASSED! (YOLO, MediaPipe, Transformers, Accelerate, SAM2, timm, sop_sequence ready)." -ForegroundColor Green

# ------------------------------------------------------------------------------
# Completion Summary
# ------------------------------------------------------------------------------
Write-Host ""
Write-Host "=======================================================" -ForegroundColor Green
Write-Host "       SETUP COMPLETED SUCCESSFULLY WITH NO ERRORS!    " -ForegroundColor Green
Write-Host "=======================================================" -ForegroundColor Green
Write-Host ""

& $VenvPython -c "
import torch, torchvision, importlib.metadata as md
print(f'  PyTorch Version       : {torch.__version__}')
print(f'  TorchVision Version   : {torchvision.__version__}')
print(f'  SOP Sequence Version  : {md.version(\"sop-sequence\")}')
print(f'  CUDA Enabled          : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU Device            : {torch.cuda.get_device_name(0)}')
"
Write-Host ""
Write-Host "Next Steps:" -ForegroundColor Cyan
Write-Host "  1. Run the application in development: Double-click run.bat" -ForegroundColor White
Write-Host "  2. Package the Windows desktop app   : Double-click build.bat" -ForegroundColor White
Write-Host "=======================================================" -ForegroundColor Green
