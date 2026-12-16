#!/usr/bin/env bash
# Install the backend and frontend on a Linux development machine.
# Run from sequence_backend (or via root ./setup.sh / ./clean_setup.sh).
# Pass --clean or -c to remove .venv and frontend dist before reinstalling.
set -euo pipefail

BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRONTEND_DIR="$(cd "$BACKEND_DIR/../sequence_frontend" && pwd)"
VENV_DIR="$BACKEND_DIR/.venv"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  :
elif command -v python3.10 >/dev/null 2>&1; then
  PYTHON_BIN="python3.10"
else
  PYTHON_BIN="python3"
fi

if [[ ! -f "$FRONTEND_DIR/package.json" ]]; then
  echo "sequence_frontend must be beside sequence_backend."
  exit 1
fi

CLEAN_SETUP=0
if [[ "${1:-}" == "--clean" || "${1:-}" == "-c" ]]; then
  CLEAN_SETUP=1
  echo "[CLEAN] Clean setup requested. Stopping any running backend processes..."
  pkill -f "$VENV_DIR" 2>/dev/null || true
  pkill -f "uvicorn app.main:app" 2>/dev/null || true
  sleep 0.5
  echo "[CLEAN] Removing existing .venv, legacy venvs, and frontend dist..."
  rm -rf "$VENV_DIR" "$BACKEND_DIR/.venv-linux-build" "$BACKEND_DIR/.venv-release" "$BACKEND_DIR/venv"
  rm -rf "$FRONTEND_DIR/dist"
fi

if [[ ! -d "$VENV_DIR" ]]; then
  VENV_FLAGS=""
  if [[ "$(uname -m)" == "aarch64" || "$(uname -m)" == "arm64" ]]; then
    VENV_FLAGS="--system-site-packages"
  fi
  "$PYTHON_BIN" -m venv $VENV_FLAGS "$VENV_DIR" || {
    echo "ERROR: Failed to create Python virtual environment."
    echo "On Ubuntu/Debian, install the required packages:"
    echo "  sudo apt update && sudo apt install -y python3-venv python3-pip python3-dev"
    exit 1
  }
fi

source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# 1. Install PyTorch 2.11.0 + torchvision 0.26.0 FIRST (CUDA 12.8 when GPU present)
HAS_NVIDIA=0
if command -v nvidia-smi >/dev/null 2>&1; then
  HAS_NVIDIA=1
  echo "NVIDIA GPU detected; verifying CUDA 12.8 PyTorch 2.11.0..."
  if [[ "$(uname -m)" == "aarch64" || "$(uname -m)" == "arm64" ]]; then
    if python -c "import torch; x=torch.ones((1,), device='cuda:0'); assert (x+1).item()==2; torch.cuda.synchronize(0)" 2>/dev/null; then
      echo "ARM64 vendor PyTorch with CUDA is already installed; keeping it."
    else
      echo "ARM64 detected, but vendor CUDA PyTorch is not installed. Installing standard PyTorch."
      python -m pip install --prefer-binary torch torchvision
    fi
  else
    if ! python -c "import torch, torchvision; assert torch.__version__.startswith('2.11.0'); x=torch.ones((1,), device='cuda:0'); assert (x+1).item()==2; torch.cuda.synchronize(0)" 2>/dev/null; then
      TORCH_IDX="${PYTORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu128}"
      echo "Installing CUDA PyTorch (torch==2.11.0+cu128, torchvision==0.26.0+cu128) from $TORCH_IDX..."
      python -m pip install --prefer-binary --index-url "$TORCH_IDX" torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
        || python -m pip install --prefer-binary --index-url "$TORCH_IDX" torch==2.11.0 torchvision==0.26.0
      if ! python -c "import torch; assert torch.cuda.is_available(); x=torch.ones((1,), device='cuda:0'); assert (x+1).item()==2; torch.cuda.synchronize(0)" 2>/dev/null; then
        echo "ERROR: Installed PyTorch from $TORCH_IDX, but CUDA kernel verification failed."
        exit 1
      fi
    else
      echo "PyTorch 2.11.0 CUDA kernels verified successfully; GPU is ready."
    fi
  fi
else
  echo "No NVIDIA GPU detected; installing CPU PyTorch 2.11.0 (note: SOP Sequence training/inference recommends a CUDA 12.8 GPU)."
  python -m pip install --prefer-binary --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
fi

# 2. Install backend + unified ML dependencies + SAM2
if [[ "$HAS_NVIDIA" -eq 1 && "$(uname -m)" != "aarch64" && "$(uname -m)" != "arm64" ]]; then
  python -m pip install --prefer-binary -r "$BACKEND_DIR/requirements.txt"
else
  TMP_REQ="$(mktemp)"
  grep -Ev '^\s*(--extra-index-url|torch==|torchvision==)' "$BACKEND_DIR/requirements.txt" > "$TMP_REQ"
  python -m pip install --prefer-binary -r "$TMP_REQ"
  rm -f "$TMP_REQ"
fi

if ! command -v git >/dev/null 2>&1; then
  echo "ERROR: git is required to install sam2."
  exit 1
fi
export SAM2_BUILD_CUDA=0
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
python -m pip uninstall -y opencv-contrib-python 2>/dev/null || true
python -m pip install --force-reinstall --no-deps opencv-python==4.13.0.92

# 3. Install bundled sop_sequence wheel
SOP_WHEEL="$(find "$BACKEND_DIR/app/ml/whl" "$BACKEND_DIR/app/ml" -maxdepth 2 -name 'sop_sequence-*.whl' -print 2>/dev/null | sort -V -r | head -n 1)"
if [[ -z "$SOP_WHEEL" ]]; then
  echo "ERROR: The bundled sop_sequence wheel is missing from app/ml/whl."
  exit 1
fi
echo "Installing $(basename "$SOP_WHEEL")..."
python -m pip install --no-deps --force-reinstall --no-cache-dir "$SOP_WHEEL"

# 4. Pre-flight smoke test
python -c "
import torch, torchvision, timm, transformers, tokenizers, accelerate, safetensors, huggingface_hub, qwen_vl_utils, av, mediapipe, openpyxl, yaml, sklearn, sam2, cv2, importlib.metadata as md
from ultralytics import YOLO
import sop_sequence
from sop_sequence import infer, train
print('PyTorch      :', torch.__version__)
print('TorchVision  :', torchvision.__version__)
print('SOP Sequence :', md.version('sop-sequence'))
print('CUDA Active  :', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU Device   :', torch.cuda.get_device_name(0))
"

# Check Luxonis OAK camera udev rules & headless MediaPipe OpenGL library on Linux
if [[ ! -f /etc/udev/rules.d/80-movidius.rules ]]; then
  echo "--------------------------------------------------------"
  echo "NOTE: DepthAI OAK camera USB udev rules not detected."
  echo "If using USB OAK cameras without root permissions, run:"
  echo "  echo 'SUBSYSTEM==\"usb\", ATTRS{idVendor}==\"03e7\", MODE=\"0666\"' | sudo tee /etc/udev/rules.d/80-movidius.rules"
  echo "  sudo udevadm control --reload-rules && sudo udevadm trigger"
  echo "--------------------------------------------------------"
fi
if ! ldconfig -p 2>/dev/null | grep -q "libGLESv2"; then
  echo "NOTE: libGLESv2 not detected. On headless Linux, MediaPipe may require: sudo apt install -y libgles2"
fi

# 5. Native Rollup/Vite modules must be installed on this exact Linux architecture
cd "$FRONTEND_DIR"
npm install --include=optional || npm install --include=optional --ignore-scripts
npm run build

echo "Setup complete. Start development with: $BACKEND_DIR/run_dev_linux.sh"
