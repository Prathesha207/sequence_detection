#!/usr/bin/env bash
# Build Linux desktop artifacts from a native Ubuntu/Debian machine.
# Run this script from sequence_backend or repo root.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -f "$SCRIPT_DIR/run.py" ]]; then
  BACKEND_DIR="$SCRIPT_DIR"
elif [[ -f "$PWD/sequence_backend/run.py" ]]; then
  BACKEND_DIR="$(cd "$PWD/sequence_backend" && pwd -P)"
elif [[ -f "$PWD/run.py" ]]; then
  BACKEND_DIR="$PWD"
else
  echo "Error: Cannot locate sequence_backend directory containing run.py."
  exit 1
fi

if [[ -d "$BACKEND_DIR/../sequence_frontend" ]]; then
  FRONTEND_DIR="$(cd "$BACKEND_DIR/../sequence_frontend" && pwd -P)"
elif [[ -d "$PWD/sequence_frontend" ]]; then
  FRONTEND_DIR="$(cd "$PWD/sequence_frontend" && pwd -P)"
else
  echo "Error: Cannot locate sequence_frontend directory."
  exit 1
fi

VENV_DIR="$BACKEND_DIR/.venv-linux-build"
MACHINE_ARCH="$(uname -m)"

case "$MACHINE_ARCH" in
  x86_64) ELECTRON_ARCH="x64" ;;
  aarch64|arm64) ELECTRON_ARCH="arm64" ;;
  *) echo "Unsupported Linux architecture: $MACHINE_ARCH"; exit 1 ;;
esac

if [[ ! -f "$FRONTEND_DIR/package.json" ]]; then
  echo "sequence_frontend must be beside sequence_backend."
  exit 1
fi

if [[ -d "$BACKEND_DIR/.venv" && -x "$BACKEND_DIR/.venv/bin/python" ]]; then
  echo "Using verified backend virtual environment ($BACKEND_DIR/.venv)..."
  VENV_DIR="$BACKEND_DIR/.venv"
else
  PYTHON_BIN="$(command -v python3.10 || command -v python3)"
  echo "Creating Linux build virtual environment ($VENV_DIR) using $PYTHON_BIN..."
  "$PYTHON_BIN" -m venv --system-site-packages "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel

# 1. Install PyTorch 2.11.0 + TorchVision 0.26.0 FIRST
USE_CUDA_BUILD=0
if [[ "${USE_CUDA:-0}" == "1" || ( "${USE_CUDA:-auto}" == "auto" && -n "$(command -v nvidia-smi 2>/dev/null || true)" ) ]]; then
  USE_CUDA_BUILD=1
  echo "NVIDIA GPU detected/requested; verifying CUDA 12.8 PyTorch 2.11.0..."
  if python -c "import torch, torchvision; assert torch.__version__.startswith('2.11.0'); x=torch.ones((1,), device='cuda:0'); assert (x+1).item()==2; torch.cuda.synchronize(0)" 2>/dev/null; then
    echo "CUDA PyTorch 2.11.0 is already operational: $(python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")')"
  elif [[ "$MACHINE_ARCH" == "aarch64" || "$MACHINE_ARCH" == "arm64" ]]; then
    echo "ARM64 detected without vendor CUDA PyTorch; installing standard PyTorch."
    python -m pip install --prefer-binary torch torchvision 2>/dev/null || true
  else
    TORCH_IDX="${PYTORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu128}"
    echo "Installing CUDA PyTorch (torch==2.11.0+cu128, torchvision==0.26.0+cu128) from $TORCH_IDX..."
    python -m pip install --prefer-binary --index-url "$TORCH_IDX" torch==2.11.0+cu128 torchvision==0.26.0+cu128 \
      || python -m pip install --prefer-binary --index-url "$TORCH_IDX" torch==2.11.0 torchvision==0.26.0
    if ! python -c "import torch; assert torch.cuda.is_available(); x=torch.ones((1,), device='cuda:0'); assert (x+1).item()==2; torch.cuda.synchronize(0)" 2>/dev/null; then
      echo "ERROR: Installed PyTorch from $TORCH_IDX, but CUDA kernel verification failed."
      exit 1
    fi
  fi
else
  echo "Building with CPU PyTorch 2.11.0. Set USE_CUDA=1 to build with CUDA 12.8."
  python -m pip install --prefer-binary --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0 \
    || python -m pip install --prefer-binary torch torchvision
fi

# 2. Install backend + unified ML requirements + SAM2
if [[ "$USE_CUDA_BUILD" -eq 1 && "$MACHINE_ARCH" != "aarch64" && "$MACHINE_ARCH" != "arm64" ]]; then
  python -m pip install --prefer-binary -r "$BACKEND_DIR/requirements.txt"
else
  TMP_REQ="$(mktemp)"
  grep -Ev '^\s*(--extra-index-url|torch==|torchvision==)' "$BACKEND_DIR/requirements.txt" > "$TMP_REQ"
  python -m pip install --prefer-binary -r "$TMP_REQ"
  rm -f "$TMP_REQ"
fi

export SAM2_BUILD_CUDA=0
python -m pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
python -m pip uninstall -y opencv-contrib-python 2>/dev/null || true
python -m pip install --force-reinstall --no-deps opencv-python==4.13.0.92

# 3. Install bundled sop_sequence wheel
SOP_WHEEL="$(find "$BACKEND_DIR/app/ml/whl" "$BACKEND_DIR/app/ml" -maxdepth 2 -name 'sop_sequence-*.whl' -print 2>/dev/null | sort -V -r | head -n 1)"
[[ -n "$SOP_WHEEL" ]] || { echo "The bundled sop_sequence wheel is missing from app/ml/whl."; exit 1; }
python -m pip install --no-deps --force-reinstall --no-cache-dir "$SOP_WHEEL"

cd "$BACKEND_DIR"
rm -rf "$BACKEND_DIR/build" "$BACKEND_DIR/dist"

DATA_ARGS=()
for DATA_DIR in "app/ml/config" "app/ml/weights" "app/ml/model"; do
  if [[ -d "$BACKEND_DIR/$DATA_DIR" ]]; then
    DATA_ARGS+=(--add-data "$BACKEND_DIR/$DATA_DIR:$DATA_DIR")
  fi
done

pyinstaller --noconfirm --clean --onedir --name backend "$BACKEND_DIR/run.py" \
  --distpath "$BACKEND_DIR/dist" \
  --workpath "$BACKEND_DIR/build" \
  --specpath "$BACKEND_DIR" \
  "${DATA_ARGS[@]}" \
  --copy-metadata torchvision \
  --copy-metadata ultralytics \
  --copy-metadata timm \
  --copy-metadata transformers \
  --copy-metadata tokenizers \
  --copy-metadata accelerate \
  --copy-metadata safetensors \
  --copy-metadata huggingface_hub \
  --copy-metadata scikit-learn \
  --copy-metadata sop-sequence \
  --collect-all app \
  --collect-all fastapi \
  --collect-all starlette \
  --collect-all uvicorn \
  --collect-all sqlalchemy \
  --collect-all cv2 \
  --collect-all torch \
  --collect-all torchvision \
  --collect-all ultralytics \
  --collect-all depthai \
  --collect-all av \
  --collect-all mediapipe \
  --collect-all scipy \
  --collect-all sklearn \
  --collect-all imageio_ffmpeg \
  --collect-all timm \
  --collect-all transformers \
  --collect-all tokenizers \
  --collect-all accelerate \
  --collect-all qwen_vl_utils \
  --collect-all safetensors \
  --collect-all huggingface_hub \
  --collect-all sam2 \
  --collect-all hydra \
  --collect-all omegaconf \
  --collect-all iopath \
  --collect-all supervision \
  --collect-all pycocotools \
  --collect-all openpyxl \
  --collect-all sop_sequence

# Strip non-runtime development files directly in dist/backend
chmod +x "$BACKEND_DIR/dist/backend/backend"
find "$BACKEND_DIR/dist/backend" -name "*.a" -delete 2>/dev/null || true
rm -rf "$BACKEND_DIR/dist/backend/_internal/torch/include" 2>/dev/null || true
rm -rf "$BACKEND_DIR/dist/backend/_internal/triton" 2>/dev/null || true

cd "$FRONTEND_DIR"
npm ci --include=optional 2>/dev/null || npm install --include=optional
npm run "package:linux:$ELECTRON_ARCH"

echo
echo "Linux $ELECTRON_ARCH artifacts are in: $FRONTEND_DIR/dist_app"
