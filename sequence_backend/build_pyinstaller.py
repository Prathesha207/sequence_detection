"""Shared PyInstaller dependency check, build, and artifact trimming for Windows & Linux builds."""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent

REQUIRED_IMPORTS = (
    "fastapi", "uvicorn", "sqlalchemy", "depthai", "imageio_ffmpeg", "PyInstaller",
    "ultralytics", "cv2", "mediapipe", "yaml", "timm", "transformers", "tokenizers",
    "accelerate", "qwen_vl_utils", "av", "safetensors", "huggingface_hub",
    "scipy", "sklearn", "openpyxl", "PIL",
)

COPY_METADATA_PACKAGES = (
    "torchvision", "ultralytics", "timm", "transformers", "tokenizers",
    "accelerate", "safetensors", "huggingface_hub", "scikit-learn", "sop-sequence",
)

COLLECT_ALL_PACKAGES = (
    "app", "fastapi", "starlette", "uvicorn", "sqlalchemy", "cv2", "torch", "torchvision",
    "ultralytics", "depthai", "av", "mediapipe", "scipy", "sklearn", "imageio_ffmpeg",
    "timm", "transformers", "tokenizers", "accelerate", "qwen_vl_utils", "safetensors",
    "huggingface_hub", "sam2", "hydra", "omegaconf", "iopath", "supervision",
    "pycocotools", "openpyxl", "sop_sequence",
)

DATA_DIRS = ("app/ml/config", "app/ml/weights", "app/ml/model")


def check_deps() -> int:
    missing = [pkg for pkg in REQUIRED_IMPORTS if importlib.util.find_spec(pkg) is None]
    if missing:
        print(f"MISSING ({', '.join(missing)})")
        return 1
    print("OK")
    return 0


def optimize_dist(dist_backend: Path) -> None:
    if not dist_backend.is_dir():
        return
    print("Optimizing dist/backend by removing non-runtime development files...")
    strip_exts = {".a", ".lib", ".pdb", ".exp"}
    for p in dist_backend.rglob("*"):
        if p.is_file() and p.suffix.lower() in strip_exts:
            try:
                p.unlink()
            except OSError:
                pass
    prune_rel = [
        "_internal/app/ml/whl",
        "_internal/sop_sequence/outputs",
        "_internal/sop_sequence/detection_code/outputs",
        "_internal/sop_sequence/detection_code/train_runs",
        "_internal/torch/include",
        "_internal/torch/testing",
        "_internal/torch/test",
        "_internal/torch/bin",
        "_internal/jaxlib",
        "_internal/psycopg2_binary.libs",
        "_internal/hf_xet",
        "_internal/_polars_runtime_32",
    ]
    if sys.platform.startswith("linux"):
        prune_rel.append("_internal/triton")
    for rel in prune_rel:
        target = dist_backend / rel
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)

    # Remove leftover interrupted-pip temp folders (~-ights, ~~ights, etc.) and auto-downloaded base YOLO weights in detection_code
    sop_dir = dist_backend / "_internal" / "sop_sequence"
    if sop_dir.is_dir():
        for tilde_dir in sop_dir.glob("~*"):
            if tilde_dir.is_dir():
                shutil.rmtree(tilde_dir, ignore_errors=True)
        for pt_file in (sop_dir / "detection_code").glob("*.pt"):
            pt_file.unlink(missing_ok=True)

    exe_bin = dist_backend / ("backend.exe" if sys.platform == "win32" else "backend")
    if exe_bin.is_file() and sys.platform != "win32":
        exe_bin.chmod(exe_bin.stat().st_mode | 0o755)


def build_backend() -> int:
    for rel in ("build", "dist", "backend.spec"):
        p = BACKEND_DIR / rel
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.is_file():
            p.unlink(missing_ok=True)

    sep = ";" if sys.platform == "win32" else ":"
    args = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--name", "backend", str(BACKEND_DIR / "run.py"),
        "--distpath", str(BACKEND_DIR / "dist"),
        "--workpath", str(BACKEND_DIR / "build"),
        "--specpath", str(BACKEND_DIR),
    ]
    for rel in DATA_DIRS:
        p = BACKEND_DIR / rel
        if p.is_dir():
            args.extend(["--add-data", f"{p}{sep}{rel}"])
    app_cfg = REPO_ROOT / "app.config.json"
    if app_cfg.is_file():
        args.extend(["--add-data", f"{app_cfg}{sep}."])

    for pkg in COPY_METADATA_PACKAGES:
        args.extend(["--copy-metadata", pkg])
    for pkg in COLLECT_ALL_PACKAGES:
        args.extend(["--collect-all", pkg])

    env = dict(os.environ)
    env["YOLO_AUTOINSTALL"] = "false"
    res = subprocess.run(args, cwd=str(BACKEND_DIR), env=env)
    if res.returncode != 0:
        return res.returncode

    optimize_dist(BACKEND_DIR / "dist" / "backend")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Shared PyInstaller builder helper")
    parser.add_argument("--check-deps", action="store_true", help="Print OK if all runtime dependencies exist")
    parser.add_argument("--build", action="store_true", help="Run PyInstaller build and strip non-runtime files")
    parser.add_argument("--optimize-only", action="store_true", help="Strip non-runtime files from existing dist/backend")
    ns = parser.parse_args()
    if ns.check_deps:
        return check_deps()
    if ns.optimize_only:
        optimize_dist(BACKEND_DIR / "dist" / "backend")
        return 0
    if ns.build:
        return build_backend()
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
