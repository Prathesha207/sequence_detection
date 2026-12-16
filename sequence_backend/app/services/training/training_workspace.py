"""Workspace paths and trained package sync helpers for sop_sequence 1.0.15."""

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from app.config import ML_CONFIG_PATH
from app.core.app_paths import APP_DIR
from app.ml import sequence_inference as seqinf

_RESERVED_DIR_NAMES = {"trained", "weights", "outputs", "specs"}


def get_packages_dir() -> Path:
    """Return writable directory for trained model output packages."""
    preferred = APP_DIR / "training_packages"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "sequence_training_packages"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def resolve_external_config_path() -> Optional[str]:
    """Return app/ml/config/config.json if present."""
    return str(ML_CONFIG_PATH) if ML_CONFIG_PATH.is_file() else None


def resolve_workspace_dir(raw_root: Optional[str]) -> Path:
    """Resolve '<raw_root>/sequence_train' cleanly (or default APP_DIR/sequence_train)."""
    cleaned = (raw_root or "").strip()
    base = Path(cleaned).expanduser().resolve() if cleaned else get_packages_dir().parent
    if base.name.lower() in {"sequence_train", "sequence_inference"}:
        return base.parent / "sequence_train"
    return base / "sequence_train"


def sanitize_name(raw_name: str, fallback: str, ascii_only: bool = False) -> str:
    """Sanitize a model display or folder name, avoiding reserved system directories."""
    pattern = r"[^A-Za-z0-9._-]+" if ascii_only else r'[\\/:*?"<>|\x00-\x1f]+'
    cleaned = re.sub(pattern, "_", (raw_name or "").strip())
    if not ascii_only:
        cleaned = re.sub(r"_+", "_", cleaned)
    cleaned = cleaned.strip(" ._-\t\r\n")
    return fallback if (not cleaned or cleaned.lower() in _RESERVED_DIR_NAMES) else cleaned


def resolve_model_output_dir(workspace: Path, model_name: str, fallback_id: str) -> Path:
    """Resolve a fresh '<workspace>/<Model_Name>' session folder without reusing stale runs."""
    folder = sanitize_name(model_name, fallback_id, ascii_only=True)
    cand = workspace / folder
    if not cand.exists() or not any(cand.iterdir()):
        return cand
    idx = 2
    while (workspace / f"{folder}_{idx}").exists():
        idx += 1
    return workspace / f"{folder}_{idx}"


def ensure_inference_workspace(workspace: Path) -> None:
    """Create unified workspace directories."""
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "trained").mkdir(parents=True, exist_ok=True)
    (workspace / "weights" / "detectors").mkdir(parents=True, exist_ok=True)


def preferred_deploy_name(model_dir: Path, fallback_name: str) -> str:
    """Use the user's training session folder name (e.g. 'Assembly_pen1') when available."""
    raw = model_dir.parent.name if model_dir.name == "sequence_model" and model_dir.parent != model_dir else fallback_name
    return sanitize_name(raw, fallback_name or "sop_model", ascii_only=True)


def sync_package_to_home(
    model_dir: Path,
    home: Path,
    model_name: str,
    deploy_name: Optional[str] = None,
) -> str:
    """Copy trained model, detector weights, shared weights, and models.json into workspace home."""
    src_model_dir = model_dir / "trained" / model_name
    if not src_model_dir.is_dir():
        raise FileNotFoundError(f"Trained model folder not found: {src_model_dir}")

    target_name = sanitize_name(deploy_name, model_name, ascii_only=True) if deploy_name else model_name
    dst_model_dir = home / "trained" / target_name

    ensure_inference_workspace(home)
    seqinf.set_data_home(str(home))
    shutil.copytree(src_model_dir, dst_model_dir, dirs_exist_ok=True)

    # Ensure deployed model.json carries the target workspace name (sop_sequence loads purely by folder name)
    dst_mj_model = dst_model_dir / "model.json"
    if dst_mj_model.is_file() and target_name != model_name:
        meta = json.loads(dst_mj_model.read_text(encoding="utf-8"))
        meta["name"] = target_name
        dst_mj_model.write_text(json.dumps(meta, indent=1), encoding="utf-8")

    src_det_dir = model_dir / "weights" / "detectors"
    if src_det_dir.is_dir():
        for pt_file in src_det_dir.glob("*.pt"):
            shutil.copy2(pt_file, home / "weights" / "detectors" / pt_file.name)

    src_weights_dir = model_dir / "weights"
    if src_weights_dir.is_dir():
        for wfile in src_weights_dir.iterdir():
            dst_w = home / "weights" / wfile.name
            if wfile.is_file() and not dst_w.exists():
                shutil.copy2(wfile, dst_w)

    src_mj = model_dir / "models.json"
    dst_mj = home / "models.json"
    if src_mj.is_file():
        src_entries = json.loads(src_mj.read_text(encoding="utf-8"))
        dst_entries = json.loads(dst_mj.read_text(encoding="utf-8")) if dst_mj.is_file() else []
        by_name = {e["name"]: e for e in dst_entries if e.get("name")}
        ordered = [e["name"] for e in dst_entries if e.get("name")]
        for entry in src_entries:
            ename = entry.get("name")
            if ename:
                if ename not in by_name:
                    ordered.append(ename)
                by_name[ename] = entry
        dst_mj.write_text(json.dumps([by_name[n] for n in ordered], indent=1), encoding="utf-8")

    (home / "trained" / "active_model.txt").write_text(target_name, encoding="utf-8")
    return target_name
