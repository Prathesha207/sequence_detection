"""
debug_routes.py - reports installed ML modules and trained sequence models.
    GET /debug/ml-module-info
"""

import os
import sys
import hashlib
import importlib.metadata as md

from fastapi import APIRouter

router = APIRouter(prefix="/debug", tags=["debug"])


def _file_hash(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception:
        return "unreadable"


@router.get("/ml-module-info")
def ml_module_info():
    """
    Reports installed sop_sequence / sequence_inference modules,
    wheel version, and trained model availability.
    """
    info = {"import_succeeded": False}
    try:
        from sop_sequence import __file__ as sop_file, __version__ as sop_version, data_folder as sop_data_folder
        from sop_sequence.infer import __file__ as infer_file
        from app.ml import sequence_inference as seqinf, sequence_training as seqtrain
        seqinf.prepare_environment()
        file_path = infer_file or sop_file
        info.update({
            "module_name": "sop_sequence",
            "import_succeeded": True,
            "file_path": file_path,
            "data_folder": str(sop_data_folder),
            "infer_methods": list(seqinf._REQUIRED_INFER_METHODS),
            "train_methods": list(seqtrain._REQUIRED_TRAIN_METHODS),
            "is_installed_wheel": bool(
                file_path and ("site-packages" in file_path or "dist-packages" in file_path)
            ),
            "last_modified": os.path.getmtime(file_path) if file_path and os.path.exists(file_path) else None,
            "sha256_short": _file_hash(file_path) if file_path else None,
            "version": sop_version,
        })
        try:
            info["installed_wheel_version"] = md.version("sop-sequence")
        except md.PackageNotFoundError:
            info["installed_wheel_version"] = None
    except Exception as e:
        info["error"] = str(e)

    # Active sequence models
    try:
        from app.ml import sequence_inference as seqinf
        info["models"] = seqinf.list_models()
        info["active_model"] = seqinf.resolve_model_name()
    except Exception as e:
        info["models_error"] = str(e)

    return info