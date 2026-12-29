import json
from pathlib import Path
import os
import sys
import tempfile
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import field_validator

_ROOT = Path(__file__).parent.parent
_ENV_PATH = _ROOT / ".env"
_DEFAULT_DB_PATH = (_ROOT / "sequence_detection.db").resolve()
_LEGACY_APP_NAME = "Sequence Detection Command Center"


def load_app_config() -> dict:
    """Load root app.config.json from PyInstaller bundle or repository root."""
    defaults = {
        "appName": "Sequence Detection",
        "version": "1.0.0",
        "badge": "PRO",
        "description": "Sequence Detection Desktop Application",
        "publisher": "Sequence-Detection",
    }
    candidates = []
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        candidates.append(Path(sys._MEIPASS) / "app.config.json")
    candidates.extend([
        _ROOT.parent / "app.config.json",
        _ROOT / "app.config.json",
    ])
    for cfg_path in candidates:
        try:
            if cfg_path.is_file():
                raw = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict):
                    return {**defaults, **{k: v for k, v in raw.items() if v is not None}}
        except Exception:
            continue
    return defaults


APP_CONFIG = load_app_config()
APP_VERSION = str(APP_CONFIG.get("version") or "1.0.0")


class Settings(BaseSettings):
    DATABASE_URL: str = f"sqlite:///{_DEFAULT_DB_PATH.as_posix()}"
    APP_NAME: str = str(APP_CONFIG.get("appName") or "Sequence Detection")
    DEBUG: bool = True
    HF_TOKEN: str = ""

    @field_validator("APP_NAME", mode="before")
    @classmethod
    def resolve_app_name(cls, v):
        if not v or (isinstance(v, str) and v.strip() == _LEGACY_APP_NAME):
            return str(APP_CONFIG.get("appName") or "Sequence Detection")
        return v

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def normalize_database_url(cls, v):
        if isinstance(v, str) and v.startswith("sqlite:///"):
            raw_path = v[len("sqlite:///"):]
            # If path is relative (e.g. ./sequence_detection.db or sequence_detection.db), anchor to _ROOT
            if not os.path.isabs(raw_path) or raw_path.startswith("./") or raw_path.startswith(".\\"):
                clean_path = raw_path.lstrip("./").lstrip(".\\")
                target = (_ROOT / clean_path).resolve()
                return f"sqlite:///{target.as_posix()}"
        return v

    @field_validator("DEBUG", mode="before")
    @classmethod
    def parse_debug(cls, v):
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes", "debug", "dev", "development")
        return bool(v)

    model_config = SettingsConfigDict(
        env_file=str(_ENV_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
if settings.HF_TOKEN and settings.HF_TOKEN.strip():
    os.environ.setdefault("HF_TOKEN", settings.HF_TOKEN.strip())
# Prevent ml/sop_sequence/detection_code/sam3_test_gui.py from forcing HF_HUB_OFFLINE=1 on first download
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from app.core.app_paths import get_user_data_dir

def is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _prepare_runtime_ml_config() -> Path:
    """Resolve portable ML config paths for Windows, Linux, and frozen bundles."""
    static_cfg = Path(__file__).resolve().parent / "ml" / "config" / "config.json"
    if not static_cfg.is_file():
        return static_cfg

    try:
        cfg = json.loads(static_cfg.read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict):
            return static_cfg
    except Exception:
        return static_cfg

    train_model_dir = Path(__file__).resolve().parent / "ml" / "train_model"

    def _resolve_rel(raw_val: str) -> Path:
        p = Path(raw_val).expanduser()
        return p if p.is_absolute() else (static_cfg.parent / p).resolve()

    raw_weights = str(cfg.get("sam2_weights") or "").strip()
    resolved_weights: Path | None = None
    for cand in (
        [_resolve_rel(raw_weights)] if raw_weights else []
    ) + [train_model_dir / "sam2.1_hiera_large.pt"]:
        if cand.is_file():
            resolved_weights = cand.resolve()
            break

    if resolved_weights is not None:
        cfg["sam2_weights"] = str(resolved_weights)
        os.environ.setdefault("SOP_SAM2_WEIGHTS", str(resolved_weights))
    else:
        cfg["sam2_weights"] = ""

    det = cfg.get("detection") if isinstance(cfg.get("detection"), dict) else {}
    raw_sam2_folder = str(det.get("sam2_folder") or "").strip()
    resolved_folder: Path | None = None
    for cand in (
        [_resolve_rel(raw_sam2_folder)] if raw_sam2_folder else []
    ) + [train_model_dir]:
        if cand.is_dir() and ((cand / "sam2.1_hiera_large.pt").is_file() or is_writable_dir(cand)):
            resolved_folder = cand.resolve()
            break

    if resolved_folder is None:
        resolved_folder = get_user_data_dir() / "sam2_models"
        resolved_folder.mkdir(parents=True, exist_ok=True)

    det["sam2_folder"] = str(resolved_folder)
    cfg["detection"] = det

    runtime_payload = json.dumps(cfg, indent=2)
    for runtime_dir in (get_user_data_dir(), Path(tempfile.gettempdir()) / "sequence-detection"):
        runtime_cfg = runtime_dir / "runtime_ml_config.json"
        try:
            runtime_dir.mkdir(parents=True, exist_ok=True)
            runtime_cfg.write_text(runtime_payload, encoding="utf-8")
            return runtime_cfg
        except Exception:
            continue
    return static_cfg


# Ensure sop_sequence inference & training always share resolved config paths
ML_CONFIG_PATH = _prepare_runtime_ml_config()
if ML_CONFIG_PATH.is_file():
    os.environ["SOP_SEQUENCE_CONFIG"] = str(ML_CONFIG_PATH)
