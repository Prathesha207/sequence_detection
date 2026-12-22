"""
sequence_inference.py - Thin ML bridge for sop_sequence 1.0.21 inference.

Imports only the required wheel methods (`load_model`, `start`, `process_frame`,
`set_cycle_mode`, `draw_frame`, `stop`, `draw_final`, `unload_model`) plus workspace model lookup.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import os
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sop_sequence import data_folder as _SOP_DATA_FOLDER
from sop_sequence.infer import (
    draw_final as _ml_draw_final,
    draw_frame as _ml_draw_frame,
    load_model as _ml_load_model,
    process_frame as _ml_process_frame,
    set_cycle_mode as _ml_set_cycle_mode,
    start as _ml_start,
    stop as _ml_stop,
    unload_model as _ml_unload_model,
)

_REQUIRED_INFER_METHODS = (
    "load_model",
    "start",
    "process_frame",
    "set_cycle_mode",
    "stop",
    "unload_model",
    "draw_frame",
    "draw_final",
)
_INFER_CALLS = {
    "load_model": _ml_load_model,
    "start": _ml_start,
    "process_frame": _ml_process_frame,
    "set_cycle_mode": _ml_set_cycle_mode,
    "stop": _ml_stop,
    "unload_model": _ml_unload_model,
    "draw_frame": _ml_draw_frame,
    "draw_final": _ml_draw_final,
}
_missing_methods = [m for m in _REQUIRED_INFER_METHODS if not callable(_INFER_CALLS.get(m))]
if _missing_methods:
    raise ImportError(f"sop_sequence.infer missing required methods: {', '.join(_missing_methods)}")

try:
    from app.core.logger import setup_logger
    logger = setup_logger("sequence-inference")
except Exception:
    logger = logging.getLogger("sequence-inference")

__all__ = [
    "SequenceInferenceError", "SequenceModelError", "SequenceBusyError",
    "SequenceConfig", "get_config", "prepare_environment", "set_data_home",
    "list_models", "resolve_model_name", "preflight", "model_steps",
    "is_loaded", "active_model_name", "active_session_id", "loaded_info",
    "load", "preload", "unload", "shutdown",
    "start_cycle", "process", "draw", "stop_cycle", "draw_final",
]


class SequenceInferenceError(RuntimeError):
    pass


class SequenceModelError(SequenceInferenceError):
    pass


class SequenceBusyError(SequenceInferenceError):
    pass


@dataclass
class SequenceConfig:
    model_name: Optional[str] = None
    data_home: Optional[str] = None
    stale_session_s: float = 300.0
    stream_annotated: bool = os.environ.get("SOP_STREAM_ANNOTATED", "0") == "1"


_config = SequenceConfig()
_env_lock, _env_info = threading.Lock(), None
_state_lock = threading.RLock()
_mon: Any = None
_model_name: Optional[str] = None
_model_info: Dict[str, Any] = {}
_active_session: Optional[Dict[str, Any]] = None


def get_config() -> SequenceConfig:
    return _config


def _find_wheel_data_dir() -> Optional[Path]:
    p = Path(_SOP_DATA_FOLDER).resolve()
    return p if (p / "models.json").is_file() else None


def _read_saved_workspace_from_db() -> Optional[Path]:
    try:
        from app.core.database import SessionLocal
        from app.models.training_model import TrainingSetting
        db = SessionLocal()
        try:
            row = db.query(TrainingSetting).filter(TrainingSetting.key == "output_root").first()
            if row and row.value and row.value.strip():
                p = Path(row.value.strip()).expanduser().resolve()
                ws = p if p.name.lower() == "sequence_train" else (p / "sequence_train")
                if (ws / "models.json").is_file() or (ws / "trained").is_dir():
                    return ws
        finally:
            db.close()
    except Exception:
        pass
    return None


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".sop_write_test"
        probe.write_text("", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def _default_writable_home() -> Path:
    try:
        from app.core.app_paths import APP_DIR
        cand = (APP_DIR / "sop_workspace").resolve()
        if _is_writable_dir(cand):
            return cand
    except Exception:
        pass
    home_cand = (Path.home() / "SOP_Inference").resolve()
    if _is_writable_dir(home_cand):
        return home_cand
    tmp_cand = (Path(tempfile.gettempdir()) / "sop_workspace").resolve()
    tmp_cand.mkdir(parents=True, exist_ok=True)
    return tmp_cand


def _sync_readonly_package_to_writable(src_root: Path, dst_home: Path, model_name: str) -> Path:
    """Copy read-only bundled model/weights into writable workspace so sop_sequence can write specs/ & outputs/."""
    (dst_home / "trained").mkdir(parents=True, exist_ok=True)
    (dst_home / "weights").mkdir(parents=True, exist_ok=True)
    (dst_home / "specs").mkdir(parents=True, exist_ok=True)
    (dst_home / "outputs").mkdir(parents=True, exist_ok=True)

    src_model = src_root / "trained" / model_name
    dst_model = dst_home / "trained" / model_name
    if src_model.is_dir() and not (
        (dst_model / "model.json").is_file() and (dst_model / "temporal.pt").is_file()
    ):
        shutil.copytree(src_model, dst_model, dirs_exist_ok=True)

    src_active = src_root / "trained" / "active_model.txt"
    dst_active = dst_home / "trained" / "active_model.txt"
    if src_active.is_file() and not dst_active.is_file():
        shutil.copy2(src_active, dst_active)

    src_weights = src_root / "weights"
    if src_weights.is_dir():
        for src_file in src_weights.rglob("*"):
            if not src_file.is_file():
                continue
            rel = src_file.relative_to(src_weights)
            dst_file = dst_home / "weights" / rel
            if not dst_file.is_file():
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)

    src_mj = src_root / "models.json"
    dst_mj = dst_home / "models.json"
    if src_mj.is_file():
        try:
            src_entries = json.loads(src_mj.read_text(encoding="utf-8"))
            dst_entries = json.loads(dst_mj.read_text(encoding="utf-8")) if dst_mj.is_file() else []
            by_name = {e["name"]: e for e in dst_entries if isinstance(e, dict) and e.get("name")}
            ordered = [e["name"] for e in dst_entries if isinstance(e, dict) and e.get("name")]
            for entry in src_entries:
                if isinstance(entry, dict) and entry.get("name"):
                    ename = entry["name"]
                    if ename not in by_name:
                        ordered.append(ename)
                        by_name[ename] = entry
            dst_mj.write_text(json.dumps([by_name[n] for n in ordered], indent=1), encoding="utf-8")
        except Exception:
            if not dst_mj.is_file():
                shutil.copy2(src_mj, dst_mj)

    return dst_home


def prepare_environment() -> Dict[str, Any]:
    global _env_info
    with _env_lock:
        if _env_info is not None:
            return _env_info
        saved_ws = None if _config.data_home else _read_saved_workspace_from_db()
        explicit = _config.data_home or (str(saved_ws) if saved_ws else None) or os.environ.get("SOP_MONITOR_HOME")
        home: Optional[Path] = None
        if explicit:
            cand = Path(explicit).expanduser().resolve()
            if _is_writable_dir(cand):
                home = cand
        if home is None:
            wheel_dir = _find_wheel_data_dir()
            if wheel_dir is not None and _is_writable_dir(wheel_dir):
                home = wheel_dir
        if home is None:
            home = _default_writable_home()
        os.environ["SOP_MONITOR_HOME"] = str(home)
        _env_info = {"home": str(home)}
        logger.info(f"[SEQ] Workspace home: {home}")
        return _env_info


def _home() -> Path:
    return Path(prepare_environment()["home"])


def set_data_home(new_home: Optional[str]) -> Dict[str, Any]:
    global _env_info
    with _env_lock:
        _config.data_home = str(Path(new_home).expanduser().resolve()) if new_home else None
        _env_info = None
    info = prepare_environment()
    if active_session_id() is None and is_loaded():
        unload()
    return info


def _wheel_pretrained_names(wheel_dir: Path) -> Optional[set]:
    try:
        pkg = wheel_dir.name
        sp = wheel_dir.parent.parent if pkg == "_data" else wheel_dir.parent
        prefix = f"{wheel_dir.parent.name}/_data/trained/" if pkg == "_data" else f"{pkg}/trained/"
        for rec in sorted(sp.glob("sop_*.dist-info/RECORD")):
            names = {
                rel[len(prefix):].split("/")[0]
                for line in rec.read_text(encoding="utf-8", errors="ignore").splitlines()
                for rel in [line.split(",", 1)[0].replace("\\", "/")]
                if rel.startswith(prefix) and rel.endswith("/model.json") and len(rel[len(prefix):].split("/")) == 2
            }
            if names:
                return names
    except Exception:
        pass
    return None


def _read_model_dir_entries(trained_dir: Path, active: Optional[str], source: str,
                            allowed_names: Optional[set] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not trained_dir.is_dir():
        return out
    for p in sorted(trained_dir.iterdir()):
        if not p.is_dir() or (allowed_names is not None and p.name not in allowed_names):
            continue
        f = p / "model.json"
        if not f.is_file() or not (p / "temporal.pt").is_file():
            continue
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
            out.append({
                "name": p.name, "trained_at": m.get("trained_at", ""),
                "steps": len((m.get("spec") or {}).get("steps") or []),
                "fps": m.get("fps"), "detectors": m.get("detectors") or [],
                "has_action_model": (p / "action_matcher.pt").is_file(),
                "active": p.name == active, "source": source, "is_pretrained": source == "wheel",
            })
        except Exception as e:
            out.append({"name": p.name, "error": str(e), "active": False,
                        "source": source, "is_pretrained": source == "wheel"})
    return out


def _resolve_model_root(name: str, home: Optional[Path] = None) -> Tuple[Path, str]:
    home = Path(home) if home else _home()
    if (home / "trained" / name / "model.json").is_file():
        return home, "workspace"
    wheel = _find_wheel_data_dir()
    if wheel and (wheel / "trained" / name / "model.json").is_file():
        allowed = _wheel_pretrained_names(wheel)
        if allowed is None or name in allowed:
            return wheel, "wheel"
    return home, "workspace"


def list_models(home: Optional[Path] = None) -> List[Dict[str, Any]]:
    home = Path(home) if home else _home()
    wheel = _find_wheel_data_dir()
    act = next((f.read_text(encoding="utf-8").strip()
                for f in (home / "trained" / "active_model.txt",
                          (wheel / "trained" / "active_model.txt") if wheel else None)
                if f and f.is_file()), None)
    ws = sorted(_read_model_dir_entries(home / "trained", act, "workspace"),
                key=lambda m: m.get("trained_at", ""), reverse=True)
    seen = {m["name"] for m in ws}
    whl: List[Dict[str, Any]] = []
    if wheel and wheel.resolve() != home.resolve():
        whl = sorted(
            [m for m in _read_model_dir_entries(wheel / "trained", act, "wheel", _wheel_pretrained_names(wheel))
             if m["name"] not in seen],
            key=lambda m: m.get("trained_at", ""), reverse=True,
        )
    return ws + whl


def resolve_model_name(requested: Optional[str] = None, home: Optional[Path] = None) -> str:
    home = Path(home) if home else _home()
    names = [m["name"] for m in list_models(home) if "error" not in m]
    if not names:
        raise SequenceModelError(f"No trained models in {home / 'trained'}")
    want = (requested or os.environ.get("SOP_MODEL_NAME") or _config.model_name or "").strip()
    if want:
        low = {n.lower(): n for n in names}
        match = want if want in names else low.get(want.lower()) or next(
            (n for n in names if n.lower().startswith(want.lower())), None
        )
        if match:
            return match
        raise SequenceModelError(f"Model '{want}' not found. Available: {', '.join(names)}")
    for f in (home / "trained" / "active_model.txt",
              ((_find_wheel_data_dir() or home) / "trained" / "active_model.txt")):
        if f.is_file():
            act = f.read_text(encoding="utf-8").strip()
            if act in names:
                return act
    return names[0]


def model_steps(name: Optional[str] = None, home: Optional[Path] = None) -> List[Dict[str, Any]]:
    name = resolve_model_name(name, home)
    root, _ = _resolve_model_root(name, home)
    m = json.loads((root / "trained" / name / "model.json").read_text(encoding="utf-8"))
    return [{"step": s["id"], "label": s.get("action_query") or s.get("text") or ""}
            for s in (m.get("spec") or {}).get("steps") or []]


def preflight(name: Optional[str] = None, home: Optional[Path] = None) -> Dict[str, Any]:
    name = resolve_model_name(name, home)
    root, source = _resolve_model_root(name, home)
    problems = [f"{name}/{f} is missing" for f in ("model.json", "temporal.pt")
                if not (root / "trained" / name / f).is_file()]
    return {"ok": not problems, "model": name, "source": source, "problems": problems}


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return _clean(o.item())
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return _clean(dataclasses.asdict(o))
    return o


# ---------------------------------------------
# Direct wrappers over sop_sequence.infer
# ---------------------------------------------
def is_loaded() -> bool:
    with _state_lock:
        return _mon is not None and _model_name is not None


def active_model_name() -> Optional[str]:
    with _state_lock:
        return _model_name


def active_session_id() -> Optional[str]:
    with _state_lock:
        return _active_session["session_id"] if _active_session is not None else None


def loaded_info() -> Dict[str, Any]:
    with _state_lock:
        return dict(_model_info)


def load(model_name: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
    global _mon, _model_name, _model_info
    with _state_lock:
        if _active_session is not None:
            raise SequenceBusyError(
                f"Cannot reload model while inspection '{_active_session['session_id']}' is running"
            )
        workspace_home = _home()
        name = resolve_model_name(model_name, workspace_home)
        if _mon is not None and name == _model_name and not force:
            return dict(_model_info)
        pre = preflight(name, workspace_home)
        if not pre["ok"]:
            raise SequenceModelError(f"Model '{name}' cannot be loaded: " + ", ".join(pre["problems"]))
        model_root, model_source = _resolve_model_root(name, workspace_home)
        if not _is_writable_dir(model_root):
            writable_target = workspace_home if _is_writable_dir(workspace_home) else _default_writable_home()
            logger.info(f"[SEQ] Read-only model root '{model_root}' -> syncing to writable '{writable_target}'")
            model_root = _sync_readonly_package_to_writable(model_root, writable_target, name)
        unload()

        t0 = time.time()
        logger.info(f"[SEQ] Loading {model_source} model '{name}' from {model_root}...")
        mon = _ml_load_model(str(model_root), model=name)
        steps = list(getattr(mon, "steps", None) or model_steps(name, workspace_home))
        detectors = list(getattr(mon, "detectors", None) or [])

        _mon = mon
        _model_name = name
        _model_info = _clean({
            "model": name,
            "home": str(model_root),
            "source": model_source,
            "detectors": detectors,
            "steps": steps,
            "load_seconds": round(time.time() - t0, 1),
        })
        logger.info(f"[SEQ] Model '{name}' ready in {_model_info['load_seconds']}s")
        return dict(_model_info)


def preload(model_name: Optional[str] = None) -> Dict[str, Any]:
    return load(model_name)


def unload() -> int:
    global _mon, _model_name, _model_info, _active_session
    with _state_lock:
        if _active_session is not None and _mon is not None:
            try:
                _ml_stop(_mon)
            except Exception:
                pass
            _active_session = None
        freed = 0
        try:
            freed = int(_ml_unload_model() or 0)
        except Exception as e:
            logger.warning(f"[SEQ] Unloading models: {e}")
        _mon = None
        _model_name = None
        _model_info = {}
        return freed


shutdown = unload


def start_cycle(
    session_id: str,
    model_name: Optional[str] = None,
    cycle_mode: Optional[bool] = None,
) -> Tuple[Any, str, List[Dict[str, Any]]]:
    global _active_session
    with _state_lock:
        if _active_session is not None:
            old_sid = _active_session["session_id"]
            idle_s = time.time() - _active_session["last_activity"]
            if old_sid == session_id or idle_s > _config.stale_session_s:
                stop_cycle(old_sid, _mon)
            else:
                raise SequenceBusyError(f"Inspection '{old_sid}' is currently running on the GPU")

        want = resolve_model_name(model_name) if model_name else None
        if _mon is None or (want is not None and want != _model_name):
            load(want)

        _ml_start(_mon, session_id)
        if cycle_mode is not None:
            _ml_set_cycle_mode(_mon, bool(cycle_mode), auto_next=True)
        _active_session = {"session_id": session_id, "last_activity": time.time()}
        return _mon, str(_model_name), list(_model_info.get("steps") or [])


def process(mon: Any, frame_bgr: np.ndarray, t: Optional[float] = None) -> Dict[str, Any]:
    res = _clean(_ml_process_frame(mon, frame_bgr, t))
    with _state_lock:
        if _active_session is not None:
            _active_session["last_activity"] = time.time()
    return res


def draw(
    frame_bgr: np.ndarray,
    result: Optional[Dict[str, Any]],
    boxes: bool = True,
    sidebar: bool = True,
) -> np.ndarray:
    try:
        kwargs: Dict[str, Any] = {"boxes": boxes, "sidebar": sidebar}
        return _ml_draw_frame(frame_bgr, result, **kwargs)
    except TypeError:
        return _ml_draw_frame(frame_bgr, result, boxes=boxes)


def stop_cycle(session_id: Optional[str], mon: Any, discard: bool = False) -> Dict[str, Any]:
    global _active_session
    try:
        if mon is None:
            return {
                "verdict": None, "status": "no_frames", "sequence": [], "steps": [],
                "anomalies": ["no monitor loaded"], "stopped": False,
            }
        if discard:
            # Drop idle/waiting frame buffer cleanly without running slow end-of-cycle verification.
            with _state_lock:
                try:
                    _ml_start(mon, "_discard")
                except Exception:
                    pass
            return {
                "verdict": None, "status": "discarded", "sequence": [], "steps": [],
                "anomalies": [], "stopped": True,
            }
        return _clean(_ml_stop(mon))
    finally:
        with _state_lock:
            if _active_session is not None and (session_id is None or _active_session["session_id"] == session_id):
                _active_session = None


def draw_final(frame_bgr: Any, verdict: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    return _ml_draw_final(frame_bgr, verdict)
