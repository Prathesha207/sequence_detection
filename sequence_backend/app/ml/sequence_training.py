"""
sequence_training.py - Thin ML bridge for sop_sequence 1.0.15 training.

Imports and validates only the wheel training methods actually used by the backend
(`train`, `check_setup`) plus wheel config, stage map, and time-estimate readers.
"""
from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from sop_sequence import data_folder as _SOP_DATA_FOLDER
from sop_sequence.train import check_setup as _ml_check_setup, train as _ml_train

_REQUIRED_TRAIN_METHODS = ("train", "check_setup")
_TRAIN_CALLS = {"train": _ml_train, "check_setup": _ml_check_setup}
_missing_methods = [m for m in _REQUIRED_TRAIN_METHODS if not callable(_TRAIN_CALLS.get(m))]
if _missing_methods:
    raise ImportError(f"sop_sequence.train missing required methods: {', '.join(_missing_methods)}")

__all__ = [
    "_REQUIRED_TRAIN_METHODS",
    "check_setup",
    "train",
    "read_bridge_stage_maps",
    "read_wheel_config",
    "compute_bridge_estimate",
]


def _parse_stage_info(ts_text: str) -> List[Tuple[int, str, str, str]]:
    """Extract STAGE_INFO {idx: (key, title, detail)} from wheel train_sequence.py."""
    m = re.search(r"STAGE_INFO\s*=\s*(\{.*?\n\})", ts_text, re.DOTALL)
    if m:
        try:
            raw = ast.literal_eval(m.group(1))
            if isinstance(raw, dict):
                return sorted(
                    (
                        (int(k), str(v[0]), str(v[1]), str(v[2]))
                        for k, v in raw.items()
                        if isinstance(v, tuple) and len(v) >= 3
                    ),
                    key=lambda x: x[0],
                )
        except Exception:
            pass
    matches = re.findall(r'@stage\(\s*(\d+)\s*,\s*"([^"]+)"\s*\)', ts_text)
    return sorted(((int(n), key, key, "") for n, key in matches), key=lambda x: x[0])


def read_bridge_stage_maps() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Read P1 (detect_objects) and P2 (train_detector) stage maps from sop_sequence."""
    try:
        db_mod = importlib.import_module("sop_sequence.training.detection_bridge")
        return (
            dict(getattr(db_mod, "P1_STAGES", {}) or {}),
            dict(getattr(db_mod, "P2_STAGES", {}) or {}),
        )
    except Exception:
        return {}, {}


def read_wheel_config() -> Dict[str, Any]:
    """Read merged ML training defaults and STAGE_INFO from the installed sop_sequence wheel."""
    info: Dict[str, Any] = {"kind": "", "fps": 0.0, "total_stages": 0, "stages": []}
    try:
        db_mod = importlib.import_module("sop_sequence.training.detection_bridge")
        cfg = db_mod.load_config() or {}
        info["kind"] = str(cfg.get("kind") or "").upper()
        info["fps"] = float(cfg.get("fps") or 0.0)

        ts_file = Path(_SOP_DATA_FOLDER) / "training" / "train_sequence.py"
        if ts_file.is_file():
            parsed = _parse_stage_info(ts_file.read_text(encoding="utf-8"))
            if parsed:
                info["stages"] = parsed
                info["total_stages"] = max(n for n, *_ in parsed) + 1
    except Exception:
        pass
    return info


def compute_bridge_estimate(
    session: Optional[str],
    video_path: Optional[str],
    seq_fps: float,
) -> Dict[str, Any]:
    """Query sop_sequence detection_bridge.estimate() safely for pre-run time estimates."""
    try:
        db_mod = importlib.import_module("sop_sequence.training.detection_bridge")
        return dict(db_mod.estimate(session=session, video=video_path, seq_fps=seq_fps or 30.0) or {})
    except Exception:
        return {}


def check_setup(config: Optional[str] = None) -> Dict[str, Any]:
    """Verify object detection environment readiness via sop_sequence.train.check_setup."""
    return dict(_ml_check_setup(config=config))


def train(
    input: Optional[str] = None,
    prompt: Optional[str] = None,
    session: Optional[str] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], Any]] = None,
    stop_event: Any = None,
    roi: Optional[List[int]] = None,
    model_dir: Optional[str] = None,
    config: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full sop_sequence.train.train pipeline and return its result dict."""
    return dict(
        _ml_train(
            input=input,
            prompt=prompt,
            session=session,
            on_progress=on_progress,
            stop_event=stop_event,
            roi=roi,
            model_dir=model_dir,
            config=config,
        )
        or {}
    )
