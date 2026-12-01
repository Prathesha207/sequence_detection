"""
sequence_inference.py - Lean ML Orchestrator for SOP Sequence Detection (sop_sequence 1.0.7).
Delegates all inference to `sop_sequence.infer.run()` / `release()` for both camera frame streams
and video files, passing ML results straight through without hardcoded business logic.
"""
from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import sop_sequence as ss
from sop_sequence import infer as pkg_infer

try:
    from app.core.logger import setup_logger
    logger = setup_logger("sequence-inference")
except Exception:
    logger = logging.getLogger("sequence-inference")

__all__ = [
    "SequenceInferenceError", "SequenceModelError", "SequenceBusyError",
    "SequenceConfig", "configure", "get_config", "prepare_environment", "set_data_home",
    "import_infer", "list_models", "resolve_model_name", "preflight", "model_steps",
    "SequenceEngine", "SequenceSession", "FrameResult", "FinalResult",
    "get_engine", "set_engine", "preload", "shutdown", "merge_final", "draw_final",
]

_FRAME_END = object()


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
    save_results: bool = False
    out_dir: Optional[str] = None
    check_every_s: Optional[float] = None
    stale_session_s: float = 300.0
    stream_annotated: bool = os.environ.get("SOP_STREAM_ANNOTATED", "0") == "1"


_config = SequenceConfig()
_env_lock, _env_info = threading.Lock(), None
_engine: Optional[SequenceEngine] = None
_engine_lock = threading.Lock()


def configure(**kw) -> SequenceConfig:
    for k, v in kw.items():
        if hasattr(_config, k):
            setattr(_config, k, v)
    return _config


def get_config() -> SequenceConfig:
    return _config


def _torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def _find_wheel_data_dir() -> Optional[Path]:
    """Return installed sop_sequence wheel package folder."""
    p = Path(ss.data_folder).resolve()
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


def prepare_environment() -> Dict[str, Any]:
    global _env_info
    with _env_lock:
        if _env_info is not None:
            return _env_info
        saved_ws = None if _config.data_home else _read_saved_workspace_from_db()
        explicit = _config.data_home or (str(saved_ws) if saved_ws else None) or os.environ.get("SOP_MONITOR_HOME")
        home = Path(explicit).expanduser().resolve() if explicit else (
            _find_wheel_data_dir() or (Path.home() / "SOP_Inference").resolve()
        )
        try:
            home.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
        _env_info = {"home": str(home)}
        logger.info(f"[SEQ] Workspace home: {home}")
        return _env_info


def _home() -> Path:
    return Path(prepare_environment()["home"])


def _default_out_dir(workspace_home: Path) -> str:
    if _config.out_dir:
        return _config.out_dir
    try:
        from app.core.app_paths import get_inference_base_dir
        return str(get_inference_base_dir())
    except Exception:
        out_dir = (workspace_home.parent / "sequence_inference").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        return str(out_dir)


def set_data_home(new_home: Optional[str]) -> Dict[str, Any]:
    global _env_info
    with _env_lock:
        target = str(Path(new_home).expanduser().resolve()) if new_home else None
        _config.data_home = target
        _env_info = None
    info = prepare_environment()
    if _engine is not None and _engine.active_session_id is None:
        try:
            _engine.close()
        except Exception as e:
            logger.warning(f"[SEQ] Reset engine for {info['home']}: {e}")
    return info


def import_infer(model_root: Optional[Path] = None):
    """Return the installed sop_sequence.infer module after verifying a valid model package exists."""
    prepare_environment()
    for cand in [Path(p).resolve() for p in (model_root, _home(), ss.data_folder) if p]:
        if (cand / "models.json").is_file() and (cand / "trained").is_dir():
            return pkg_infer
    raise SequenceModelError("No valid model package (models.json + trained/) found for sop_sequence.infer")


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
        whl = sorted([m for m in _read_model_dir_entries(wheel / "trained", act, "wheel", _wheel_pretrained_names(wheel))
                      if m["name"] not in seen], key=lambda m: m.get("trained_at", ""), reverse=True)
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


@dataclass
class FrameResult:
    stats: Dict[str, Any]
    status: Any
    frame_size: Tuple[int, int] = (0, 0)
    annotated_bgr: Optional[np.ndarray] = None


@dataclass
class FinalResult:
    stats: Dict[str, Any]
    raw: Any = None


def merge_final(stats: Dict[str, Any], final: FinalResult) -> Dict[str, Any]:
    verdict = final.stats.get("verdict")
    merged = _clean({
        **stats,
        **final.stats,
        "final": True,
        "verdict": verdict,
        "state": verdict,
        "status": verdict or stats.get("status"),
        "status_color": (final.stats.get("status_bar") or {}).get("color"),
    })
    stats.clear()
    stats.update(merged)
    return stats


def draw_final(frame_bgr: np.ndarray, final: FinalResult) -> np.ndarray:
    """Render a clean verdict banner on frame_bgr directly from ML's FinalResult dict."""
    img = frame_bgr.copy()
    stats = final.stats if isinstance(final.stats, dict) else {}
    verdict = str(stats.get("verdict") or "DONE")
    bar = stats.get("status_bar") or {}
    text = str(bar.get("text") or f"VERDICT: {verdict}   sequence {stats.get('sequence', [])}")
    col_map = {"NORMAL": (141, 211, 95), "ANOMALY": (107, 107, 255), "UNCERTAIN": (78, 193, 242)}
    accent = col_map.get(verdict, (240, 235, 235))
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, min(72, max(48, h // 10))), (20, 22, 28), -1)
    cv2.putText(img, text[:110], (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, accent, 2, cv2.LINE_AA)
    anomalies = stats.get("anomalies") or []
    if anomalies:
        cv2.putText(img, str(anomalies[0])[:110], (16, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 255), 1, cv2.LINE_AA)
    return img


def _scale_detections(detections: List[Dict[str, Any]], src_hw: Tuple[int, int],
                      dst_hw: Tuple[int, int]) -> List[Dict[str, Any]]:
    H, W = dst_hw
    fh, fw = src_hw
    sx, sy = W / float(fw or W), H / float(fh or H)
    out = []
    for i, det in enumerate(detections or []):
        box = det.get("box") or []
        if len(box) < 4:
            continue
        out.append({
            "id": i,
            **det,
            "box": [round(float(v) * s, 1) for v, s in zip(box[:4], (sx, sy, sx, sy))],
        })
    return out


def _draw_boxes(img_bgr: np.ndarray, detections: List[Dict[str, Any]],
                frame_size: Optional[List[int]] = None) -> np.ndarray:
    H, W = img_bgr.shape[:2]
    fw, fh = (frame_size or [W, H])[:2]
    sx, sy = W / float(fw or W), H / float(fh or H)
    for d in detections or []:
        box = d.get("box") or []
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = (int(round(float(v) * s)) for v, s in zip(box[:4], (sx, sy, sx, sy)))
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (80, 200, 120), 2)
        cv2.putText(img_bgr, f"{d.get('name', '')} {float(d.get('conf', 0.0)):.2f}",
                    (x1, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 200, 120), 1, cv2.LINE_AA)
    return img_bgr


def _stats_from_frame_dict(
    d: Dict[str, Any],
    model_name: str,
    steps: List[Dict[str, Any]],
    frame_hw: Tuple[int, int],
) -> Dict[str, Any]:
    """Forward ML 1.0.7 run() frame dict verbatim, preserving UI-expected keys."""
    clean_d = {k: v for k, v in d.items() if k not in ("type", "image_rgb", "annotated_bgr")}
    ml_seq = list(clean_d.get("sequence") or [])
    by_step: Dict[int, Dict[str, Any]] = {}
    for item in ml_seq:
        if isinstance(item, dict) and item.get("step") is not None:
            by_step.setdefault(int(item["step"]), item)
    steps_out = [
        {**by_step[sid], "status": by_step[sid].get("kind")}
        if sid in by_step
        else {"step": sid, "label": s.get("label", ""), "kind": "waiting", "status": "waiting"}
        for s in steps for sid in [int(s["step"])]
    ]
    fw, fh = (clean_d.get("frame_size") or (frame_hw[1], frame_hw[0]))[:2]
    ml_status = clean_d.get("status")
    done = int(clean_d.get("steps_done") or 0)
    active_state = bool(
        done > 0
        or clean_d.get("doing")
        or clean_d.get("taken")
        or clean_d.get("pending")
        or clean_d.get("warnings")
        or (ml_status not in (None, "IDLE"))
    )
    return _clean({
        **clean_d,
        "model": clean_d.get("model") or model_name,
        "steps": steps_out,
        "record": active_state,
        "final": False,
        "verdict": None,
        "anomalies": [],
        "detections": _scale_detections(clean_d.get("detections") or [], (int(fh), int(fw)), frame_hw),
    })


def _final_from_result(row: Dict[str, Any], model_name: str, steps: List[Dict[str, Any]]) -> FinalResult:
    d = {k: v for k, v in (row or {}).items() if k not in ("type", "frames")}
    seq = list(d.get("sequence") or [])
    total = len(d.get("steps") or []) or len(steps)
    verdict = d.get("verdict")
    return FinalResult(
        stats=_clean({
            **d,
            "model": d.get("model") or model_name,
            "state": verdict,
            "order_done": seq,
            "steps_done": len(seq),
            "steps_total": total,
        }),
        raw=row,
    )


class SequenceSession:
    """Per-frame orchestrator backed by `sop_sequence.infer.run(..., stream=True)`."""

    def __init__(self, engine: SequenceEngine, model_root: Path, model_name: str,
                 steps: List[Dict[str, Any]], session_id: str, kind: str,
                 source: Optional[str], out_dir: str):
        self.engine = engine
        self.model_root = model_root
        self.model_name = model_name
        self.steps = [dict(s) for s in steps]
        self.session_id = session_id
        self.kind = kind
        self.source = source
        self._out_dir = out_dir
        self.lock = threading.RLock()
        self.closed = self.finished = False
        self.final: Optional[FinalResult] = None
        self.last_stats: Optional[Dict[str, Any]] = None
        self.frames = 0
        self.last_activity = time.time()
        self._in_q: "queue.Queue[Any]" = queue.Queue()
        self._stop_event = threading.Event()
        self._iter: Optional[Iterator[Dict[str, Any]]] = None

    def _frame_generator(self):
        while True:
            item = self._in_q.get()
            if item is _FRAME_END:
                return
            yield item

    def _start_stream(self) -> None:
        session_out = str(Path(self._out_dir) / self.session_id)
        self._iter = pkg_infer.run(
            str(self.model_root),
            self._frame_generator(),
            output_dir=session_out,
            model=self.model_name,
            name=self.session_id,
            stream=True,
            draw=True,
            with_image=False,
            keep_frames=False,
            keep_loaded=True,
            stop_event=self._stop_event,
        )

    def process(self, frame_bgr: np.ndarray, t: Optional[float] = None) -> FrameResult:
        with self.lock:
            if self.closed:
                raise SequenceInferenceError(f"Session {self.session_id} is already finished")
            if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3:
                raise ValueError("process() requires a BGR image (H, W, 3)")
            self._in_q.put((frame_bgr, float(t) if t is not None else None))
            if self._iter is None:
                self._start_stream()

            torch = _torch()
            with (torch.inference_mode() if torch is not None else contextlib.nullcontext()):
                ev = next(self._iter)

            if ev.get("type") != "frame":
                raise SequenceInferenceError(ev.get("error") or "ML stream ended unexpectedly")

            annotated_bgr = ev.pop("annotated_bgr", None)
            ev.pop("image_rgb", None)
            self.frames += 1
            self.last_activity = time.time()
            self.last_stats = _stats_from_frame_dict(ev, self.model_name, self.steps, frame_bgr.shape[:2])
            return FrameResult(
                stats=self.last_stats,
                status=ev,
                frame_size=(frame_bgr.shape[1], frame_bgr.shape[0]),
                annotated_bgr=annotated_bgr,
            )

    def draw(self, frame_bgr: np.ndarray, fr: Optional[FrameResult] = None,
             boxes: bool = True, hud: bool = True) -> np.ndarray:
        img = (
            fr.annotated_bgr.copy()
            if (hud and fr is not None and fr.annotated_bgr is not None)
            else frame_bgr.copy()
        )
        if boxes and fr is not None:
            dets = (fr.stats or {}).get("detections") or []
            _draw_boxes(img, dets)
        return img

    def finish(self) -> FinalResult:
        with self.lock:
            if self.finished and self.final is not None:
                return self.final
            row: Dict[str, Any] = {}
            if self._iter is not None:
                try:
                    self._in_q.put(_FRAME_END)
                    for item in self._iter:
                        if item.get("type") == "result":
                            row = item
                finally:
                    try:
                        self._iter.close()
                    except Exception:
                        pass
                    self._iter = None
            if row and row.get("verdict") is not None:
                self.final = _final_from_result(row, self.model_name, self.steps)
            else:
                err = row.get("error") or "no frames processed"
                self.final = FinalResult(stats={"verdict": None, "sequence": [], "order_done": [], "anomalies": [err]})
            self.finished = self.closed = True
            self.engine._release(self)
            return self.final

    def abort(self, reason: str = "") -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self._stop_event.set()
            self._in_q.put(_FRAME_END)
            if self._iter is not None:
                try:
                    for _ in self._iter:
                        pass
                except Exception as e:
                    logger.debug(f"[SEQ] abort drain: {e}")
                finally:
                    try:
                        self._iter.close()
                    except Exception:
                        pass
                    self._iter = None
            self.engine._release(self)
            logger.info(f"[SEQ] {self.session_id}: dropped ({reason})")

    def idle_s(self) -> float:
        return time.time() - self.last_activity


class SequenceEngine:
    def __init__(self):
        self._lock = threading.RLock()
        self._active: Optional[SequenceSession] = None
        self._active_run_id: Optional[str] = None
        self._model_root: Optional[Path] = None
        self.model_name: Optional[str] = None
        self.info: Dict[str, Any] = {}

    @property
    def loaded(self) -> bool:
        return self._model_root is not None and self.model_name is not None

    @property
    def active_session_id(self) -> Optional[str]:
        if self._active is not None:
            return self._active.session_id
        return self._active_run_id

    def load(self, model_name: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self.active_session_id is not None:
                raise SequenceBusyError(f"Cannot reload model while inspection '{self.active_session_id}' is running")
            workspace_home = _home()
            name = resolve_model_name(model_name, workspace_home)
            if self.loaded and name == self.model_name and not force:
                return self.info
            pre = preflight(name, workspace_home)
            if not pre["ok"]:
                raise SequenceModelError(f"Model '{name}' cannot be loaded: " + ", ".join(pre["problems"]))
            model_root, model_source = _resolve_model_root(name, workspace_home)
            self.close()

            t0 = time.time()
            logger.info(f"[SEQ] Loading {model_source} model '{name}' from {model_root} via sop_sequence 1.0.7...")
            if hasattr(pkg_infer, "_session"):
                warm = pkg_infer._session(str(model_root), name, True)
                steps = list(warm.steps)
                detectors = list(getattr(warm.monitor, "detectors", []) or [])
            else:
                steps = model_steps(name, workspace_home)
                detectors = []

            self._model_root = model_root
            self.model_name = name
            self._cudnn_benchmark_off()
            torch = _torch()
            self.info = _clean({
                "model": name,
                "home": str(model_root),
                "source": model_source,
                "detectors": detectors,
                "steps": steps,
                "cuda": bool(torch is not None and torch.cuda.is_available()),
                "load_seconds": round(time.time() - t0, 1),
            })
            logger.info(f"[SEQ] Model '{name}' ready in {self.info['load_seconds']}s")
            return self.info

    def close(self) -> None:
        with self._lock:
            if self._active is not None:
                self._active.abort("Engine closed")
            try:
                pkg_infer.release()
            except Exception as e:
                logger.warning(f"[SEQ] Releasing models: {e}")
            self._model_root = None
            self.model_name = None
            self.info = {}

    @staticmethod
    def _cudnn_benchmark_off() -> None:
        torch = _torch()
        if torch is not None:
            try:
                torch.backends.cudnn.benchmark = False
            except Exception:
                pass

    def _ensure_ready(self, session_id: str, model_name: Optional[str]) -> Tuple[Path, str, List[Dict[str, Any]]]:
        a = self._active
        if a is not None:
            if a.session_id == session_id:
                a.abort("Replaced by new run")
            elif a.idle_s() > _config.stale_session_s:
                a.abort(f"Idle {a.idle_s():.0f}s - taken over by '{session_id}'")
            else:
                raise SequenceBusyError(f"Inspection '{a.session_id}' is currently running on the GPU")
        if self._active_run_id is not None:
            raise SequenceBusyError(f"Inspection '{self._active_run_id}' is currently running on the GPU")
        want = resolve_model_name(model_name) if model_name else None
        if not self.loaded or (want is not None and want != self.model_name):
            self.load(want)
        self._cudnn_benchmark_off()
        assert self._model_root is not None and self.model_name is not None
        return self._model_root, self.model_name, list(self.info.get("steps") or [])

    def open_session(self, session_id: str, kind: str = "video", source: Optional[str] = None,
                     model_name: Optional[str] = None) -> SequenceSession:
        with self._lock:
            model_root, active_name, steps = self._ensure_ready(session_id, model_name)
            sess = SequenceSession(
                self, model_root, active_name, steps, session_id, kind, source, _default_out_dir(_home())
            )
            self._active = sess
            logger.info(f"[SEQ] Session '{session_id}' ({kind}) started on model '{active_name}'")
            return sess

    def run_video(
        self,
        video_path: str,
        session_id: str = "video",
        model_name: Optional[str] = None,
        on_frame: Optional[Callable[[Dict[str, Any], np.ndarray, np.ndarray], None]] = None,
        stop_event: Optional[threading.Event] = None,
        output_dir: Optional[str] = None,
        fps: Optional[float] = None,
    ) -> FinalResult:
        """Run sop_sequence 1.0.7 infer.run() directly on a video file with warm GPU caching."""
        with self._lock:
            model_root, active_name, steps = self._ensure_ready(session_id, model_name)
            self._active_run_id = session_id

        out_dir = output_dir or str(Path(_default_out_dir(_home())) / session_id)

        def _on_ml_frame(d: Dict[str, Any]) -> None:
            if on_frame is None:
                return
            img_rgb = d.pop("image_rgb", None)
            ann_bgr = d.pop("annotated_bgr", None)
            if img_rgb is not None:
                raw_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            elif ann_bgr is not None:
                raw_bgr = ann_bgr
            else:
                return
            h_f, w_f = raw_bgr.shape[:2]
            stats = _stats_from_frame_dict(d, active_name, steps, (h_f, w_f))
            if ann_bgr is None:
                ann_bgr = raw_bgr.copy()
            _draw_boxes(ann_bgr, d.get("detections") or [], d.get("frame_size"))
            on_frame(stats, ann_bgr, raw_bgr)

        try:
            torch = _torch()
            with (torch.inference_mode() if torch is not None else contextlib.nullcontext()):
                summary = pkg_infer.run(
                    str(model_root),
                    str(video_path),
                    output_dir=out_dir,
                    model=active_name,
                    name=session_id,
                    fps=fps,
                    on_frame=_on_ml_frame if on_frame is not None else None,
                    stop_event=stop_event,
                    draw=on_frame is not None,
                    with_image=on_frame is not None,
                    keep_frames=False,
                    keep_loaded=True,
                )
            results = summary.get("results") or []
            if not results:
                raise SequenceInferenceError(summary.get("error") or "Video inference produced no result")
            row = results[0]
            if row.get("verdict") is None and not (stop_event is not None and stop_event.is_set()):
                raise SequenceInferenceError(row.get("error") or summary.get("error") or "Video inference failed")
            return _final_from_result(row, active_name, steps)
        finally:
            with self._lock:
                if self._active_run_id == session_id:
                    self._active_run_id = None

    def _release(self, sess: SequenceSession) -> None:
        with self._lock:
            if self._active is sess:
                self._active = None

    def steps(self) -> List[Dict[str, Any]]:
        return list(self.info.get("steps") or [])


def get_engine() -> SequenceEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = SequenceEngine()
        return _engine


def set_engine(engine: SequenceEngine) -> None:
    global _engine
    with _engine_lock:
        _engine = engine


def preload(model_name: Optional[str] = None) -> Dict[str, Any]:
    return get_engine().load(model_name)


def shutdown() -> None:
    global _engine
    with _engine_lock:
        e, _engine = _engine, None
    if e is not None:
        e.close()
