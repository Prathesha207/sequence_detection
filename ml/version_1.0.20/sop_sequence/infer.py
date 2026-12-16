#!/usr/bin/env python3
"""
infer.py - SOP sequence INFERENCE, the application's entry point.

Frames in, results out. Nothing is written to disk here (the application stores the results it gets back), and no
FPS is hardcoded. The ML code (inference/infer.py) is only imported and called; it is never changed.

    # One call (frames = BGR images in order, a list or a generator):
    out = infer.main(frames, model_dir, fps=25)
    # -> {"model", "steps", "status", "results": [verdict], "frames": [one dict per frame]}

    # Frame by frame (video or live camera):
    mon = infer.load_model(model_dir)                # load models onto the GPU once (the model's trained rate)
    infer.start(mon, "cycle_1")                      # start one inspection cycle
    result = infer.process_frame(mon, frame_bgr, t)  # t = frame_idx / video_fps (file) or None (camera wall clock)
    shown = infer.draw_frame(frame_bgr, result)      # optional: boxes + status bar + steps panel, from the dict
    verdict = infer.stop(mon)                        # finalize the cycle -> verdict dict (NORMAL / ANOMALY / UNCERTAIN)
    card = infer.draw_final(shown, verdict)          # optional: end-of-cycle verdict card, from the dict
    infer.unload_model()                             # free the GPU

model_dir = the model package from train.py, or the training SESSION folder (its sequence_model is used).
"""
from __future__ import annotations

import gc
import importlib
import math
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
_LOCK = threading.RLock()                                  # one frame / load / stop at a time
_package: Dict[str, Any] = {"folder": None, "ml": None}   # the package whose ML code is imported right now


# ---------------------------------------------
# Import the ML code
# ---------------------------------------------
def package_dir(model_dir: str | Path) -> Path:
    """The model package folder (<session>/sequence_model when given a training session folder)."""
    folder = Path(model_dir).expanduser().resolve()
    if (folder / "session.json").is_file() and (folder / "sequence_model").is_dir():
        return folder / "sequence_model"
    return folder


def _module_names() -> List[str]:
    return ([f"{__package__}.inference.infer"] if __package__ else []) + ["inference.infer"]


def _clear_ml_modules() -> None:
    for name in _module_names():
        for stale in (name, name.rpartition(".")[0]):
            sys.modules.pop(stale, None)


def _import_ml():
    """Import the ML code fresh: it reads SOP_MONITOR_HOME while it is imported."""
    _clear_ml_modules()
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))
    last: Optional[Exception] = None
    for name in _module_names():
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as e:
            if e.name not in (name, name.rpartition(".")[0]):
                raise                                      # a missing dependency of the ML code: show it as it is
            last = e
    raise ImportError(f"ML engine (inference/infer.py) was not found under {_HERE}") from last


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def engine(model_dir: Optional[str | Path] = None):
    """The ML module. A new model_dir unloads the previous package first. None = the package loaded before."""
    with _LOCK:
        if model_dir is None:
            if _package["ml"] is None:
                raise RuntimeError("No model is loaded: call load_model(model_dir) first.")
            return _package["ml"]

        folder = package_dir(model_dir)
        if _package["ml"] is None or _package["folder"] != folder:
            if not (folder / "models.json").is_file() or not (folder / "trained").is_dir():
                raise FileNotFoundError(
                    f"{folder} is not a model package from train.py (models.json / trained/ missing)")
            if _package["ml"] is not None:
                try:
                    _package["ml"].unload_model()
                finally:
                    _clear_ml_modules()
                    _package.update(folder=None, ml=None)
                    _free_gpu()
            os.environ["SOP_MONITOR_HOME"] = str(folder)
            _package.update(folder=folder, ml=_import_ml())
        return _package["ml"]


# ---------------------------------------------
# Input checks
# ---------------------------------------------
def _as_bgr(frame: Any) -> np.ndarray:
    """Any image-like input -> contiguous uint8 BGR (H, W, 3). Values are expected in 0..255."""
    if frame is None:
        raise ValueError("Expected an image frame, got None")
    a = np.asarray(frame)
    if a.ndim == 3 and a.shape[2] == 1:
        a = a[:, :, 0]
    if a.ndim == 2:
        a = np.stack([a] * 3, axis=-1)
    elif a.ndim == 3 and a.shape[2] == 4:
        a = a[:, :, :3]
    if a.ndim != 3 or a.shape[2] != 3 or a.size == 0:
        raise ValueError(f"Frame must be an image (H, W, 3), got shape {a.shape}")
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def _time(t: Optional[float]) -> Optional[float]:
    """Frame time in seconds (finite, >= 0), or None for the wall clock."""
    if t is None:
        return None
    val = float(t)
    if not math.isfinite(val) or val < 0:
        raise ValueError(f"t must be a finite number of seconds >= 0, got {val}")
    return val


def _rate(value: Optional[float], name: str) -> Optional[float]:
    if value is None:
        return None
    val = float(value)
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"{name} must be > 0 (or None), got {val}")
    return val


# ---------------------------------------------
# The result of one frame
# ---------------------------------------------
def frame_result(d: Dict[str, Any]) -> Dict[str, Any]:
    """The ML code's frame dict (FrameStatus.as_dict()) -> the dict the application gets."""
    seq = d.get("sequence") or []
    return {
        "frame": d["frame"],                                       # 1-based in this cycle
        "frame_index": d["frame"] - 1,                             # 0-based
        "t": d["t"],                                               # seconds since the first frame of the cycle
        "status": d.get("status"),                                 # INSPECTING / STEP IN PROGRESS / OUT OF ORDER
        "status_color": d.get("status_color"),                     # '#rrggbb'
        "steps_done": d.get("steps_done", 0),
        "steps_total": d.get("steps_total", 0),
        "order_done": d.get("order_done", []),                     # step ids in the order they were done
        "in_progress": [r["step"] for r in seq if r.get("kind") in ("doing", "taken")],   # being worked on now
        "warnings": [{"step": r.get("step"), "text": r.get("text"), "note": r.get("note", "")}
                     for r in seq if r.get("kind") in ("warning", "out_of_order")],       # taken / done out of order
        "sequence": seq,                                           # every step: kind, label, t, text, color, note
        "events": d.get("events", []),                             # what changed on this frame
        "detections": d.get("detections", []),                     # name, conf, box, box_original, model
        "model": d.get("model"),
        "model_frame": d.get("model_frame"),                       # this frame also went to the step model
        "frame_size": d.get("frame_size"),                         # analysed frame (w, h)
        "source_size": d.get("source_size"),                       # your frame (w, h)
        "latency_ms": {"total": d.get("frame_ms"), **(d.get("stage_ms") or {})},   # detect / features / tcn / step_check
        "fps": d.get("fps"),
        "not_done": d.get("not_done", []),                         # (14 Dec) experiment: steps NOT DONE PROPERLY (box + outline, 0-1)
        "cycle_state": d.get("cycle_state"),                       # (16 Dec) cycle mode only: WAITING / ACTIVE / COMPLETED / ABORTED (else None)
        "cycle_reason": d.get("cycle_reason"),                     # unit_arrived / all_steps_done / product_removed
    }


# ---------------------------------------------
# Drawing (from plain dicts only: works without the model, even after unload_model())
# ---------------------------------------------
def _hex_bgr(h: Optional[str]) -> Tuple[int, int, int]:
    """'#rrggbb' -> (b, g, r)"""
    h = (h or "#ffffff").lstrip("#")
    if len(h) != 6:
        return (255, 255, 255)
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def _box_color(name: Any) -> Tuple[int, int, int]:
    """One fixed colour (b, g, r) per object name."""
    n = sum(ord(c) * (i + 3) for i, c in enumerate(str(name)))
    return ((n * 53) % 156 + 80, (n * 97) % 156 + 80, (n * 29) % 156 + 80)


def _text(img: np.ndarray, s: str, x: float, y: float, scale: float, color: Tuple[int, int, int], thick: int = 1) -> None:
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_boxes(frame_bgr: Any, result: Optional[Dict[str, Any]]) -> np.ndarray:
    """A copy of the frame with the detection boxes + names (box_original = YOUR frame's pixels)."""
    img = _as_bgr(frame_bgr).copy()
    H, W = img.shape[:2]
    fs, th = max(0.4, min(W, H) / 1100.0), max(1, int(round(min(W, H) / 400.0)))
    for d in (result or {}).get("detections") or ():
        b = d.get("box_original")
        if b is None or len(b) < 4:
            b = d.get("box")
        if b is None or len(b) < 4:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in b[:4])
        col = _box_color(d.get("name"))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, th)
        _text(img, f'{d.get("name", "")} {float(d.get("conf", 0.0)):.2f}', x1 + 2, max(14, y1 - 5), fs, col, th)
    return img


def draw_frame(frame_bgr: Any, result: Optional[Dict[str, Any]], boxes: bool = True) -> np.ndarray:
    """A copy of the frame with the boxes, the status bar and the steps panel (result = process_frame()'s dict)."""
    if not result:
        return _as_bgr(frame_bgr).copy()
    img = draw_boxes(frame_bgr, result) if boxes else _as_bgr(frame_bgr).copy()
    H, W = img.shape[:2]
    fs, row = max(0.45, min(W, H) / 1000.0), max(20, int(min(W, H) * 0.04))
    bar = img.copy()
    cv2.rectangle(bar, (0, 0), (W, row + 8), (0, 0, 0), -1)
    img = cv2.addWeighted(bar, 0.6, img, 0.4, 0)
    model_name = result.get("model") or ""
    status_text = result.get("status") or ""
    done = result.get("steps_done") or 0
    total = result.get("steps_total") or 0
    _text(img, f"{model_name}   {status_text}   {done}/{total} steps",
          8, row, fs, _hex_bgr(result.get("status_color")), 1)
    rows = result.get("sequence") or []
    if rows:
        y0, w = row + 16, int(W * 0.36)
        panel = img.copy()
        cv2.rectangle(panel, (4, y0), (4 + w, min(H, y0 + row * len(rows) + 8)), (0, 0, 0), -1)
        img = cv2.addWeighted(panel, 0.55, img, 0.45, 0)
        for i, r in enumerate(rows):
            _text(img, str(r.get("text") or ""), 10, y0 + row * (i + 1), fs * 0.9, _hex_bgr(r.get("color")), 1)
    return img


def draw_final(frame_bgr: Any, verdict: Optional[Dict[str, Any]]) -> Optional[np.ndarray]:
    """The end-of-cycle verdict card on a copy of the frame (verdict = stop()'s dict or main()'s results[0])."""
    if frame_bgr is None:
        return None
    img = _as_bgr(frame_bgr)
    if not verdict or verdict.get("verdict") is None:      # no frames / no verdict: nothing to draw
        return img.copy()
    H, W = img.shape[:2]
    v = verdict["verdict"]
    col = (0, 0, 255) if v == "ANOMALY" else (0, 200, 0) if v == "NORMAL" else (0, 200, 255)
    tint = np.zeros_like(img)
    tint[:] = (0, 0, 100) if v == "ANOMALY" else (0, 70, 10)
    out = cv2.addWeighted(img, 0.40, tint, 0.60, 0)
    fs = max(1.4, min(W, H) / 260.0)
    label = f"FINAL: {v}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, fs, 3)
    cv2.putText(out, label, ((W - tw) // 2, H // 4), cv2.FONT_HERSHEY_DUPLEX, fs, col, 3, cv2.LINE_AA)
    seq = verdict.get("sequence") or []
    lines = [(f"Sequence : {' -> '.join(map(str, seq)) or '-'}", (255, 255, 255))]
    for s in verdict.get("steps") or []:
        t = "-" if s.get("done_s") is None else f'{float(s["done_s"]):.1f}s'
        lines.append((f'  {s.get("step")}. {str(s.get("label") or "")[:40]:<40} {str(s.get("status") or ""):<13} {t}',
                      (255, 255, 255)))
    lines += [(f"! {str(a)[:90]}", (0, 0, 255)) for a in (verdict.get("anomalies") or [])[:3]]
    fs2, rh = max(0.5, fs * 0.33), max(22, int(H * 0.036))
    y = H // 4 + th + 20
    for i, (s, c) in enumerate(lines):
        _text(out, s, int(W * 0.1), y + rh * i, fs2, c, 1)
    return out


# ---------------------------------------------
# Lifecycle and frame calls
# ---------------------------------------------
def load_model(model_dir: Optional[str | Path] = None, model: str = "", model_fps: Optional[float] = None):
    """Load every model onto the GPU once and return the monitor. The same arguments again return the SAME monitor
    (a running cycle is not disturbed).
    model       a trained model of the package ("" = the active one)
    model_fps   rate of the step model; None = the rate the model was trained at. Pass a number only to override it."""
    rate = _rate(model_fps, "model_fps")
    with _LOCK:
        mon = engine(model_dir).load_model(model or "", 0.0 if rate is None else rate)
        if not hasattr(mon, "_sop_frames"):                # first time for this monitor
            mon._sop_frames = 0
            mon._sop_size = None
            mon.save_results = False                        # the ML code writes no files: the application saves
        return mon


def start(mon: Any, name: str = "inspection") -> None:
    """Begin one inspection cycle on the loaded monitor (an unfinished cycle is dropped)."""
    if mon is None:
        raise ValueError("Monitor is None: call load_model() first.")
    with _LOCK:
        mon._sop_frames = 0
        mon._sop_size = None
        mon.start(str(name))


def process_frame(mon: Any, frame_bgr: Any, t: Optional[float] = None) -> Dict[str, Any]:
    """Process one BGR frame -> its result dict.
    t = frame_index / video_fps for recorded video; None = the wall clock (live camera)."""
    if mon is None:
        raise ValueError("Monitor is None: call load_model() first.")
    frame, ts = _as_bgr(frame_bgr), _time(t)
    with _LOCK:
        size = (frame.shape[1], frame.shape[0])
        first = getattr(mon, "_sop_size", None)
        if first is not None and size != first:             # the ML code records the frames into a fixed-size file
            raise ValueError(f"Frame size changed inside one cycle: {size[0]}x{size[1]} after "
                             f"{first[0]}x{first[1]}. Call start() again for a new cycle.")
        if first is None:
            mon._sop_size = size
        try:
            res = frame_result(mon.process_frame(frame, ts).as_dict())   # the ML code runs its own torch.no_grad()
        except Exception:
            if first is None and getattr(mon, "_live", None) is None:    # ML/recorder never opened -> safe to unlock
                mon._sop_size = None
            raise
        mon._sop_frames = getattr(mon, "_sop_frames", 0) + 1
        return res


def stop(mon: Any) -> Dict[str, Any]:
    """Finalize the cycle -> the verdict dict (NORMAL / ANOMALY / UNCERTAIN, sequence, steps, anomalies)."""
    with _LOCK:
        if mon is None or getattr(mon, "_live", None) is None:     # the ML monitor has seen no frame
            if mon is not None:
                mon._sop_frames = 0
                mon._sop_size = None
            return {"model": getattr(mon, "model_name", None), "verdict": None, "status": "no_frames",
                    "sequence": [], "steps": [], "anomalies": ["no frames were processed"], "stopped": False}
        try:
            raw = mon.stop()
        finally:
            mon._sop_frames = 0
            mon._sop_size = None
        out = raw.as_dict() if hasattr(raw, "as_dict") else (
            dict(raw) if isinstance(raw, dict) else engine().result_dict(raw)
        )
        out["status"] = "stopped" if out.get("stopped") else "ok"
        return out


def unload_model(model_dir: Optional[str | Path] = None, model: Optional[str] = None) -> int:
    """Free the GPU -> how many were freed (0 if nothing is loaded).
    model given: only that trained model (the package stays loaded). Otherwise every model, and the ML code is
    forgotten. model_dir given: only acts when it is the loaded package."""
    with _LOCK:
        ml = _package["ml"]
        if ml is None:
            return 0
        if model_dir is not None and package_dir(model_dir) != _package["folder"]:
            return 0
        if model:
            freed = int(ml.unload_model(model) or 0)
        else:
            try:
                freed = int(ml.unload_model() or 0)
            finally:
                _clear_ml_modules()
                _package.update(folder=None, ml=None)
    if freed or not model:
        _free_gpu()
    return freed


# ---------------------------------------------
# The main call
# ---------------------------------------------
def main(frames: Iterable[Any], model_dir: Optional[str | Path] = None, model: str = "",
         fps: Optional[float] = None, model_fps: Optional[float] = None, name: str = "inspection") -> Dict[str, Any]:
    """BGR frames in order (list or generator) -> {"model", "steps", "status", "results": [verdict], "frames": [...]}
    fps         frame rate of the frames: frame i is at i / fps seconds. None = the wall clock (live camera).
    model_fps   rate of the step model (None = the trained rate).
    Nothing is saved: the application stores the returned dict."""
    video_rate = _rate(fps, "fps")
    mon = load_model(model_dir, model, model_fps)
    start(mon, name)
    frame_results = [process_frame(mon, frame, None if video_rate is None else i / video_rate)
                     for i, frame in enumerate(frames)]
    verdict = stop(mon)
    return {"model": mon.model_name, "steps": mon.steps, "status": verdict["status"],
            "results": [verdict], "frames": frame_results}
