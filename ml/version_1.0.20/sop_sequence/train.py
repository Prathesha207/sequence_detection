#!/usr/bin/env python3
"""
train.py - SOP sequence TRAINING, the application's entry point.

The training steps and settings live in the ML code (training/train_pipeline.py). This file calls it and adds what
the application needs: the progress dict, the log file and one result dict, also when something goes wrong.

    import train
    r = train.train(input="good.mp4", prompt="1. ... 2. ...")      # THE one call: detect the objects, train the
                                                                    # detector, train the sequence model -> result dict
    r = train.train(input="good.mp4", prompt="...", roi=[x1, y1, x2, y2])   # search the objects only in this area
    r = train.train(input="good.mp4", prompt="...", model_dir="D:/models/box")  # save the model where you want
    r = train.train(session=s)                                     # or from a detect_objects() session
    d = train.detect_objects("good.mp4", prompt="1. ... 2. ...")   # only the first part -> d["session"], d["message"]
    train.check_setup()                                            # is object detection usable?

    python train.py --input good.mp4 --prompt "1. ... 2. ..." [--session S] [--output_dir D] [--weights best.pt]
                    [--events_jsonl events.jsonl] [--stop_file STOP]      (python train.py --help: every option)

WHAT THIS FILE IMPORTS (from this file import this)
    from __future__ import annotations
    import importlib, json, sys, time, traceback  Python's own tools: load a module by name, write progress.json, the
                                                  clock, the text of an error
    from pathlib import Path                      folder paths
    from typing import Any, Dict, List, Optional  type hints
    from training.train_pipeline import ...       THE ML code, imported by engine() on the first call (importlib, so the
        plan_run          what the run will do + where the log / progress files go
        run_training      the real work: detect the objects, train the detector, train the sequence model
        detect_objects    only the first part
        check_setup       is object detection usable?
        main              the command line
        (SEQUENCE_SHARE, PlatformError, Stopped, STEPS ...  anything else is passed through)
    ...and training/train_pipeline.py in turn loads, when it needs them:
        from training.detection_bridge import ...      detect_objects, new_session, session_info, check_setup, explain
        from training.train_sequence import ...        the sequence-model training, stages 0-8 (sop_engine.py next to it)
        from training.finish_classifier import ...     learns "done properly" from the good video
    import cv2, numpy                             only inside draw_roi()
    Written HERE, not in the ML code: draw_roi, PHASES, _TrainLog (logs/train.log), _Tracker (the progress dict + progress.json),
    _conclude (the result's "progress", "log_file", "log_tail", the error printed).

The result dict, the progress events ({"step", "progress_percent", "message", ...}), the inputs, the output folder and the
exit codes are described at the top of training/train_pipeline.py. train() runs the training in its own process, so
the calling script needs `if __name__ == "__main__":`.
"""
from __future__ import annotations

import importlib
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

_HERE = Path(__file__).resolve().parent
_package: Dict[str, Any] = {"ml": None}                    # the ML module (training/train_pipeline.py), imported once


# ---------------------------------------------
# Import the ML code
# ---------------------------------------------
def _module_names() -> List[str]:
    return ([f"{__package__}.training.train_pipeline"] if __package__ else []) + ["training.train_pipeline"]


def engine():
    """The ML module (training/train_pipeline.py). Imported by name, so the training process it starts can import it too."""
    if _package["ml"] is None:
        if str(_HERE) not in sys.path:
            sys.path.insert(0, str(_HERE))
        last: Optional[Exception] = None
        for name in _module_names():
            try:
                _package["ml"] = importlib.import_module(name)
                break
            except ModuleNotFoundError as e:
                if e.name not in (name, name.rpartition(".")[0]):
                    raise                                  # a missing dependency of the ML code: show it as it is
                last = e
        else:
            raise ImportError(f"ML code (training/train_pipeline.py) was not found under {_HERE}") from last
    return _package["ml"]


def __getattr__(name: str):
    """Everything else (PHASES, STEPS, PlatformError, Stopped, estimate_run, ...) is the ML module's."""
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(engine(), name)


# ---------------------------------------------
# The progress dict and the training log (added to every event / the result)
# ---------------------------------------------
PHASES = {"detect": ("detecting_objects", "Detecting the objects and making the dataset", 300.0),
          "detector": ("training_detector", "Training the object detector", 200.0),
          "sequence": ("training_sequence", "Training the sequence model", 500.0)}     # key, name, default seconds


class _TrainLog:
    """<session>/logs/train.log: every log line, the progress, the error - written at once (a crash keeps it)"""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a", encoding="utf-8", errors="replace")
        self.tail = []
        self.write(f"===== training started {time.strftime('%Y-%m-%d %H:%M:%S')} =====")

    def write(self, line):
        for ln in str(line).splitlines() or [""]:
            self.tail = (self.tail + [ln])[-30:]
            try:
                self.f.write(f"{time.strftime('%H:%M:%S')} {ln}\n")
                self.f.flush()
            except (OSError, ValueError):
                pass

    def close(self):
        try:
            self.f.close()
        except OSError:
            pass


class _Tracker:
    """Every progress event -> ev["progress"] = {"status", "step", "step_name", "progress_percent", "message",
    "elapsed_s", "remaining_s", "estimated_total_s"} (the whole train(): detect -> detector -> sequence), also
    <folder>/progress.json. "status" is "running" until the end, then "ok", "failed" or "stopped"."""

    def __init__(self, host, logf, progress_file, with_detect=True, with_detector=True):
        self.host, self.logf, self.file = host, logf, Path(progress_file)
        self.t0 = time.time()
        self.pct = {k: 0.0 for k in PHASES}              # 0-100 of each phase
        self.secs = {k: v[2] for k, v in PHASES.items()}  # its expected seconds (replaced by the real estimates)
        self.phase, self.last, self.note = "detect" if with_detect else "detector", None, ""
        if not with_detect:
            self.pct["detect"] = 100.0
        self.with_detector = with_detector
        if not with_detector:
            self.pct["detector"] = 100.0

    def done(self, phase, seconds=None):
        self.pct[phase] = 100.0
        if seconds:
            self.secs[phase] = float(seconds)

    def _update(self, ev):
        kind, ph = ev.get("kind"), ev.get("phase")
        if kind == "estimate" and ph == "detect" and ev.get("total_s"):
            self.secs["detect"] = float(ev["total_s"])
        elif kind == "estimate" and ph == "train":
            if self.with_detector and ev.get("detector_s"):
                self.secs["detector"] = float(ev["detector_s"])
            if ev.get("sequence_s"):
                self.secs["sequence"] = float(ev["sequence_s"])
        elif ph in ("detect", "detector"):
            self.phase = ph
            if ev.get("overall_pct") is not None:
                self.pct[ph] = max(self.pct[ph], float(ev["overall_pct"]))
            if kind == "stage_done" and ev.get("stage_key") == "train" and ph == "detector":
                self.pct[ph] = 100.0
        elif isinstance(ev.get("stage"), int) and "last_stage" in ev:          # the sequence training, stages 0-8
            self.phase = "sequence"
            self.pct["detect"] = self.pct["detector"] = 100.0
            share = engine().SEQUENCE_SHARE["D"] * 100
            self.pct["sequence"] = max(self.pct["sequence"], min(share, float(ev.get("overall_pct") or 0) * engine().SEQUENCE_SHARE["D"]))
            if ev.get("kind") == "iter":
                self.note = f"{ev.get('model')} iteration {ev.get('iter')}/{ev.get('total_iters')}, loss {ev.get('loss')}"
            else:
                self.note = ""
        elif kind == "step_started" and ev.get("step") == "D3":
            self.phase, self.note = "sequence", ""
            self.pct["sequence"] = max(self.pct["sequence"], engine().SEQUENCE_SHARE["D"] * 100)
        elif kind == "step_done" and ev.get("step") in ("D3", "E"):
            self.pct["sequence"] = 100.0
        elif kind == "result" and ev.get("status") == "ok":
            self.pct = {k: 100.0 for k in PHASES}

    def progress(self, ev, final=False) -> dict:
        total = sum(self.secs.values())
        pct = sum(self.secs[k] * self.pct[k] for k in PHASES) / total
        left = sum(self.secs[k] * (100 - self.pct[k]) for k in PHASES) / 100
        key, name, _ = PHASES[self.phase]
        what = ev.get("stage_name") or name
        msg = ev.get("message") or ""
        if ev.get("kind") in ("step_started", "step_done"):
            what, msg = ev.get("stage_name"), ""
        text = f"{what}: {msg}" if msg and msg != what else what
        if self.note:
            text += f" ({self.note})"
        return {"status": "running", "step": key, "step_name": name, "progress_percent": round(min(pct, 100.0), 1),
                "message": text, "elapsed_s": round(time.time() - self.t0, 1), "remaining_s": 0 if final else round(left),
                "estimated_total_s": round(time.time() - self.t0 + left)}

    def save(self, p):
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps(p, indent=1), encoding="utf-8")
        except OSError:
            pass

    def __call__(self, ev):
        self._update(ev)
        p = self.progress(ev)
        ev["progress"] = p
        key = (p["step"], int(p["progress_percent"]))
        if key != self.last or ev.get("kind") in ("stage_started", "stage_done", "result"):
            self.logf.write(f"[progress] {p['progress_percent']}% {p['step']} - {p['message']} "
                            f"(~{p['remaining_s'] // 60} min left)")
        self.last = key
        self.save(p)
        if self.host is not None:
            try:
                self.host(ev)
            except Exception as e:                       # an error in the application's callback never stops training
                self.logf.write(f"(on_progress failed: {type(e).__name__}: {e})")


def _conclude(result: dict, track: "_Tracker", logf: "_TrainLog", show) -> dict:
    """the last touches of train()'s result: the final progress dict, the log file, and the error printed + logged"""
    failed = result.get("status") != "ok"
    final = track.progress({"message": result.get("error") or "training finished"}, final=not failed)
    if not failed:
        final.update(progress_percent=100.0, step="done", step_name="Training finished", message="training finished")
    result["progress"] = final
    result["log_file"] = str(logf.path)
    if failed:
        text = (f"TRAINING {str(result.get('status')).upper()} in step '{result.get('failed_step')}': "
                f"{result.get('error')}")
        if result.get("traceback"):
            text += "\n" + result["traceback"]
        show(text)                                         # shown and written to the log
        final.update(remaining_s=None, error=result.get("error"))
        result["log_tail"] = list(logf.tail)
    final["status"] = result.get("status")
    track.save(final)                                      # progress.json shows how the training ended
    logf.write(f"===== training {result.get('status')} - exit code {result.get('exit_code')} =====")
    logf.close()
    return result


def _failed(step: str, error: str, session=None, tb: Optional[str] = None, exit_code: int = 2) -> dict:
    """the result when the training could not start: the same keys as any other failed result"""
    print(f"TRAINING FAILED in step '{step}': {error}" + (f"\n{tb}" if tb else ""), flush=True)
    progress = {"status": "failed", "step": step, "step_name": "Training failed", "progress_percent": 0.0,
                "message": error, "error": error, "elapsed_s": 0.0, "remaining_s": None, "estimated_total_s": None}
    if session and Path(session).is_dir():
        try:
            (Path(session) / "progress.json").write_text(json.dumps(progress, indent=1), encoding="utf-8")
        except OSError:
            pass
    return {"status": "failed", "failed_step": step, "error": error, "traceback": tb, "exit_code": exit_code,
            "session": session, "progress": progress, "log_file": None, "log_tail": []}


# ---------------------------------------------
# The ROI (the area of the video where the objects are searched)
# ---------------------------------------------
def draw_roi(frame_bgr, roi, label: str = "ROI", dim: float = 0.55):
    """A copy of the frame with the ROI shown: the area outside it dimmed, a white border, a label.
    roi = [x1, y1, x2, y2] in the frame's pixels, the same list you give to train(roi=...); None = the whole frame."""
    import cv2
    import numpy as np
    img = np.asarray(frame_bgr).copy()
    if roi is None:
        return img
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (int(round(float(v))) for v in roi)
    x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2))
    y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
    if x2 - x1 < 2 or y2 - y1 < 2:
        raise ValueError(f"roi {list(roi)} is empty inside the {W}x{H} frame")
    out = (img * (1.0 - dim)).astype(np.uint8)
    out[y1:y2, x1:x2] = img[y1:y2, x1:x2]
    cv2.rectangle(out, (x1, y1), (x2 - 1, y2 - 1), (255, 255, 255), max(2, min(W, H) // 400))
    if label:
        pos, scale = (x1 + 6, max(18, y1 + 22)), max(0.5, min(W, H) / 1000.0)
        cv2.putText(out, label, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------
# The calls
# ---------------------------------------------
def train(input=None, prompt=None, session=None, on_progress=None, stop_event=None, roi=None, model_dir=None,
          config=None) -> dict:
    """THE training call (blocks) -> the result dict: status, progress, stages, estimate, model, ... .
    It does not raise on errors: check result["status"] ("ok", "failed", "stopped"), result["error"] says why.
    ONE call does everything: train(input="good.mp4", prompt="the SOP") detects the objects first (Qwen numbers the SOP,
    SAM 3 labels the video, the dataset is made), then trains the detector, then the sequence model.
    input          the good video
    prompt         the SOP, any text or numbered steps
    session        the folder to use / create (default: a new one under ./sessions). A session whose dataset is already
                   made is reused: train(session=s) is enough
    on_progress    fn(event) for every progress event; event["progress"] = {"step", "progress_percent", "message", ...}
    stop_event     threading.Event: set it to stop cleanly (status "stopped")
    roi            [x1, y1, x2, y2] in the video's pixels: the objects are searched only there (default: whole frame).
                   Used while detecting the objects, so not with a session whose objects are already detected
    model_dir      the folder to save the trained model in (default <session>/sequence_model). Give the same folder
                   to inference: load_model(model_dir). The result says where it is: result["model_dir"]
    The model is in model_dir, the log <session>/logs/train.log (also printed), the latest progress
    <session>/progress.json.
    config         the path of YOUR config.json (SAM 2 folder, detector epochs, ...), in any folder; not given: the
                   environment variable SOP_SEQUENCE_CONFIG, else the defaults"""
    try:
        if isinstance(config, (str, Path)) and str(config) and not Path(config).is_file():
            return _failed("config", f"the config file {config} does not exist", session)
        ml = engine()
        if not (input and prompt) and not (session and ml._detection_done(session)):
            return _failed("input", "give the good video AND the SOP: train(input=..., prompt=...), or a session "
                                    "whose objects are already detected: train(session=...)", session)
        plan = ml.plan_run(input=input, prompt=prompt, session=session)
        logf = _TrainLog(plan["log_path"])
    except Exception as e:                               # nothing started yet, so there is no log file
        return _failed("start", f"{type(e).__name__}: {e}", session, traceback.format_exc(), exit_code=1)
    track = _Tracker(on_progress, logf, plan["progress_path"], with_detect=plan["with_detect"],
                     with_detector=plan["with_detector"])

    def show(line):                                      # every log line: printed AND written to the log file
        logf.write(line)
        print(line, flush=True)
    if roi is not None and not plan["with_detect"]:
        show("roi not used: the objects of this session are already detected (give roi to detect_objects())")
    try:
        result = ml.run_training(plan, track, logf, show, input=input, prompt=prompt, stop_event=stop_event,
                                 session=plan["session"], roi=roi, config=config,
                                 output_dir=str(Path(model_dir).resolve()) if model_dir else None)
        if result.get("status") == "ok":
            result["model_dir"] = result.get("output_dir")
    except Exception as e:
        result = {"status": "failed", "failed_step": track.phase, "error": f"{type(e).__name__}: {e}",
                  "traceback": traceback.format_exc(), "exit_code": 1, "session": plan["session"]}
    except BaseException:                                # Ctrl+C and the like still stop the program
        logf.close()
        raise
    return _conclude(result, track, logf, show)


def detect_objects(input, prompt=None, session=None, sessions_root=None, on_progress=None, stop_event=None,
                   config=None, roi=None) -> dict:
    """The "Detect objects from prompt" button -> {"status", "session", "objects", "images", "warnings", "message"}.
    Never raises: "message" is what to show the user; pass "session" on to train(session=...). The detection settings
    (detectors, fps, key-frame spacing) come from config. roi = [x1, y1, x2, y2]: search the objects only there."""
    return engine().detect_objects(input, prompt, session=session, sessions_root=sessions_root,
                                   on_progress=on_progress, stop_event=stop_event, config=config, roi=roi)


def check_setup(config=None) -> dict:
    """Is object detection usable with these settings? -> {"ok", "message", "python", "root", "config_files", ...}."""
    return engine().check_setup(config)


def main(argv=None, on_progress=None, on_result=None) -> int:
    """The command line (argv = None: sys.argv) -> exit code (0 trained, 2 failed, 130 stopped, 1 unexpected)."""
    return engine().main(argv, on_progress=on_progress, on_result=on_result)


# ---------------------------------------------
# Entrypoint
# ---------------------------------------------
if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.exit(code)
