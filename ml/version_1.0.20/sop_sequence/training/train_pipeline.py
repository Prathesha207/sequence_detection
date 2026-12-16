"""
train_pipeline.py - the ML side of train.py: ALL the training code (the application's train.py only calls it)
========================================================================================
The platform passes only what IT owns (paths, the input video, the detector from the object-tracking job);
model-internal settings (TCN / LSTR, fps, rules) stay in training/config.json.

    python train.py --input good.mp4 --output_dir <trained_models/.../sequential_models>
                    --data_path <training/.../sequential_models>
                    [--weights <object_tracking .../best.pt>] [--prompt "1. ... 2. ..." | --prompt_file sop.txt]
                    [--video_to_frames True] [--stream_mode False]
                    [--events_jsonl <events.jsonl>] [--stop_file <path>]

    Python:  r = train.train(session=s)       THE one call -> the result dict (also <output_dir>/result.json)

INPUTS
  --input        the GOOD video: the SOP done once, correctly, every step in order
  --output_dir   where the trained model goes. It becomes a SELF-CONTAINED MODEL PACKAGE that infer.py runs
                 directly (infer.main(frames, model_dir=<output_dir>))
  --data_path    the session's working folder. The SOP is read from here when no --prompt / --prompt_file is
                 given: sop_prompt.txt | sop.txt | prompt.txt | job.json {"prompt": ...}
  --weights      the trained detector(s) (.pt, YOLO detect / segment / obb), e.g. the objectTracking job's best.pt;
                 repeatable. Without it: the enabled detectors of ./models.json
  --prompt / --prompt_file   the SOP as NUMBERED steps; each step must name one of the detector's classes
  --video_to_frames / --stream_mode   accepted for the platform's common flags; the video is read directly
                 (every frame, 30 fps), no frame folder is needed
  --events_jsonl the progress events as JSON, ONE OBJECT PER LINE (flushed at once), for a host that runs this
                 script as a subprocess: the same dicts as train()'s on_progress (see training/train_sequence.py,
                 PROGRESS FOR THE APPLICATION). The FIRST line is the time estimate {"kind": "estimate", ...}; the
                 LAST line is always {"kind": "result", "status": ..., "result": <result.json>} - also when a step
                 A-C failed or the training was stopped
  --stop_file    create this file to STOP the training (default <output_dir>/STOP; a stale one is removed at the
                 start). The training stops at its next check (within a frame / ~20 iterations / a stage), writes
                 result.json with "status": "stopped" and exits with 130. On Windows, CTRL_BREAK_EVENT (Popen with
                 CREATE_NEW_PROCESS_GROUP) and on Linux SIGTERM do the same. proc.terminate() still works as a last
                 resort but kills it without a result.json

SESSIONS (1 Dec 2026) - the detection model made from the SAME video + SOP, no --weights needed:
  1. the application's "Detect objects from prompt" button:
        detect_objects(video, prompt)            (or: python train.py --detect_only --input V --prompt "...")
        -> sessions/session_<YYYYmmdd_HHMMSS>/ with the objects, key frames, tracked + repaired labels, dataset
  2. its "Train" button:
        train(session=<that folder>)             (or: python train.py --session <that folder>)
        -> step P trains the DETECTION model on the session's dataset (<session>/detector/*.pt), then steps
           A-E train the SEQUENCE model with that detector into <session>/sequence_model/
  3. inference:  infer.main(frames, model_dir=<session>)
           (the package holds the session's detector: weights/detectors/<session>_detector.pt)
  Every failure comes back as a plain message (training/detection_bridge.py: explain()), e.g. "No objects were
  found in the SOP. Write it as numbered steps ...", "The graphics card ran out of memory during ...".
  The detectors run in their own Python (training/config.json -> "detection": {"python", "root"}).

STEPS  (one function each, called in order by run_steps(); result.json "failed_step" says where it stopped)
  A  step_a_sop         the SOP text -> sop_prompt.txt
  P  step_p_detector    (--session) the detection model trained on the session's dataset -> its .pt is used by B
  B  step_b_detectors   the detector(s) copied in -> models.json
  C  step_c_shared      DINOv2 + MediaPipe hand models copied in
  D  step_d_train       the sequence model: training/train_sequence.py stages 0-8 (name shown to the user):
                         0 Checking the video and SOP          1 Loading the object detector
                         2 Reading the SOP steps  -> event "sop_ready" + sop_steps.json (the steps, at once)
                         3 Finding where each object starts    4 Saving the SOP model (model.json)
                         5 Learning pick-up and place moments  6 Recording how each step looks
                         7 Learning each step's action and checking it                8 Finishing up
                        - an error names its stage
  D2 step_d2_finish     (OPTIONAL - off since 3 Dec, as in the main application; config.json "finish_look": true)
                        each step's FINISHED region look from the good video's end -> finish_look.json
  D3 step_d3_finish_classifier  "done properly", learnt from the good video itself (training/finish_classifier.py):
                        per step the finished-vs-half-done classifier (finish_classifiers.json), the PATCH bank, the
                        finished SHAPE (completion/), and the OBJECT IDENTITY references (identity_bank.npz)
  E  step_e_clean       the work folder (feature caches) removed

RESULT  (train() returns it; also <output_dir>/result.json)
  status ("ok" | "failed" | "stopped"), error, failed_step, output_dir, model_name, model_folder, self_check, steps,
  sop_steps, elapsed_seconds, train_seconds, stage_seconds, exit_code, inference (the command line), and
  estimate  {"detector_s", "sequence_s", "total_s", "frames", "steps": {"P", "D", "D3"}}   the time expected, seconds
  stages    [{"step", "key", "name", "status" (done | failed | stopped | not run | skipped), "seconds",
              "estimated_s"}, ...] A-E in order; step D also "stages": its stages 0-8 the same way

OUTPUT  (<output_dir>/)
  models.json                  the detector entries (paths relative to this folder)
  weights/detectors/*.pt       the detector(s) used for training - inference uses the SAME ones
  weights/dinov2_vits14.safetensors, weights/hand_landmarker.task   shared feature / hand models
  trained/<name>/              the sequence model (model.json, places.json, temporal.pt, action_matcher.pt, ...)
  trained/active_model.txt     <name>
  sop_prompt.txt               the SOP it was trained on
  result.json                  the RESULT above
EXIT CODE  0 trained · 2 training failed (result.json says why) · 130 stopped · 1 unexpected error
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

# ---------------------------------------------
# Configuration
# ---------------------------------------------
PKG = Path(__file__).resolve().parent.parent           # the package folder: training/, inference/, weights/, models.json
SHARED = ["dinov2_vits14.safetensors", "hand_landmarker.task"]
SAM2_HIERA = "sam2.1_hiera_large.pt"               # the original SAM2.1-Large file, preferred when present
SAM2 = "sam2.1_l.pt"                                   # optional shared model, see step_c_shared
SOP_FILES = ["sop_prompt.txt", "sop.txt", "prompt.txt"]
CONFIG_ENV = "SOP_SEQUENCE_CONFIG"                       # the application's OWN config.json (see config_file())
_CONFIG_LOCK = threading.Lock()
# the platform steps in order: step -> (key, name shown to the user)
STEPS = {"A": ("sop", "Reading the SOP"),
         "P": ("detector", "Training the object detector"),
         "B": ("detectors", "Copying the detector into the package"),
         "C": ("shared", "Copying the shared models"),
         "D": ("train", "Training the sequence model"),
         "D2": ("finish look", "Learning each step's finished look"),
         "D3": ("finish classifier", "Learning 'done properly' from the good video"),
         "E": ("clean", "Removing the work files")}
# share of the sequence-time estimate per step (measured 1 Dec session: D 326 s of a 527 s run, the rest mostly D3)
SEQUENCE_SHARE = {"D": 0.62, "D3": 0.38}
_STEP_HOOK = {"fn": None}                                # run_steps() puts its on_progress here for _run_step


# ---------------------------------------------
# Errors
# ---------------------------------------------
class PlatformError(RuntimeError):
    """An expected failure (bad input, training could not learn): exit code 2, the message in result.json."""


class Stopped(RuntimeError):
    """The user stopped the training (stop file / CTRL_BREAK / SIGTERM / train(stop_event=...)): exit code 130."""


# ---------------------------------------------
# Logging and file loading
# ---------------------------------------------
def log(s):
    """One log line, flushed at once."""
    print(s, flush=True)


def _load_file(name: str, path: Path, on_path: bool = False):
    """A package .py loaded from its FILE once per process (not on the import path; editors stay quiet)."""
    if name in sys.modules:
        return sys.modules[name]
    if not path.is_file():
        raise PlatformError(f"{path.name} missing: {path} (reinstall the package)")
    if on_path:
        sys.path.insert(0, str(path.parent))             # its own imports find the files next to it
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _bridge():
    """training/detection_bridge.py (sessions, object detection, settings, the time estimate)."""
    return _load_file("detection_bridge", PKG / "training" / "detection_bridge.py")


def _load_training():
    """training/train_sequence.py (+ its sop_engine.py next to it): the sequence training, stages 0-8."""
    return _load_file("train_sequence", PKG / "training" / "train_sequence.py", on_path=True)


# ---------------------------------------------
# The SOP and the detectors
# ---------------------------------------------
def read_prompt(a) -> str:
    """The SOP: --prompt, --prompt_file, or a file in --data_path (sop_prompt.txt / sop.txt / prompt.txt / job.json)."""
    if a.prompt:
        return a.prompt
    if a.prompt_file:
        return Path(a.prompt_file).read_text(encoding="utf-8")
    d = Path(a.data_path) if a.data_path else None
    if d and d.is_dir():
        for n in SOP_FILES:
            if (d / n).is_file():
                return (d / n).read_text(encoding="utf-8")
        if (d / "job.json").is_file():
            j = json.loads((d / "job.json").read_text(encoding="utf-8"))
            if j.get("prompt"):
                return str(j["prompt"])
    return ""


def detector_entries(weights: list, out: Path) -> list:
    """The detector(s) -> models.json entries in the package; the .pt files copied into it."""
    dst = out / "weights" / "detectors"
    dst.mkdir(parents=True, exist_ok=True)
    entries = []
    if weights:
        from ultralytics import YOLO
        used = set()
        for w in weights:
            p = Path(w)
            if not p.is_file():
                raise FileNotFoundError(f"detector weights not found: {p}")
            stem = p.stem if p.stem not in ("best", "last") else f"{p.parent.parent.name or 'detector'}_{p.stem}"
            while stem in used:
                stem += "_2"
            used.add(stem)
            m = YOLO(str(p))
            task = getattr(m, "task", "detect") or "detect"
            names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
            shutil.copy2(p, dst / f"{stem}.pt")
            entries.append({"type": "yolo", "name": f"{stem} ({task})", "path": f"weights/detectors/{stem}.pt",
                            "conf": 0.25, "imgsz": 0, "enabled": True, "task": task,
                            "classes": [str(names[k]) for k in sorted(names)], "use_for": "trained with this model"})
            del m
    else:
        for e in json.loads((PKG / "models.json").read_text(encoding="utf-8")):
            if not e.get("enabled", True):
                continue
            src = Path(e["path"]) if Path(e["path"]).is_absolute() else PKG / e["path"]
            if not src.is_file():
                raise FileNotFoundError(f"detector weights not found: {src} ({e['name']})")
            shutil.copy2(src, dst / src.name)
            entries.append(dict(e, path=f"weights/detectors/{src.name}"))
    if not entries:
        raise PlatformError("no detector: give --weights or enable one in models.json")
    return entries


# ---------------------------------------------
# Settings: the application's own config.json
# ---------------------------------------------
def config_file(config, folder=None):
    """The application's settings (a config.json path or a dict) -> a file path laid over training/config.json."""
    if config is None or config == "":
        return None
    if isinstance(config, dict):
        d = Path(folder) if folder else Path(tempfile.gettempdir()) / "sop_sequence"
        d.mkdir(parents=True, exist_ok=True)
        f = d / "config_used.json"
        f.write_text(json.dumps(config, indent=1), encoding="utf-8")
        return str(f.resolve())
    return str(Path(config).resolve())


class _with_config:
    """$SOP_SEQUENCE_CONFIG = f only while one in-process call runs (put back after; one at a time)."""

    def __init__(self, f):
        self.f = f

    def __enter__(self):
        if self.f:
            _CONFIG_LOCK.acquire()
            self.old = os.environ.get(CONFIG_ENV)
            os.environ[CONFIG_ENV] = self.f

    def __exit__(self, *exc):
        if self.f:
            if self.old is None:
                os.environ.pop(CONFIG_ENV, None)
            else:
                os.environ[CONFIG_ENV] = self.old
            _CONFIG_LOCK.release()


# ---------------------------------------------
# Stop
# ---------------------------------------------
def check_stop_file(a) -> None:
    """Between the platform steps (step D checks the stop itself, much more often)."""
    if a.stop_file and Path(a.stop_file).exists():
        raise Stopped("training stopped by the user")


def _stop_on_signal(stop_file: str) -> None:
    """CTRL_BREAK (Windows) / SIGTERM (Linux, macOS) -> the stop file: the same clean stop as creating it."""
    import signal

    def handler(signum, frame):
        try:
            Path(stop_file).touch()
        except OSError:
            pass
    for sig in ("SIGBREAK", "SIGTERM") if os.name == "nt" else ("SIGTERM",):
        if hasattr(signal, sig):
            try:
                signal.signal(getattr(signal, sig), handler)
            except (ValueError, OSError):                # not the main thread: the stop file still works
                pass


# ---------------------------------------------
# Time estimate and the stage list
# ---------------------------------------------
def estimate_run(a, with_detector: bool, on_progress=None) -> dict:
    """Seconds this training should take (detector / sequence / total + per step) -> logged + the "estimate" event."""
    try:
        est = _bridge().estimate(a.session if with_detector else None, video=a.input, base_model=a.detector_model,
                                 epochs=a.detector_epochs, imgsz=a.detector_imgsz, seq_fps=a.fps or float(_bridge().load_config().get("fps") or 30.0))
    except Exception as e:                               # an estimate must never stop the training
        log(f"[estimate] not available ({type(e).__name__}: {e})")
        return {"detector_s": None, "sequence_s": None, "total_s": None, "frames": None, "steps": {}}
    seq = est["sequence_s"]
    est["steps"] = {"P": est["detector_s"] if with_detector else None,
                    **{k: round(seq * f) for k, f in SEQUENCE_SHARE.items()}}
    log(f"[estimate] detection model {est['detector_s'] // 60} min, sequence model {seq // 60} min, "
        f"total about {max(1, est['total_s'] // 60)} min")
    if on_progress:
        on_progress({"kind": "estimate", "phase": "train", "detector_s": est["detector_s"], "sequence_s": seq,
                     "total_s": est["total_s"], "frames": est.get("frames"), "steps": est["steps"],
                     "message": f"about {max(1, est['total_s'] // 60)} min in total"})
    return est


def stage_list(plan: list, est: dict) -> list:
    """Every platform step A-E with its status ("not run" / "skipped" until it runs) and estimated seconds."""
    return [{"step": k, "key": key, "name": name, "status": "not run" if k in plan else "skipped", "seconds": None,
             "estimated_s": (est.get("steps") or {}).get(k)} for k, (key, name) in STEPS.items()]


def _run_step(res: dict, step: str, fn, *args):
    """Run one platform step, timed, into res["stages"] (an exception leaves it "running" for _finish)."""
    entry = next(e for e in res["stages"] if e["step"] == step)
    entry.update(status="running", started=time.time())
    _step_event("step_started", step, entry)
    out = fn(*args)
    entry.update(status="done", seconds=round(time.time() - entry.pop("started"), 1))
    _step_event("step_done", step, entry)
    return out


def _step_event(kind: str, step: str, entry: dict) -> None:
    """a platform step A-E started / ended -> a progress event (the progress dict shows the step's name)"""
    fn = _STEP_HOOK["fn"]
    if fn is not None:
        fn({"kind": kind, "step": step, "stage_key": entry["key"], "stage_name": entry["name"]})


def _close_stages(res: dict, end_status: str) -> None:
    """At the end: a step still running gets end_status + its time; step D gets its stages 0-8."""
    for e in res["stages"]:
        if e["status"] == "running":
            e.update(status=end_status, seconds=round(time.time() - e.pop("started"), 1))
        if e["step"] == "D" and e["status"] != "skipped" and "train_sequence" in sys.modules:
            e["stages"] = sys.modules["train_sequence"].stage_plan(e.get("estimated_s"),
                                                                   None if e["status"] == "done" else e["status"])


# ---------------------------------------------
# The platform steps (run_steps() calls them in order; each fails with a clear message in result.json)
# ---------------------------------------------
def step_a_sop(a, out: Path) -> str:
    """Step A: the SOP text (--prompt / --prompt_file / a file in --data_path), saved into the package."""
    prompt = read_prompt(a)
    if a.session:                                        # (9 Dec) the session's numbered steps (Qwen) are the SOP
        prompt = (_bridge().session_info(a.session).get("sop_numbered") or prompt)
    if not prompt.strip():
        raise PlatformError("no SOP: give --prompt / --prompt_file or put sop_prompt.txt in --data_path")
    (out / "sop_prompt.txt").write_text(prompt.strip(), encoding="utf-8")
    log(f"[A sop] {' '.join(prompt.split())[:160]}")
    return prompt


def step_p_detector(a, out: Path, prompt: str, on_progress=None) -> str:
    """Step P: the session's DETECTION model trained first; its .pt becomes the detector of step B and inference."""
    DB = _bridge()
    try:
        J = DB.check_session(a.session, a.input, prompt)
    except DB.DetectionError as e:
        raise PlatformError(str(e)) from None
    # every SOP step must name one of the dataset's objects - checked NOW, not 20 minutes later in stage 2
    bad = DB.steps_without_object(prompt, J.get("objects") or [])
    if bad:
        raise PlatformError(DB.explain("must name one of the detector", "load",
                                       detail="; ".join(bad) + " - name one of: "
                                       + ", ".join(str(c).replace("_", " ") for c in J.get("objects") or [])))
    r = DB.train_detector(a.session, a.detector_model, a.detector_epochs, a.detector_imgsz,
                          on_progress=on_progress, stop_file=a.stop_file)
    if r["status"] == "stopped":
        raise Stopped(r["message"])
    if r["status"] != "ok":
        raise PlatformError(r["message"])
    log(f"[P detector] {r['message']}")
    return r["weights"]


def step_b_detectors(a, out: Path) -> list:
    """Step B: the detector(s) copied into the package + models.json written (inference uses the SAME files)."""
    entries = detector_entries(a.weights or [], out)
    (out / "models.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")
    for e in entries:
        log(f"[B detector] {e['name']}: {', '.join(e['classes'])}")
    return entries


def step_c_shared(out: Path) -> None:
    """Step C: the shared models (DINOv2 features, MediaPipe hands, optional SAM2) copied into the package."""
    (out / "weights").mkdir(exist_ok=True)
    (out / "trained").mkdir(exist_ok=True)
    for n in SHARED:
        src = PKG / "weights" / n
        if not src.is_file():
            raise PlatformError(f"shared model missing in this folder: {src}")
        if not (out / "weights" / n).is_file():
            shutil.copy2(src, out / "weights" / n)
    # SAM2 (shape check + identity references): $SOP_SAM2_WEIGHTS / weights/ / the detection code's weights/, else
    # downloaded on first use; without a network those two checks are skipped
    sam = out / "weights" / SAM2
    if not sam.is_file() and not (out / "weights" / SAM2_HIERA).is_file():
        try:
            root = Path((_bridge().load_config().get("detection") or {}).get("root") or PKG.parent)
        except Exception:
            root = PKG.parent
        try:                                             # config.json "sam2_weights": the SAM2.1-Large file the developer names
            cfg = str(_bridge().load_config().get("sam2_weights") or "")
            cfg = str(Path(cfg) if not cfg or Path(cfg).is_absolute() else PKG / cfg)
        except Exception:
            cfg = ""
        for c in (os.environ.get("SOP_SAM2_WEIGHTS", ""), cfg, PKG / "weights" / SAM2_HIERA, root / "weights" / SAM2_HIERA,
                  PKG / "weights" / SAM2, root / "weights" / SAM2):
            if c and str(c) != "." and Path(c).is_file():
                # the engine looks for these two names in weights/ (a file with another 'sam2.1' name is stored as the hiera name)
                shutil.copy2(c, out / "weights" / (Path(c).name if Path(c).name in (SAM2, SAM2_HIERA) else SAM2_HIERA))
                break
    if (out / "weights" / SAM2_HIERA).is_file():
        sam = out / "weights" / SAM2_HIERA
    log(f"[C shared] {', '.join(SHARED)}" + (f", {SAM2}" if sam.is_file() else f" ({SAM2} not found - downloaded "
                                                                                 f"on first use)"))


def step_d_train(a, out: Path, prompt: str, entries: list, on_progress=None, estimated_s=None) -> dict:
    """Step D: the sequence model trained INTO the package (training/train_sequence.py, stages 0-8)."""
    os.environ["SOP_MONITOR_HOME"] = str(out)           # the engine's data folder = the package (read on import)
    TS = _load_training()
    TS.DATA = out
    try:
        return TS.train(a.input, prompt, [e["name"] for e in entries], a.kind, a.name, a.fps,
                        on_progress=on_progress, stop_file=a.stop_file, estimated_s=estimated_s)
    except TS.TrainingStopped as e:
        raise Stopped(str(e)) from None
    except TS.TrainingError as e:
        raise PlatformError(str(e)) from e


def step_d2_finish(a, out: Path, name: str) -> dict:
    """Step D2: each step's FINISHED look from the good video's end -> finish_look.json (optional, never fatal)."""
    try:
        ml = _load_file("sop_seq_infer", PKG / "infer.py").engine(out)          # the ML code of this package
        code = ml.host_cli(["--model", name, "--input", str(a.input), "--no_excel", "--learn_finish",
                            "--output_dir", str(out / "outputs" / "_finish_look")])
        f = out / "trained" / name / "finish_look.json"
        if f.is_file():
            st = json.loads(f.read_text(encoding="utf-8")).get("steps", {})
            log(f"[D2 finish look] learnt: {sum(v.get('checked', False) for v in st.values())}/{len(st)} step(s) "
                f"checked for 'left half-done'")
            return st
        log(f"[D2 finish look] not learnt (exit {code}) - the model works without it")
    except Exception as e:
        log(f"[D2 finish look] not learnt ({type(e).__name__}: {e}) - the model works without it")
    return {}


def step_d3_finish_classifier(a, out: Path, name: str) -> dict:
    """Step D3: every state step's 'finished vs left half-done' classifier from the GOOD video (optional, never fatal)."""
    try:
        st = _load_file("sop_seq_finish_clf", PKG / "training" / "finish_classifier.py").run_auto(out, name, [a.input],
                                                                                              states=True)    # (16 Dec) + the product's start / end shapes
        log(f"[D3 finish classifier] learnt for {len(st)} step(s): "
            + (", ".join(f"step {k} ({v.get('label', '')})" for k, v in st.items()) or "none (every state step is "
               "finished as soon as it is done in the good video)"))
        return {k: {"label": v.get("label"), "n": v.get("n"), "not_finished": v.get("not_finished")}
                for k, v in st.items()}
    except Exception as e:
        log(f"[D3 finish classifier] not learnt ({type(e).__name__}: {e}) - the model works without it")
    return {}


def step_e_clean(a, out: Path) -> None:
    """Step E: the training caches (outputs/: features, detections, boundaries) removed - only what inference needs."""
    if not a.keep_work:
        shutil.rmtree(out / "outputs", ignore_errors=True)


def run_steps(a, out: Path, res: dict, on_progress=None) -> int:
    """THE training task: the time estimate, then steps A-E in order, filling res -> the exit code."""
    with_detector = bool(a.session and not a.weights)
    try:                                                 # D2 is off by default (config.json "finish_look": true = on)
        use_d2 = bool(_bridge().load_config().get("finish_look", False))
    except Exception:
        use_d2 = False
    plan = ["A"] + (["P"] if with_detector else []) + ["B", "C", "D"] + (["D2"] if use_d2 else []) + ["D3", "E"]
    _STEP_HOOK["fn"] = on_progress
    res["estimate"] = estimate_run(a, with_detector, on_progress)
    res["stages"] = stage_list(plan, res["estimate"])
    step = "start"
    try:
        step = "A sop"
        prompt = _run_step(res, "A", step_a_sop, a, out)                     # A  the SOP
        res["prompt"] = res["sop_numbered"] = " ".join(prompt.split())
        check_stop_file(a)
        if with_detector:
            step = "P detector"
            a.weights = [_run_step(res, "P", step_p_detector, a, out, prompt, on_progress)]   # P  the detector
            res["session"], res["detector"] = a.session, a.weights[0]
            check_stop_file(a)
        step = "B detectors"
        entries = _run_step(res, "B", step_b_detectors, a, out)              # B  detector(s) + models.json
        res["detectors"] = [{"name": e["name"], "classes": e["classes"]} for e in entries]
        check_stop_file(a)
        step = "C shared"
        _run_step(res, "C", step_c_shared, out)                              # C  DINOv2 + hands
        check_stop_file(a)
        step = "D train"
        r = _run_step(res, "D", step_d_train, a, out, prompt, entries, on_progress,
                      res["estimate"]["steps"].get("D"))                     # D  the sequence model (stages 0-8)
        check_stop_file(a)
        if use_d2:
            step = "D2 finish look"
            res["finish_look"] = _run_step(res, "D2", step_d2_finish, a, out, r["name"])   # D2 finished look
            check_stop_file(a)
        step = "D3 finish classifier"
        res["finish_classifiers"] = _run_step(res, "D3", step_d3_finish_classifier, a, out, r["name"])
        step = "E clean"
        _run_step(res, "E", step_e_clean, a, out)                            # E  work folder removed
        res.update(status="ok", model_name=r["name"], model_folder=r["folder"], self_check=r["self_check"],
                   action_self_check_steps=r.get("action_self_check_steps", {}), steps=r.get("steps", []),
                   sop_steps=r.get("sop_steps", []),
                   step_times_status="UNCERTAIN",    # (8 Dec) self_check repeats its own labels: times not verified
                   train_seconds=r.get("elapsed_seconds"), stage_seconds=r.get("stage_seconds", {}),
                   inference=f'infer.main(frames, model_dir="{out}")')
        if a.session:
            _bridge()._update(a.session, sequence_status="ok", sequence_model=str(out), model_name=r["name"])
        _close_stages(res, "done")
        return 0
    except (KeyboardInterrupt, Stopped) as e:                                # Ctrl+C / stop file / the job cancelled
        why = str(e) if isinstance(e, Stopped) and str(e) else "training stopped by the user (Ctrl+C)"
        res.update(status="stopped", failed_step=step, error=why)
        log(f"\n[train] STOPPED in step {step}")
        _close_stages(res, "stopped")
        if step == "D train":
            step_e_clean(a, out)                                             # no half-written feature caches left
        return 130
    except (PlatformError, FileNotFoundError) as e:                          # expected: bad input / not learnable
        res.update(failed_step=step, error=str(e))
        log(f"[train] FAILED in step {step}: {e}")
        _close_stages(res, "failed")
        return 2
    except Exception as e:                                                   # unexpected: a bug - full traceback
        res.update(failed_step=step, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        log(res["traceback"])
        _close_stages(res, "failed")
        return 1


def _progress_sink(events_jsonl, host_progress):
    """The progress events -> the --events_jsonl file (one line each, flushed) and / or the host's callback."""
    events = None
    if events_jsonl:
        Path(events_jsonl).resolve().parent.mkdir(parents=True, exist_ok=True)
        events = open(events_jsonl, "w", encoding="utf-8")
    if events is None and host_progress is None:
        return None, None

    def progress(ev):
        if events is not None:
            try:
                events.write(json.dumps(ev, default=str) + "\n")
                events.flush()
            except Exception:                                                # the file must never stop the training
                pass
        if host_progress is not None:
            host_progress(ev)
    return progress, events


def _finish(a, out: Path, res: dict, code: int, t_start: float, on_progress, events, on_result) -> int:
    """result.json written, the LAST "result" event sent, the stop file removed -> the exit code."""
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    res["elapsed_seconds"] = round(time.time() - t_start, 1)                 # the whole run (steps A-E)
    res["exit_code"] = code
    (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log(f"[train] result -> {out / 'result.json'}  ({res['status']})")
    sys.stdout.flush()
    if on_progress is not None:                                              # always the LAST event
        try:
            on_progress({"kind": "result", "status": res["status"], "message": res.get("error") or
                         f"trained {res.get('model_name')}", "elapsed_s": res["elapsed_seconds"], "result": dict(res)})
        except Exception as e:
            log(f"  (on_progress callback failed: {type(e).__name__}: {e})")
    if events is not None:
        events.close()
    try:
        Path(a.stop_file).unlink(missing_ok=True)
    except OSError:
        pass
    if on_result is not None:
        on_result(dict(res))
    return code


# ---------------------------------------------
# CLI
# ---------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    """Every command-line option of train.py."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="the GOOD video (default with --session: the session's video)")
    ap.add_argument("--output_dir", help="the model package to write (default with --session: "
                                         "<session>/sequence_model)")
    ap.add_argument("--session", help="a session folder of detect_objects(): its detection model is "
                                      "trained first (step P) and used for the sequence model")
    ap.add_argument("--detect_only", action="store_true",
                    help="only 'Detect objects from prompt': a NEW session from --input + the SOP, then exit")
    ap.add_argument("--sessions_root", help="where new sessions go (default ./sessions)")
    ap.add_argument("--detector_model", default=None, help="yolov8s | yolov8s-p2 | yolo11s (config.json)")
    ap.add_argument("--detector_epochs", type=int, default=None)
    ap.add_argument("--detector_imgsz", type=int, default=None)
    ap.add_argument("--data_path", default="", help="session working folder (the SOP file may be here)")
    ap.add_argument("--weights", action="append", help="trained detector .pt (repeatable)")
    ap.add_argument("--prompt", help="the SOP: numbered steps")
    ap.add_argument("--prompt_file", "--prompt-file", dest="prompt_file", help="a text file with the SOP")
    ap.add_argument("--name", help="model name (default: <video>_<date>_<time>)")
    ap.add_argument("--kind", choices=["TCN", "LSTR", "tcn", "lstr"], help="default: training/config.json")
    ap.add_argument("--fps", type=float, help="default: training/config.json (30 = every frame)")
    ap.add_argument("--keep_work", action="store_true", help="keep outputs/_training (feature caches)")
    ap.add_argument("--events_jsonl", "--events-jsonl", dest="events_jsonl",
                    help="write the progress events here, one JSON object per line")
    ap.add_argument("--stop_file", "--stop-file", dest="stop_file",
                    help="create this file to stop the training (default <output_dir>/STOP)")
    ap.add_argument("--video_to_frames", default="True", help=argparse.SUPPRESS)
    ap.add_argument("--stream_mode", default="False", help=argparse.SUPPRESS)
    ap.add_argument("--config", help="the application's own config.json, laid over training/config.json "
                                     "(also: the environment variable SOP_SEQUENCE_CONFIG)")
    return ap


def main(argv=None, on_progress=None, on_result=None):
    """Command line (argv = None: sys.argv) -> exit code; on_progress(event) per event, on_result(result) at the end."""
    ap = build_arg_parser()
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.config:                                       # this process (the training's own child / the command line)
        os.environ[CONFIG_ENV] = str(Path(a.config).resolve())
    cfg_check = _bridge().check_setup() if os.environ.get(CONFIG_ENV) else None
    if cfg_check is not None and "config_files" not in cfg_check:          # the external file is missing / broken
        log(f"[train] FAILED: {cfg_check['message']}")
        if on_result is not None:
            on_result({"status": "failed", "failed_step": "config", "error": cfg_check["message"]})
        return 2
    if a.detect_only:                                                        # the "Detect objects" button
        if not a.input:
            ap.error("--detect_only needs --input (the good video) and the SOP")
        r = _bridge().detect_objects(a.input, read_prompt(a), session=a.session, sessions_root=a.sessions_root,
                                     on_progress=on_progress, stop_file=a.stop_file)
        log(f"[detect] {r['status']}: {r.get('message')}\n[detect] session: {r['session']}")
        print("[RESULT] " + json.dumps(r, default=str), flush=True)
        if on_result is not None:
            on_result(r)
        return 0 if r["status"] in ("ok", "warning") else (130 if r["status"] == "stopped" else 2)
    if a.session:                                                            # the session's video / SOP / folder
        a.session = str(Path(a.session).resolve())
        J = _bridge().session_info(a.session)
        if not J:
            log(f"[train] FAILED: {_bridge().explain('no dataset')}  (no session at {a.session})")
            return 2
        a.input = a.input or J.get("video")
        a.data_path = a.data_path or a.session
        a.output_dir = a.output_dir or str(Path(a.session) / "sequence_model")
    if not a.input or not a.output_dir:
        ap.error("--input and --output_dir are needed (or --session)")
    out = Path(a.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    a.stop_file = str(Path(a.stop_file).resolve() if a.stop_file else out / "STOP")
    try:
        Path(a.stop_file).unlink(missing_ok=True)                            # a stale stop from an earlier run
    except OSError:
        pass
    _stop_on_signal(a.stop_file)
    res = {"status": "failed", "input": str(Path(a.input).resolve()), "output_dir": str(out),
           "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:                                                                     # which settings files this training used
        res["config_files"] = _bridge().load_config().get("_config_files", [])
    except Exception:
        pass
    progress, events = _progress_sink(a.events_jsonl, on_progress)
    t_start = time.time()
    log(f"[train] package: {out}")
    code = run_steps(a, out, res, progress)
    return _finish(a, out, res, code, t_start, progress, events, on_result)


# ---------------------------------------------
# Python API (each call = one button of the application)
# ---------------------------------------------
class _QueueLines:
    """The child's stdout: each line -> ("log", line) on the queue."""
    encoding = "utf-8"

    def __init__(self, q):
        self.q, self.buf = q, ""

    def write(self, s):
        self.buf += str(s)
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.q.put(("log", line))
        return len(s)

    def flush(self):
        pass

    def reconfigure(self, **kw):
        pass


def _child(argv, q):
    """The training process: main() with its events, log lines and result sent to the parent through the queue."""
    sys.stdout = sys.stderr = _QueueLines(q)
    # MediaPipe / TFLite print from C++ straight to the console (not through sys.stdout): keep them quiet
    for k, v in (("GLOG_minloglevel", "2"), ("TF_CPP_MIN_LOG_LEVEL", "3"), ("ABSL_MIN_LOG_LEVEL", "2")):
        os.environ.setdefault(k, v)
    code = 1
    try:
        code = main(argv, on_progress=lambda ev: q.put(("progress", ev)), on_result=lambda r: q.put(("result", r)))
    finally:
        if sys.stdout.buf:
            q.put(("log", sys.stdout.buf))
        q.put(("exit", code))


def check_setup(config=None) -> dict:
    """Is object detection usable with these settings? -> {"ok", "message", "python", "root", "config_files", ...}."""
    with _with_config(config_file(config)):
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in _bridge().check_setup().items()}


def detect_objects(input, prompt=None, prompt_file=None, session=None, sessions_root=None, on_progress=None,
                   stop_event=None, config=None, **detect_settings) -> dict:
    """The "Detect objects from prompt" button -> {"status", "session", "objects", "images", "warnings", "message"}."""
    # never raises: "message" is what to show the user; pass "session" on to train(session=...)
    # on_progress gets the same event dicts as train() ("phase": "detect", "stage": "P1", "stage_key", "eta_s", ...)
    # detect_settings: primary, fallback, fps, every, roi;  config: the application's own config.json path or a dict
    DB = _bridge()
    if prompt_file and not prompt:
        prompt = Path(prompt_file).read_text(encoding="utf-8")
    with _with_config(config_file(config)):
        return DB.detect_objects(input, prompt, session=session, sessions_root=sessions_root,
                                 on_progress=on_progress, stop_event=stop_event, **detect_settings)


def _detection_done(session) -> bool:
    """does this session already hold a finished dataset (detect_objects ran)?"""
    if not session:
        return False
    info = _bridge().session_info(session)
    return bool(info) and info.get("detect_status") in ("ok", "warning")         and (Path(session) / "detection" / "dataset" / "dataset.yaml").is_file()


def _detection_failed(detection: dict, on_progress) -> dict:
    """detect_objects failed / was stopped -> train()'s result dict (the same keys, failed_step "detect objects")"""
    res = {"status": detection["status"], "error": detection["message"], "failed_step": "detect objects",
           "session": detection.get("session"), "detection": detection,
           "exit_code": 130 if detection["status"] == "stopped" else 2}
    if on_progress:
        on_progress({"kind": "result", "status": res["status"], "result": res})
    return res


def _add_detection(result: dict, detection: dict) -> None:
    """put the detection step into train()'s result: the session, the objects, the numbered SOP, its stage + time"""
    result["session"] = detection["session"]
    result["sop_numbered"] = result.get("sop_numbered") or detection.get("sop_numbered")
    result["detection"] = {k: detection.get(k) for k in ("status", "objects", "images", "warnings", "message", "seconds")}
    stage = {"step": "P1", "key": "detect", "name": "Detecting the objects and making the dataset", "status": "done",
             "seconds": detection.get("seconds"), "estimated_s": detection.get("seconds")}
    result["stages"] = [stage] + list(result.get("stages") or [])
    est = result.get("estimate") or {}
    if est.get("total_s") is not None:
        est["detect_s"] = round(detection.get("seconds") or 0)
        est["total_s"] += est["detect_s"]


def _numbered_steps(text) -> list:
    """"1. open the box 2. close it" -> [{"id": 1, "label": "open the box", "object": None}, ...]"""
    text = " ".join(str(text or "").split())
    marks = []
    for m in re.finditer(r"(?<![\w.])(\d{1,2})[.)](?!\d)\s*", text):
        if int(m.group(1)) == len(marks) + 1:                # only 1, 2, 3 ... in order
            marks.append(m)
    ends = [m.start() for m in marks[1:]] + [len(text)]
    return [{"id": i + 1, "label": text[m.end():end].strip(" ,;."), "object": None}
            for i, (m, end) in enumerate(zip(marks, ends))]


def _show_sop_early(sop_numbered, on_progress, show) -> None:
    """send the numbered steps as soon as the objects are detected (the sequence training sends them again later,
    with each step's object)"""
    steps = _numbered_steps(sop_numbered)
    if not steps:
        return
    try:
        on_progress({"kind": "sop_ready", "message": f"SOP read: {len(steps)} steps", "steps": steps,
                     "sop_numbered": " ".join(str(sop_numbered).split())})
    except Exception as e:                                   # a host callback must never stop the training
        show(f"  (callback failed: {type(e).__name__}: {e})")


# ---------------------------------------------
# The detection's console output goes to the training log too
# ---------------------------------------------
class _Tee:
    """sys.stdout while the detection runs in this process: the lines go to the console AND the log file"""

    def __init__(self, out, logf):
        self.out, self.logf, self.buf = out, logf, ""

    def write(self, s):
        self.out.write(s)
        self.buf += str(s)
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self.logf.write(line)
        return len(s)

    def flush(self):
        self.out.flush()


def plan_run(input=None, output_dir=None, weights=None, prompt=None, prompt_file=None, session=None,
             sessions_root=None) -> dict:
    """What train() needs to know before it starts: does the run detect the objects first / train a detector, and where
    the log and progress files go (a new session is made now when the objects are detected: the log lives in it)."""
    with_detect = bool(not weights and input and (prompt or prompt_file) and not _detection_done(session))
    if with_detect and not session:
        session = str(_bridge().new_session(sessions_root, Path(input).stem))
    base = Path(session) if session else Path(output_dir or ".")
    return {"session": session, "with_detect": with_detect, "with_detector": bool(session and not weights),
            "log_path": str(base / "logs" / "train.log" if session else base / "train.log"),
            "progress_path": str(base / "progress.json")}


def run_training(plan, track, logf, show, input=None, output_dir=None, weights=None, prompt=None, prompt_file=None,
                 data_path="", name=None, kind=None, fps=None, python=None, stop_event=None, events_jsonl=None,
                 stop_grace_s=60.0, on_sop=None, session=None, detector_model=None, detector_epochs=None,
                 detector_imgsz=None, config=None, sessions_root=None, roi=None) -> dict:
    """THE training (in its own process; blocks) -> the result dict. The application's train.py makes `track` (the
    progress dict: called with every event, .done(phase, seconds)), `logf` (the log file: .write(line)) and `show`
    (log line -> screen + file) and concludes the result."""
    # (9 Dec) ONE call does everything: it detects the objects first (Qwen numbers the SOP, SAM 3 labels the video, the
    # dataset is made), then trains the detector, then the sequence model.
    # session: the folder to use / create (default: plan["session"]); one with a finished dataset is reused
    # on_sop    fn(sop) once, as soon as stage 2 has read the SOP: {"steps", "sop_steps", "sop"}
    # stop_event     threading.Event: set it to stop cleanly (status "stopped"); terminated stop_grace_s later
    # The child is a multiprocessing 'spawn' process: the calling script needs `if __name__ == "__main__":`.
    import contextlib
    import multiprocessing as mp
    import queue
    detection = None
    session, with_detect = plan["session"], plan["with_detect"]
    on_progress = track
    if with_detect:
        with contextlib.redirect_stdout(_Tee(sys.stdout, logf)):                  # the detection prints in this process
            detection = detect_objects(input, prompt, prompt_file, session=session, sessions_root=sessions_root,
                                       on_progress=on_progress, stop_event=stop_event, config=config, roi=roi)
        if detection["status"] not in ("ok", "warning"):
            return _detection_failed(detection, on_progress)
        track.done("detect", detection.get("seconds"))
        session, prompt, prompt_file = detection["session"], None, None      # train() reads the numbered SOP from the session
    if detection is not None or session:                  # the objects are detected: show the steps now
        info = detection or _bridge().session_info(session) or {}
        _show_sop_early(info.get("sop_numbered"), on_progress, show)
    if session:
        output_dir = output_dir or str(Path(session) / "sequence_model")
    stop_file = Path(output_dir).resolve() / "STOP"
    argv = ["--output_dir", str(output_dir), "--data_path", str(data_path or ""), "--stop_file", str(stop_file)]
    if input:
        argv += ["--input", str(input)]
    for k, v in (("--session", session), ("--detector_model", detector_model), ("--detector_epochs", detector_epochs),
                 ("--detector_imgsz", detector_imgsz)):
        if v:
            argv += [k, str(v)]
    if events_jsonl:
        argv += ["--events_jsonl", str(events_jsonl)]
    cf = config_file(config, Path(output_dir).resolve())
    if cf:
        argv += ["--config", cf]
    for w in ([weights] if isinstance(weights, (str, Path)) else (weights or [])):
        argv += ["--weights", str(w)]
    for k, v in (("--prompt", prompt), ("--prompt_file", prompt_file), ("--name", name), ("--kind", kind),
                 ("--fps", fps)):
        if v:
            argv += [k, str(v)]
    ctx = mp.get_context("spawn")
    if python:
        ctx.set_executable(str(python))
    q = ctx.Queue()
    proc = ctx.Process(target=_child, args=(argv, q), daemon=False)
    proc.start()
    result, code = None, None
    stop_sent = None                                     # when the stop file was written (the grace time runs)

    def ask_stop():
        nonlocal stop_sent
        if stop_sent is None:
            try:
                stop_file.parent.mkdir(parents=True, exist_ok=True)
                stop_file.touch()
            except OSError:
                pass
            stop_sent = time.time()
    try:
        while code is None:
            if stop_event is not None and stop_event.is_set():
                ask_stop()
            if stop_sent is not None and time.time() - stop_sent > stop_grace_s and proc.is_alive():
                show(f"  (the training did not stop within {stop_grace_s:.0f} s - terminated)")
                proc.terminate()
            try:
                kind_, val = q.get(timeout=0.5)
            except queue.Empty:
                if not proc.is_alive():                  # the child died without a word (killed / crashed hard)
                    break
                continue
            if kind_ == "progress":
                for fn, arg in ((on_progress, val),
                                (on_sop if val.get("kind") == "sop_ready" else None,
                                 {k: val.get(k) for k in ("steps", "sop_steps", "sop")})):
                    if fn is None:
                        continue
                    try:
                        fn(arg)
                    except Exception as e:               # a host callback must never stop the training
                        show(f"  (callback failed: {type(e).__name__}: {e})")
            elif kind_ == "log":
                show(val)
            elif kind_ == "result":
                result = val
            elif kind_ == "exit":
                code = val
    finally:
        if proc.is_alive() and code is None:             # the host stopped waiting (Ctrl+C): stop the training too
            ask_stop()                                   # cleanly first (result.json "stopped") ...
            proc.join(timeout=min(10.0, stop_grace_s))
            if proc.is_alive():
                proc.terminate()                         # ... then hard
        proc.join()
    if result is None:
        stopped = stop_sent is not None
        result = {"status": "stopped" if stopped else "failed",
                  "error": ("training stopped by the user (terminated, no result.json)" if stopped else
                            f"the training process ended without a result (exit code {proc.exitcode})")}
    result["exit_code"] = code if code is not None else proc.exitcode
    if detection is not None:
        _add_detection(result, detection)
    result.setdefault("session", session)
    return result
