"""
train.py - SEQUENCE MODEL TRAINING, the application's entry point
========================================================================================
The platform passes only what IT owns (paths, the input video, the detector from the object-tracking job);
model-internal settings (TCN / LSTR, fps, rules) stay in training/config.json.

    python train.py --input good.mp4 --output_dir <trained_models/.../sequential_models>
                    --data_path <training/.../sequential_models>
                    [--weights <object_tracking .../best.pt>] [--prompt "1. ... 2. ..." | --prompt_file sop.txt]
                    [--video_to_frames True] [--stream_mode False]
                    [--events_jsonl <events.jsonl>] [--stop_file <path>]

INPUTS
  --input        the GOOD video: the SOP done once, correctly, every step in order
  --output_dir   where the trained model goes. It becomes a SELF-CONTAINED MODEL PACKAGE that infer.py runs
                 directly (python infer.py --model_dir <output_dir> --input test.mp4)
  --data_path    the session's working folder. The SOP is read from here when no --prompt / --prompt_file is
                 given: sop_prompt.txt | sop.txt | prompt.txt | job.json {"prompt": ...}
  --weights      the trained detector(s) (.pt, YOLO detect / segment / obb), e.g. the objectTracking job's best.pt;
                 repeatable. Without it: the enabled detectors of ./models.json
  --prompt / --prompt_file   the SOP as NUMBERED steps; each step must name one of the detector's classes
  --video_to_frames / --stream_mode   accepted for the platform's common flags; the video is read directly
                 (every frame, 30 fps), no frame folder is needed
  --events_jsonl the progress events as JSON, ONE OBJECT PER LINE (flushed at once), for a host that runs this
                 script as a subprocess: the same dicts as train()'s on_progress (see training/train_sequence.py,
                 PROGRESS FOR THE APPLICATION). The LAST line is always {"kind": "result", "status": ..., "result":
                 <result.json>} - also when a step A-C failed or the training was stopped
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
  3. inference:  python infer.py --model_dir <session>/sequence_model --input test.mp4
           (the package holds the session's detector: weights/detectors/<session>_detector.pt)
  Every failure comes back as a plain message (training/detection_bridge.py: explain()), e.g. "No objects were
  found in the SOP. Write it as numbered steps ...", "The graphics card ran out of memory during ...".
  The detectors run in their own Python (training/config.json -> "detection": {"python", "root"}).

STEPS  (one function each, called in order by main(); result.json "failed_step" says where it stopped)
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
  D2 step_d2_finish     (30 Nov) each step's FINISHED look from the good video's end -> finish_look.json: a later
                        video whose step is left half-done (the box closed, its flaps not tucked in) is not done
  D3 step_d3_finish_classifier  (30 Nov) every state step's 'finished vs left half-done' classifier, learnt from
                        the good video itself (detected done -> settled in its final look = not finished)
                        -> finish_classifiers.json
  E  step_e_clean       the work folder (feature caches) removed

OUTPUT  (<output_dir>/)
  models.json                  the detector entries (paths relative to this folder)
  weights/detectors/*.pt       the detector(s) used for training - inference uses the SAME ones
  weights/dinov2_vits14.safetensors, weights/hand_landmarker.task   shared feature / hand models
  trained/<name>/              the sequence model (model.json, places.json, temporal.pt, action_matcher.pt, ...)
  trained/active_model.txt     <name>
  sop_prompt.txt               the SOP it was trained on
  result.json                  {"status": "ok" | "failed", "model_name", "self_check", "error", ...}
EXIT CODE  0 trained · 2 training failed (result.json says why) · 130 stopped · 1 unexpected error
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

PKG = Path(__file__).resolve().parent                  # this folder: training/, inference/, weights/, models.json
SHARED = ["dinov2_vits14.safetensors", "hand_landmarker.task"]
SOP_FILES = ["sop_prompt.txt", "sop.txt", "prompt.txt"]


def log(s):
    print(s, flush=True)


def read_prompt(a) -> str:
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
    """the detector(s) -> models.json entries in the package; the .pt files copied into it"""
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


# ══════════════════════════════════════════════════════════════════════════════
#  THE PLATFORM STEPS  (main() calls them in order; each fails with a clear message in result.json)
# ══════════════════════════════════════════════════════════════════════════════

def step_a_sop(a, out: Path) -> str:
    # Step A: the SOP text (--prompt / --prompt_file / a file in --data_path), saved into the package
    prompt = read_prompt(a)
    if not prompt.strip():
        raise PlatformError("no SOP: give --prompt / --prompt_file or put sop_prompt.txt in --data_path")
    (out / "sop_prompt.txt").write_text(prompt.strip(), encoding="utf-8")
    log(f"[A sop] {' '.join(prompt.split())[:160]}")
    return prompt


def _bridge():
    """training/detection_bridge.py loaded from its FILE (as _load_training: it sits in training/, not on the import
    path - in this folder and in the installed wheel alike; loading by path also keeps editors from flagging an
    unresolved import). Loaded once per process."""
    if "detection_bridge" in sys.modules:
        return sys.modules["detection_bridge"]
    import importlib.util
    f = PKG / "training" / "detection_bridge.py"
    if not f.is_file():
        raise PlatformError(f"object detection bridge missing: {f} (reinstall the package)")
    spec = importlib.util.spec_from_file_location("detection_bridge", f)
    m = importlib.util.module_from_spec(spec)
    sys.modules["detection_bridge"] = m
    spec.loader.exec_module(m)
    return m


def step_p_detector(a, out: Path, prompt: str, on_progress=None) -> str:
    # Step P (1 Dec): the DETECTION model of the session (made by detect_objects from this video + SOP) trained
    # first; its .pt becomes the detector of step B and so of the sequence model and of inference
    DB = _bridge()
    try:
        J = DB.check_session(a.session, a.input, prompt)
    except DB.DetectionError as e:
        raise PlatformError(str(e)) from None
    # every SOP step must name one of the dataset's objects - checked NOW, not 20 minutes later in stage 2 (the
    # engine cannot be loaded yet: it needs the package's models.json, written by step B; stage 2 checks again)
    bad = DB.steps_without_object(prompt, J.get("objects") or [])
    if bad:
        raise PlatformError(DB.explain("must name one of the detector", "load",
                                       detail="; ".join(bad) + " - name one of: "
                                       + ", ".join(str(c).replace("_", " ") for c in J.get("objects") or [])))
    est = DB.estimate(a.session, base_model=a.detector_model, epochs=a.detector_epochs, imgsz=a.detector_imgsz,
                      seq_fps=a.fps or 30.0)
    log(f"[P detector] estimated time: detection model {est['detector_s'] // 60} min, sequence model "
        f"{est['sequence_s'] // 60} min, total about {max(1, est['total_s'] // 60)} min")
    if on_progress:
        on_progress({"kind": "estimate", "phase": "train", "detector_s": est["detector_s"],
                     "sequence_s": est["sequence_s"], "total_s": est["total_s"],
                     "message": f"about {max(1, est['total_s'] // 60)} min in total"})
    r = DB.train_detector(a.session, a.detector_model, a.detector_epochs, a.detector_imgsz,
                          on_progress=on_progress, stop_file=a.stop_file)
    if r["status"] == "stopped":
        raise Stopped(r["message"])
    if r["status"] != "ok":
        raise PlatformError(r["message"])
    log(f"[P detector] {r['message']}")
    return r["weights"]


def step_b_detectors(a, out: Path) -> list:
    # Step B: the detector(s) copied into the package + models.json written (inference uses the SAME files)
    entries = detector_entries(a.weights or [], out)
    (out / "models.json").write_text(json.dumps(entries, indent=1), encoding="utf-8")
    for e in entries:
        log(f"[B detector] {e['name']}: {', '.join(e['classes'])}")
    return entries


def step_c_shared(out: Path) -> None:
    # Step C: the shared models (DINOv2 features, MediaPipe hands) copied into the package
    (out / "weights").mkdir(exist_ok=True)
    (out / "trained").mkdir(exist_ok=True)
    for n in SHARED:
        src = PKG / "weights" / n
        if not src.is_file():
            raise PlatformError(f"shared model missing in this folder: {src}")
        if not (out / "weights" / n).is_file():
            shutil.copy2(src, out / "weights" / n)
    log(f"[C shared] {', '.join(SHARED)}")


def step_d_train(a, out: Path, prompt: str, entries: list, on_progress=None) -> dict:
    # Step D: the sequence model trained INTO the package (training/train_sequence.py, stages 0-8)
    os.environ["SOP_MONITOR_HOME"] = str(out)           # the engine's data folder = the package (read on import)
    TS = _load_training()                                # training/train_sequence.py (+ its sop_engine.py)
    TS.DATA = out
    try:
        return TS.train(a.input, prompt, [e["name"] for e in entries], a.kind, a.name, a.fps,
                        on_progress=on_progress, stop_file=a.stop_file)
    except TS.TrainingStopped as e:
        raise Stopped(str(e)) from None
    except TS.TrainingError as e:
        raise PlatformError(str(e)) from e


def _load_training():
    """training/train_sequence.py loaded from its FILE (it sits in training/, not on the import path; loading by
    path also keeps editors from flagging an unresolved import). Its own 'import sop_engine' finds the file next
    to it because training/ is put on sys.path first."""
    import importlib.util
    d = PKG / "training"
    sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location("train_sequence", d / "train_sequence.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["train_sequence"] = m
    spec.loader.exec_module(m)
    return m


def step_d2_finish(a, out: Path, name: str) -> dict:
    # Step D2 (30 Nov): each step's FINISHED look learnt from the good video's end (inference/infer.py, the same
    # engine that checks later) -> trained/<name>/finish_look.json. Optional: a failure is logged, never fatal
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("sop_seq_infer_cli", PKG / "infer.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        code = m.main(["--model_dir", str(out), "--model", name, "--input", str(a.input), "--no_preview",
                       "--no_excel", "--learn_finish", "--output_dir", str(out / "outputs" / "_finish_look")])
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
    # Step D3 (30 Nov): every STATE step's 'finished vs left half-done' classifier, learnt from the GOOD video itself
    # (training/finish_classifier.py --auto: after the step is detected done, until its object SETTLES in its final
    # look = not finished; after = finished) -> trained/<name>/finish_classifiers.json. The engine then marks a step
    # left half-done (the box closed, flaps out) as not done -> ANOMALY. Optional: a failure is logged, never fatal
    import importlib.util
    try:
        spec = importlib.util.spec_from_file_location("sop_seq_finish_clf", PKG / "training" / "finish_classifier.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        st = m.run_auto(out, name, [a.input])
        log(f"[D3 finish classifier] learnt for {len(st)} step(s): "
            + (", ".join(f"step {k} ({v.get('label', '')})" for k, v in st.items()) or "none (every state step is "
               "finished as soon as it is done in the good video)"))
        return {k: {"label": v.get("label"), "n": v.get("n"), "not_finished": v.get("not_finished")}
                for k, v in st.items()}
    except Exception as e:
        log(f"[D3 finish classifier] not learnt ({type(e).__name__}: {e}) - the model works without it")
    return {}


def step_e_clean(a, out: Path) -> None:
    # Step E: the training caches (outputs/: features, detections, boundaries) removed - only what inference needs
    if not a.keep_work:
        shutil.rmtree(out / "outputs", ignore_errors=True)


class PlatformError(RuntimeError):
    """an expected failure (bad input, training could not learn): exit code 2, the message in result.json"""


class Stopped(RuntimeError):
    """the user stopped the training (the stop file / CTRL_BREAK / SIGTERM / train(stop_event=...)): exit code 130"""


def check_stop_file(a) -> None:
    """between steps A-C (step D checks it itself, much more often)"""
    if a.stop_file and Path(a.stop_file).exists():
        raise Stopped("training stopped by the user")


def _stop_on_signal(stop_file: str) -> None:
    """CTRL_BREAK (Windows) / SIGTERM (Linux, macOS) -> the stop file: the same clean stop as creating it"""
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


class _QueueLines:
    """the child's stdout: each line -> ("log", line) on the queue"""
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
    """the training process: main() with its progress events, log lines and result sent to the parent as Python
    objects - ("progress", event dict), ("log", line), ("result", result dict), ("exit", exit code)"""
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


CONFIG_ENV = "SOP_SEQUENCE_CONFIG"     # (2 Dec) the application's OWN config.json (see config_file())
_CONFIG_LOCK = __import__("threading").Lock()


def config_file(config, folder=None):
    """(2 Dec) the application's own settings -> the path of a config.json file, or None (the package's own).
    config: a path to a config.json (any place, e.g. app/ml/config/config.json) or a dict with the same keys.
    It is laid OVER the package's training/config.json: only the keys it has are replaced, "detection" key by key -
    e.g. {"fps": 30, "kind": "TCN", "detection": {"python": "...", "root": "...", "min_test_map50": 0.5}}"""
    if config is None or config == "":
        return None
    if isinstance(config, dict):
        d = Path(folder) if folder else Path(__import__("tempfile").gettempdir()) / "sop_sequence"
        d.mkdir(parents=True, exist_ok=True)
        f = d / "config_used.json"
        f.write_text(json.dumps(config, indent=1), encoding="utf-8")
        return str(f.resolve())
    return str(Path(config).resolve())


class _with_config:
    """$SOP_SEQUENCE_CONFIG = f only while one in-process call runs (put back after; one at a time)"""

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


def check_setup(config=None) -> dict:
    """(2 Dec) is object detection usable with these settings? -> {"ok", "message", "python", "root", ...,
    "config_files": [the package's, the application's]} - call it once at the start of the service"""
    with _with_config(config_file(config)):
        return {k: (str(v) if isinstance(v, Path) else v) for k, v in _bridge().check_setup().items()}


def detect_objects(input, prompt=None, prompt_file=None, session=None, sessions_root=None, on_progress=None,
                   stop_event=None, config=None, **detect_settings) -> dict:
    """(1 Dec) the application's "Detect objects from prompt" button -> {"status": "ok" | "warning" | "failed" |
    "stopped", "session": <folder>, "objects", "images", "warnings", "message", "seconds"}. Never raises: "message"
    is what to show the user. Pass "session" on to train(session=...). Runs the detectors in their own Python
    (training/config.json "detection"); on_progress gets the same event dicts as train() ("phase": "detect",
    "stage": "P1", "stage_key", "stage_name", "eta_s", "overall_pct"). detect_settings: primary, fallback, fps, every.
    config: (2 Dec) the application's own config.json path or a dict (see config_file()) - every setting, incl.
    detection.python / root / min_test_map50"""
    DB = _bridge()
    if prompt_file and not prompt:
        prompt = Path(prompt_file).read_text(encoding="utf-8")
    with _with_config(config_file(config)):
        return DB.detect_objects(input, prompt, session=session, sessions_root=sessions_root,
                                 on_progress=on_progress, stop_event=stop_event, **detect_settings)


def train(input=None, output_dir=None, weights=None, prompt=None, prompt_file=None, data_path="", name=None,
          kind=None, fps=None, python=None, on_progress=None, on_log=None, stop_event=None, events_jsonl=None,
          stop_grace_s=60.0, on_sop=None, session=None, detector_model=None, detector_epochs=None,
          detector_imgsz=None, config=None) -> dict:
    """Python API: one training in its OWN process (the engine's data folder is fixed per process) -> the result
    as a dict ({"status": "ok" | "failed" | "stopped", "model_name", "self_check", "error", ...}; also written to
    <output_dir>/result.json).
      on_progress(event)  called for every progress event: a dict (kind stage_started / stage_done / scan / iter /
                          finished / failed / stopped, stage, stage_name, overall_pct, elapsed_s, eta_s, stage_pct,
                          stage_elapsed_s, stage_eta_s, message, scan_pct ...; the last one is kind "result")
                          stage_name = the stage's name for the USER ("Finding where each object starts"),
                          stage_key = its short code name ("places"), stage_detail = one line on what it does
      on_sop(sop)         (1 Dec) called ONCE, as soon as stage 2 has read the SOP (the training goes on):
                          {"steps": [{"id", "label", "object"}], "sop_steps": model.json's spec.steps exactly,
                          "sop": {"task", "ordered", "steps"}} - also the event kind "sop_ready" and the file
                          <output_dir>/sop_steps.json
      on_log(line)        called for every log line (default: printed)
      stop_event          a threading.Event: set it (e.g. from an HTTP /training/stop handler, another thread) to
                          stop the training cleanly -> status "stopped"; if the child has not ended stop_grace_s
                          seconds later it is terminated
      events_jsonl        also write the events to this file, one JSON object per line
      session             (1 Dec) a detect_objects() session: its detection model is trained FIRST (step P,
                          events "phase": "detector") and used for the sequence model; input / output_dir /
                          the SOP default to the session's (output_dir = <session>/sequence_model)
      config              (2 Dec) the application's own config.json path (e.g. app/ml/config/config.json) or a
                          dict - laid over the package's training/config.json (only its keys replaced, "detection"
                          key by key): fps, kind, detection.python / root / primary / fallback / base_model / epochs
                          / imgsz / min_test_map50 ... (see config_file()); result.json "config_files" lists both
    This call BLOCKS until the training ends: from a web server run it in a worker thread and keep the stop_event.
    The child is a multiprocessing 'spawn' process: the calling script needs the usual
    `if __name__ == "__main__":` guard (for a web server, or a script without it, run this file as a subprocess
    instead: python train.py ... --events_jsonl ... --stop_file ...)."""
    import multiprocessing as mp
    import queue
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
    show = on_log or (lambda s: print(s, flush=True))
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
    return result


def main(argv=None, on_progress=None, on_result=None):
    """command line (argv = None: sys.argv) -> exit code. In this process: on_progress(event dict) for every
    progress event, on_result(result dict) once at the end (the API train() above runs this in a child process
    and passes both back)"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="the GOOD video (default with --session: the session's video)")
    ap.add_argument("--output_dir", help="the model package to write (default with --session: "
                                         "<session>/sequence_model)")
    ap.add_argument("--session", help="(1 Dec) a session folder of detect_objects(): its detection model is "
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
    ap.add_argument("--config", help="(2 Dec) the application's own config.json, laid over training/config.json "
                                     "(also: the environment variable SOP_SEQUENCE_CONFIG)")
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
    res = {"status": "failed", "input": str(Path(a.input).resolve()), "output_dir": str(out), "started": time.strftime(
        "%Y-%m-%d %H:%M:%S")}
    try:                                                 # (2 Dec) which settings files this training used
        res["config_files"] = _bridge().load_config().get("_config_files", [])
    except Exception:
        pass

    # the progress events: to the host's callback and / or the --events_jsonl file (one line each, flushed)
    events = None
    if a.events_jsonl:
        Path(a.events_jsonl).resolve().parent.mkdir(parents=True, exist_ok=True)
        events = open(a.events_jsonl, "w", encoding="utf-8")
    host_progress = on_progress

    def progress(ev):
        if events is not None:
            try:
                events.write(json.dumps(ev, default=str) + "\n")
                events.flush()
            except Exception:                                                # the file must never stop the training
                pass
        if host_progress is not None:
            host_progress(ev)

    on_progress = progress if (events is not None or host_progress is not None) else None
    t_start = time.time()

    def finish(code):
        res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        res["elapsed_seconds"] = round(time.time() - t_start, 1)              # the whole run (steps A-E)
        res["exit_code"] = code
        (out / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        log(f"[train] result -> {out / 'result.json'}  ({res['status']})")
        sys.stdout.flush()
        if on_progress is not None:                                          # always the LAST event
            try:
                on_progress({"kind": "result", "status": res["status"], "message": res.get("error") or
                             f"trained {res.get('model_name')}", "elapsed_s": res["elapsed_seconds"],
                             "result": dict(res)})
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

    log(f"[train] package: {out}")
    step = "start"
    try:
        step = "A sop"
        prompt = step_a_sop(a, out)                                          # A  the SOP
        res["prompt"] = " ".join(prompt.split())
        check_stop_file(a)
        if a.session and not a.weights:
            step = "P detector"
            a.weights = [step_p_detector(a, out, prompt, on_progress)]          # P  the session's detection model
            res["session"], res["detector"] = a.session, a.weights[0]
            check_stop_file(a)
        step = "B detectors"
        entries = step_b_detectors(a, out)                                   # B  detector(s) + models.json
        res["detectors"] = [{"name": e["name"], "classes": e["classes"]} for e in entries]
        check_stop_file(a)
        step = "C shared"
        step_c_shared(out)                                                   # C  DINOv2 + hands
        check_stop_file(a)
        step = "D train"
        r = step_d_train(a, out, prompt, entries, on_progress)               # D  the sequence model (stages 0-8)
        check_stop_file(a)
        step = "D2 finish look"
        res["finish_look"] = step_d2_finish(a, out, r["name"])               # D2 each step's finished look
        check_stop_file(a)
        step = "D3 finish classifier"
        res["finish_classifiers"] = step_d3_finish_classifier(a, out, r["name"])   # D3 left half-done, learnt
        step = "E clean"
        step_e_clean(a, out)                                                 # E  work folder removed
        res.update(status="ok", model_name=r["name"], model_folder=r["folder"], self_check=r["self_check"],
                   action_self_check_steps=r.get("action_self_check_steps", {}), steps=r.get("steps", []),
                   sop_steps=r.get("sop_steps", []),
                   train_seconds=r.get("elapsed_seconds"), stage_seconds=r.get("stage_seconds", {}),
                   inference=f'python infer.py --model_dir "{out}" --input <video | camera index>')
        if a.session:
            _bridge()._update(a.session, sequence_status="ok", sequence_model=str(out), model_name=r["name"])
        return finish(0)
    except (KeyboardInterrupt, Stopped) as e:                                # Ctrl+C / stop file / the job cancelled
        why = str(e) if isinstance(e, Stopped) and str(e) else "training stopped by the user (Ctrl+C)"
        res.update(status="stopped", failed_step=step, error=why)
        log(f"\n[train] STOPPED in step {step}")
        if step == "D train":
            step_e_clean(a, out)                                             # no half-written feature caches left
        return finish(130)
    except (PlatformError, FileNotFoundError) as e:                          # expected: bad input / not learnable
        res.update(failed_step=step, error=str(e))
        log(f"[train] FAILED in step {step}: {e}")
        return finish(2)
    except Exception as e:                                                   # unexpected: a bug - full traceback
        res.update(failed_step=step, error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        log(res["traceback"])
        return finish(1)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.exit(code)
