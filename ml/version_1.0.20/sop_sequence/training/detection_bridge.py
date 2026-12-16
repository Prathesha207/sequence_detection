"""detection_bridge.py - the OBJECT DETECTION part of a training session (1 Dec 2026), for train.py.

The application has two buttons; each is one function here:

  detect_objects(video, prompt)            "Detect objects from prompt"
      -> creates  sessions/session_<YYYYmmdd_HHMMSS>/  and runs P1 there: objects from the SOP -> first / last frame
         -> detector on key frames + look check -> SAM2 tracking -> YOLO label repair -> dataset (train/val/test)
  train_detector(session)                  first stage of "Train" (train.py calls it, then the sequence training)
      -> P2: YOLOv8s on that session's dataset -> <session>/detector/<session>_detector.pt

Everything of one session lives in its folder, so the sequence model and inference use THAT session's detector:

  sessions/session_20261201_213045/
    session.json          video, prompt, status of every step, the detector and sequence model paths, errors
    sop_prompt.txt        the SOP
    detection/            P1: describe/, first/ (key frames), labels/, checks/, preliminary_yolov8/, dataset/
    detector/             P2: session_20261201_213045_detector.pt, its training chart and scores
    sequence_model/       train.py's model package (infer.py --model_dir <this>)
    logs/                 detect_events.jsonl, train_events.jsonl

The detectors (SAM 3, SAM 2, DINOv2, YOLO) run in the environment of environment_one.yml, as their own process:
P1 / P2 run
detection_train.py in it (training/config.json -> "detection": {"python": ..., "root": ...}). Progress comes back
as events (the same dicts as the sequence training's, "phase": "detect" | "detector"); every failure is turned
into a plain message by explain().
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]            # sequence_training_inference/
# sessions: $SOP_SESSIONS_ROOT; else in the SOURCE folder (it has build_wheel.py) its sessions/; installed from the
# wheel (the install folder is not the place for data) ~/sop_sequence_sessions
SESSIONS = Path(os.environ["SOP_SESSIONS_ROOT"]) if os.environ.get("SOP_SESSIONS_ROOT") else (
    PKG / "sessions" if (PKG / "build_wheel.py").is_file() else Path.home() / "sop_sequence_sessions")
P1_STAGES = {"objects": "Extracting the objects from the SOP",
             "identity": "Deciding which object is which (10 frames)",   # (8 Dec) v4
             "descriptions": "Finding the objects on the first / last frame",
             "detection": "Detecting the objects on key frames",
             "tracking": "Tracking the objects through the video (SAM2)",
             "verification": "Checking the annotations",
             "repair": "Repairing the annotations (preliminary YOLO)",
             "dataset": "Creating and validating the dataset"}
P2_STAGES = {"load": "Loading the dataset", "augment": "Augmenting the training images",
             "train": "Training the detection model", "pick": "Choosing the best balanced epoch",
             "save": "Saving the detection model + test score"}
MIN_TEST_MAP50 = 0.5     # below: the detection model is too weak for the sequence training (stop, with the reason)


class DetectionError(Exception):
    """a failure with a message for the USER (explain()) and the stage it happened in"""

    def __init__(self, message, stage="", detail=""):
        super().__init__(message)
        self.stage, self.detail = stage, detail


class DetectionStopped(Exception):
    pass


# ── configuration ────────────────────────────────────────────────────────────────────────────────────────────
CONFIG_ENV = "SOP_SEQUENCE_CONFIG"      # (2 Dec) path of the application's OWN config.json (overrides the package's)


def load_config() -> dict:
    """(2 Dec) the settings in use: the package's training/config.json, then the application's own file on top of it
    ($SOP_SEQUENCE_CONFIG, set by train(config=...) / --config) - only the keys it has are replaced ("detection"
    key by key). A missing / broken external file -> DetectionError (never silently the package's settings)."""
    try:
        base = json.loads((PKG / "training" / "config.json").read_text(encoding="utf-8-sig"))
    except Exception:
        base = {}
    ext_path = os.environ.get(CONFIG_ENV, "").strip()
    if not ext_path:
        return dict(base, _config_files=[str(PKG / "training" / "config.json")])
    p = Path(ext_path)
    if not p.is_file():
        raise DetectionError(f"the config file {p} (from {CONFIG_ENV} / config=) does not exist", "config")
    try:
        ext = json.loads(p.read_text(encoding="utf-8-sig"))   # -sig: a file written by PowerShell has a BOM
    except Exception as e:
        raise DetectionError(f"the config file {p} is not valid JSON: {e}", "config")
    if not isinstance(ext, dict):
        raise DetectionError(f"the config file {p} must hold a JSON object {{...}}", "config")
    out = dict(base, **{k: v for k, v in ext.items() if k != "detection"})
    out["detection"] = dict(base.get("detection") or {}, **(ext.get("detection") or {}))
    out["_config_files"] = [str(PKG / "training" / "config.json"), str(p.resolve())]
    return out


def _config() -> dict:
    full = load_config()
    c = full.get("detection") or {}
    root = Path(c.get("root") or (PKG / "detection_code" if (PKG / "detection_code").is_dir() else PKG.parent))   # (9 Dec) own copy first
    py = c.get("python") or sys.executable                  # (10 Dec) not set: the python running this (one env)
    return {"root": root, "python": py, "script": root / "detection_train.py",
            "primary": c.get("primary", "sam3_follow"), "fallback": c.get("fallback", ""),
            "fps": float(c.get("fps", 5.0)), "every": int(c.get("every", 10)),
            "identity": bool(c.get("identity", False)),               # (8 Dec) v4: the object identity stage
            "base_model": c.get("base_model", "yolov8s"), "epochs": int(c.get("epochs", 60)),
            "imgsz": int(c.get("imgsz", 0)),                         # 0 = automatic
            "min_test_map50": float(c.get("min_test_map50", MIN_TEST_MAP50)),
            "config_files": full.get("_config_files", [])}


def check_setup() -> dict:
    """is object detection installed here? -> {"ok", "message", "python", "root", "config_files"}"""
    try:
        c = _config()
    except DetectionError as e:
        return {"ok": False, "message": str(e)}
    if not Path(c["python"]).is_file():
        return {"ok": False, "message": explain("python missing", python=c["python"]), **c}
    if not c["script"].is_file():
        return {"ok": False, "message": explain("script missing", root=str(c["root"])), **c}
    if any(str(c[k]).startswith(("wevisone", "wedetect")) for k in ("primary", "fallback")):
        return {"ok": False, "message": 'WeVisOne and WeDetect are no longer part of this package. In config.json -> '
                '"detection" use "primary": "sam3_follow" and "fallback": "".', **c}
    mods = "torch, ultralytics, sam2, transformers"
    try:
        r = subprocess.run([str(c["python"]), "-c", f"import {mods}"], capture_output=True, text=True, timeout=180,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "message": f"python ({c['python']}) could not be started: {e}", **c}
    if r.returncode != 0:
        err = (r.stderr.strip().splitlines() or ["?"])[-1]
        return {"ok": False, "message": f"python ({c['python']}) cannot import {mods}: {err}. Install the "
                                        "environment (environment_one.yml, see INSTALL_ONE_ENV.md).", **c}
    return {"ok": True, "message": "object detection ready", **c}


# ── messages when something goes wrong ───────────────────────────────────────────────────────────────────────
MESSAGES = [  # (pattern in the error / log, message for the user) - the first match wins
    (r"python missing", "Object detection is not installed on this computer: its Python ({python}) was not found. "
                        "Set in your config.json -> \"detection\": {{\"python\": \"<path to python.exe>\"}}."),
    (r"script missing", "Object detection is not installed on this computer: detection_train.py was not found in "
                        "{root}. Set in your config.json -> \"detection\": {{\"root\": \"<folder>\"}}."),
    (r"cannot read the video|could not open|video has 0 frames",
     "The video cannot be read. Check that the file exists, is not still being copied, and is an .mp4 / .mov / .avi."),
    (r"no objects found|no objects in the SOP|NUMBERED steps|no steps found",
     "No objects were found in the SOP. Write it as numbered steps that name the objects, e.g. "
     "\"1. Open the box. 2. Put the mouse into the open box. 3. Close the box.\""),
    (r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC|out of memory",
     "The graphics card ran out of memory during \"{stage}\". Close other programs using the GPU (another "
     "training, a video viewer, a second window) and start again; the finished steps are reused."),
    (r"no CUDA|CUDA is not available|Torch not compiled with CUDA|no NVIDIA",
     "No usable NVIDIA graphics card was found. Object detection and training need a CUDA GPU (8 GB or more)."),
    (r"No space left|disk full|Errno 28", "The disk is full. Free some space (each session needs about 1-3 GB)."),
    (r"is already being processed|_running.lock|\[busy\]",
     "This session is already running in another window or process. Wait for it to finish, or stop it first."),
    (r"weights.*not found|No such file.*\.pt|cannot download|ConnectionError|HTTPSConnection|getaddrinfo",
     "A model file could not be loaded or downloaded during \"{stage}\". Check the internet connection the first "
     "time (the YOLO and detector weights are downloaded once), then start again."),
    (r"only \d+ training boxes|NOT reliable|insufficient",
     "Some objects were not found often enough to learn them: {detail}. Use a video where they are clearly "
     "visible, or name them in the SOP the way they look (e.g. \"black battery cover\")."),
    (r"not seen:", "Some objects were not found on the first / last frame: {detail}. They are looked for on the "
                   "other frames too; if they stay missing, describe them more clearly in the SOP."),
    (r"no dataset|run 'Detect objects|dataset\.yaml",
     "There is no dataset for this session yet. Click \"Detect objects\" first (with this video and SOP)."),
    (r"changed after|video or SOP changed",
     "The video or the SOP changed after \"Detect objects\". Run \"Detect objects\" again for the new one."),
    (r"detector is weak|test mAP50",
     "The detection model is not accurate enough ({detail}). The sequence model would learn from wrong boxes. "
     "Try a longer or clearer video, a larger image size, or more epochs."),
    (r"step .* does not name|must name one of the detector",
     "A step of the SOP names no object the detection model knows: {detail}"),
    (r"stopped", "Stopped by the user during \"{stage}\". Finished steps are kept and reused next time."),
]


def explain(text, stage="", detail="", **kw) -> str:
    """an error / log text -> the message the user reads (what went wrong and what to do)"""
    t = str(text or "")
    name = P1_STAGES.get(stage) or P2_STAGES.get(stage) or stage or "the detection"
    for pat, msg in MESSAGES:
        if re.search(pat, t, re.I):
            try:
                return msg.format(stage=name, detail=detail or t[:200], **kw)
            except (KeyError, IndexError):
                return msg
    return f"Something went wrong during \"{name}\": {t[:300]}"


# ── sessions ─────────────────────────────────────────────────────────────────────────────────────────────────
def new_session(sessions_root=None, name=None) -> Path:
    root = Path(sessions_root) if sessions_root else SESSIONS
    head = (re.sub(r"[^A-Za-z0-9_-]+", "_", str(name)).strip("_")[:40] + "_") if name else "session_"   # (9 Dec) dataset name first
    s = root / time.strftime(head + "%Y%m%d_%H%M%S")
    while s.exists():                                   # two sessions in the same second
        time.sleep(1.0)
        s = root / time.strftime(head + "%Y%m%d_%H%M%S")
    for d in ("detection", "detector", "logs"):
        (s / d).mkdir(parents=True, exist_ok=True)
    return s


def session_info(session) -> dict:
    p = Path(session) / "session.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _update(session_dir, **kw) -> dict:
    s = Path(session_dir)
    J = session_info(s)
    J.update(kw)
    (s / "session.json").write_text(json.dumps(J, indent=1, default=str), encoding="utf-8")
    return J


def latest_session(sessions_root=None):
    root = Path(sessions_root) if sessions_root else SESSIONS
    ss = sorted((p for p in root.iterdir() if (p / "session.json").is_file()), key=lambda p: p.stat().st_mtime) if root.exists() else []
    return ss[-1] if ss else None


# ── running detection_train.py ───────────────────────────────────────────────────────────────────────────────
def _run(args, phase, stages, on_progress=None, stop_event=None, stop_file=None, events_file=None):
    """detection_train.py <args> in the detection environment; its [STAGE] / [ESTIMATE] / [RESULT] lines become
    events -> (exit code, result dict, {stage: (status, text)}, last log lines)"""
    c = _config()
    st = check_setup()
    if not st["ok"]:
        raise DetectionError(st["message"])
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen([c["python"], "-u", str(c["script"])] + args, cwd=str(c["root"]),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"), creationflags=flags)
    stopped = threading.Event()

    def watch():                                        # stop: the event / the stop file -> the whole process tree
        while proc.poll() is None:
            if (stop_event is not None and stop_event.is_set()) or (stop_file and Path(stop_file).exists()):
                stopped.set()
                if sys.platform == "win32":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
                else:
                    proc.kill()
                return
            time.sleep(0.5)
    threading.Thread(target=watch, daemon=True).start()
    ev_f = open(events_file, "a", encoding="utf-8") if events_file else None
    est, t0, done, result, tail, status = {}, time.time(), set(), None, [], {}

    def emit(ev):
        ev.update(phase=phase, elapsed_s=round(time.time() - t0, 1))
        left = sum(v for k, v in est.items() if k not in done)
        ev["eta_s"] = round(left) if est else None
        total = sum(est.values()) or 1
        ev["overall_pct"] = round(100 * sum(v for k, v in est.items() if k in done) / total, 1) if est else None
        if ev_f:
            ev_f.write(json.dumps(ev, default=str) + "\n")
            ev_f.flush()
        if on_progress:
            try:
                on_progress(ev)
            except Exception:
                pass
    for line in proc.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-40:]
        print(line, flush=True)
        if line.startswith("[ESTIMATE] "):
            est.update(json.loads(line[11:]))
            emit({"kind": "estimate", "stages": dict(est), "total_s": sum(est.values()),
                  "message": f"about {round(sum(est.values()) / 60)} min"})
        elif line.startswith("[STAGE] "):
            parts = line[8:].split(" ", 3)
            k, s_ = parts[0], parts[1]
            secs = parts[2][2:] if len(parts) > 2 and parts[2].startswith("t=") else "-"
            txt = parts[3] if len(parts) > 3 else ""
            status[k] = (s_, txt)
            if s_ in ("done", "cached", "warning"):
                done.add(k)
            kind = {"running": "stage_started", "done": "stage_done", "cached": "stage_done",
                    "warning": "stage_warning", "failed": "stage_failed"}.get(s_, s_)
            emit({"kind": kind, "stage": "P1" if phase == "detect" else "P2", "stage_key": k,
                  "stage_name": stages.get(k, k), "status": s_, "message": txt,
                  "seconds": float(secs) if secs not in ("-", "") else None, "stage_eta_s": est.get(k)})
        elif line.startswith("[RESULT] "):
            result = json.loads(line[9:])
    code = proc.wait()
    if ev_f:
        ev_f.close()
    if stopped.is_set():
        raise DetectionStopped(f"stopped during {next((k for k, v in status.items() if v[0] == 'running'), '')}")
    return code, result, status, tail


def _failure(status, tail, code):
    """-> DetectionError with the user's message for a failed run"""
    k = next((k for k, v in status.items() if v[0] == "failed"), None) or \
        next((k for k, v in reversed(list(status.items())) if v[0] == "running"), "")
    txt = status.get(k, ("", ""))[1] if k else ""
    log = "\n".join(tail)
    why = txt or next((ln for ln in reversed(tail) if re.search(r"Error|error|Exception|exit", ln)), log[-300:])
    return DetectionError(explain(why + "\n" + log, k), stage=k, detail=why)


def _save_roi(base, video, roi, primary) -> None:
    """roi [x1, y1, x2, y2] in the video's pixels -> <base>/sam3_setup.json, which the detection reads"""
    import cv2
    ok, frame = cv2.VideoCapture(str(video)).read()
    if not ok:
        raise DetectionError(explain("cannot read the video"), "objects")
    H, W = frame.shape[:2]
    try:
        x1, y1, x2, y2 = (int(round(float(v))) for v in roi)
        x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
    except (TypeError, ValueError, OverflowError):
        x1 = y1 = x2 = y2 = 0
    if x2 - x1 < 32 or y2 - y1 < 32:
        raise DetectionError(f"The ROI {roi!r} is not usable: give [x1, y1, x2, y2] in the video's pixels "
                             f"(the video is {W}x{H}), at least 32 pixels wide and high.", "objects")
    if primary != "sam3_follow":
        raise DetectionError(f"An ROI works only with the 'sam3_follow' detector (this setup uses '{primary}').",
                             "objects")
    p = base / "sam3_setup.json"
    old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    area, path = [x1, y1, x2, y2], str(Path(video).resolve())
    same = old.get("video") == path and old.get("roi") == area          # a new area: the words are searched again
    p.write_text(json.dumps({"video": path, "roi": area, "words": old.get("words", {}) if same else {},
                             "searched": same and bool(old.get("searched"))}, indent=1), encoding="utf-8")
    print(f"[detect] objects are searched inside the ROI {area} of the {W}x{H} video", flush=True)


# ── BUTTON "Detect objects from prompt" ──────────────────────────────────────────────────────────────────────
def detect_objects(video, prompt, session=None, sessions_root=None, primary=None, fallback=None, fps=None,
                   every=None, on_progress=None, stop_event=None, stop_file=None, roi=None) -> dict:
    """P1 for a NEW session (or again in `session`) -> {"status": "ok" | "warning" | "failed" | "stopped",
    "session", "objects", "images", "warnings", "message", "seconds"}. Never raises: the message says what to do."""
    try:
        c = _config()
    except DetectionError as e:
        return {"status": "failed", "session": None, "message": str(e), "failed_stage": "config", "seconds": 0.0}
    s = Path(session) if session else new_session(sessions_root, Path(video).stem)
    for d in ("detection", "detector", "logs"):
        (s / d).mkdir(parents=True, exist_ok=True)
    prompt = (prompt or "").strip()
    (s / "sop_prompt.txt").write_text(prompt, encoding="utf-8")
    _update(s, session=s.name, video=str(Path(video).resolve()), prompt=prompt,
            created=session_info(s).get("created") or time.strftime("%Y-%m-%d %H:%M:%S"), detect_status="running",
            detect_started=time.strftime("%Y-%m-%d %H:%M:%S"))
    T = time.time()
    out = {"session": str(s), "status": "failed"}
    try:
        if not Path(video).is_file():
            raise DetectionError(explain("cannot read the video"), "objects")
        if not prompt:
            raise DetectionError(explain("no objects found"), "objects")
        if roi is not None:
            _save_roi(s / "detection", video, roi, primary or c["primary"])
        args = ["dataset", "--video", str(Path(video).resolve()), "--sop-file", str(s / "sop_prompt.txt"),
                "--name", s.name, "--base", str(s / "detection"), "--primary", primary or c["primary"],
                "--fallback", c["fallback"] if fallback is None else (fallback or ""),
                "--fps", str(fps or c["fps"]), "--every", str(every or c["every"])]
        args += ["--identity"] if c["identity"] else []
        code, res, status, tail = _run(args, "detect", P1_STAGES, on_progress, stop_event, stop_file,
                                       s / "logs" / "detect_events.jsonl")
        man = s / "detection" / "pipeline.json"
        res = res or (json.loads(man.read_text(encoding="utf-8")).get("result") if man.exists() else None)
        if code not in (0, 2) or not res:
            raise _failure(status, tail, code)
        warn = res.get("warnings", [])
        ok = bool(res.get("ok"))
        msg = (f"{len(res['classes'])} objects detected and a dataset created ({res['images']['train']} train / "
               f"{res['images']['val']} val / {res['images']['test']} test images)" if ok else
               explain("NOT reliable", "dataset", detail="; ".join(warn)))
        if ok and warn:
            msg += ". Warnings: " + "; ".join(warn)
        out.update(status="ok" if ok and not warn else ("warning" if ok else "failed"), objects=res["classes"],
                   sop_numbered=res.get("sop_numbered"),      # (9 Dec) the SOP as numbered steps (Qwen)
                   images=res["images"], boxes=res.get("boxes"), warnings=warn, message=msg,
                   dataset=str(s / "detection" / "dataset" / "dataset.yaml"))
    except DetectionStopped as e:
        out.update(status="stopped", message=explain("stopped", str(e).split()[-1] if str(e).split() else ""))
    except DetectionError as e:
        out.update(status="failed", message=str(e), failed_stage=e.stage, detail=e.detail)
    except Exception as e:                              # a bug: the message + the details for the developer
        out.update(status="failed", message=explain(f"{type(e).__name__}: {e}"), detail=repr(e))
    out["seconds"] = round(time.time() - T, 1)
    _update(s, detect_status=out["status"], detect_message=out.get("message"), detect_seconds=out["seconds"],
            objects=out.get("objects"), dataset=out.get("dataset"), sop_numbered=out.get("sop_numbered"))
    return out


# ── first stage of "Train": the detection model ──────────────────────────────────────────────────────────────
def check_session(session, video=None, prompt=None) -> dict:
    """may this session's dataset be used for training `video` + `prompt`? -> session.json (raises DetectionError)"""
    s = Path(session)
    J = session_info(s)
    if not J or not (s / "detection" / "dataset" / "dataset.yaml").is_file():
        raise DetectionError(explain("no dataset"), "load")
    if J.get("detect_status") not in ("ok", "warning"):
        raise DetectionError(J.get("detect_message") or explain("no dataset"), "load")
    if video and Path(video).resolve() != Path(J["video"]):
        raise DetectionError(explain("video or SOP changed") + f" (session video: {J['video']})", "load")
    if prompt and " ".join(prompt.split()) not in (" ".join(J.get("prompt", "").split()),
                                                    " ".join((J.get("sop_numbered") or "").split())):
        raise DetectionError(explain("video or SOP changed"), "load")
    return J


def steps_without_object(prompt, objects) -> list:
    """the numbered SOP steps that name none of the objects (every word of an object's name in the step, or the
    object in brackets) -> ["3. ...", ...]"""
    names = [str(o).replace("_", " ").lower().split() for o in objects]
    heads = [n[-1] for n in names if n]
    states = {h for h in heads if heads.count(h) > 1}        # "closed box" / "open box": the state objects of ONE thing
    steps = re.split(r"(?:^|\s)(?=\d+[.)]\s)", " ".join(str(prompt).split()))
    bad = []
    for st in steps:
        if not re.match(r"\d+[.)]\s", st):
            continue
        words = set(re.findall(r"[a-z0-9]+", st.lower().replace("_", " ")))
        if not any(n and set(n) <= words for n in names) and not (states & words):     # 'close the box' names the box
            bad.append(st.strip()[:80])
    return bad


def train_detector(session, base_model=None, epochs=None, imgsz=None, on_progress=None, stop_event=None,
                   stop_file=None) -> dict:
    """P2 on the session's dataset -> {"status": "ok" | "failed" | "stopped", "weights", "test", "message",
    "seconds"}; the .pt is <session>/detector/<session>_detector.pt. A model already trained for this session
    with the same settings is reused (a retrain of the sequence model starts at once)."""
    try:
        c = _config()
    except DetectionError as e:
        return {"status": "failed", "message": str(e), "failed_stage": "config", "seconds": 0.0}
    s = Path(session)
    T = time.time()
    base_model, epochs, imgsz = base_model or c["base_model"], int(epochs or c["epochs"]), int(imgsz or c["imgsz"])
    name = f"{s.name}_detector"
    w = s / "detector" / f"{name}.pt"
    J = session_info(s)
    same = {"base_model": base_model, "epochs": epochs, "imgsz": imgsz}
    if w.is_file() and J.get("detector_settings") == same and J.get("detector_status") == "ok":
        r = {"status": "ok", "weights": str(w), "test": J.get("detector_test", {}), "reused": True,
             "message": f"the session's detection model is reused ({w.name})", "seconds": 0.0}
        if on_progress:
            on_progress({"kind": "stage_done", "phase": "detector", "stage": "P2", "stage_key": "train",
                         "stage_name": P2_STAGES["train"], "status": "cached", "message": r["message"]})
        return r
    out = {"status": "failed"}
    try:
        check_session(s)
        args = ["train", "--name", s.name, "--model-name", name, "--base-model", base_model, "--epochs", str(epochs),
                "--imgsz", str(imgsz), "--base", str(s / "detection"), "--weights-dir", str(s / "detector")]
        _update(s, detector_status="running")
        code, res, status, tail = _run(args, "detector", P2_STAGES, on_progress, stop_event, stop_file,
                                       s / "logs" / "train_events.jsonl")
        if code != 0 or not res or not w.is_file():
            raise _failure(status, tail, code)
        test = res.get("test") or {}
        mn = c["min_test_map50"]
        if test and test.get("mAP50", 1.0) < mn:
            raise DetectionError(explain("detector is weak", "save",
                                         detail=f"test mAP50 {test['mAP50']:.2f} < {mn:.2f}"), "save")
        out.update(status="ok", weights=str(w), test=test, epoch=res.get("epoch"),
                   message=f"detection model trained ({w.name}" + (f", test mAP50 {test['mAP50']:.2f}" if test
                                                                    else "") + ")")
        _update(s, detector_status="ok", detector=str(w), detector_test=test, detector_settings=same)
    except DetectionStopped as e:
        out.update(status="stopped", message=explain("stopped", "train"))
        _update(s, detector_status="stopped")
    except DetectionError as e:
        out.update(status="failed", message=str(e), failed_stage=e.stage, detail=e.detail)
        _update(s, detector_status="failed", detector_message=str(e))
    out["seconds"] = round(time.time() - T, 1)
    return out


# ── time estimates ───────────────────────────────────────────────────────────────────────────────────────────
SEQ_SEC_PER_FRAME = 0.5   # the sequence training (stages 0-8 + D2 / D3) per video frame read (packing: 570 frames
#                           ~ 4.8 min; box 943 frames ~ 8 min) - a rough guide, its own ETA follows once it runs


def estimate(session=None, video=None, base_model=None, epochs=None, imgsz=None, seq_fps=30.0) -> dict:
    """seconds the whole 'Train' will take: {"detector_s", "sequence_s", "total_s"} (detector 0 when reused)"""
    import cv2
    c = _config()
    J = session_info(session) if session else {}
    video = video or J.get("video")
    n_frames = 0
    if video:
        cap = cv2.VideoCapture(str(video))
        vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / max(1.0, vfps / float(seq_fps or vfps)))
        cap.release()
    det_s = 0
    if session:
        epochs, imgsz = int(epochs or c["epochs"]), int(imgsz or c["imgsz"])
        imgsz_est = imgsz if imgsz > 0 else 640                # automatic: 640 unless the objects are tiny
        same = {"base_model": base_model or c["base_model"], "epochs": epochs, "imgsz": imgsz}
        reuse = J.get("detector_status") == "ok" and J.get("detector_settings") == same
        man = Path(session) / "detection" / "pipeline.json"
        if not reuse and man.exists():
            res = json.loads(man.read_text(encoding="utf-8")).get("result") or {}
            n = (res.get("images") or {}).get("train", 0)
            try:                                        # the same model as the detection window (learned times)
                R = json.loads((c["root"] / "outputs/_dataset/_timings.json").read_text(encoding="utf-8"))
            except Exception:
                R = {}
            raw = 20 + epochs * (n * 2 * 0.035 * (imgsz_est / 640) ** 2 + 3)
            det_s = round(raw * R.get("train_epoch", 1.0) * 0.6)   # early stop: ~60 % of the max epochs
    seq_s = round(60 + SEQ_SEC_PER_FRAME * n_frames)
    return {"detector_s": det_s, "sequence_s": seq_s, "total_s": det_s + seq_s, "frames": n_frames}
