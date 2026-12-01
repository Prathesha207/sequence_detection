"""
train_sequence.py - TRAIN A SEQUENCE MODEL  (the desktop app's "Train model", without the window)
====================================================================================================
SOP prompt (numbered steps) + ONE good video (the SOP done correctly, every step in order) + the detector(s)
    ->  trained/<name>/   (model.json, places.json, temporal.pt, action_matcher.pt, ...)
    ->  trained/active_model.txt = <name>, so ../inference/infer.py uses it straight away

    python train_sequence.py --video good.mp4 --prompt "An operator ... 1. ... 2. ... 3. ..."
    python train_sequence.py --video good.mp4 --prompt-file sop.txt --detector "packing_box_auto (detect)"
    python train_sequence.py --video good.mp4 --prompt-file sop.txt --kind LSTR --name my_model

STAGES (the app's order; ONE FUNCTION EACH below, called in order by train(); each logs "[n name] ... done in x s"
and an error names its stage: "stage 5 (step model) failed: ...")
  0. INPUTS       video exists, SOP not empty, settings from config.json                   check_inputs()
  1. DETECTORS    models.json (next to this folder) -> the registry the engine uses        load_detectors()
  2. SPEC         numbered SOP -> steps, each step's object = a detector class (rules)     make_spec()
  3. PLACES       where each step's object lies at the start of the good video             learn_places()  places.json
  4. SAVE         prompt, spec, detectors                                                  save_model()    model.json
  5. STEP MODEL   per-frame features -> pickup / place events (TCN or LSTR)                train_step_model() temporal.pt
  6. REFERENCES   reference actions per step (optional, the model works without)           build_references()
  7. ACTION MODEL each step's start / end on the good video from the detector (completion  train_action_model()
                  landmarks, self-correcting timing), the action matcher trained on them    action_matcher.pt
                  (prefix training + detection dropout), the step lifecycle, + the self-check
  8. FINISH       the self-check read back, this model made the ACTIVE one                  finish()
The whole engine is ONE file next to this one: sop_engine.py (built from the app's sopmon/ - see ../tools).
Settings: config.json (fps 30 = every frame, TCN / LSTR). No VLM: the SOP must be NUMBERED and every step must
name one of the detector's classes (write the class in brackets when the words differ: "4. close the lid (close_box)").
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent                                     # models.json, weights/, trained/, specs/, outputs/
os.environ.setdefault("SOP_MONITOR_HOME", str(DATA))  # the engine's data folder (read when sop_engine is imported)
sys.path.insert(0, str(HERE))
import sop_engine as E                                 # noqa: E402  (the training engine, one file)

CFG = {"fps": 30.0, "kind": "TCN"}
if (HERE / "config.json").is_file():
    CFG.update(json.loads((HERE / "config.json").read_text(encoding="utf-8-sig")))
# (2 Dec) the application's OWN config.json on top ($SOP_SEQUENCE_CONFIG - train.py's train(config=...) / --config):
# only the keys it has replace the package's ("detection" key by key)
_EXT = os.environ.get("SOP_SEQUENCE_CONFIG", "").strip()
if _EXT:
    if not Path(_EXT).is_file():
        raise RuntimeError(f"[config] the config file {_EXT} (SOP_SEQUENCE_CONFIG / config=) does not exist")
    try:
        _ext = json.loads(Path(_EXT).read_text(encoding="utf-8-sig"))
    except Exception as e:
        raise RuntimeError(f"[config] the config file {_EXT} is not valid JSON: {e}")
    _det = dict(CFG.get("detection") or {}, **(_ext.get("detection") or {}))
    CFG.update({k: v for k, v in _ext.items() if k != "detection"}, detection=_det)


# ══════════════════════════════════════════════════════════════════════════════
#  PROGRESS FOR THE APPLICATION
#  train(..., on_progress=fn): fn(event) is called for every progress event, a plain dict:
#  event = {"kind": "stage_started" | "stage_done" | "sop_ready" | "scan" | "iter" | "finished" | "failed" | "stopped",
#           "stage": 0-8, "last_stage": 8,
#           "stage_name": "Finding where each object starts"  <- (1 Dec) for the USER (STAGE_INFO)
#           "stage_key": "places"                              <- short, stable, for code (the old stage_name)
#           "stage_detail": "Runs the detector over the video and finds where ..."   <- one line: what it does
#           + kind sop_ready (1 Dec; right after stage 2's stage_done): "steps" [{"id", "label", "object"}],
#                               "sop_steps" = model.json's spec.steps exactly, "sop" {"task", "ordered", "steps"};
#                               also written to <package>/sop_steps.json
#           "overall_pct": 0-100, "elapsed_s": .., "eta_s": .. | None      <- the WHOLE training (stages 0-8)
#           "stage_pct": 0-100, "stage_elapsed_s": .., "stage_eta_s": .. | None   <- the running stage only
#           "message": "detecting 120/570 frames (~16s left)", "scan_pct": 0-100 | None,
#           + kind iter:        "model" (TCN | LSTR | Action), "iter", "total_iters", "loss", "run" (1, 2 .. : the
#                               action model is trained again by the self-correction - iter restarts at 0)
#           + kind stage_done:  "seconds" (the stage's time); stage 1 also "detectors"; stage 2 also "steps"
#                               [{"id", "label", "object"}] (the same list as the final result), "sop_steps", "sop"
#           + "result" (finished) / "error" (failed, stopped)}
#  eta_s / stage_eta_s are None until 5 % of the training / the stage is done (too early to estimate).
#  (train.py's train() runs this in a child process and passes the same dicts back through a queue;
#   train.py --events_jsonl writes them to a file, one JSON object per line)
#
#  STOP: train(..., stop_event=threading.Event(), stop_file="<path>") - set the event or create the file: the
#  training stops at its next check (every frame of a scan, every LOSS_EVERY iterations, every stage) and
#  raises TrainingStopped (event kind "stopped").
# ══════════════════════════════════════════════════════════════════════════════
_ON_PROGRESS = None
_ITER = re.compile(r"\b(TCN|LSTR|Action) iter\s+(\d+)(?:\s*/\s*(\d+))?\s+loss\s+([\d.]+)", re.I)
LOSS_EVERY = int(CFG.get("loss_every", 20))                # an "iter" event every n iterations (the loss curve)
PRINT_EVERY = 200                                          # ... but a printed log line only every 200, as before
_RUNS = {}                                                 # model -> how many times it started training (run)
STOP = threading.Event()                                   # set -> the training stops at its next check


def log(s: str) -> None:
    m = _ITER.search(s) if isinstance(s, str) else None
    if m:                                                  # the step model's / action matcher's training iterations
        it, total = int(m.group(2)), (int(m.group(3)) if m.group(3) else None)
        model = m.group(1).upper() if m.group(1).lower() != "action" else "Action"
        if it == 0:
            _RUNS[model] = _RUNS.get(model, 0) + 1
        if it % PRINT_EVERY == 0 or total is None or it == total - 1:
            print(s, flush=True)
        emit("iter", s.strip(), model=model, iter=it, total_iters=total, loss=float(m.group(4)),
             run=_RUNS.get(model, 1))
        check_stop()
        return
    print(s, flush=True)


log.loss_every = LOSS_EVERY                                # the engine's training loops read this (default 200)


def check_stop() -> None:
    """the user asked to stop -> E.Cancelled (the engine's own stop signal; train() turns it into TrainingStopped)"""
    if STOP.is_set():
        raise E.Cancelled()


def _watch_stop(stop_event, stop_file, done: threading.Event) -> None:
    """(thread) the host's stop_event / stop_file -> STOP, checked twice a second until the training ends"""
    f = Path(stop_file) if stop_file else None
    while not done.wait(0.5):
        if (stop_event is not None and stop_event.is_set()) or (f is not None and f.exists()):
            STOP.set()
            return


def emit(kind: str, message: str = "", scan_pct=None, **extra) -> None:
    """one progress event (a dict) -> the host's callback"""
    if _ON_PROGRESS is None:
        return
    try:
        _ON_PROGRESS(OVERALL.event(kind, message, scan_pct, **extra))
    except Exception as e:                                 # a host callback must never stop the training
        print(f"  (on_progress callback failed: {type(e).__name__}: {e})", flush=True)


class TrainingError(RuntimeError):
    """the sequence model could not be trained (the message says why)"""


class TrainingStopped(TrainingError):
    """the user stopped the training (stop_event / stop_file)"""


# ══════════════════════════════════════════════════════════════════════════════
#  1. DETECTORS
# ══════════════════════════════════════════════════════════════════════════════

def detectors(names=None) -> list:
    """models.json -> the registry: the named detectors (default: every enabled one), paths made absolute"""
    reg = json.loads((DATA / "models.json").read_text(encoding="utf-8"))
    out = []
    for e in reg:
        if (names and e["name"] not in names) or (not names and not e.get("enabled", True)):
            continue
        e = dict(e, enabled=True)
        p = Path(e["path"])
        e["path"] = str(p if p.is_absolute() else (DATA / p).resolve())
        if not Path(e["path"]).is_file():
            raise TrainingError(f"detector weights not found: {e['path']} ({e['name']})")
        out.append(e)
    if names and len(out) != len(names):
        have = [e["name"] for e in reg]
        raise TrainingError(f"detector(s) not in models.json: {sorted(set(names) - {e['name'] for e in out})}; "
                            f"there: {have}")
    if not out:
        raise TrainingError("no detector enabled in models.json")
    return out


def class_names(registry: list) -> list:
    return sorted({str(x).replace("_", " ").strip() for x in E.models.own_labels(registry) if str(x).strip()})


# ══════════════════════════════════════════════════════════════════════════════
#  2. SPEC
# ══════════════════════════════════════════════════════════════════════════════

def build_spec(prompt: str, registry: list, work: Path) -> dict:
    """numbered SOP -> the spec (rules, no VLM); each step's object = the most specific class its text names"""
    labels = class_names(registry)
    if E.pipeline.rule_spec(prompt, labels) is None:
        raise TrainingError("the SOP must be NUMBERED steps (1. ... 2. ...) and every step must name one of the "
                            f"detector's classes: {', '.join(labels)}  (write it in brackets if the words differ)")
    pl = E.pipeline.Pipeline(None, registry, work / "_spec", spec_dir=DATA / "specs", algorithm_only=True,
                             log=lambda s: None)
    spec = pl.compile_spec(prompt, labels)
    if not spec.get("steps"):
        raise TrainingError("no steps found in the SOP")
    return E.models.specific_parts(spec, sorted({c for e in registry for c in (e.get("classes") or [])}), log=log)


# ══════════════════════════════════════════════════════════════════════════════
#  3 - 8. TRAINING STAGES  (one function each; train() below calls them in order)
# ══════════════════════════════════════════════════════════════════════════════

STAGE_SECONDS = {}                                         # "3 places": seconds - filled by stage(), in result.json
LAST_STAGE = 8
# (1 Dec) each stage: (stage_key - short, stable, for code; stage_name - what the USER reads; stage_detail - what it
# does, one line for the UI)
STAGE_INFO = {
    0: ("inputs", "Checking the video and SOP",
        "Checks that the good video exists and the SOP text is not empty, and reads the training settings."),
    1: ("detectors", "Loading the object detector",
        "Loads the object detector and the list of objects it can see."),
    2: ("spec", "Reading the SOP steps",
        "Splits the numbered SOP into steps and links each step to the object it works on."),
    3: ("places", "Finding where each object starts",
        "Runs the detector over the video and finds where each step's object lies before the work starts."),
    4: ("save", "Saving the SOP model",
        "Writes model.json: the SOP, its steps, the detector and the objects' start places."),
    5: ("step model", "Learning pick-up and place moments",
        "Trains the step model (TCN) on the video: when each object is picked up and when it is placed."),
    6: ("references", "Recording how each step looks",
        "Records reference views of each step's action (optional - the model works without them)."),
    7: ("action model", "Learning each step's action and checking it",
        "Finds each step's start and end in the good video, trains the action model on them, then checks the "
        "good video with the new model (self-check)."),
    8: ("finish", "Finishing up",
        "Reads back the self-check result and makes this model the active one."),
}
# each stage's share of a whole training (measured: packing 4 steps / 570 frames - places 56 s, step model 103 s,
# references 58 s, action model 67 s; the rest under 1 s) -> the overall % and the time left
STAGE_WEIGHT = {0: 0.1, 1: 0.2, 2: 0.5, 3: 20.0, 4: 0.1, 5: 36.0, 6: 20.0, 7: 23.0, 8: 0.1}


class Overall:
    """where the WHOLE training is: the stage running (n of 8), the overall %, elapsed and the time left"""

    def __init__(self):
        self.t0, self.n, self.title, self.frac = None, None, "", 0.0
        self.st0 = None                                    # when the running stage started
        self.total = sum(STAGE_WEIGHT.values())

    def start(self, n, title):
        self.t0 = self.t0 or time.time()
        self.st0 = time.time()
        self.n, self.title, self.frac = n, title, 0.0

    def pct(self, frac=None) -> float:
        if self.n is None:
            return 0.0
        if frac is not None:
            self.frac = max(self.frac, min(1.0, float(frac)))  # never goes backwards within a stage
        done = sum(w for k, w in STAGE_WEIGHT.items() if k < self.n)
        return min(1.0, (done + STAGE_WEIGHT.get(self.n, 0.0) * self.frac) / self.total)

    def _numbers(self, frac=None):
        p = self.pct(frac)
        el = time.time() - (self.t0 or time.time())
        return p, el, (el / p * (1 - p) if p >= 0.05 else None)

    def tag(self, frac=None) -> str:
        """'[5/8 step model] overall 41% · 2m10s · ~3m05s left'"""
        p, el, eta = self._numbers(frac)
        left = f" · ~{_mmss(eta)} left" if eta is not None else ""
        return f"[{self.n}/{LAST_STAGE} {self.title}] overall {p * 100:.0f}% · {_mmss(el)}{left}"

    def event(self, kind, message="", scan_pct=None, **extra) -> dict:
        """the same numbers as a dict for the host (see emit())"""
        p, el, eta = self._numbers()
        sel = time.time() - (self.st0 or time.time())      # the running stage: elapsed, share done, time left
        seta = sel / self.frac * (1 - self.frac) if self.frac >= 0.05 else None
        key, _, detail = STAGE_INFO.get(self.n, (self.title, self.title, ""))
        return {"kind": kind, "stage": self.n, "stage_name": self.title, "stage_key": key, "stage_detail": detail,
                "last_stage": LAST_STAGE,
                "overall_pct": round(p * 100, 1), "elapsed_s": round(el, 1),
                "eta_s": None if eta is None else round(eta, 1),
                "stage_pct": round(self.frac * 100, 1), "stage_elapsed_s": round(sel, 1),
                "stage_eta_s": None if seta is None else round(seta, 1), "message": message,
                "scan_pct": None if scan_pct is None else round(100 * float(scan_pct), 1), **extra}


def _mmss(s: float) -> str:
    s = int(round(s))
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


OVERALL = Overall()


def stage(n: int, key: str, done=None):
    """runs one stage: logs its start and time (with the overall %); any error is re-raised as TrainingError naming
    the stage. done(result) -> a dict of extra fields for the stage_done event (stage 2: the steps).
    key: the stage's short name (STAGE_SECONDS, stage_key); the user-facing name comes from STAGE_INFO"""
    title = STAGE_INFO.get(n, (key, key, ""))[1]

    def wrap(fn):
        def run(*args, **kw):
            check_stop()
            t = time.time()
            OVERALL.start(n, title)
            log(f"{OVERALL.tag()}  - started")
            emit("stage_started", f"stage {n} {title} started")
            try:
                out = fn(*args, **kw)
                check_stop()
            except E.Cancelled:
                raise
            except TrainingError as e:
                msg = str(e)
                raise (e if msg.startswith("stage ") else TrainingError(f"stage {n} ({title}): {msg}")) from None
            except Exception as e:
                raise TrainingError(f"stage {n} ({title}) failed: {type(e).__name__}: {e}") from e
            STAGE_SECONDS[f"{n} {key}"] = round(time.time() - t, 1)
            log(f"{OVERALL.tag(1.0)}  - done in {STAGE_SECONDS[f'{n} {key}']:.1f} s")
            extra = {}
            if done is not None:
                try:
                    extra = done(out) or {}
                except Exception as e:                     # extra event data must never fail the stage
                    print(f"  (stage_done data failed: {type(e).__name__}: {e})", flush=True)
            emit("stage_done", f"stage {n} {title} done", seconds=STAGE_SECONDS[f"{n} {key}"], **extra)
            if n == 2 and extra.get("sop_steps") is not None:
                # (1 Dec) the SOP steps are known now (model.json gets exactly these in stage 4): one event for the
                # host + <package>/sop_steps.json, so the UI can show the steps while the rest still trains
                try:
                    (DATA / "sop_steps.json").write_text(json.dumps({"steps": extra["steps"], "sop": extra["sop"]},
                                                                    indent=1, default=str), encoding="utf-8")
                except OSError as e:
                    print(f"  (sop_steps.json not written: {e})", flush=True)
                emit("sop_ready", f"SOP read: {len(extra['steps'])} steps", steps=extra["steps"],
                     sop_steps=extra["sop_steps"], sop=extra["sop"])
            return out
        run.__name__ = fn.__name__
        return run
    return wrap


@stage(0, "inputs")
def check_inputs(video: str, prompt: str, kind, fps, name) -> dict:
    # Stage 0: the good video exists, the SOP is text, the settings are filled from config.json
    if not Path(video).is_file():
        raise TrainingError(f"good video not found: {video}")
    if not str(prompt).strip():
        raise TrainingError("the SOP prompt is empty")
    name = name or E.trained.default_name(video)
    return {"video": str(video), "prompt": " ".join(str(prompt).split()), "kind": (kind or CFG["kind"]).lower(),
            "fps": float(fps or CFG["fps"]), "name": name, "folder": E.trained.model_dir(name),
            "work": DATA / "outputs" / "_training" / name}


def spec_steps(spec: dict) -> list:
    """the steps as the application shows them (stage 2's stage_done event and the final result use the same)"""
    return [{"id": s.get("id"), "label": s.get("action_query"), "object": s.get("part")}
            for s in (spec or {}).get("steps", [])]


@stage(1, "detectors", done=lambda reg: {"detectors": [{"name": e["name"], "classes": e.get("classes") or []}
                                                       for e in reg]})
def load_detectors(det_names) -> list:
    # Stage 1: the detector(s) from models.json - their weights must exist; their classes are the step objects
    registry = detectors(det_names)
    for e in registry:
        log(f"    {e['name']}: {', '.join(e.get('classes') or [])}")
    return registry


def sop_payload(spec: dict) -> dict:
    """(1 Dec) the SOP as model.json's "spec" holds it: "sop_steps" = spec.steps exactly (id, text, action_query,
    part, count, ...), "sop" = {"task", "ordered", "steps"}"""
    steps = [dict(s) for s in (spec or {}).get("steps", [])]
    return {"steps": spec_steps(spec), "sop_steps": steps,
            "sop": {"task": (spec or {}).get("task"), "ordered": (spec or {}).get("ordered"), "steps": steps}}


@stage(2, "spec", done=sop_payload)
def make_spec(job: dict, registry: list) -> dict:
    # Stage 2: numbered SOP -> steps; each step's object = the most specific detector class its words name
    spec = build_spec(job["prompt"], registry, job["work"])
    for s in spec["steps"]:
        log(f"    {s['id']}. {s.get('action_query')}   [object: {s.get('part')}]")
    return spec


class Progress:
    """the engine's progress callback -> '[progress] detecting 120/720 frames (~18s left) (17%)' lines on stdout
    (a UI can parse them). Throttled: a line when the task changes, every 5 %, or at least every 2 s."""

    def __init__(self, every_frac=0.05, every_s=2.0):
        self.every_frac, self.every_s = every_frac, every_s
        self.task, self.frac, self.t = None, -1.0, 0.0
        self.stage_n, self.tasks_done = None, 0               # scans finished inside the current stage

    def stage_frac(self, frac):
        """the stage's share done, from its scans: each finished scan counts, the running one by its %; it never
        reaches 1 before the stage ends (1 - 1/(1 + done + frac): 0.33 at half the 1st scan, 0.5 after it ...)"""
        return 1.0 - 1.0 / (1.0 + self.tasks_done + max(0.0, min(1.0, frac or 0.0)))

    def __call__(self, stage, frac=None):
        check_stop()                                         # (27 Nov) a stop is seen within one frame of a scan
        task ="".join(ch for ch in str(stage) if not ch.isdigit()).split("(~")[0].strip()   # without counts / ETA
        now = time.time()
        if OVERALL.n != self.stage_n:                        # a new training stage: its scans counted from 0
            self.stage_n, self.tasks_done, self.task, self.frac = OVERALL.n, 0, None, -1.0
        new = task != self.task
        if new and self.task is not None:                    # the previous scan of this stage is finished
            self.tasks_done += 1
        if new:
            self.task = task
        tag = OVERALL.tag(self.stage_frac(frac))             # (updates the overall % on every frame)
        emit("scan", str(stage), scan_pct=frac)              # (27 Nov) EVERY frame to the application
        # the printed log stays readable: a line when the scan changes, every 5 %, or at least every 2 s
        if not new and frac is not None and frac < 1.0 and frac - self.frac < self.every_frac \
                and now - self.t < self.every_s:
            return
        if not new and frac is None and now - self.t < self.every_s:
            return
        self.t = now
        self.frac = frac if frac is not None else self.frac
        log(f"{tag}  {stage}" + (f" ({frac * 100:.0f}%)" if frac is not None else ""))


def make_pipeline(job: dict, registry: list):
    # (helper) the engine's video pipeline: reads the good video, runs the detector, holds the places file;
    # its progress (detecting k/n frames, ~ETA) is printed as '[progress] ...' lines
    job["folder"].mkdir(parents=True, exist_ok=True)
    return E.pipeline.Pipeline(None, registry, job["work"], fps=job["fps"], spec_dir=DATA / "specs",
                               algorithm_only=True, log=log, progress=Progress(),
                               stop=STOP, places_file=str(job["folder"] / "places.json"))


@stage(3, "places")
def learn_places(pl, job: dict, spec: dict) -> None:
    # Stage 3: where each step's object lies at the start of the good video (its source place)
    if not pl.learn_positions(job["video"], job["prompt"], spec=spec):
        raise TrainingError("nothing learned: no step's object was found in the first seconds of the video")


@stage(4, "save")
def save_model(job: dict, spec: dict, registry: list) -> dict:
    # Stage 4: model.json = prompt + spec + detectors + places (the model folder is usable from here on)
    model = E.trained.save(job["name"], job["prompt"], spec, job["video"], registry, str(job["folder"] / "places.json"))
    log(f"    {job['folder']}")
    return model


@stage(5, "step model")
def train_step_model(pl, job: dict, spec: dict) -> dict:
    # Stage 5: per-frame features -> pickup / place events, the TCN (or LSTR) -> temporal.pt
    info = E.temporal.train_model(pl, [job["video"]], job["prompt"], spec, job["folder"], log=log, kind=job["kind"])
    return E.trained.update(job["name"], temporal=info, train_videos=[Path(job["video"]).name], fps=job["fps"])


@stage(6, "references")
def build_references(pl, job: dict, model: dict, registry: list) -> None:
    # Stage 6: reference actions per step (OPTIONAL - a failure here is logged, the model works without them)
    try:
        for ln in E.completion.train(model, job["video"], registry, log=log, check=pl._check, progress=pl.progress):
            log(ln)
    except E.Cancelled:
        raise
    except Exception as e:
        log(f"    not built ({type(e).__name__}: {e}) - the model works without them")


@stage(7, "action model")
def train_action_model(pl, job: dict, model: dict, registry: list) -> None:
    # Stage 7: each step's start / end on the good video -> the action matcher + step lifecycle + self-check
    for ln in E.label_gui.auto_train(dict(model, name=job["name"]), job["video"], registry, log=log,
                                     check=pl._check, kind=job["kind"], progress=pl.progress):
        log(ln)


@stage(8, "finish")
def finish(job: dict) -> dict:
    # Stage 8: read back the self-check, make this the ACTIVE model (inference uses it next)
    T = E.trained
    m = dict(T.load(job["name"]), name=job["name"])
    check = m.get("action_self_check") if T.action_model(m) is not None else m.get("self_check")
    (DATA / "trained").mkdir(parents=True, exist_ok=True)
    (DATA / "trained" / "active_model.txt").write_text(job["name"], encoding="utf-8")
    log("\n" + "\n".join(T.sequence_lines(m)))
    return {"name": job["name"], "folder": str(job["folder"]), "self_check": check,
            "action_self_check_steps": m.get("action_self_check_steps") or {},     # per step: status, start, end
            "steps": spec_steps(m.get("spec")), "sop_steps": sop_payload(m.get("spec"))["sop_steps"]}


def train(video: str, prompt: str, det_names=None, kind: str = None, name: str = None, fps: float = None,
          on_progress=None, stop_event=None, stop_file=None) -> dict:
    """the whole training, stage by stage -> {"name", "folder", "self_check", ...}; the model becomes the ACTIVE one.
    on_progress: fn(event) called for every progress event (see PROGRESS FOR THE APPLICATION above)
    stop_event / stop_file: set the event / create the file to stop -> TrainingStopped"""
    global _ON_PROGRESS, OVERALL
    _ON_PROGRESS, OVERALL = on_progress, Overall()                  # a fresh count for every training
    STAGE_SECONDS.clear()
    _RUNS.clear()
    STOP.clear()
    done = threading.Event()
    if stop_event is not None or stop_file:
        threading.Thread(target=_watch_stop, args=(stop_event, stop_file, done), daemon=True).start()
    try:
        try:
            res = _train(video, prompt, det_names, kind, name, fps)
        except E.Cancelled:
            raise TrainingStopped("training stopped by the user") from None
        except TrainingError as e:
            if STOP.is_set() and not isinstance(e, TrainingStopped):  # a stop the engine re-wrapped on its way out
                raise TrainingStopped(f"training stopped by the user (in {OVERALL.n} {OVERALL.title})") from None
            raise
    except TrainingStopped as e:
        emit("stopped", str(e), error=str(e))
        raise
    except TrainingError as e:
        emit("failed", str(e), error=str(e))
        raise
    finally:
        done.set()
    emit("finished", f"trained {res['name']} - self-check {res['self_check']}",
         result={k: res.get(k) for k in ("name", "folder", "self_check", "elapsed_seconds", "stage_seconds")})
    return res


def _train(video, prompt, det_names, kind, name, fps) -> dict:
    t0 = time.time()
    job = check_inputs(video, prompt, kind, fps, name)                       # 0 inputs
    log(f"[train] {job['name']}  <-  {Path(video).name}   ({job['kind'].upper()}, {job['fps']:g} fps)")
    registry = load_detectors(det_names)                                     # 1 detectors
    spec = make_spec(job, registry)                                          # 2 SOP -> steps
    pl = make_pipeline(job, registry)
    try:
        learn_places(pl, job, spec)                                          # 3 source places
        model = save_model(job, spec, registry)                              # 4 model.json
        model = train_step_model(pl, job, spec)                              # 5 TCN / LSTR
        build_references(pl, job, model, registry)                           # 6 references (optional)
        train_action_model(pl, job, model, registry)                         # 7 action model + self-check
    except E.Cancelled:
        raise TrainingStopped(f"training stopped by the user (in stage {OVERALL.n} {OVERALL.title})") from None
    res = finish(job)                                                       # 8 active model
    res["elapsed_seconds"] = round(time.time() - t0, 1)
    res["stage_seconds"] = dict(STAGE_SECONDS)
    log(f"\n[train] {job['name']} trained in {res['elapsed_seconds']:.0f} s  ·  self-check {res['self_check']}  ·  "
        f"now the ACTIVE model (../inference/infer.py uses it)")
    return res


def main(argv=None, on_progress=None):
    """command line (argv = None: sys.argv) - on_progress: fn(event) for every progress event"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="the GOOD video (every step, in order)")
    ap.add_argument("--prompt", help="the SOP: numbered steps")
    ap.add_argument("--prompt-file", help="a text file with the SOP")
    ap.add_argument("--detector", action="append", help="detector name in models.json (repeatable; default: enabled)")
    ap.add_argument("--kind", choices=["TCN", "LSTR", "tcn", "lstr"], help="step model (default config.json)")
    ap.add_argument("--fps", type=float, help="frames per second for training (default config.json: 30 = every frame)")
    ap.add_argument("--name", help="model name (default: <video>_<date>_<time>)")
    ap.add_argument("--stop_file", help="create this file to stop the training")
    a = ap.parse_args(argv)
    prompt = a.prompt or (Path(a.prompt_file).read_text(encoding="utf-8") if a.prompt_file else "")
    if not prompt.strip():
        sys.exit("give --prompt or --prompt-file")
    try:
        train(a.video, prompt, a.detector, a.kind, a.name, a.fps, on_progress=on_progress, stop_file=a.stop_file)
    except TrainingStopped as e:
        log(f"[train] STOPPED: {e}")
        sys.exit(130)
    except TrainingError as e:
        log(f"[train] FAILED: {e}")
        sys.exit(2)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
