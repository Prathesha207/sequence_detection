"""
infer.py - SEQUENCE INFERENCE with a model package made by train.py (platform entry point)
==========================================================================================
Whatever train.py trained is what this runs: the package holds the sequence model AND the detector(s) it was
trained with, so training and inference can never use different files.

    python infer.py --model_dir <train.py's --output_dir> --input test.mp4 [more.mp4 ...] [--output_dir results/]
    python infer.py --model_dir <package> --input 0                      (camera 0, live window)
    python infer.py --model_dir <package> --list                         (the models in the package)

  --model_dir    the package (models.json, weights/, trained/)
  --input        video file(s), a camera index or a stream URL
  --output_dir   where results go (default <model_dir>/inference_results); result.json = verdict per input +
                 "frames": every analysed frame (t, status, steps done, sequence, detections, step events)
  --no_frames    leave "frames" out of result.json
  --model        a model name inside the package (default: its trained/active_model.txt)
  --no_preview / --save_video / --real_time / --no_excel / --fps / --require_gpu   as inference/infer.py
EXIT CODE  0 every input NORMAL · 3 at least one ANOMALY / UNCERTAIN · 2 bad package or input · 1 unexpected error

From Python - ONE CALL does everything (load once + kept warm, read, every frame, verdict; never raises):
    res = infer.run("<model_dir>", "test.mp4")                 # or "0" / "rtsp://..." / YOUR frames (generator)
    res["results"][0]["verdict"], ["sequence"], ["steps"], ["status_bar"], ["events"], ["frames"]
    for d in infer.run("<model_dir>", my_frames(), stream=True):      # frame by frame, live
        d["type"] == "frame": d["status_bar"], d["sequence"], d["detections"], d["events"]
        d["type"] == "result" / "done": the verdict per input / the whole summary
  (see run()'s docstring for every key; infer.release() frees the GPU)

From Python - a host application with its OWN frames (frame by frame, plain dicts):
    import infer
    s = infer.open_session("<model_dir>")           # loads once (keep it for the life of the service)
    s.start("cycle_1")                              # a new inspection
    d = s.process_frame(frame_bgr, t)               # EVERY frame -> dict: "status", "steps_done", "sequence",
                                                    #   "detections", "events", "state", "doing", ... (as run()'s on_frame)
    res = s.stop()                                  # the end (the host's stop button) -> the result dict, as run()'s
    s.close()                                       #   results[i]: "verdict", "sequence", "steps", "anomalies", "frames"
  (infer.load_monitor() gives the underlying SOPMonitor: the same calls with dataclasses instead of dicts)

From Python - a video file / camera / stream that the engine reads itself:
    stop = threading.Event()
    res = infer.run("<model_dir>", ["test.mp4"], on_frame=..., on_step=..., stop_event=stop)   # stop.set() ends it

From Python - run() with your OWN frames (a list or a generator of BGR numpy frames, or (frame, t) pairs):
    res = infer.run("<model_dir>", my_frame_generator(), name="cycle_1", on_frame=..., on_step=...)
    # same callbacks, same result dict; fps=<video fps> if the frames come from a file, omit for a live camera
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import traceback
from dataclasses import asdict
from pathlib import Path

PKG = Path(__file__).resolve().parent
_ENGINES = {}                          # (27 Nov) package folder -> its own copy of inference/infer.py
import threading as _threading         # noqa: E402
_LOCK = _threading.Lock()


def engine(model_dir):
    """inference/infer.py loaded with this package as its data folder - ONE MODULE COPY PER PACKAGE, kept: a host
    can switch between packages in one process (user-trained ones, the wheel's shipped one). The engine fixes its
    data folder at import, so each copy keeps reading its own package. GPU memory is held by the SOPMonitors made
    from it: close() the ones no longer used (or call unload(model_dir))."""
    md = Path(model_dir).resolve()
    if not (md / "models.json").is_file() or not (md / "trained").is_dir():
        raise FileNotFoundError(f"{md} is not a model package from train.py (models.json / trained/ missing)")
    with _LOCK:
        if md in _ENGINES:
            return _ENGINES[md]
        name = f"sop_infer_{len(_ENGINES)}"
        old = os.environ.get("SOP_MONITOR_HOME")
        os.environ["SOP_MONITOR_HOME"] = str(md)          # read while the copy is imported, then put back
        try:
            spec = importlib.util.spec_from_file_location(name, PKG / "inference" / "infer.py")
            m = importlib.util.module_from_spec(spec)
            sys.modules[name] = m
            spec.loader.exec_module(m)
        finally:
            if old is None:
                os.environ.pop("SOP_MONITOR_HOME", None)
            else:
                os.environ["SOP_MONITOR_HOME"] = old
        _ENGINES[md] = m
        return m


def unload(model_dir) -> bool:
    """forget a package's module copy (its SOPMonitors should be closed first) -> True if it was loaded"""
    md = Path(model_dir).resolve()
    with _LOCK:
        m = _ENGINES.pop(md, None)
    if m is not None:
        sys.modules.pop(m.__name__, None)
    return m is not None


def load_monitor(model_dir, model=None):
    """the integration API: a loaded SOPMonitor for the package's model"""
    M = engine(model_dir)
    return M.SOPMonitor(model) if model else M.SOPMonitor()


class FrameSession:
    """(1 Dec) frame-by-frame inference for a host that grabs its own frames, with PLAIN DICTS in and out - the
    same dicts as run(): process_frame() -> run()'s on_frame dict, stop() -> one of run()'s "results".
    One session per model, used from one thread; start() / stop() around each inspection."""

    def __init__(self, model_dir, model=None, keep_frames=True):
        """model_dir: a package from train.py. model: a model name in it (None = the active one).
        keep_frames: stop()'s result also holds "frames" (every frame dict without the image), as result.json"""
        self.monitor = load_monitor(model_dir, model)
        self._M = engine(model_dir)
        self.keep_frames = keep_frames
        self._frames, self._name, self._active = [], "inspection", False

    @property
    def model_name(self) -> str:
        return self.monitor.model_name

    @property
    def steps(self) -> list:
        """the trained sequence: [{"step", "label"}]"""
        return self.monitor.steps

    @property
    def active(self) -> bool:
        """an inspection is running (start() called, stop() not yet)"""
        return self._active

    def start(self, name="inspection") -> None:
        """begin a new inspection (an unfinished one is dropped)"""
        self.monitor.start(name=str(name))
        self._frames, self._name, self._active = [], str(name), True

    def process_frame(self, frame_bgr, t=None, with_image=False) -> dict:
        """one BGR frame (as OpenCV gives it) -> its dict. t: seconds since start() - a FILE: frame_no / video_fps;
        a CAMERA: None (the wall clock). with_image: add "image_rgb", the analysed frame (numpy) as run() does.
        Keys: "frame", "t", "fps", "frame_ms", "stage_ms", "frame_size", "detections": [{"name", "conf", "box",
        "model"}], "events": [step event dicts changed on THIS frame], "status", "status_color", "model",
        "steps_done", "steps_total", "sequence": [...], + "state", "doing", "taken", "taken_back", "pending",
        "warnings", "video" (the inspection name)"""
        if not self._active:
            raise RuntimeError("call start() before process_frame()")
        st = self.monitor.process_frame(frame_bgr, t)
        d = st.as_dict()
        d.update(state=st.state, doing=list(st.doing), taken=list(st.taken), taken_back=list(st.taken_back),
                 pending={int(k): round(float(v), 2) for k, v in st.pending.items()},
                 warnings={int(k): str(v) for k, v in st.warnings.items()}, video=self._name)
        d["status_bar"] = {"status": d.get("status"), "color": d.get("status_color"), "model": d.get("model"),
                           "steps_done": d.get("steps_done"), "steps_total": d.get("steps_total"),
                           "order_done": d.get("order_done", []),
                           "text": f"{d.get('status')}   {d.get('steps_done')}/{d.get('steps_total')} steps   "
                                   f"t {d.get('t', 0.0):.1f}s   {d.get('fps', 0.0):.1f} fps"}
        if self.keep_frames:
            self._frames.append(dict(d))
        if with_image:
            last = getattr(self.monitor, "_last", None)
            d["image_rgb"] = last.rgb if last is not None else None
        return d

    def stop(self) -> dict:
        """end the inspection -> its result dict ("verdict", "sequence", "steps", "anomalies", ... + "frames" if
        keep_frames). The report / CSVs / result.json are saved in the engine's outputs folder ("out_dir")."""
        if not self._active:
            raise RuntimeError("no inspection is running - call start() first")
        self._active = False
        frames, self._frames = self._frames, []
        row = self._M.result_dict(self.monitor.stop())         # RuntimeError if no frame came since start()
        if self.keep_frames:
            row["frames"] = frames
        return row

    def draw(self, frame_bgr):
        """a copy of the frame with the HUD (status bar, steps so far) for the host's display"""
        return self.monitor.draw(frame_bgr)

    def close(self) -> None:
        """free the GPU (the session cannot be used after this)"""
        self._active = False
        self.monitor.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_session(model_dir, model=None, keep_frames=True) -> FrameSession:
    """the frame-by-frame API (plain dicts): see FrameSession"""
    return FrameSession(model_dir, model, keep_frames)


_WARM = {}                             # (1 Dec) (package, model) -> FrameSession kept loaded between run() calls
_VERDICT_COL = {"NORMAL": "#5fd38d", "ANOMALY": "#ff6b6b", "UNCERTAIN": "#f2c14e"}


def _frames_input(inputs):
    """(1 Dec) inputs given as FRAMES (numpy BGR images, or (frame, t) pairs; a list or any iterator / generator)
    -> (True, an iterator over them); video paths / camera index / URL -> (False, a list of them)"""
    import itertools
    if isinstance(inputs, (str, Path, int)) and not isinstance(inputs, bool):
        return False, [str(inputs)]
    if hasattr(inputs, "ndim"):                              # one numpy array: a single frame or a stack (N, H, W, 3)
        return True, iter([inputs] if inputs.ndim == 3 else list(inputs))
    it = iter(inputs)
    try:
        first = next(it)
    except StopIteration:
        return False, []
    rest = itertools.chain([first], it)
    if isinstance(first, (str, Path)) or (isinstance(first, int) and not isinstance(first, bool)):
        return False, list(rest)
    return True, rest


def _sources(inputs, name, fps):
    """-> (inspection name, iterator of (frame_bgr, t), error) per input. Video files: t = frame_no / video fps;
    camera / stream: t = None (the wall clock); the host's frames: the pair's t, else frame_no / fps, else None"""
    import cv2
    is_frames, inputs = _frames_input(inputs)
    if is_frames:
        def own(items=inputs):
            n = 0
            for item in items:
                fr, t = item if isinstance(item, tuple) else (item, n / float(fps) if fps else None)
                n += 1
                yield fr, t
        yield name or "inspection", own(), None
        return
    for v in inputs:
        src = str(v).strip().strip('"')
        live = src.isdigit() or "://" in src
        nm = name if name and len(inputs) == 1 else (f"camera_{src}" if src.isdigit() else
                                                     src.rsplit("/", 1)[-1] if live else Path(src).stem)
        bad = missing_inputs([src])
        if bad:
            yield nm, None, bad[0]
            continue
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        if not cap.isOpened():
            yield nm, None, f"{src}: cannot be opened (not a video / camera / stream OpenCV can read)"
            continue
        vf = None if live else float(fps or cap.get(cv2.CAP_PROP_FPS) or 30.0)

        def read(cap=cap, vf=vf):
            n = 0
            try:
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        return
                    yield fr, (n / vf if vf else None)
                    n += 1
            finally:
                cap.release()
        yield nm, read(), None


def _session(model_dir, model, keep_loaded) -> FrameSession:
    """the package's FrameSession: the warm one from an earlier run() call, else a newly loaded one"""
    key = (str(Path(model_dir).resolve()), model or "")
    with _LOCK:
        s = _WARM.get(key)
    if s is not None:
        return s
    s = FrameSession(model_dir, model, keep_frames=True)
    s.run_lock = _threading.Lock()
    if keep_loaded:
        with _LOCK:
            s = _WARM.setdefault(key, s)
    return s


def release(model_dir=None, model=None) -> int:
    """free the GPU of the models run() keeps loaded (all, one package, or one model of it) -> how many freed"""
    md = None if model_dir is None else str(Path(model_dir).resolve())
    with _LOCK:
        keys = [k for k in _WARM if (md is None or k[0] == md) and (model is None or k[1] == (model or ""))]
        ss = [_WARM.pop(k) for k in keys]
    for s in ss:
        s.close()
    return len(ss)


def _safe_call(fn, arg):
    """a host callback that raises must not stop the inference"""
    if fn is None:
        return
    try:
        fn(arg)
    except Exception:
        traceback.print_exc()


def _final_bar(row, last) -> dict:
    """the status bar at the END of an inspection: the verdict, its colour, the sequence"""
    v = row.get("verdict")
    steps = row.get("steps") or []
    ok = sum(1 for x in steps if x.get("status") == "OK")
    return {"status": v, "color": _VERDICT_COL.get(v, "#ebebf0"), "model": row.get("model"),
            "steps_done": ok, "steps_total": len(steps), "order_done": list(row.get("sequence") or []),
            "text": f"VERDICT: {v}   sequence {row.get('sequence')}   {ok}/{len(steps)} steps OK",
            "sequence": (last or {}).get("sequence", [])}


def _run_iter(model_dir, inputs, output_dir, model, show, save_video, on_frame, on_step, stop_event, name, fps,
              keep_loaded, with_image, draw, keep_frames):
    """run()'s work, one item per frame: {"type": "frame", ...}, per input {"type": "result", ...}, last
    {"type": "done", the whole summary}"""
    md = str(Path(model_dir).resolve())
    out = Path(output_dir or Path(model_dir) / "inference_results").resolve()
    summary = {"model_dir": md, "model": None, "steps": [], "results": [], "status": "ok", "error": None}

    def done(code):
        summary["exit_code"] = code
        if code == 2 and summary["status"] == "ok":
            summary["status"] = "failed"
        try:
            out.mkdir(parents=True, exist_ok=True)
            (out / "result.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
            summary["result_json"] = str(out / "result.json")
        except OSError as e:
            summary["error"] = summary["error"] or f"result.json not written: {e}"
        return dict(summary, type="done")

    try:
        s = _session(model_dir, model, keep_loaded)
    except Exception as e:
        summary.update(status="failed", error=f"model package not loaded: {e}")
        yield done(2)
        return
    summary.update(model=s.model_name, steps=s.steps)
    import cv2
    with s.run_lock:
        try:
            for nm, frames, err in _sources(inputs, name, fps):
                if err is None and stop_event is not None and stop_event.is_set():
                    frames.close()
                    err = "skipped: stopped before this input"
                if err is not None:
                    row = {"video": nm, "model": s.model_name, "verdict": None, "status": "failed", "error": err}
                    summary["results"].append(row)
                    yield dict(row, type="result")
                    continue
                s.start(nm)
                n, events, last, writer, error = 0, [], None, None, None
                win = f"SOP inference | {nm} | {s.model_name}  (Q = stop)"
                try:
                    for fr, t in frames:
                        if stop_event is not None and stop_event.is_set():
                            break
                        d = s.process_frame(fr, t, with_image=with_image)
                        n += 1
                        evs = [dict(e, video=nm) for e in d.get("events") or []]
                        events += evs
                        if draw or show or save_video:
                            vis = s.draw(fr)
                            if draw:
                                d["annotated_bgr"] = vis
                            if save_video:
                                if writer is None:
                                    out.mkdir(parents=True, exist_ok=True)
                                    writer = cv2.VideoWriter(str(out / f"{nm}_annotated.mp4"),
                                                             cv2.VideoWriter_fourcc(*"mp4v"), float(fps or 30.0),
                                                             (vis.shape[1], vis.shape[0]))
                                writer.write(vis)
                            if show:
                                cv2.imshow(win, vis)
                                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                                    break
                        for e in evs:
                            _safe_call(on_step, e)
                        _safe_call(on_frame, d)
                        last = d
                        yield dict(d, type="frame")
                except Exception as e:
                    traceback.print_exc()
                    error = f"{type(e).__name__}: {e}"
                finally:
                    frames.close()
                    if writer is not None:
                        writer.release()
                    if show:
                        try:
                            cv2.destroyWindow(win)
                        except cv2.error:
                            pass
                if n == 0:
                    s._active = False
                    row = {"video": nm, "model": s.model_name, "verdict": None, "status": "failed",
                           "error": error or "no frame could be read"}
                else:
                    try:
                        row = s.stop()
                        row.update(status="ok" if error is None else "error", error=error)
                    except Exception as e:
                        s._active = False
                        row = {"video": nm, "model": s.model_name, "verdict": None, "status": "failed",
                               "error": error or f"{type(e).__name__}: {e}"}
                    if row.get("verdict"):
                        row["status_bar"] = _final_bar(row, last)
                    row["events"] = events
                    if save_video and writer is not None:
                        row["annotated_video"] = str(out / f"{nm}_annotated.mp4")
                if not keep_frames:
                    row.pop("frames", None)
                summary["results"].append(row)
                yield dict(row, type="result")
        finally:
            if not keep_loaded:
                s.close()
    rows = summary["results"]
    if not rows:
        summary["error"] = "no input given"
        yield done(2)
    elif any(r.get("verdict") is None for r in rows):
        summary["status"] = "failed" if all(r.get("verdict") is None for r in rows) else "partly failed"
        summary["error"] = "; ".join(f"{r['video']}: {r['error']}" for r in rows if r.get("verdict") is None)
        yield done(2)
    else:
        yield done(0 if all(r["verdict"] == "NORMAL" for r in rows) else 3)


def run(model_dir, inputs, output_dir=None, model=None, show=False, on_frame=None, on_step=None, stop_event=None,
        name=None, fps=None, stream=False, save_video=False, draw=False, with_image=None, keep_frames=True,
        keep_loaded=True):
    """(1 Dec) THE ONE INFERENCE CALL - everything inference needs is done in here: it loads the package's model
    (kept loaded on the GPU for the next call), reads the input, runs every frame, and returns every result.
    It does not raise: a bad package / input comes back as "status": "failed" + "error".

      model_dir    a package from train.py (models.json, weights/, trained/)
      inputs       a video file / list of files, a camera index ("0" or 0), a stream URL ("rtsp://...")
                   OR your OWN frames: a list or generator of BGR numpy frames, or of (frame, t) pairs
      name         the inspection name (default: the file name)       fps   the frames' rate when YOUR frames come
      model        a model in the package (default: the active one)         from a video file (omit for a camera)
      stream       False -> returns the summary dict at the end (below)
                   True  -> returns a GENERATOR: one dict per frame as it is processed ("type": "frame"), one per
                            input when it ends ("type": "result"), then the summary ("type": "done")
      on_frame(d) / on_step(e)   optional callbacks with the same frame dicts / step events (instead of stream)
      stop_event   a threading.Event: set it to end now (the current input still gets its verdict)
      show / save_video / draw   a window with the HUD / <output_dir>/<name>_annotated.mp4 / "annotated_bgr" in
                   each frame dict (the frame with the HUD drawn, numpy BGR)
      with_image   "image_rgb" in each frame dict (default: on when on_frame is given)
      keep_frames  every frame dict also in the result's "frames"           keep_loaded  False = free the GPU after

    EACH FRAME (stream item / on_frame):
      "frame", "t", "fps", "frame_ms", "stage_ms" {detect, features, tcn, step_check}, "frame_size" [w, h], "video"
      "status_bar"  {"status", "color", "model", "steps_done", "steps_total", "order_done", "text"}   the top bar
      "sequence"    [{"kind", "step", "label", "t", "in_order", "took", "detected", "note", "text", "color"}]  the
                    step list as the HUD shows it; kind: done / out_of_order / confirming / taken / doing /
                    warning / undone
      "detections"  [{"name", "conf", "box" [x1, y1, x2, y2] in frame_size coordinates, "model"}]
      "events"      the step events of THIS frame: {"kind" done / pending / doing / taken / taken_back / warning /
                    warning_withdrawn, "step", "label", "t", "in_order", "detected", "note", "shown_at"}
      "status", "status_color", "steps_done", "steps_total", "order_done", "state", "doing", "taken",
      "taken_back", "pending", "warnings"      (+ "image_rgb" / "annotated_bgr" when asked)
    RETURNS (stream=False; the stream's last item):
      {"status": "ok" / "partly failed" / "failed", "error", "exit_code" (0 all NORMAL, 3 any ANOMALY / UNCERTAIN,
       2 failed), "model_dir", "model", "steps" (the trained sequence), "result_json",
       "results": [per input: {"video", "verdict" NORMAL / ANOMALY / UNCERTAIN, "sequence" [step ids as done],
                   "steps" [{"step", "label", "status" OK / MISSING / OUT OF ORDER / REMOVED / UNCERTAIN, "start_s",
                   "done_s", "duration_s", "shown_at_s", "detected_pct", "evidence"}], "anomalies",
                   "status_bar" (the final bar: verdict + colour), "events" (all step events), "frames",
                   "frames_read", "seconds", "fps", "frame_ms", "status", "error"}]}"""
    it = _run_iter(model_dir, inputs, output_dir, model, show, save_video, on_frame, on_step, stop_event, name, fps,
                   keep_loaded, (on_frame is not None) if with_image is None else bool(with_image), draw,
                   keep_frames)
    if stream:
        return it
    final = {}
    for item in it:
        if item.get("type") == "done":
            final = item
    final.pop("type", None)
    return final


def missing_inputs(inputs) -> list:
    """the --input entries that cannot be opened: a file path that does not exist (a camera index '0' and a stream
    URL 'rtsp://...' are not checked) -> ['<path>: why', ...]"""
    bad = []
    for v in inputs:
        s = str(v).strip().strip('"')
        if s.isdigit() or "://" in s:
            continue
        p = Path(s)
        if p.is_file():
            continue
        if p.is_dir():
            bad.append(f"{s}: is a folder, not a video file")
        elif not p.parent.exists():
            bad.append(f"{s}: the folder {p.parent} does not exist on this computer")
        else:
            bad.append(f"{s}: no such file in {p.parent}")
    return bad


def main(argv=None, on_frame=None, on_step=None, on_result=None, stop_event=None):
    """command line (argv = None: sys.argv) -> exit code. on_frame / on_step / stop_event: see run(); on_result(dict)
    once at the end with {"model_dir", "results": [result dicts]}"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--input", nargs="+")
    ap.add_argument("--output_dir")
    ap.add_argument("--model")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no_preview", action="store_true")
    ap.add_argument("--save_video", action="store_true")
    ap.add_argument("--real_time", action="store_true")
    ap.add_argument("--no_excel", action="store_true")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--require_gpu", action="store_true")
    ap.add_argument("--learn_finish", action="store_true",
                    help="the --input is the model's GOOD video: learn each step's FINISHED look from its end "
                         "(trained/<model>/finish_look.json) - a later video whose step is left half-done (the box "
                         "closed, its flaps not tucked in) is then not done. train.py does this itself")
    ap.add_argument("--no_frames", action="store_true",
                    help="leave the frame-by-frame results out of result.json (only the verdict per input)")
    ap.add_argument("--data_path", default="", help=argparse.SUPPRESS)          # platform common flags
    ap.add_argument("--video_to_frames", default="True", help=argparse.SUPPRESS)
    ap.add_argument("--stream_mode", default="False", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):               # a host may have replaced stdout (no reconfigure)
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        M = engine(a.model_dir)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"[infer] {e}")
        return 2
    if a.list or not a.input:
        for r in M.list_models():
            print(f"  {'*' if r['active'] else ' '} {r['name']:<55} {r['trained_at'] or '':<17} "
                  f"self-check {r['self_check']}")
        return 0
    out = Path(a.output_dir or Path(a.model_dir) / "inference_results").resolve()
    out.mkdir(parents=True, exist_ok=True)

    def failed(msgs):                                    # (27 Nov) a clear message + result.json says why
        print("[infer] INPUT NOT FOUND - nothing was run:")
        for m_ in msgs:
            print(f"    {m_}")
        summary = {"model_dir": str(Path(a.model_dir).resolve()), "status": "failed",
                   "error": "input not found: " + "; ".join(msgs), "results": []}
        (out / "result.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        if on_result is not None:
            on_result(summary)
        return 2
    bad = missing_inputs(a.input)
    if bad:
        return failed(bad)
    M.FINISH_LEARN = bool(a.learn_finish)                # (30 Nov) learn the finished look from this (good) video
    cfg = M.PipelineConfig()
    if a.model:
        cfg.paths.model = a.model
    cfg.paths.videos = list(a.input)
    cfg.paths.out_base = str(out)
    cfg.inspection.real_time |= a.real_time
    if a.fps is not None:
        cfg.inspection.fps = a.fps
    cfg.ui.show_preview &= not a.no_preview
    cfg.ui.save_video |= a.save_video
    cfg.ui.excel_log &= not a.no_excel
    cfg.device.require_gpu |= a.require_gpu
    runs = []                                            # (30 Nov) frame-by-frame result per input -> result.json

    def _frame(d):
        if not a.no_frames:
            if not runs or runs[-1][0] != d.get("video"):
                runs.append((d.get("video"), []))
            runs[-1][1].append({k: v for k, v in d.items() if k not in ("image_rgb", "video")})
        if on_frame is not None:
            on_frame(d)
    try:
        results = M.run_inference(cfg, on_frame=_frame, on_step=on_step, stop_event=stop_event)
    except FileNotFoundError as e:
        print(f"[infer] {e}")
        return 2
    rows = [M.result_dict(r) for r in results]
    if not a.no_frames:
        for row, (_, frames) in zip(rows, runs):
            row["frames"] = frames
    summary = {"model_dir": str(Path(a.model_dir).resolve()), "results": rows}
    (out / "result.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(f"[infer] result -> {out / 'result.json'}")
    if on_result is not None:
        on_result(summary)
    return 0 if results and all(r.verdict == "NORMAL" for r in results) else 3


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.exit(code)
