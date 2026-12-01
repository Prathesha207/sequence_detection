"""
sop_sequence - SOP sequence TRAINING + INFERENCE (installed from the wheel).

    import sop_sequence as ss
    d = ss.detect_objects("good.mp4", prompt="1. ... 2. ...")  # (1 Dec) button 1 -> d["session"], d["message"]
    r = ss.train(session=d["session"])                         # button 2: detection model, then the sequence model
    res = ss.run(r["output_dir"], "test.mp4")                  # inference with that session's models
    (see DEVELOPER_NOTE.md in the package for every function, its arguments and what it returns)
    YOUR OWN SETTINGS (2 Dec): config="app/ml/config/config.json" (or a dict) on detect_objects / train /
    check_setup, or the environment variable SOP_SEQUENCE_CONFIG - laid over the package's training/config.json
    r = ss.train("good.mp4", "out/model_pkg", weights="best.pt", prompt="1. ... 2. ...")   # -> result.json dict
    r["status"], r["model_name"], r["self_check"]
    res = ss.run("out/model_pkg", ["test.mp4"])               # -> {"results": [{"verdict", "sequence", ...}]}
    res = ss.run("out/model_pkg", my_frames(), name="cycle_1", on_frame=fn, on_step=fn)   # YOUR frames (generator
                                                               #   / list of BGR numpy frames, or (frame, t) pairs)
    s = ss.open_session("out/model_pkg")                       # your own frame loop (plain dicts):
    s.start(); d = s.process_frame(frame_bgr, t); res = s.stop(); s.close()
    ss.run(..., stop_event=threading.Event())                  # set the event to end a run() early

Command line:  sop-seq-train --input good.mp4 --output_dir pkg --weights best.pt --prompt "1. ... 2. ..."
               sop-seq-infer --model_dir pkg --input test.mp4
The shipped models: sop_sequence.data_folder is itself a model package (sop-seq-infer --model_dir <it> --list).
"""
from pathlib import Path


def train(*args, **kw):
    """sop_sequence.train.train(input, output_dir, weights=None, prompt=None, ...) -> result.json dict"""
    from .train import train as _t
    return _t(*args, **kw)


def run(*args, **kw):
    """sop_sequence.infer.run(model_dir, inputs, output_dir=None, model=None, show=False, on_frame=None,
    on_step=None, stop_event=None, name="inspection", fps=None) -> result.json dict.
    inputs: video path(s) / camera index / URL, OR your own frames (numpy BGR, or (frame, t) pairs)"""
    from .infer import run as _r
    return _r(*args, **kw)


def open_session(*args, **kw):
    """sop_sequence.infer.open_session(model_dir, model=None) -> FrameSession: start() / process_frame(frame, t) ->
    dict / stop() -> result dict / close()  (your own frames, plain dicts)"""
    from .infer import open_session as _o
    return _o(*args, **kw)


def detect_objects(*args, **kw):
    """(1 Dec) the "Detect objects from prompt" button: sop_sequence.train.detect_objects(input, prompt=...) ->
    {"status", "session", "objects", "images", "warnings", "message"}; pass "session" to train(session=...)"""
    from .train import detect_objects as _d
    return _d(*args, **kw)


def check_setup(*args, **kw):
    """(2 Dec) sop_sequence.train.check_setup(config=None) -> {"ok", "message", "python", "root", "config_files"}:
    is object detection usable with these settings (config = your own config.json path or a dict)"""
    from .train import check_setup as _c
    return _c(*args, **kw)


def load_monitor(*args, **kw):
    """sop_sequence.infer.load_monitor(model_dir, model=None) -> a loaded SOPMonitor"""
    from .infer import load_monitor as _l
    return _l(*args, **kw)


__version__ = "1.0.9"
data_folder = Path(__file__).resolve().parent
