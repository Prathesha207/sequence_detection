"""
sop_sequence - SOP sequence TRAINING + INFERENCE (installed from the wheel).

    import sop_sequence as ss
    ss.check_setup()                                             # is object detection usable here?
    r = ss.train("good.mp4", prompt="1. ... 2. ...")             # THE one call: objects, detector, sequence model
    ss.train("good.mp4", prompt="...", roi=[x1, y1, x2, y2])      # search the objects only in this area (ss.draw_roi shows it)
    r["status"], r["error"], r["session"]                        # the model is <session>/sequence_model

    out = ss.run(my_frames, r["session"], fps=30)                # frames (BGR) -> {"results": [verdict], "frames": [...]}
    mon = ss.load_model(r["session"])                            # or frame by frame: load ONCE
    ss.start(mon); d = ss.process_frame(mon, frame_bgr, t); verdict = ss.stop(mon); ss.unload_model()

Your own settings: the environment variable SOP_SEQUENCE_CONFIG = your config.json (not set: the defaults).
Command line:  sop-seq-train --input good.mp4 --prompt "1. ... 2. ..." --session folder
The shipped model: sop_sequence.data_folder is itself a model package (ss.run(frames, ss.data_folder, fps=30)).
"""
from pathlib import Path


# imported now, not inside a function: importing the submodule train.py later would replace the NAME train with it
from .train import train, detect_objects, check_setup, draw_roi


def run(*args, **kw):
    """sop_sequence.infer.main(frames, model_dir=None, model="", fps=None) -> ONE dict {"model", "steps", "status", "results", "frames"}"""
    from .infer import main as _r
    return _r(*args, **kw)


def load_model(*args, **kw):
    """sop_sequence.infer.load_model(model_dir, model="") -> the loaded monitor"""
    from .infer import load_model as _l
    return _l(*args, **kw)


def unload_model(*args, **kw):
    """sop_sequence.infer.unload_model(model_dir, model=None) -> frees the GPU"""
    from .infer import unload_model as _u
    return _u(*args, **kw)


def start(mon, name="inspection"):
    """sop_sequence.infer.start(mon, name) -> begin one inspection cycle"""
    from .infer import start as _s
    return _s(mon, name)


def stop(mon):
    """sop_sequence.infer.stop(mon) -> the verdict dict of the cycle"""
    from .infer import stop as _s
    return _s(mon)


def process_frame(*args, **kw):
    """sop_sequence.infer.process_frame(mon, frame_bgr, t=None) -> the frame's dict"""
    from .infer import process_frame as _p
    return _p(*args, **kw)


__version__ = "1.0.20"
data_folder = Path(__file__).resolve().parent
