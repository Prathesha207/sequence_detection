"""mp_hands.py - HANDS from MediaPipe's hand landmarker (Apache 2.0; weights/hand_landmarker.task), as detector-like
boxes named 'hand' - so sopmon/relations.py can see a hand holding an object and LETTING GO of it (release).

  hands(rgb)              -> [[x1, y1, x2, y2], ...] one box per hand (its 21 landmarks, grown a little: the fingers'
                             tips are the landmarks, the hand's skin goes a bit beyond them)
  for_video(video, L)     -> per record frame the hand boxes (cached), for a video file
  add_to(L, boxes)        -> a copy of the record with ('hand', box) added to each frame's detections
The top camera sees hands from above and partly (an arm from the side): MediaPipe finds most, not all - a hand it
misses is simply 'no hand', so release evidence is used when it is there and never required.
"""
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "2")      # MediaPipe / LiteRT: no INFO lines in the app's console
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "weights" / "hand_landmarker.task"
CACHE = ROOT / "outputs" / "_hands"
NAME = "hand"
GROW = 0.15          # each box grown by this share of its size (skin beyond the landmarks)
MAX_SIDE = 960       # frames larger than this are scaled down for MediaPipe (speed; hands are large)

_LM = None


def available():
    try:
        import mediapipe  # noqa: F401
        return MODEL.exists()
    except Exception:
        return False


def _landmarker():
    global _LM
    if _LM is None:
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)), num_hands=4,
                                            min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3,
                                            running_mode=vision.RunningMode.IMAGE)
        _LM = vision.HandLandmarker.create_from_options(opts)
        close_at_exit(_LM)
    return _LM


def close_at_exit(lm):
    """close a MediaPipe task at exit, while Python's thread pools still run: its close() goes through one, and
    a close after their shutdown fails ("cannot schedule new futures"), then its __del__ prints "'NoneType' object
    is not callable". threading's exit hooks run before the pools stop (atexit's run after)."""
    import threading
    reg = getattr(threading, "_register_atexit", None)
    try:
        if reg:
            reg(_close_quiet, lm)
            return
    except RuntimeError:                                   # already shutting down
        pass
    import atexit
    atexit.register(_close_quiet, lm)


def _close_quiet(lm):
    """close a MediaPipe task once, ignoring a second close"""
    try:
        lm.close()
    except Exception:
        pass


TIPS = (4, 8, 12)    # thumb, index, middle finger tips: what touches / holds an object


def hands(rgb, out_w=None):
    """one RGB frame -> per hand {"box": [x1, y1, x2, y2], "tips": [[x, y] thumb, index, middle tip]} in its pixels
    (or scaled to a frame out_w wide: the record's W0 - the detector's boxes are in the record's size)"""
    import cv2
    import mediapipe as mp
    h, w = rgb.shape[:2]
    k = (out_w / w) if out_w else 1.0
    s = min(1.0, MAX_SIDE / max(h, w))
    im = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    res = _landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(im)))
    out = []
    for lms in res.hand_landmarks or []:
        xs = np.array([p.x for p in lms]) * w
        ys = np.array([p.y for p in lms]) * h
        x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
        gx, gy = GROW * (x2 - x1), GROW * (y2 - y1)
        out.append({"box": [k * float(max(0, x1 - gx)), k * float(max(0, y1 - gy)), k * float(min(w, x2 + gx)),
                            k * float(min(h, y2 + gy))],
                    "tips": [[k * float(xs[i]), k * float(ys[i])] for i in TIPS]})
    return out


def for_video(video, L, log=print):
    """the hands at each record frame of a video file -> [[box, ...] per frame] (cached)"""
    import cv2
    v = Path(video)
    CACHE.mkdir(parents=True, exist_ok=True)
    c = CACHE / f"{v.stem}_{v.stat().st_size}_{len(L['t'])}_{int(L['W0'])}_v2.json"
    if c.exists():
        return json.loads(c.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(str(v))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    log(f"  [hands] MediaPipe hands over {v.name} ({len(L['t'])} frames) ...")
    out, fi = [], 0
    for tk in L["t"]:
        want = int(round(float(tk) * fps))
        while fi < want and cap.grab():
            fi += 1
        ok, fr = cap.read()
        fi += 1
        out.append(hands(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), out_w=float(L["W0"])) if ok else [])
    cap.release()
    c.write_text(json.dumps(out), encoding="utf-8")
    return out


def add_to(L, hands_per_frame):
    """the record with the hands in its detections (a copy; the detector's own classes untouched) + their finger
    tips per frame (L['hand_tips']: what 'a hand on the object' is measured with)"""
    L2 = dict(L)
    hp = [hands_per_frame[i] if i < len(hands_per_frame) else [] for i in range(len(L["dets"]))]
    L2["dets"] = [list(ds) + [[NAME, h["box"]] for h in hp[i]] for i, ds in enumerate(L["dets"])]
    L2["hand_tips"] = [[p for h in hp[i] for p in h["tips"]] for i in range(len(hp))]
    return L2
