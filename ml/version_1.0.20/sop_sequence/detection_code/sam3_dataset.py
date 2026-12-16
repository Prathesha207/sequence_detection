"""sam3_dataset.py - (8 Dec) Button 1's labels from SAM 3 instead of the detectors (primary 'sam3_follow'): SAM 3 +
Qwen3-VL name every part on the first frame, SAM 2 follows them (sam3_follow.run, the SAM 3 window's own steps,
with the ROI and words set in the detection window). Writes what the tracking stage writes
(labels/, checks/report.json), so verification, repair, dataset and training run as before. A part that is not visible
on the first frame is never labelled."""
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

import prompt_to_detector as P
import sam3_follow as F
import sam3_tiny
import sam3_words as W


# ===== ROI and words of a project =====
SETUP = "sam3_setup.json"


def save_setup(base, video, roi, words, searched=False):
    """written by the detection window and by the automatic word search (searched = it was done for this video);
    no ROI, no words and not searched = no file"""
    p = base / SETUP
    if not roi and not words and not searched:
        p.unlink(missing_ok=True)
        return
    base.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"video": str(Path(video).resolve()), "roi": roi, "words": words, "searched": searched},
                            indent=1), encoding="utf-8")


def load_setup(base, video):
    """-> {"roi", "words", "searched"}; an ROI drawn on another video is not used"""
    p = base / SETUP
    s = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    same = bool(video) and s.get("video") == str(Path(video).resolve())
    return {"roi": s.get("roi") if same else None, "words": s.get("words") or {},
            "searched": bool(s.get("searched")) and same}


# ===== Better words =====
def find_words(video, sop, base, log=lambda s: print(s, flush=True)):
    """sam3_words on this video: wordings made from the SOP, tried by SAM 3 -> saved in the setup + a picture"""
    import sam3_test_gui as G
    labels = P.objects_from_prompt(sop)[2]
    roi = load_setup(base, video)["roi"]
    seconds = G.App._duration(str(video))
    frames = [f for f in (G.App._frame(str(video), t) for t in W.sample_times(seconds)) if f is not None]
    views = [G.App._frame(str(video), seconds * x) for x in W.QWEN_FRAMES]
    chosen, seen, _ = W.better_words(G.Sam3, frames, views, sop, labels, roi,
                                     tick=lambda i, n: log(f"[words] trying the wordings: frame {i}/{n}"))
    (base / "sam3").mkdir(parents=True, exist_ok=True)
    W.sheet(frames, seen, chosen, base / "sam3" / "words.jpg")
    words = {x: w for x, (w, _, _) in chosen.items() if w != x}
    save_setup(base, video, roi, words, searched=True)
    lost = [x for x, c in chosen.items() if c[2] == "not found"]
    log(f"[words] new words for: {', '.join(words) or 'none'}; not found: {', '.join(lost) or 'none'}")


# ===== Naming and following =====
def follow_video(video, sop, classes, fps, base, log):
    """the test window's own pipeline with the project's ROI + words -> (frame results, SAM 2 tracks, state pairs)"""
    import sam3_test_gui as G
    setup = load_setup(base, video)
    if setup["roi"] or setup["words"]:
        log(f"[sam3] ROI and words of this project: ROI {setup['roi'] or 'whole frame'}, better words for "
            f"{', '.join(setup['words']) or 'none'}")
    info = {}
    results, named, view = F.run(video, sop, classes, G.Sam3, P.free_gpu, setup["roi"], log=log,
                                 wording=setup["words"], fps=fps, info=info)
    if not named:
        raise RuntimeError("SAM 3 named no object on the first frame")
    (base / "sam3").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(base / "sam3" / "named.jpg"), view)
    return results, info["tracks"], info["pairs"]


# ===== Labels =====
def missing(found, tracked, pairs):
    """followed parts that have a mask on this frame but no accepted box: maybe visible, so not 'background'"""
    other = dict(pairs)
    out = set()
    for x in tracked:
        states = [x] + ([other[x]] if x in other else [])
        if not any(found.get(s) for s in states):
            out.update(states)
    return out


def label_video(video, sop, name, fps, base, log=lambda s: print(s, flush=True)):
    """base/labels (AnyLabeling) + base/checks/report.json"""
    t0 = time.time()
    classes = P.objects_from_prompt(sop)[2]
    setup = load_setup(base, video)
    if not setup["searched"] and not setup["words"]:     # one shot: Qwen3-VL rewords the objects, SAM 3 tries the words
        log("[words] rewording the objects with Qwen3-VL and testing the words with SAM 3 (automatic)")
        try:
            find_words(video, sop, base, log)
        except Exception as e:                           # the names themselves still work: carry on with them
            log(f"[words] word search failed ({type(e).__name__}: {e}) - the objects' own names are used")
        P.free_gpu()
    results, tracks, pairs = follow_video(video, sop, classes, fps, base, log)
    frames, times, _, _ = P.read_frames(video, fps)
    N = len(frames)
    if len(results) != N:
        raise RuntimeError(f"SAM 2 followed {len(results)} of {N} frames")
    final = {c: {k: found[c][0]["box"] for k, (_, _, found) in enumerate(results) if found.get(c)} for c in classes}
    h, w = frames[0].shape[:2]
    small = {x for x, L in results[0][2].items()                # left its spot = gone, not 'lost'
             if L and np.prod(sam3_tiny.wh(L[0]["box"])) < sam3_tiny.TINY * w * h}
    P.INCOMPLETE.clear()
    P.VISIBILITY.clear()
    for k, (_, _, found) in enumerate(results):
        gone = missing(found, [x for x in tracks.get(k, {}) if x not in small], pairs)
        if gone:
            P.INCOMPLETE[k] = gone
    lab = base / "labels"
    shutil.rmtree(lab, ignore_errors=True)
    P.write_anylabeling(lab, frames, times, final, [[] for _ in range(N)], classes, name)
    (base / "checks").mkdir(exist_ok=True)
    rep = {"video": str(video), "classes": classes, "verdicts": {c: {"frames": len(final[c])} for c in classes},
           "key_frame_removed": {}, "size_dropped": {}, "track_time_s": round(time.time() - t0, 1)}
    (base / "checks" / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    P.INCOMPLETE.clear()
    return final
