"""detection_train.py - the detection window's two buttons as two functions (1 Dec 2026).

  build_dataset(video, sop, name, ...)   BUTTON 1  Detect objects & create dataset
      SOP -> objects (+ state pairs) -> first / last frame: primary + independent fallback cross-check
      -> key frames: primary + fallback alternatives for misses/disagreements -> SAM2 tight boxes + DINOv2 look
      check -> SAM2 multi-object tracking
      (automatic: key-frame boxes judged, re-seeded where the track disagrees) -> preliminary YOLO repairs the
      labels (look-checked, multi-view reference bank) -> dataset/ (train / val / test by time, dataset.yaml)
      -> validation: every object needs enough reliable boxes, else a warning
  train_model(name, model_name, ...)      BUTTON 2  Train detection model
      dataset/ (never rebuilt) -> augmentation (train split only) -> YOLOv8s / YOLOv8s-P2 / YOLO11s -> early stop
      + the best balanced epoch -> weights/<model_name>.pt (+ score on the held-out test split)

Both report progress as lines  [STAGE] <key> <running|done|cached|warning|failed> <text>  (the window reads them).
Results are cached per stage in outputs/_dataset/<name>/pipeline.json: a new video / SOP / detector / fps / every
invalidates them; training again with another model reuses the dataset.

  python detection_train.py dataset --video V --sop-file S --name N [--primary wevisone_2b --fallback wedetect_l]
      (4 Dec) experimental: --primary sam31 --fallback ''   (SAM 3 + Grounding DINO check, det_sam31.py)
  python detection_train.py train --name N --model-name M [--base-model yolov8s --epochs 60 --imgsz 0 (auto)]
Runs in the sop_one env when using the SAM 3 backend (Transformers 5.12).
"""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import describe_detect as DD  # noqa: E402
import prompt_to_detector as P  # noqa: E402

DS = ROOT / "outputs/_dataset"
STAGES = [("objects", "Object extraction"),
          ("identity", "Object identity: text + look on 10 frames"),
          ("descriptions", "Object description + first / last frame"),
          ("detection", "Object detection on key frames + check"),
          ("tracking", "SAM2 segmentation and tracking"),
          ("verification", "Automatic annotation verification"),
          ("repair", "YOLO annotation repair"),
          ("dataset", "Dataset creation + validation")]
TRAIN_STAGES = [("load", "Load generated dataset"), ("augment", "Training augmentation"),
                ("train", "Train detection model"), ("pick", "Best balanced epoch"), ("save", "Save + test score")]
MIN_SHARE = 0.03        # an object needs boxes on >= 3% of the training frames (and >= 5 boxes) to be 'reliable'
MIN_BOXES = 5
AUG_ONLINE = ["colour", "flip", "scale", "rotate", "mosaic"]
AUG_KINDS = ["light", "blur", "noise", "occlude"]


def report(key, status, text="", secs=None):
    """[STAGE] <key> <status> t=<seconds> <text>   (t=- while it has no time yet)"""
    t = f"t={secs:.0f}" if secs is not None else "t=-"
    print(f"[STAGE] {key} {status} {t} {text}".rstrip(), flush=True)


SAM3 = "sam3_follow"    # (8 Dec) experimental primary: SAM 3 names + SAM 2 follows (sam3_dataset.py)
PRIMARY_EXTRA = {SAM3: "SAM 3 name + follow (experimental)"}


# ── time estimates (1 Dec): a rough model per step x a correction learned from this PC's own past runs ──────────
TIMINGS = DS / "_timings.json"
SEC_FRAME = {"wevisone_2b": 4.0, "wedetect_l": 0.6, "wedetect_b": 0.5, "llmdet": 1.0, "rexomni": 20.0,
             "qwen3vl": 60.0, "sam3": 1.5, "gdino_b": 1.8, "sam31": 3.3}   # detector seconds per frame (8 GB GPU)
SEC_LOAD = {"wevisone_2b": 35.0, "rexomni": 60.0, "qwen3vl": 90.0, "sam3": 8.0, "gdino_b": 5.0, "sam31": 13.0}


def _ratios():
    try:
        return json.loads(TIMINGS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _learn(key, raw, measured):
    """the measured / estimated ratio of one step, averaged with the earlier runs (stored per step + detector)"""
    if raw <= 0 or measured <= 0:
        return
    R = _ratios()
    r = measured / raw
    R[key] = round(0.5 * R[key] + 0.5 * r, 3) if key in R else round(r, 3)
    TIMINGS.parent.mkdir(parents=True, exist_ok=True)       # (9 Dec) a fresh package has no outputs/ yet
    TIMINGS.write_text(json.dumps(R, indent=1), encoding="utf-8")


def _identity_secs(cfg, C):
    """the identity stage: its detectors on its frames (+ tiles: about half the objects in 'auto')"""
    c = {**{k: v[0] for k, v in _ri_settings().items()}, **(cfg or {})}
    n, srcs = int(c["frames"]), list(c["sources"])
    tsrc = [s for s in srcs if s in c["tile_sources"]] or srcs[-1:]
    det = lambda d, m: SEC_LOAD.get(d, 15.0) + m * SEC_FRAME.get(d if d != "yoloe" else "wedetect_b", 2.0)
    t = sum(det(s, n) for s in srcs) + 40 + 3 * C
    tiles = {"off": 0, "auto": 0.5, "always": 1.0}.get(c["tiles"], 0) * n * int(c["tile_grid"]) ** 2
    return t + sum(tiles * SEC_FRAME.get(s if s != "yoloe" else "wedetect_b", 2.0) for s in tsrc) if tiles else t


def _ri_settings():
    import ref_identity as RI
    return RI.SETTINGS


def estimate(video, classes, primary, fallback, fps, every, imgsz=640, identity=False, identity_cfg=None):
    """-> ({stage: seconds}, {stage: (ratio key, raw seconds)}) for Button 1's stages"""
    _, _, N = DD.video_info(video, fps)
    K = len(range(0, N, max(1, every))) + 1
    C = max(1, len(classes))
    det = lambda d, n: SEC_LOAD.get(d, 15.0) + n * SEC_FRAME.get(d, 2.0)
    fb = fallback if fallback and fallback != primary else None
    raw = {"objects": 1.0,
           "identity": _identity_secs(identity_cfg, C) if identity else 0,
           "descriptions": 10 if identity else det(primary, 2) + (det(fb, 2) if fb else 0) + 15,
           "detection": det(primary, K) + (det(fb, K) if fb else 0) + 25 + 1.5 * K,
           "tracking": 30 + 0.17 * N * C,                  # box 1 Dec: 158 frames x 5 objects in 132-176 s
           "verification": 1.0,
           "repair": 25 + 30 * 0.75 * N * 0.05 * (imgsz / 640) ** 2 + 0.2 * N,
           "dataset": 3 + 0.02 * N}
    if primary == SAM3:                                     # no detector stages; naming + following instead
        raw.update(identity=0, descriptions=0, detection=0, tracking=150 + 0.17 * N * C)
    keys = {s: (f"{s}|{primary}" if s in ("descriptions", "detection") or primary == SAM3 and s == "tracking"
                else s, v) for s, v in raw.items()}
    R = _ratios()
    est = {s: round(v * R.get(k, 1.0)) for s, (k, v) in keys.items()}
    return est, keys


def train_estimate(n_train, copies, epochs, imgsz):
    """seconds for `epochs` epochs (early stop usually ends sooner)"""
    raw = 20 + epochs * (n_train * (1 + copies) * 0.035 * (imgsz / 640) ** 2 + 3)
    return round(raw * _ratios().get("train_epoch", 1.0)), raw


def _key(video, sop, primary, fallback, fps, every, identity=False, identity_cfg=None, base=None):
    v = Path(video)
    st = v.stat()
    k = {"video": str(v.resolve()), "size": st.st_size, "mtime": int(st.st_mtime),
         "sop": hashlib.sha1(sop.strip().encode("utf-8")).hexdigest(), "primary": primary,
         "fallback": fallback or "", "fps": float(fps), "every": int(every),
         "detection_policy": "independent-fallback-alternatives-v1"}
    if primary == SAM3 and base and (Path(base) / "sam3_setup.json").exists():   # ROI / words of this project
        k["sam3_setup"] = hashlib.sha1((Path(base) / "sam3_setup.json").read_bytes()).hexdigest()[:12]
    if identity:                                            # (7 Dec) only when on: old projects stay cached;
        full = {**{s: v[0] for s, v in _ri_settings().items()}, **(identity_cfg or {})}   # changed setting or
        k["identity"] = "ref_identity:" + hashlib.sha1(      # changed default = made again
            json.dumps(full, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return k


def _manifest(base):
    p = base / "pipeline.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_manifest(base, M):
    (base / "pipeline.json").write_text(json.dumps(M, indent=1), encoding="utf-8")


HOLD_IOU = 0.5          # (7 Dec) a part on two neighbouring key frames at this overlap = it lay still in between
HOLD_HAND = 0.5         # ... unless this share of its box is under a MediaPipe hand on that frame (picked up)
HOLD_GAP = 5            # TINY parts: across up to 5 key frames that only MISS it (none puts it elsewhere): ~10 s
HOLD_TINY = 40          # px, short side: tiny (SAM2 drops them); bigger parts only bridge neighbouring key frames
                        # (box 7 Dec: the wide bridge for the pen cost F1 0.841 -> 0.837; neighbours only 0.842)


def identity_keyframes(base, video, fps):
    """(7 Dec) persistent identity: the identity stage's checked physical tracks (ref_identity: names proven on 10
    frames + SOP relations, DINOv3-checked, re-identified) name the key-frame boxes; the detectors only give WHERE.
    A key-frame box on a named track (IoU >= 0.5) takes the track's name; a box with that name far from where the
    track is now is dropped; a reliably tracked object without a box gets the track's box -> {relabelled, dropped,
    added} (the key-frame JSON files are changed)
    (8 Dec) An item with states ('box' = open box / close box) is one physical object: identity says WHERE it is,
    never which state - the detector's state name stays; an added box takes the nearest key frame's state."""
    import pickle
    import cv2
    import ref_identity as RI
    d = base / "identity"
    tn = d / "track_names.json"
    if not tn.exists() and (d / "regions.pkl").exists():   # an older identity run: name its tracks now (cached)
        C = pickle.load(open(d / "regions.pkl", "rb"))
        J = json.loads((d / "identity.json").read_text(encoding="utf-8"))
        RI.configure(J.get("settings", {}))
        RI.resolve(C["regs"], C["items"], C["labels"], RI.det_norm(C["regs"]), video, C["ks"], C["step"], d)
    tp = d / ("tracks_checked.pkl" if (d / "tracks_checked.pkl").exists() else "tracks.pkl")
    if not tn.exists() or not tp.exists():
        return {}
    names = {int(o): P.cname(n) for o, n in json.loads(tn.read_text(encoding="utf-8"))["names"].items()}
    dup = {n for n in names.values() if list(names.values()).count(n) > 1}
    names = {o: n for o, n in names.items() if n not in dup}   # one physical object per name
    items = json.loads((d / "identity.json").read_text(encoding="utf-8")).get("items", {})
    group = {P.cname(i): [P.cname(c) for c in v.get("classes") or [i]] for i, v in items.items()}
    group = {n: group.get(n) or [n] for n in names.values()}   # the label names each track may carry
    TR = pickle.load(open(tp, "rb"))["TR"]
    state = TR.get("state")
    vfps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 30.0
    step5 = max(1, round(vfps / float(fps)))
    cnt = {"relabelled": 0, "dropped": 0, "added": 0}

    def bx(s):
        (x1, y1), (x2, y2) = s["points"][:2]
        return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    orig = base / "first_before_identity"                  # the detectors' own key frames (for the timeline)
    orig.mkdir(exist_ok=True)
    seen = {n: {} for n in names.values()}                   # name -> {key frame: the detector's state label}
    for p in P.keyframe_files(base):
        if not (orig / p.name).exists():
            shutil.copy(p, orig / p.name)
        J = json.loads((orig / p.name).read_text(encoding="utf-8"))
        for s in J["shapes"]:
            for n in seen:
                if s["label"] in group[n]:
                    seen[n][int(J["frame_index"])] = s["label"]

    def label_of(n, frame):                                  # None: a state item never seen in any state
        if len(group[n]) == 1:
            return group[n][0]
        return seen[n][min(seen[n], key=lambda k: abs(k - frame))] if seen[n] else None
    for p in P.keyframe_files(base):
        J = json.loads(p.read_text(encoding="utf-8"))
        here = int(J["frame_index"])
        fi = min(len(TR["boxes"]) - 1, round(int(J["frame_index"]) * step5 / TR["step"]))
        tb = {o: b for o, b in TR["boxes"][fi].items() if o in names}
        if not tb:
            continue
        S = J["shapes"]
        ch = False
        match = {}
        for o, b in tb.items():                             # the key-frame box on each named track
            ious = [(P.iou(bx(s), b), j) for j, s in enumerate(S)]
            best = max(ious, default=(0, -1))
            if best[0] < 0.5:
                continue
            j = best[1]
            rival = [o2 for o2, b2 in tb.items() if o2 != o and names[o2] != names[o] and P.iou(bx(S[j]), b2) > best[0] - 0.05]
            if not rival:                                   # two tracks on one box (an assembled object): left alone
                match[o] = j
        for o, j in match.items():
            new = label_of(names[o], here)
            if new and S[j]["label"] not in group[names[o]]:
                S[j]["text"] = f"{S[j].get('text', '')} | identity track: was {S[j]['label']}"
                S[j]["label"] = new
                cnt["relabelled"] += 1
                ch = True
        keep = []
        for j, s in enumerate(S):                           # the same name elsewhere: the detector's mistake
            o = next((o for o, n in names.items() if s["label"] in group[n] and o in tb), None)
            if o is not None and match.get(o) != j and P.iou(bx(s), tb[o]) < 0.3:
                cnt["dropped"] += 1
                ch = True
                continue
            keep.append(s)
        S = keep
        for o, b in tb.items():                             # a reliably tracked object the detectors missed
            if state and state[fi].get(o) != "tracked":
                continue
            new = label_of(names[o], here)
            if not new or any(s["label"] in group[names[o]] for s in S) or any(P.iou(bx(s), b) > 0.5 for s in S):
                continue
            S.append({"label": new, "text": "identity track", "points": [[b[0], b[1]], [b[2], b[3]]],
                      "group_id": None, "shape_type": "rectangle", "flags": {"identity": True}})
            cnt["added"] += 1
            ch = True
        if ch:
            J["shapes"] = S
            p.write_text(json.dumps(J, indent=2), encoding="utf-8")
    return cnt


def hold_still(base):
    """(7 Dec, general) object permanence for parts that lie still: SAM2 drops tiny still parts (the mouse screw,
    ~8 px at its 960 px tracking size) between key frames. Where two neighbouring key frames find a part at the same
    place, the label frames in between that miss it get that box (marked 'held still') - not where a hand covers
    the spot, nor where another object's box now is -> {class: boxes added}"""
    import re
    kf = {}
    for p in P.keyframe_files(base):
        J = json.loads(p.read_text(encoding="utf-8"))
        kf[int(J["frame_index"])] = {s["label"]: [min(s["points"][0][0], s["points"][1][0]),
                                                  min(s["points"][0][1], s["points"][1][1]),
                                                  max(s["points"][0][0], s["points"][1][0]),
                                                  max(s["points"][0][1], s["points"][1][1])] for s in J["shapes"]}
    lab = base / "labels"
    files = {int(re.findall(r"_(\d+)\.json$", p.name)[0]): p for p in lab.glob("*.json")}
    ks = sorted(kf)
    todo = {}                                                # label frame -> [(class, box)]
    for c in {c for d in kf.values() for c in d}:
        seen = [k for k in ks if c in kf[k]]                # key frames that found it (the ones between only miss it)
        for a, b in zip(seen, seen[1:]):
            ba, bb = kf[a][c], kf[b][c]
            tiny = min(ba[2] - ba[0], ba[3] - ba[1], bb[2] - bb[0], bb[3] - bb[1]) < HOLD_TINY
            if ks.index(b) - ks.index(a) > (HOLD_GAP if tiny else 1) or P.iou(ba, bb) < HOLD_IOU:
                continue
            box = [(x + y) / 2 for x, y in zip(ba, bb)]
            for k in range(a + 1, b):
                if k in files:
                    todo.setdefault(k, []).append((c, box))
    if not todo:
        return {}
    try:
        from sopmon import mp_hands as MH
        hands_ok = MH.available()
    except Exception:
        hands_ok = False
    import cv2
    added = {}
    for k, L in sorted(todo.items()):
        J = json.loads(files[k].read_text(encoding="utf-8"))
        have = {s["label"]: s for s in J["shapes"]}
        need = [(c, box) for c, box in L if c not in have]
        if not need:
            continue
        hb = []
        if hands_ok:
            im = cv2.imread(str(lab / J["imagePath"]))
            hb = [h["box"] for h in MH.hands(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))] if im is not None else []
        for c, box in need:
            under = max([max(0, min(box[2], h[2]) - max(box[0], h[0])) * max(0, min(box[3], h[3]) - max(box[1], h[1]))
                         for h in hb] + [0.0]) / max(1.0, P.area(box))
            if under >= HOLD_HAND or any(P.iou(box, [min(s["points"][0][0], s["points"][1][0]),
                                                     min(s["points"][0][1], s["points"][1][1]),
                                                     max(s["points"][0][0], s["points"][1][0]),
                                                     max(s["points"][0][1], s["points"][1][1])]) > 0.5
                                         for s in J["shapes"]):
                continue
            J["shapes"].append({"label": c, "text": "held still", "points": [[box[0], box[1]], [box[2], box[3]]],
                                "group_id": None, "shape_type": "rectangle", "flags": {"held": True}})
            inc = [x for x in J.get("flags", {}).get("incomplete") or [] if x != c]
            if "incomplete" in J.get("flags", {}):
                if inc:
                    J["flags"]["incomplete"] = inc
                else:
                    del J["flags"]["incomplete"]
            added[c] = added.get(c, 0) + 1
        files[k].write_text(json.dumps(J, indent=2), encoding="utf-8")
    return added


def check_tiny(base, labels):
    """tiny_verify on one label folder of this project -> True when boxes changed"""
    import tiny_verify as TV
    changed = TV.verify_tiny(labels, base / "tiny_bank.npz", images_dir=base / "labels",
                             log=lambda s: print(s, flush=True))
    P.free_gpu()
    for c, n in changed.items():
        print(f"[tiny] {c}: {n['removed']} boxes removed, {n['added']} added in {labels.name}", flush=True)
    return bool(changed)


def _count_boxes(ds, split, names):
    n = {c: 0 for c in names}
    files = list((ds / "labels" / split).glob("*.txt"))
    for t in files:
        for ln in t.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                n[names[int(ln.split()[0])]] += 1
    return n, len(files)


# ── BUTTON 1 ─────────────────────────────────────────────────────────────────────────────────────────────────
def build_dataset(video, sop, name, primary="wevisone_2b", fallback="wedetect_l", fps=5.0, every=10,
                  repair_model="yolov8s", imgsz=640, force=False, base=None, identity=False, identity_cfg=None):
    """everything of Button 1 -> {"ok": bool, "warnings": [...], "dataset": path, "classes": [...], ...}
    base: the folder for everything (a training session's detection/ folder); default outputs/_dataset/<name>
    identity: (7 Dec, experimental) references from ref_identity.py (text + look on 10 frames) instead of the
    first / last frame's best detector box"""
    T0 = time.time()
    base = Path(base) if base else DS / name
    base.mkdir(parents=True, exist_ok=True)
    P.take_lock(base)
    import cv2
    cap = cv2.VideoCapture(str(video))
    ok_v = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0 and cap.read()[0]
    cap.release()
    if not ok_v:
        report("objects", "failed", f"cannot read the video: {video}")
        return {"ok": False, "warnings": [f"cannot read the video: {video}"]}
    key = _key(video, sop, primary, fallback, fps, every, identity, identity_cfg, base)
    M = _manifest(base)
    if force or M.get("key") != key:                        # another video / SOP / detector: nothing reused
        if M.get("key"):
            print("[dataset] video, SOP or detection settings changed: everything is made again", flush=True)
        M = {"key": key, "done": [], "result": None}
        shutil.rmtree(base / "dataset", ignore_errors=True)
    done = set(M["done"])

    # (9 Dec) any SOP text -> numbered steps first (Qwen, checked against the user's own words); the rest uses them
    nf = base / "sop_numbered.txt"
    if not M.get("done") and nf.exists():
        nf.unlink()                                        # a stale numbering from another SOP
    if nf.exists():
        sop, how = nf.read_text(encoding="utf-8"), "from the last run"
    else:
        import sop_numbering
        sop, how = sop_numbering.numbered(sop)
        nf.write_text(sop, encoding="utf-8")
    print(f"[dataset] SOP steps ({how}): {sop}", flush=True)

    t0, keys = {}, {}

    def el(stage):
        return time.time() - t0.get(stage, time.time())

    def finish(stage):
        done.add(stage)
        M["done"] = sorted(done)
        M.setdefault("seconds", {})[stage] = round(el(stage))
        _save_manifest(base, M)
        if stage in keys:                                   # this PC's real time corrects the next estimate
            _learn(keys[stage][0], keys[stage][1], el(stage))

    def cached(stage, text=""):
        if stage in done:
            report(stage, "cached", text or "from the last run (same video, SOP and settings)", 0)
            return True
        t0[stage] = time.time()
        report(stage, "running")
        return False

    a = argparse.Namespace(video=str(video), prompt=sop, prompt_file=None, classes=None, name=name, fps=float(fps),
                           every=int(every), fast=True, first_det=primary if primary in
                           ("wevisone_2b", "wedetect_l", *DD.S31.NAMES) else "wevisone_2b", fallback=fallback or None, text="auto", compare=None,
                           detector=primary + (f">{fallback}" if fallback and fallback != primary else ""))
    try:
        # 1 objects from the SOP (the rule parser, no VLM)
        st = "objects"
        steps, _, classes = P.objects_from_prompt(sop)
        if not classes:
            report(st, "failed", "no objects found: write numbered steps (1. ... 2. ...)")
            return {"ok": False, "warnings": ["no objects in the SOP"]}
        pairs = P.state_pairs(classes)
        est, keys = estimate(video, classes, primary, fallback, fps, every, imgsz, identity, identity_cfg)
        print("[ESTIMATE] " + json.dumps({k: v for k, v in est.items() if k not in done}), flush=True)
        report(st, "done", f"{len(classes)} objects: {', '.join(classes)}"
               + (f"; states: {', '.join(x + ' / ' + y for x, y in pairs)}" if pairs else ""))
        # 1b (7 Dec) object identity: which box IS each object, from the SOP text + the look on 10 frames
        sam3 = primary == SAM3
        if sam3:
            identity = False                                # SAM 3's own first-frame naming is the identity
        st = "identity"
        a.identity = None
        if not identity:
            report(st, "off", "tick 'object identity' to use it")
        else:
            idj = base / "identity" / "identity.json"
            if not cached(st) or not idj.exists():
                import ref_identity as RI
                t0[st] = time.time()
                R = RI.build_references(video, sop, fps, base / "identity", identity_cfg)
                P.free_gpu()
                miss = [it for it, v in R.items() if not v["refs"]]
                report(st, "warning" if miss else "done", ", ".join(f"{it} {len(v['refs'])}" for it, v in R.items())
                       + " references" + (f"; unresolved: {', '.join(miss)}" if miss else ""), el(st))
                finish(st)
            a.identity = str(idj)
        # 2 descriptions + the first / last frame (references)
        st = "descriptions"
        if sam3:
            report(st, "off", "not used with SAM 3 name + follow")
        elif not cached(st):
            J = DD.stage_describe(a, base)
            P.free_gpu()
            seen = {c: [x["when"] for x in J["objects"][c]["refs"]] for c in J["classes"]}
            alias = {**{x: y for x, y in pairs}, **{y: x for x, y in pairs}}
            # a state between the first and the last (the OPEN box of a box shut at both ends) is never on them
            miss = [c for c, w in seen.items() if not w and not seen.get(alias.get(c))]
            report(st, "warning" if miss else "done",
                   f"found on the first / last frame: {sum(1 for w in seen.values() if w)}/{len(seen)}"
                   + (f"; not seen: {', '.join(miss)}" if miss else ""), el(st))
            finish(st)
        # 3 key frames: detector + SAM2 + look check
        st = "detection"
        if sam3:
            report(st, "off", "SAM 3 finds the objects in the next stage")
        elif not cached(st):
            DD.stage_keyframes(a, base)
            P.free_gpu()
            n = len(P.keyframe_files(base))
            report(st, "done", f"{n} key frames (every {every}. frame at {fps:g} fps)", el(st))
            finish(st)
        # 3b (7 Dec) persistent identity: the checked physical tracks name the key-frame boxes
        if identity:
            fixed = identity_keyframes(base, video, fps)
            if any(fixed.values()):
                print("[identity] key frames named by the physical tracks: " +
                      ", ".join(f"{k} {v}" for k, v in fixed.items()), flush=True)
                done.discard("tracking")                    # tracking + repair start from the corrected key frames
                done.discard("repair")
        # 4 SAM2 tracking (automatic: unchecked key frames are evidence)
        st = "tracking"
        if not cached(st):
            P.KF_TRUST = False
            (base / "tiny_bank.npz").unlink(missing_ok=True)   # new tracks: new negative examples
            if sam3:
                import sam3_dataset
                sam3_dataset.label_video(video, sop, name, float(fps), base)
            else:
                P.stage_track(a, base)
            P.free_gpu()
            rep = json.loads((base / "checks" / "report.json").read_text(encoding="utf-8"))
            report(st, "done", f"{rep['track_time_s']:.0f} s; " + ", ".join(
                f"{c} {v.get('frames', 0)}" for c, v in rep["verdicts"].items()) + " frames", el(st))
            finish(st)
        # 5 verification summary of the tracked labels
        st = "verification"
        t0[st] = time.time()
        lab = base / "labels"
        held = {} if sam3 else hold_still(base)             # (7 Dec) still parts kept between key frames
        if held:
            print("[verification] held still between key frames: " + ", ".join(f"{c} {n}" for c, n in held.items()),
                  flush=True)
            done.discard("repair")                           # the labels changed: repair them again
        if check_tiny(base, lab):                            # (8 Dec) tiny parts: no holes / lenses as the part
            done.discard("repair")
        js = sorted(lab.glob("*.json"))
        names = (lab / "classes.txt").read_text(encoding="utf-8").split()
        per, inc = {c: 0 for c in names}, 0
        for j in js:
            Jj = json.loads(j.read_text(encoding="utf-8"))
            for s in Jj["shapes"]:
                if s["label"] in per:
                    per[s["label"]] += 1
            inc += bool(Jj.get("flags", {}).get("incomplete"))
        rep = json.loads((base / "checks" / "report.json").read_text(encoding="utf-8"))
        rej = sum(len(v) for v in rep.get("key_frame_removed", {}).values())
        drop = sum(len(v) for v in rep.get("size_dropped", {}).values())
        report(st, "done", f"{rej} key-frame boxes rejected, {drop} tracked boxes dropped (look / size), "
               f"{inc}/{len(js)} frames incomplete", el(st))
        # 6 preliminary YOLO repair (trained on the train split only)
        st = "repair"
        work = base / "preliminary_yolov8"
        fixed = work / "labels_repaired"
        if not cached(st) or not fixed.exists():
            if st in done:
                t0[st] = time.time()
                report(st, "running")
            ra = argparse.Namespace(name=f"{name}_pre", imgsz=int(imgsz), batch=16, base_model=repair_model)
            P.yolo_repair(lab, work, ra, test=True, bank_dir=base / "describe" / "reference_bank")
            P.free_gpu()
            inc2 = sum(1 for j in fixed.glob("*.json")
                       if json.loads(j.read_text(encoding="utf-8")).get("flags", {}).get("incomplete"))
            report(st, "done", f"{inc - inc2} frames completed by the repair; {inc2} still incomplete (left out)",
                   el(st))
            finish(st)
        check_tiny(base, fixed)                              # the repair model may put the same boxes back
        # 7 dataset + validation
        st = "dataset"
        t0[st] = time.time()
        report(st, "running")
        ds = base / "dataset"
        data, names = P.to_yolo(fixed, ds, test=True)
        shutil.copy(data, ds / "dataset.yaml")
        ntr, ftr = _count_boxes(ds, "train", names)
        nva, fva = _count_boxes(ds, "val", names)
        nte, fte = _count_boxes(ds, "test", names)
        need = max(MIN_BOXES, int(MIN_SHARE * ftr))
        warn = [f"{c}: only {ntr[c]} training boxes (needs {need})" for c in names if ntr[c] < need]
        warn += [f"{c}: no validation boxes" for c in names if nva[c] == 0 and ntr[c] >= need]
        gone = [P.cname(c) for c in classes if P.cname(c) not in names]   # (8 Dec) an SOP class with no label at all
        warn += [f"{c}: named in the SOP but not in the dataset" for c in gone]
        ok = not [w for w in warn if "training boxes" in w] and not gone and ftr > 0
        res = {"ok": ok, "warnings": warn, "sop_numbered": sop, "dataset": str(ds / "dataset.yaml"), "classes": names,
               "images": {"train": ftr, "val": fva, "test": fte},
               "boxes": {"train": ntr, "val": nva, "test": nte}, "seconds": round(time.time() - T0)}
        M["result"] = res
        finish(st)
        report(st, "done" if ok and not warn else "warning",
               f"{ftr} train / {fva} val / {fte} test images" + (f"; {'; '.join(warn)}" if warn else ""), el(st))
        try:                                                # (7 Dec) where each object gets lost, stage by stage
            import timeline as TL
            TL.timeline(base, video, fps, log=lambda s: print(s, flush=True))
        except Exception as e:
            print(f"[TIMELINE] not made: {type(e).__name__}: {e}", flush=True)
        print("[RESULT] " + json.dumps(res), flush=True)
        return res
    except SystemExit as e:
        report(st, "failed", str(e))
        raise
    except Exception as e:
        report(st, "failed", f"{type(e).__name__}: {e}")
        raise


# ── BUTTON 2 ─────────────────────────────────────────────────────────────────────────────────────────────────
AUTO_MIN_PX = 20       # (2 Dec) the smallest objects must be >= ~20 px at the training size: else 960 instead of 640


def auto_imgsz(ds):
    """(2 Dec) the training image size from the dataset itself: 640 unless its SMALL objects (the 10th percentile of
    the boxes' short side, in pixels of a 640 image) fall under AUTO_MIN_PX - then 960 (mouse screws ~19 x 15 px in
    1080p). Box video: 640 px / 60 epochs 4.4 min, mAP50 0.707 vs 960 px / 100 epochs 27.6 min, 0.719"""
    import numpy as np
    short = []
    for t in (ds / "labels" / "train").glob("*.txt"):
        for ln in t.read_text(encoding="utf-8").splitlines():
            v = ln.split()
            if len(v) == 5:
                short.append(min(float(v[3]), float(v[4])))       # fraction of the image side
    if not short:
        return 640
    px = float(np.percentile(short, 10)) * 640
    return 640 if px >= AUTO_MIN_PX else 960


def train_model(name, model_name, base_model="yolov8s", epochs=60, imgsz=0, overfit_protect=True,
                aug_online=None, aug_kinds=None, aug_copies=1, base=None, weights_dir=None):
    """the dataset of build_dataset() -> <weights_dir>/<model_name>.pt (default weights/) ->
    {"weights", "epoch", "test": {...}, ...}. base: the same folder build_dataset used"""
    base = Path(base) if base else DS / name
    P.take_lock(base)
    M = _manifest(base)
    ds = base / "dataset"
    report("load", "running")
    if not (ds / "dataset.yaml").exists() or not M.get("result"):
        report("load", "failed", "no dataset: run 'Detect objects & create dataset' first")
        sys.exit(1)
    if not M["result"].get("ok"):
        report("load", "warning", "the dataset has warnings: " + "; ".join(M["result"].get("warnings", [])))
    names = M["result"]["classes"]
    im = M["result"]["images"]
    if not imgsz or int(imgsz) <= 0:                        # (2 Dec) automatic: 640, or 960 for tiny objects
        imgsz = auto_imgsz(ds)
        print(f"[train] image size {imgsz} px (automatic: from the dataset's smallest objects)", flush=True)
    kinds_ = AUG_KINDS if aug_kinds is None else aug_kinds
    cp = int(aug_copies) if kinds_ else 0
    t_train, _ = train_estimate(im["train"], cp, int(epochs), int(imgsz))
    print("[ESTIMATE] " + json.dumps({"load": 2, "augment": round(2 + 0.08 * im["train"] * cp), "train": t_train,
                                      "pick": 2, "save": round(10 + 0.3 * im["test"])}), flush=True)
    print(f"[TRAINRUN] {ROOT / 'train_runs' / model_name}  epochs={int(epochs)}", flush=True)
    T = time.time()
    report("load", "done", f"{M['result']['images']['train']} train / {M['result']['images']['val']} val / "
           f"{M['result']['images']['test']} test images, {len(names)} classes")
    report("augment", "running")
    T = time.time()
    work = base / f"train_{model_name}" / "data"
    shutil.rmtree(work.parent, ignore_errors=True)
    shutil.copytree(ds, work)                               # the dataset itself is never changed
    y = (work / "dataset.yaml").read_text(encoding="utf-8").splitlines()
    y = [f"path: {work.resolve().as_posix()}" if ln.startswith("path:") else ln for ln in y]
    (work / "dataset.yaml").write_text("\n".join(y) + "\n", encoding="utf-8")
    kinds = AUG_KINDS if aug_kinds is None else aug_kinds
    online = AUG_ONLINE if aug_online is None else aug_online
    if kinds and aug_copies:
        P.augment_all(work, names, kinds, copies=int(aug_copies))
    report("augment", "done", f"online: {', '.join(online) or 'none'}; saved copies: "
           + (f"{aug_copies} x ({', '.join(kinds)})" if kinds and aug_copies else "none") + " (train split only)",
           time.time() - T)
    report("train", "running", f"{base_model}, up to {epochs} epochs, {imgsz} px")
    T = time.time()
    patience = 30 if overfit_protect else int(epochs)
    bs = 16 if int(imgsz) <= 640 else 8 if int(imgsz) <= 960 else 4          # (2 Dec) 1280 px on an 8 GB GPU: 4
    run = P.train(work / "dataset.yaml", model_name, int(epochs), int(imgsz), bs,
                  patience=patience, online=online, model=base_model)
    t_tr = time.time() - T
    n_ep = max(1, sum(1 for _ in open(run / "results.csv")) - 1) if (run / "results.csv").exists() else int(epochs)
    _learn("train_epoch", train_estimate(im["train"], cp, n_ep, int(imgsz))[1], t_tr)
    report("train", "done", f"{n_ep} epochs" + (" (early stop: 30 without improvement)" if overfit_protect and
                                                n_ep < int(epochs) else ""), t_tr)
    report("pick", "running")
    T = time.time()
    best = P.pick_balanced(run) if overfit_protect else P.pick_balanced(run, map_keep=0.0)
    report("pick", "done", f"epoch {best['epoch']}: val loss {best['val_loss']:.3f}, gap {best['gap']:+.3f}, "
           f"mAP50 {best['mAP50']:.3f}", time.time() - T)
    report("save", "running")
    T = time.time()
    wd = Path(weights_dir) if weights_dir else ROOT / "weights"
    wd.mkdir(parents=True, exist_ok=True)
    dst = wd / f"{model_name}.pt"
    shutil.copy(best["file"], dst)
    for p in (run / "weights").glob("epoch*.pt"):
        p.unlink()
    from ultralytics import YOLO
    test = {}
    if M["result"]["images"]["test"]:                       # held-out frames: never trained on, never picked on
        m = YOLO(str(dst)).val(data=str(work / "dataset.yaml"), split="test", imgsz=int(imgsz), verbose=False,
                               plots=False, project=str(run), name="test", exist_ok=True)
        test = {"precision": round(float(m.box.mp), 3), "recall": round(float(m.box.mr), 3),
                "mAP50": round(float(m.box.map50), 3), "mAP50-95": round(float(m.box.map), 3)}
    best.update(weights=str(dst), classes=names, run=str(run), base_model=base_model, test=test)
    (base / f"model_{model_name}.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
    P.training_chart(best, base / f"training_{model_name}.png")
    report("save", "done", f"{dst.name}" + (f"; test split: P {test['precision']} R {test['recall']} "
                                            f"mAP50 {test['mAP50']}" if test else ""), time.time() - T)
    out = {"weights": str(dst), "epoch": best["epoch"], "test": test, "chart": str(base / f"training_{model_name}.png")}
    print("[RESULT] " + json.dumps(out), flush=True)
    return out


detect_objects = build_dataset          # (1 Dec) the names the application / train.py use
train_detector = train_model


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dataset", help="BUTTON 1: detect objects & create the dataset")
    w = sub.add_parser("words", help="(SAM 3) better words for the objects, from the SOP and the video")
    w.add_argument("--video", required=True)
    w.add_argument("--sop-file", required=True)
    w.add_argument("--name", required=True)
    d.add_argument("--video", required=True)
    d.add_argument("--sop")
    d.add_argument("--sop-file")
    d.add_argument("--name", required=True)
    d.add_argument("--primary", default="wevisone_2b", choices=list(DD.DETECTORS) + list(PRIMARY_EXTRA))
    d.add_argument("--fallback", default="wedetect_l", help="'' = none")
    d.add_argument("--fps", type=float, default=5.0)
    d.add_argument("--every", type=int, default=10)
    d.add_argument("--repair-model", default="yolov8s", choices=list(P.BASE_MODELS))
    d.add_argument("--force", action="store_true", help="make everything again (no cache)")
    d.add_argument("--base", help="the folder for everything (default outputs/_dataset/<name>)")
    d.add_argument("--identity", action="store_true", help="(7 Dec) object identity stage (ref_identity.py)")
    d.add_argument("--identity-cfg", default="", help="JSON: ref_identity.SETTINGS keys to change")
    t = sub.add_parser("train", help="BUTTON 2: train the detection model on the dataset")
    t.add_argument("--name", required=True)
    t.add_argument("--model-name", required=True)
    t.add_argument("--base-model", default="yolov8s", choices=list(P.BASE_MODELS))
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--imgsz", type=int, default=0, help="0 = automatic (640, or 960 when the objects are tiny)")
    t.add_argument("--no-overfit-protection", action="store_true")
    t.add_argument("--aug-online", default=",".join(AUG_ONLINE))
    t.add_argument("--aug-kinds", default=",".join(AUG_KINDS))
    t.add_argument("--aug-copies", type=int, default=1)
    t.add_argument("--base", help="the folder build_dataset used (default outputs/_dataset/<name>)")
    t.add_argument("--weights-dir", help="where the .pt goes (default weights/)")
    a = ap.parse_args()
    if a.cmd == "words":
        import sam3_dataset
        sam3_dataset.find_words(a.video, Path(a.sop_file).read_text(encoding="utf-8"), DS / a.name)
        return
    if a.cmd == "dataset":
        sop = a.sop or Path(a.sop_file).read_text(encoding="utf-8")
        fb = a.fallback if a.fallback and a.fallback in DD.DETECTORS else None
        r = build_dataset(a.video, sop, a.name, a.primary, fb, a.fps, a.every, a.repair_model, force=a.force,
                          base=a.base, identity=a.identity,
                          identity_cfg=json.loads(a.identity_cfg) if a.identity_cfg else None)
        sys.exit(0 if r.get("ok") else 2)
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    train_model(a.name, a.model_name, a.base_model, a.epochs, a.imgsz, not a.no_overfit_protection,
                split(a.aug_online), split(a.aug_kinds), a.aug_copies, base=a.base, weights_dir=a.weights_dir)


if __name__ == "__main__":
    main()
