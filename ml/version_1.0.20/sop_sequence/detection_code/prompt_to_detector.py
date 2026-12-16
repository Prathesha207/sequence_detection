"""prompt_to_detector.py - SOP prompt + video -> objects -> LLMDet -> SAM2 checks -> SAM2 tracks -> dataset ->
YOLO11s. Standalone (not part of app.py). Runs in the groundedsam env.  Window: prompt_to_detector_gui.py
(23 Nov: LLMDet + SAM2 only. Grounding DINO / OWLv2 / YOLO-World / YOLOE and the SAM3-only path were removed;
 copies in old_versions/2026-11-23_before_llmdet_only/)

  1. objects   numbered SOP steps -> the noun phrases around each step's prepositions ('insert THE BATTERY into
               THE MOUSE'); '(name)' in a step forces the name; --classes "a, b, c" overrides the list.
  2. detect    LLMDet looks for every object in every frame (text only): llmdet = large, llmdet_b = base;
               both = two opinions (consensus seeds, re-seeding).
               Inside one detector: one box = one object (the higher score wins); boxes > half the image dropped.
  3. SAM       SAM2 (image) turns each detector's best box per frame into a mask -> a tight box + SAM's own quality
               score.  conf = detector score (on that detector's own scale, 0..1) x SAM quality.
  4. check     per object and detector: found in % of frames, agrees (IoU > 0.5) with another detector, SAM
               quality, Q = mean conf x (0.3 + 0.7 agree).  The best Q is chosen (change it in choice.json / the
               window).  Seeds = frames where detectors AGREE (consensus), else the chosen detector's best frames.
  5. track     SAM2 (video) follows each object from its seeds; its life = first .. last frame where a detector
               agrees; per-frame flags (tracker alone, detector sees it elsewhere, same box, jumps); verdicts
               OK / WEAK / BAD / MISSING; AnyLabeling JSON (flag needs_check) + crops sheet.
  6. train     YOLO dataset (val = time blocks, BAD / MISSING left out) -> YOLO11s -> balanced checkpoint
               (lowest val_loss + |val_loss - train_loss|) -> weights/<name>.pt

  KEY FRAMES (27 Nov) - the way to go when LLMDet misses objects or they appear later:
  python prompt_to_detector.py --stage first --every 10 --video V.mp4 --prompt "..." --name N
                 LLMDet-L + SAM2 on every 10th labelled frame + the last -> first/first.json + first/kf_*.json;
                 fix them in the window (Frames (edit)); an object not boxed = not on that frame
  python prompt_to_detector.py --stage track --name N --video V.mp4
                 SAM2 seeded from EVERY checked key frame; cut where the key frames on both sides lack the object

  python prompt_to_detector.py --stage detect --video V.mp4 --prompt "1. ... 2. ..." --name N   (1-4, then stop)
  python prompt_to_detector.py --stage track  --name N        (5, uses detect/ + choice.json)
  python prompt_to_detector.py --stage all    --video ... --prompt ... --name N [--no-train]
  python prompt_to_detector.py --from-labels DIR --name N     (6 only, from corrected AnyLabeling labels)
  --compare GT_DIR   score the auto labels against hand-checked AnyLabeling labels of the same frames
"""
import argparse
import csv
import difflib
import json
import re
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def app_detection_config() -> dict:
    """the "detection" settings: the package's training/config.json, then the APPLICATION's own config.json on top
    ($SOP_SEQUENCE_CONFIG, set by sop_sequence's train(config=...) / detect_objects(config=...) / --config)"""
    import os
    out = {}
    for p in (str(ROOT.parent / "training" / "config.json"), os.environ.get("SOP_SEQUENCE_CONFIG", "").strip()):
        if not p or not Path(p).is_file():
            continue
        try:
            out.update(json.loads(Path(p).read_text(encoding="utf-8-sig")).get("detection") or {})
        except Exception:
            pass
    return out


_APP_DET = app_detection_config()
SAM_ROOT = Path(_APP_DET.get("sam2_root") or Path.home() / ".cache/autodistill/segment_anything_2/segment-anything-2")
# (10 Dec) where the SAM 2 files are: config.json "detection" -> "sam2_folder" (not set: the folder below). A file
# that is not there yet is downloaded into it. The old key "sam2_checkpoint" (one file's path) still works
SAM_DIR = Path(_APP_DET.get("sam2_folder") or Path.home() / ".cache/sop_sequence/sam2")
SAM_CKPT = str(_APP_DET.get("sam2_checkpoint") or SAM_DIR / "sam2.1_hiera_large.pt")
_SAM_WEB = "https://dl.fbaipublicfiles.com/segment_anything_2/"
SAM_URLS = {"sam2.1_hiera_large.pt": _SAM_WEB + "092824/sam2.1_hiera_large.pt",
            "sam2_hiera_small.pt": _SAM_WEB + "072824/sam2_hiera_small.pt",
            "sam2_hiera_tiny.pt": _SAM_WEB + "072824/sam2_hiera_tiny.pt"}


def sam_file(path) -> str:
    """the SAM 2 checkpoint at this path; not there yet -> downloaded once"""
    p = Path(path)
    if p.is_file():
        return str(p)
    url = SAM_URLS.get(p.name)
    if not url:
        raise FileNotFoundError(f"SAM 2 file not found: {p} (config \"sam2_folder\")")
    import urllib.request
    p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_name(p.name + ".part")                # a broken download is never taken for the file
    print(f"[setup] downloading {p.name} (only the first time) -> {p.parent}", flush=True)
    try:
        urllib.request.urlretrieve(url, part)
    except Exception as e:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"cannot download {p.name} from {url}: {e}")
    part.replace(p)
    return str(p)


SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
YOLO_BASE = ROOT / "outputs/_dataset/yolo11s.pt"
# (1 Dec) the detector trained: name -> (architecture yaml or None, pretrained weights). P2 = an extra stride-4 head
# for tiny parts (screws); its new head starts untrained, the rest from yolov8s.pt
BASE_MODELS = {"yolo11s": (None, "yolo11s.pt"), "yolov8s": (None, "yolov8s.pt"), "yolov8m": (None, "yolov8m.pt"),
               "yolov8s-p2": ("yolov8s-p2.yaml", "yolov8s.pt")}
INCOMPLETE = {}     # frame -> {class}: the object is there but its label was dropped (written to the label JSON)
DETECTORS = {"llmdet": "LLMDet-L", "llmdet_b": "LLMDet-B"}
THR = {"llmdet": 0.15, "llmdet_b": 0.15}
TRACK_ONLY = "track only"       # choice: SAM2 follows the first-frame box alone, no detector box mixed in
# general detection guards (every video):
MAX_FRAME_SHARE = 0.30          # a part box over 30 % of the frame is the table / the whole sheet, not the part
SEED_AREA = (0.15, 4.0)         # a box 0.15-4x its checked first-frame box (4x: a thin part turned 45 degrees)
MIN_Q = 0.25                    # best detector Q below this: the text detector does not know the part -> track only
RECOVER = True                  # DINOv2 search for a part where its SAM2 track lost it (first-frame crop = exemplar)
RECOVER_MIN_GAP = 6             # only gaps of >= 6 frames are searched
RECOVER_MAX = 4                 # at most 4 recovered seeds per part
RECOVER_COARSE = 1200           # candidate boxes per gap, coarse grid (fixed budget: seconds, not hours)
RECOVER_FINE = 300              # candidate boxes around the best coarse one
# LLMDet (MM-Grounding-DINO trained with an LLM, iSEE-Laboratory): model id, input short side. Large at 640 px:
# ~0.9 s/frame for 6 objects, 5 GB; base at 800 px: ~0.5 s/frame, 2 GB (fp16 weights + autocast, 8 GB GPU).
LLMDET = {"llmdet": ("iSEE-Laboratory/llmdet_large", 640), "llmdet_b": ("iSEE-Laboratory/llmdet_base", 800)}

# ── 1. objects from the SOP ─────────────────────────────────────────────────────────────────────────────────
VERBS = set("""put place insert install attach fit close open press slide push pull remove take pick mount screw
unscrew tighten loosen connect disconnect plug unplug add move lift turn rotate check inspect seal fold unfold apply
align hold drop pack unpack assemble cover secure fasten lay set get use grab return position load unload fill empty
wrap tape stick snap clip hang carry bring lower raise flip tilt fix glue join mark cut peel""".split())
LEAD = {"first", "then", "next", "finally", "now", "carefully", "gently", "and", "also", "please"}
STOP = {"the", "a", "an", "its", "their", "his", "her", "this", "that", "these", "those", "it", "them", "some",
        "each", "all", "down", "up", "out", "off", "away", "together", "properly", "fully", "firmly", "again"}
PLACE = {"bottom", "top", "side", "left", "right", "front", "rear", "middle", "center", "centre", "place",
         "position", "way", "table", "workbench", "bench", "desk", "hand", "hands", "operator", "end", "edge",
         "inside", "outside", "area", "spot", "corner"}
SPLIT = re.compile(r"\b(?:into|onto|inside|in|on|at|to|from|with|and|under|over|of|then|so|until|for|by|near|"
                   r"next|beside|toward|towards|through)\b|[,;]")
STATE = {"open", "opened", "closed", "close", "empty", "full", "filled", "sealed", "unsealed", "assembled",
         "folded", "unfolded", "packed", "unpacked", "finished"}


def sop_steps(prompt):
    """the numbered steps '1. ... 2. ...' in order -> list of step texts"""
    seq, want = [], 1
    for m in re.finditer(r"(?<![\w.])(\d{1,2})[.)]\s+", prompt):
        if int(m.group(1)) == want:
            seq.append(m)
            want += 1
    out = []
    for i, m in enumerate(seq):
        t = prompt[m.end(): seq[i + 1].start() if i + 1 < len(seq) else len(prompt)]
        t = re.split(r"\.\s+[A-Z]|\.\s*$", t)[0]            # stop at the end of the sentence
        out.append(t.strip(" ,;."))
    return out


def step_objects(text):
    br = re.findall(r"\(([^)]+)\)", text)
    if br:
        return [" ".join(re.findall(r"[a-z0-9]+", b.lower().replace("_", " "))) for b in br]
    out = []
    for ph in SPLIT.split(text.lower()):
        w = re.findall(r"[a-z][a-z\-]*", ph)
        while w and w[0] in LEAD:
            w = w[1:]
        if w and w[0] in VERBS:                             # one leading verb ('insert the battery')
            w = w[1:]
        w = [x for x in w if x not in STOP]
        if not w or (len(w) == 1 and w[0] in PLACE):
            continue
        out.append(" ".join(w[-3:]))
    return out


STATE_VERB = {"open": "open", "opened": "open", "close": "closed", "closed": "closed", "shut": "closed",
              "seal": "sealed", "fold": "folded", "unfold": "unfolded", "fill": "full", "empty": "empty"}


def _state_root(w):
    return STATE_VERB.get(w, w).rstrip("ed").rstrip("e")      # 'close' / 'closed' -> 'clos', 'open' -> 'open'


def bare_state_objects(steps, per):
    """(30 Nov, every SOP) 'Open the box' / 'Close the box' gave the bare object 'box' next to 'open box' and
    'close box': ONE physical object in two states, so a bare head noun with state-qualified classes of the same head
    is not a class of its own. A step whose verb is a state verb becomes that state ('close the box' -> 'closed box',
    or the SOP's own spelling 'close box'); any other step names the object in its current state (dropped)."""
    allo = [o for objs in per for o in objs]
    heads = {}
    for o in allo:
        w = o.split()
        if len(w) > 1 and set(w[:-1]) & STATE:
            heads.setdefault(w[-1], []).append(o)
    if not heads:
        return per
    out = []
    for text, objs in zip(steps, per):
        lw = re.findall(r"[a-z]+", text.lower())
        verb = next((w for w in lw if w not in LEAD), "")
        new = []
        for o in objs:
            if o in heads:                                  # the bare noun
                st = STATE_VERB.get(verb)
                if st:
                    same = [c for c in heads[o] if _state_root(c.split()[0]) == _state_root(st)]
                    o = same[0] if same else f"{st} {o}"
                else:
                    continue
            if o not in new:
                new.append(o)
        out.append(new)
    return out


def objects_from_prompt(prompt):
    steps = sop_steps(prompt)
    per = bare_state_objects(steps, [step_objects(s) for s in steps])
    seen = []
    for objs in per:
        for o in objs:
            if o not in seen:
                seen.append(o)
    return steps, per, seen


def state_pairs(classes):
    """classes with the same head noun and a state word ('open box' -> 'closed box'), in mention order"""
    pairs = []
    for i, a in enumerate(classes):
        for b in classes[i + 1:]:
            wa, wb = a.split(), b.split()
            if wa[-1] == wb[-1] and wa != wb and (set(wa[:-1]) | set(wb[:-1])) & STATE:
                pairs.append((a, b))
    return pairs


# ── helpers ─────────────────────────────────────────────────────────────────────────────────────────────────
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def cname(c):
    return c.replace(" ", "_")


def log(s):
    print(s, flush=True)


def free_gpu():
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()


def read_frames(video, fps):
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / fps)) if fps else 1
    frames, times, i = [], [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
            times.append(round(i / vfps, 3))
        i += 1
    return frames, times, vfps, step


def keep(boxes, W, H, max_frac=0.5):
    """clip to the image, drop tiny and > max_frac boxes, top 5 by score"""
    out = []
    for b in boxes:
        x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(W - 1, b[2]), min(H - 1, b[3])
        if x2 - x1 > 3 and y2 - y1 > 3 and (x2 - x1) * (y2 - y1) <= max_frac * W * H:
            out.append([x1, y1, x2, y2, b[4]])
    return sorted(out, key=lambda b: -b[4])[:5]


# ── 2. the detectors (each returns dets[c][k] = [[x1, y1, x2, y2, score], ...]) ─────────────────────────────
def det_llmdet(frames, classes, kind):
    """LLMDet: all objects in ONE prompt per frame (its text labels say which object each box is)"""
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    mid, edge = LLMDET[kind]
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(mid, dtype=torch.float16).to("cuda").eval()
    H, W = frames[0].shape[:2]
    size = {"shortest_edge": edge, "longest_edge": int(edge * 1333 / 800)}
    # one box gets ONE name inside a prompt, so 'open box' would always win over 'closed box': the later member
    # of each state pair gets a pass of its own
    later = {b for _, b in state_pairs(classes)}
    prompts = [[c for c in classes if c not in later]] + [[c] for c in classes if c in later]
    dets = {c: [] for c in classes}
    for k, f in enumerate(frames):
        pil = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        per = {c: [] for c in classes}
        for pr in prompts:
            inp = proc(images=pil, text=[pr], return_tensors="pt", size=size).to("cuda")
            inp["pixel_values"] = inp["pixel_values"].half()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                out = model(**inp)
            out.logits, out.pred_boxes = out.logits.float(), out.pred_boxes.float()
            r = proc.post_process_grounded_object_detection(out, threshold=THR[kind], target_sizes=[(H, W)],
                                                            text_labels=[pr])[0]
            for b, s, l in zip(r["boxes"], r["scores"], r["text_labels"]):
                if l in pr:                                 # '' = the box matched no whole object name
                    per[l].append([*b.tolist(), float(s)])
        for c in classes:
            dets[c].append(keep(per[c], W, H))
        progress(kind, k, len(frames))
    del model
    return dets


_T0 = {}


def progress(name, k, n):
    if k == 0:
        _T0[name] = time.time()
    if k % 10 == 0 or k == n - 1:
        log(f"[2 detect] {name}: frame {k + 1}/{n}  ({time.time() - _T0[name]:.0f} s)")


def resolve(dets, classes, N):
    """inside ONE detector, per frame: all boxes of all objects by score; a box of another object overlapping
    (IoU > 0.6) an accepted one is dropped -> the best remaining box per object (or None)"""
    best = {c: [None] * N for c in classes}
    for k in range(N):
        allb = sorted(((b[4], c, b) for c in classes for b in dets[c][k]), key=lambda x: -x[0])
        kept = []
        for s, c, b in allb:
            if all(c2 == c or iou(b, b2) <= 0.6 for c2, b2 in kept):
                kept.append((c, b))
                if best[c][k] is None:
                    best[c][k] = b
    return best


# ── 3. SAM (image) refines every detector's box ─────────────────────────────────────────────────────────────
def sam_refine(frames, best):
    """best[d][c][k] = raw box -> R[d][c][k] = [x1, y1, x2, y2, score, sam_q] (tight box from the mask)"""
    import torch
    sys.path.insert(0, str(SAM_ROOT))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor(build_sam2(SAM_CFG, sam_file(SAM_CKPT), device="cuda"))
    R = {d: {c: [None] * len(frames) for c in best[d]} for d in best}
    t0 = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k, f in enumerate(frames):
            jobs = [(d, c, best[d][c][k]) for d in best for c in best[d] if best[d][c][k] is not None]
            if not jobs:
                continue
            pred.set_image(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            masks, scores, _ = pred.predict(box=np.array([b[:4] for _, _, b in jobs], np.float32),
                                            multimask_output=False)
            masks = np.asarray(masks).reshape(len(jobs), -1, *f.shape[:2])[:, 0]
            scores = np.asarray(scores, np.float32).reshape(len(jobs), -1)[:, 0]
            for (d, c, b), m, q in zip(jobs, masks, scores):
                ys, xs = np.nonzero(m > 0)
                rb = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] if len(xs) > 50 else None
                if rb is None or iou(rb, b) < 0.3:          # SAM grabbed something else: keep the box, lower q
                    rb, q = b[:4], float(q) * 0.5
                R[d][c][k] = [*rb, b[4], float(q)]
            if k % 20 == 0 or k == len(frames) - 1:
                log(f"[3 SAM] frame {k + 1}/{len(frames)}  ({time.time() - t0:.0f} s)")
    del pred
    return R


# ── 4. check the detectors against each other ───────────────────────────────────────────────────────────────
def normalise(R, classes, N):
    """conf = score on the detector's own scale (score / its 95th percentile, max 1) x SAM quality"""
    for d in R:
        allv = [R[d][c][k][4] for c in classes for k in range(N) if R[d][c][k]]
        p95 = float(np.percentile(allv, 95)) if allv else 1.0
        for c in classes:
            for k in range(N):
                r = R[d][c][k]
                if r:
                    r[6:] = [round(min(1.0, r[4] / max(p95, 1e-6)) * r[5], 4)]
    return R


def drop_implausible(R, classes, N, W, H, first):
    """A detector box that cannot be the part: over MAX_FRAME_SHARE of the frame (LLMDet put 'refill' on the whole
    sheet of paper), or far from the size of the part's checked first-frame box. Dropped before the detectors are
    compared, so a detector is not rewarded for finding the table."""
    n = {}
    for d in R:
        for c in classes:
            a0 = area(first[c][1]) if c in first else None
            for k in range(N):
                r = R[d][c][k]
                if not r:
                    continue
                a = area(r[:4])
                if a > MAX_FRAME_SHARE * W * H or (a0 and not SEED_AREA[0] <= a / max(1.0, a0) <= SEED_AREA[1]):
                    R[d][c][k] = None
                    n[(d, c)] = n.get((d, c), 0) + 1
    for (d, c), v in n.items():
        log(f"[4 check] {d} / {c}: {v} implausible box(es) dropped (too big for the frame or not its first-frame size)")
    return R


def compare_detectors(R, classes, N):
    """-> table[c][d] = {found, agree, sam, Q}, choice[c], consensus[c][k] = (votes, box, conf)"""
    ds = list(R)
    table, choice, cons = {}, {}, {}
    for c in classes:
        cons[c] = [None] * N
        for k in range(N):
            best = None
            for d in ds:
                r = R[d][c][k]
                if not r:
                    continue
                v = 1 + sum(1 for e in ds if e != d and R[e][c][k] and iou(r, R[e][c][k]) > 0.5)
                if best is None or (v, r[6]) > (best[0], best[2]):
                    best = (v, r[:4], r[6])
            cons[c][k] = best
    for c in classes:
        table[c] = {}
        others = [c2 for c2 in classes if c2 != c]
        for d in ds:
            ks = [k for k in range(N) if R[d][c][k]]
            agr = [any(R[e][c][k] and iou(R[d][c][k], R[e][c][k]) > 0.5 for e in ds if e != d) for k in ks]
            ag = float(np.mean(agr)) if ks and len(ds) > 1 else (1.0 if ks else 0.0)
            # clash: the box sits on ANOTHER object that >= 2 detectors agree on (battery box on the mouse)
            cl = [not agr[i] and any(cons[c2][k] and cons[c2][k][0] >= 2 and iou(R[d][c][k], cons[c2][k][1]) > 0.4
                                     for c2 in others) for i, k in enumerate(ks)]
            clash = float(np.mean(cl)) if ks else 0.0
            conf = float(np.mean([R[d][c][k][6] for k in ks])) if ks else 0.0
            table[c][d] = {"found": round(len(ks) / N, 2), "agree": round(ag, 2), "clash": round(clash, 2),
                           "sam": round(float(np.mean([R[d][c][k][5] for k in ks])), 2) if ks else 0.0,
                           "Q": round(conf * (0.3 + 0.7 * ag) * (1 - clash), 3)}
        choice[c] = max(ds, key=lambda d: table[c][d]["Q"]) if ds else None
    return table, choice, cons


def windows(R, cons, classes, N):
    win = {c: [0, N - 1] for c in classes}
    sc = {c: np.array([cons[c][k][2] * cons[c][k][0] if cons[c][k] else 0.0 for k in range(N)]) for c in classes}
    for a, b in state_pairs(classes):
        d = sc[a] - sc[b]                                   # > 0 where 'a' looks right
        gain = [d[:t].sum() - d[t:].sum() for t in range(1, N)]
        t = int(np.argmax(gain)) + 1
        win[a][1] = min(win[a][1], t - 1)
        win[b][0] = max(win[b][0], t)
        log(f"[4 check] state '{a}' -> '{b}' switch at frame {t}")
    return win


def part_hosts(steps, classes):
    """(27 Nov) the SOP's 'X into / onto / inside / on Y' -> {X: [Y (+ Y's other state)]}: X is a separate part
    until that step is done, so a box of X lying INSIDE Y is Y's own region (the mouse's battery-cover area read as
    'black battery cover') or X already fitted - never where X starts"""
    alias = {**{x: y for x, y in state_pairs(classes)}, **{y: x for x, y in state_pairs(classes)}}
    out = {}
    for st in steps or []:
        objs = [o for o in st.get("objects") or [] if o in classes]
        if len(objs) >= 2 and objs[0] != objs[1] and \
                re.search(r"\b(into|onto|on to|in to|inside|on)\b", str(st.get("text", "")).lower()):
            h = objs[1]
            out.setdefault(objs[0], [])
            out[objs[0]] += [x for x in (h, alias.get(h)) if x and x not in out[objs[0]]]
    return out


def inside_host(bx, k, cons, hosts, frac=0.8):
    """>= frac of the box lies inside a host's box (the detectors' consensus box) on frame k"""
    for h in hosts:
        hb = cons.get(h, [None] * (k + 1))[k] if h in cons else None
        if not hb:
            continue
        hb = hb[1]
        ix = max(0, min(bx[2], hb[2]) - max(bx[0], hb[0]))
        iy = max(0, min(bx[3], hb[3]) - max(bx[1], hb[1]))
        if ix * iy >= frac * max(1.0, area(bx)):
            return True
    return False


def seeds(R, cons, c, src, win, nmax=3, seed_thr=0.35, hosts=()):
    """seed frames for SAM2: detectors agreeing (votes >= 2) first, then the chosen detector's best frames.
    hosts: the objects c is fitted into / onto (part_hosts) - a candidate inside one is not a seed"""
    a, b = win[c]
    if src == "consensus":
        cand = [(cons[c][k][0], cons[c][k][2], k, cons[c][k][1]) for k in range(a, b + 1) if cons[c][k]]
    else:
        cand = [((cons[c][k][0] if cons[c][k] and iou(cons[c][k][1], R[src][c][k]) > 0.5 else 1),
                 R[src][c][k][6], k, R[src][c][k][:4]) for k in range(a, b + 1) if R[src][c][k]]
    if hosts:                                                # (27 Nov) a part STARTS separate from its host:
        outside = [x for x in cand if not inside_host(x[3], x[2], cons, hosts)]
        if outside:                                          # its seed = the EARLIEST candidates outside the host;
            k0 = min(x[2] for x in outside)                  # later ones are look-alikes once it went in (the
            early = [x for x in outside if x[2] <= k0 + max(3, (b - a + 1) // 10)]   # battery f14-22 outside the
            log(f"[5 seeds] {c}: start seed from frames {k0}-{max(x[2] for x in early)} outside "   # mouse were all
                f"{' / '.join(hosts)} ({len(cand) - len(early)} later / inside candidates not used)")  # wrong)
            cand = early                                     # all inside: kept as they are (no seed is worse)
    cand.sort(key=lambda x: (-x[0], -x[1]))
    if not cand:
        return []
    # the usual size: the 10 best candidates; a start seed (few frames, look-alikes among them): the 3 best - the
    # battery f0-2 (both detectors, 0.85) was dropped as 'too small' next to a look-alike at f3-6
    med = float(np.median([area(x[3]) for x in cand[:3 if hosts else 10]]))
    gap = max(3, (b - a + 1) // 8)
    out = []
    for v, s, k, bx in cand:
        if len(out) >= nmax:
            break
        if out and (s < seed_thr or v < cand[0][0]):
            break
        if not 0.4 * med <= area(bx) <= 2.5 * med:
            continue
        if all(abs(k - k2) >= gap for k2, _ in out):
            out.append((k, bx))
    return out


def detector_sheet(path, frames, R, table, choice, classes):
    """rows = objects, columns = detectors; each cell = its 3 best frames (crop + box), chosen cell green"""
    H, W = frames[0].shape[:2]
    ds = list(R)
    cw, ch = 130, 110
    rows = []
    head = np.full((34, 170 + len(ds) * (3 * cw + 12), 3), 255, np.uint8)
    for j, d in enumerate(ds):
        cv2.putText(head, DETECTORS[d], (170 + j * (3 * cw + 12) + 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    rows.append(head)
    for i, c in enumerate(classes):
        lab = np.full((ch + 40, 170, 3), 255, np.uint8)
        cv2.putText(lab, cname(c)[:16], (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[i % 9], 2)
        cv2.putText(lab, f"use: {choice.get(c)}", (6, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cells = [lab]
        for d in ds:
            ks = sorted((k for k in range(len(frames)) if R[d][c][k]), key=lambda k: -R[d][c][k][6])[:3]
            tiles = []
            for k in ks:
                b = R[d][c][k]
                pw, ph = (b[2] - b[0]) * 0.4 + 10, (b[3] - b[1]) * 0.4 + 10
                x1, y1 = int(max(0, b[0] - pw)), int(max(0, b[1] - ph))
                x2, y2 = int(min(W, b[2] + pw)), int(min(H, b[3] + ph))
                t = frames[k][y1:y2, x1:x2].copy()
                cv2.rectangle(t, (int(b[0]) - x1, int(b[1]) - y1), (int(b[2]) - x1, int(b[3]) - y1), COLORS[i % 9], 3)
                t = cv2.resize(t, (cw - 4, ch - 4))
                cv2.putText(t, f"f{k} {b[6]:.2f}", (3, ch - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)
                tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
            while len(tiles) < 3:
                tiles.append(np.full((ch, cw, 3), 200, np.uint8))
            t = table[c][d]
            info = np.full((40, 3 * cw, 3), 255, np.uint8)
            cv2.putText(info, f"Q {t['Q']:.2f}  found {t['found']:.0%}  agree {t['agree']:.0%}  sam {t['sam']:.2f}",
                        (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cell = np.vstack([np.hstack(tiles), info])
            col = (40, 170, 40) if choice.get(c) == d else (235, 235, 235)
            cells.append(cv2.copyMakeBorder(cell, 0, 0, 6, 6, cv2.BORDER_CONSTANT, value=col))
        rows.append(cv2.copyMakeBorder(np.hstack(cells), 0, 6, 0, 0, cv2.BORDER_CONSTANT, value=(220, 220, 220)))
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])


# ── 5. SAM2 tracking ────────────────────────────────────────────────────────────────────────────────────────
MASK_AREA = {}      # MASK_AREA[class][frame] = SAM2 mask pixels of the last track() (rotation-free size)


def track(frames, seedmap, win, tmp):
    import torch
    shutil.rmtree(tmp, ignore_errors=True)                  # a stopped run leaves its frames: SAM2 would read
    tmp.mkdir(parents=True, exist_ok=True)                  # them too (828 old frames + 138 new: 6x slower)
    for k, f in enumerate(frames):
        cv2.imwrite(str(tmp / f"{k:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sys.path.insert(0, str(SAM_ROOT))
    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor(SAM_CFG, sam_file(SAM_CKPT), device="cuda")
    H, W = frames[0].shape[:2]
    boxes = {c: {} for c in seedmap}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for c, sd in seedmap.items():
            if not sd:
                continue
            st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=True)
            MASK_AREA[c] = {}
            for k, bx in sd:
                pred.add_new_points_or_box(st, frame_idx=k, obj_id=1, box=np.array(bx, np.float32))
            a, b = win[c]
            first = min(k for k, _ in sd)
            for rev in (False, True):
                for fi, _, logits in pred.propagate_in_video(st, start_frame_idx=first, reverse=rev):
                    if not a <= fi <= b:
                        continue
                    m = (logits[0, 0] > 0).cpu().numpy()
                    if m.sum() < max(200, 1e-4 * W * H):
                        continue
                    ys, xs = np.nonzero(m)
                    boxes[c][fi] = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
                    MASK_AREA.setdefault(c, {})[fi] = int(len(xs))
            pred.reset_state(st)
            MASK_AREA[c] = {k: v for k, v in MASK_AREA.get(c, {}).items() if k in boxes[c]}
            log(f"[5 track] {c}: seeds at frames {[k for k, _ in sd]} -> {len(boxes[c])} frames")
    del pred
    shutil.rmtree(tmp, ignore_errors=True)
    return boxes


def _segment(F, m, minlen=3):
    """split a sequence of feature vectors into m segments (least within-segment spread) -> cut indices"""
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    n = len(F)
    cs = np.vstack([np.zeros(F.shape[1]), np.cumsum(F, 0)])
    cq = np.concatenate([[0.0], np.cumsum((F ** 2).sum(1))])
    cost = lambda a, b: cq[b] - cq[a] - ((cs[b] - cs[a]) ** 2).sum() / (b - a)
    D = np.full((m + 1, n + 1), np.inf)
    Pp = np.zeros((m + 1, n + 1), int)
    D[0, 0] = 0
    for s in range(1, m + 1):
        for b in range(s * minlen, n + 1):
            for a in range((s - 1) * minlen, b - minlen + 1):
                v = D[s - 1, a] + cost(a, b)
                if v < D[s, b]:
                    D[s, b], Pp[s, b] = v, a
    cuts, b = [], n
    for s in range(m, 0, -1):
        b = Pp[s, b]
        cuts.append(b)
    return sorted(cuts)[1:]


def state_steps(steps, a, b, classes):
    """SOP steps acting on the object in state a (before b appears) and in state b -> (n_a, n_b)"""
    def has(st, c):
        return any(set(o.split()) <= set(c.split()) or o == c for o in st.get("objects") or [])
    na = nb = 0
    for st in steps or []:
        if has(st, b):
            nb += 1
        elif has(st, a) and nb == 0:
            na += 1
    return na, max(nb, 1)


def appearance_switch(frames, bx, n_a, n_b):
    """where a tracked object changes STATE (open box -> closed box). A text detector cannot tell the states
    apart (LLMDet called the closed box 'open box' in most frames). The object's look (DINOv2-B embedding of its
    crop) changes once per SOP step acting on it: n_a steps in state a, then n_b in state b -> split the track
    into n_a + n_b changes; the switch is change number n_a + 1. Packing_box: steps 3 | 4, 5 -> [43, 53, 73],
    switch f53 (hand labels f54; LLMDet scores gave f73)."""
    import timm
    import torch
    from PIL import Image
    ks = sorted(bx)
    m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).cuda().eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))
    F = []
    with torch.no_grad():
        for i in range(0, len(ks), 16):
            batch = []
            for k in ks[i:i + 16]:
                x1, y1, x2, y2 = [int(v) for v in bx[k]]
                crop = frames[k][max(0, y1):y2 + 1, max(0, x1):x2 + 1]
                batch.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
            F.append(m(torch.stack(batch).cuda()).float().cpu().numpy())
    del m
    F = np.concatenate(F)
    n = n_a + n_b
    while n > 1 and len(ks) < (n + 1) * 3:
        n -= 1
    cuts = _segment(F, n + 1)
    i = min(n_a, len(cuts) - 1)
    return ks[cuts[i]], [ks[c] for c in cuts]


def _grid(cx, cy, rad, shapes, budget, W, H):
    """candidate boxes of the given (w, h) shapes centred on an n x n grid within +-rad of (cx, cy), at most
    `budget` in all, inside the frame"""
    n = max(3, int((budget / max(1, len(shapes))) ** 0.5))
    offs = np.linspace(-rad, rad, n)
    out = []
    for bw, bh in shapes:
        if bw <= 6 or bh <= 6:
            continue
        for dy in offs:
            for dx in offs:
                x1, y1 = cx + dx - bw / 2, cy + dy - bh / 2
                if x1 >= 0 and y1 >= 0 and x1 + bw < W and y1 + bh < H:
                    out.append([x1, y1, x1 + bw, y1 + bh])
    return out


def recover_seeds(frames, boxes, forced, win, classes):
    """Where SAM2 LOST a part with a checked first-frame box (a gap of >= RECOVER_MIN_GAP frames), look for it
    by its LOOK: DINOv2-B embedding of the first-frame crop (and of the last tracked crop) against windows of
    the part's size near where it was last seen. The threshold comes from the part's own track (0.85 x the median
    similarity of tracked frames), so no fixed number per video. A match becomes a new SAM2 seed; a part really
    hidden (spring inside the pen) finds no match that close. -> {class: [(frame, box)]}"""
    import timm
    import torch
    from PIL import Image
    N = len(frames)
    H, W = frames[0].shape[:2]
    jobs = {}
    for c in classes:
        if c not in forced or not boxes.get(c):
            continue
        a, b = win.get(c, [0, N - 1])
        tb = boxes[c]
        miss = [k for k in range(a, b + 1) if k not in tb]
        runs, s = [], None
        for i, k in enumerate(miss):                         # runs of consecutive missing frames
            if s is None:
                s = k
            if i == len(miss) - 1 or miss[i + 1] != k + 1:
                if k - s + 1 >= RECOVER_MIN_GAP:
                    runs.append((s, k))
                s = None
        if runs:
            jobs[c] = sorted(runs, key=lambda r: r[0] - r[1])[:RECOVER_MAX]   # the longest gaps first
    if not jobs:
        return {}
    m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).cuda().eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))

    def emb(k, bxs):
        out = []
        for i in range(0, len(bxs), 64):
            batch = []
            for x1, y1, x2, y2 in bxs[i:i + 64]:
                crop = frames[k][int(max(0, y1)):int(min(H, y2 + 1)), int(max(0, x1)):int(min(W, x2 + 1))]
                batch.append(tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
            with torch.no_grad():
                f = m(torch.stack(batch).cuda()).float()
            out.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        return np.concatenate(out)

    out = {}
    for c, runs in jobs.items():
        k0, b0 = forced[c]
        tb = boxes[c]
        ref = emb(k0, [b0])
        tk = sorted(tb)
        samp = tk[:: max(1, len(tk) // 12)][:12]
        own = np.concatenate([emb(k, [tb[k]]) for k in samp]) @ ref[0]
        thr = max(0.5, 0.85 * float(np.median(own)))
        add = []
        for s, e in runs:
            k = (s + e) // 2
            near = [j for j in tk if j < s] or [j for j in tk if j > e]
            if not near:
                continue
            j = max(near) if max(near) < s else min(near)
            p = tb[j]
            refs = np.vstack([ref, emb(j, [p])])
            w, h = p[2] - p[0], p[3] - p[1]
            cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
            diag = (w * w + h * h) ** 0.5
            # (27 Nov) COARSE-TO-FINE, a fixed budget per gap: a grid of at most RECOVER_COARSE boxes (both
            # orientations, two sizes) within a radius capped at a quarter of the frame, then RECOVER_FINE boxes
            # around the best one. The old fixed stride (1/3 of the SHORT side) gave ~10 000 crops for a thin
            # part (the screwdriver) - hours per gap.
            shapes = [(sw * sc, sh * sc) for sw, sh in ((w, h), (h, w)) for sc in (0.85, 1.15)]
            rad = min(1.5 * diag, 0.25 * max(W, H))
            cand = _grid(cx, cy, rad, shapes, RECOVER_COARSE, W, H)
            if not cand:
                continue
            sim = (emb(k, cand) @ refs.T).max(1)
            i = int(np.argmax(sim))
            b0 = cand[i]
            step = 2 * rad / max(1.0, (RECOVER_COARSE / len(shapes)) ** 0.5 - 1)
            fine = _grid((b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2, step, shapes, RECOVER_FINE, W, H)
            if fine:
                fs = (emb(k, fine) @ refs.T).max(1)
                if fs.max() > sim[i]:
                    cand, sim, i = fine, fs, int(np.argmax(fs))
            if sim[i] >= thr:
                add.append((k, [float(v) for v in cand[i]]))
                log(f"[5 recover] {c}: f{k} found by look (similarity {sim[i]:.2f} >= {thr:.2f}; gap f{s}-{e})")
            else:
                log(f"[5 recover] {c}: f{s}-{e} not found by look (best {sim[i]:.2f} < {thr:.2f}): left unlabelled")
        if add:
            out[c] = add
    del m
    return out


def flag_classes(f):
    """'open box: box jumps' -> {'open box'};  'mouse / battery: same box' -> {'mouse', 'battery'}"""
    return {x.strip() for x in f.split(":")[0].split(" / ")}


def parts_of(steps, classes):
    """(part, host) pairs from the SOP: 'fit THE COVER onto THE MOUSE' -> (cover, mouse). A step's object names
    the class that has all its words (renamed in the list: 'battery cover' -> 'black battery cover')"""
    def to_class(o):
        if o in classes:
            return o
        m = [c for c in classes if set(o.split()) <= set(c.split())]
        return min(m, key=len) if m else None
    out = set()
    for st in steps or []:
        o = [to_class(x) for x in st.get("objects") or []]
        if len(o) >= 2 and o[0] and o[1] and o[0] != o[1]:
            out.add((o[0], o[1]))
    return out


def merges(final, classes, steps, min_run=3):
    """a part fitted onto / into another object: from then on SAM2's mask spreads over the host and both have
    the same box. Find the first run of >= min_run frames where two objects share a box (IoU > 0.7); the PART
    (from the SOP, else the one whose box grew) ends there. -> list of (part, host, frame)"""
    rel, cuts = parts_of(steps, classes), []
    for i, c1 in enumerate(classes):
        for c2 in classes[i + 1:]:
            same = sorted(k for k in final[c1] if k in final[c2] and iou(final[c1][k], final[c2][k]) > 0.7)
            start, run = None, 0
            for j, k in enumerate(same):
                run = run + 1 if j and k - same[j - 1] <= 2 else 1
                if run >= min_run:
                    start = same[j - run + 1]
                    break
            if start is None:
                continue
            if (c1, c2) in rel or (c2, c1) in rel:
                part, host = (c1, c2) if (c1, c2) in rel else (c2, c1)
            else:                                           # the part's box grew to the host's size
                grow = lambda c: area(final[c][start]) / max(1.0, float(np.median(
                    [area(b) for k, b in final[c].items() if k < start] or [area(final[c][start])])))
                part, host = (c1, c2) if grow(c1) >= grow(c2) else (c2, c1)
            if sum(1 for k in final[part] if k < start) < min_run:
                continue                                    # same box from the start = a tracking mix-up, not a
                #                                             fitting: keep the labels, the 'same box' flag stays
            for k in [k for k in final[part] if k >= start]:
                del final[part][k]
            cuts.append((part, host, start))
    return cuts


def check(boxes, R, cons, choice, classes, N, seed_thr=0.35, steps=None, forced=None, alias=None):
    """support = the chosen detector's box, or any box at least 2 detectors agree on (for a state pair also a
    box of the other state: same physical object). Trim each object to the first .. last supported frame, end
    parts fitted onto another object, then flag frames -> final boxes, flags, verdicts"""
    final, flags, verdict, sups = {}, {k: [] for k in range(N)}, {}, {}
    alias = alias or {}
    for c in classes:
        src = choice.get(c)
        bx = boxes.get(c, {})

        def sup_boxes(k):
            out = []
            for cc in [c] + ([alias[c]] if c in alias else []):
                if cons[cc][k] and cons[cc][k][0] >= 2:
                    out.append(cons[cc][k][1])
                if src in R and R[src][cc][k]:
                    out.append(R[src][cc][k][:4])
            if forced and k in forced.get(c, {}):             # a box checked by hand counts as support
                out.append(forced[c][k])
            return out
        if src == TRACK_ONLY:                               # no detector to agree: every tracked frame counts
            sup = {k: True for k in bx}
        else:
            sup = {k: max([iou(b, s) for s in sup_boxes(k)] or [0]) >= 0.5 for k, b in bx.items()}
        sups[c] = sup
        ok = sorted(k for k, v in sup.items() if v)
        if not ok:
            final[c] = {}
            verdict[c] = {"verdict": "MISSING", "frames": 0, "support": 0.0, "flagged": 0,
                          "why": "no detector agrees with the tracker" if bx else "no detector found a seed"}
            continue
        final[c] = {k: v for k, v in bx.items() if ok[0] <= k <= ok[-1]}
    fitted = {}
    for part, host, k0 in merges(final, classes, steps):
        log(f"[5 check] '{part}' is fitted onto '{host}' at frame {k0}: '{part}' labels end there")
        verdict.setdefault(part, {})["fitted"] = {"onto": host, "frame": k0}
        fitted[part] = k0
    # EVERY FRAME: an object the detector steadily sees in a frame (conf >= 0.5, same place in a neighbouring
    # frame) but that has no label there (SAM2 lost it, or outside its tracked range) gets the detector's box.
    # Not after a part is fitted, not outside its state's frames, not on a box another object already has.
    filled = {}
    for c in classes:
        if verdict.get(c, {}).get("verdict") == "MISSING" and not boxes.get(c):
            continue
        src = choice.get(c)
        if src == TRACK_ONLY or (not boxes.get(c) and not final.get(c)):
            continue
        # only gaps INSIDE the object's own tracked span (+- 2 frames): after a part disappears into another
        # object (battery into the mouse) the detector still 'sees' it there - those were 19 wrong boxes
        span = sorted(set(boxes.get(c, {})) | set(final.get(c, {})))
        lo, hi = max(0, span[0] - 2), min(N - 1, span[-1] + 2)
        hi = min(hi, fitted.get(c, N) - 1)

        def det_box(k):
            cands = []
            if src in R and R[src][c][k]:
                cands.append((R[src][c][k][6], R[src][c][k][:4]))
            if cons[c][k] and cons[c][k][0] >= 2:
                cands.append((cons[c][k][2], cons[c][k][1]))
            return max(cands, key=lambda x: x[0]) if cands else None
        own = dict(final.get(c, {}))                        # the object's own (tracked) boxes, before filling
        for k in range(lo, hi + 1):
            if k in final.get(c, {}):
                continue
            d = det_box(k)
            if not d or d[0] < 0.5:
                continue
            # must be NEXT TO the object's own track a few frames away: after the battery went into the mouse,
            # LLMDet kept calling a static object elsewhere 'battery' (16 wrong boxes, f27-54)
            near = [j for j in own if abs(j - k) <= 3]
            if not near:
                continue
            p = own[min(near, key=lambda j: abs(j - k))]
            diag = ((p[2] - p[0]) ** 2 + (p[3] - p[1]) ** 2) ** 0.5
            dist = (((d[1][0] + d[1][2]) - (p[0] + p[2])) ** 2 + ((d[1][1] + d[1][3]) - (p[1] + p[3])) ** 2) ** 0.5 / 2
            if dist > diag or not 0.33 <= area(d[1]) / max(1.0, area(p)) <= 3:
                continue
            nb = [det_box(j) for j in (k - 1, k + 1) if 0 <= j < N]
            steady = any(x and iou(x[1], d[1]) > 0.5 for x in nb) or any(
                j in final.get(c, {}) and iou(final[c][j], d[1]) > 0.3 for j in (k - 1, k + 1))
            taken = any(k in final.get(c2, {}) and iou(final[c2][k], d[1]) > 0.7 for c2 in classes if c2 != c)
            if steady and not taken:
                final.setdefault(c, {})[k] = list(d[1])
                sups.setdefault(c, {})[k] = True
                filled.setdefault(c, []).append(k)
                flags[k].append(f"{c}: filled from detector")
        if filled.get(c):
            log(f"[5 fill] {c}: detector box added in {len(filled[c])} frame(s) the tracker missed: {filled[c][:20]}")
            if verdict.get(c, {}).get("verdict") == "MISSING":
                verdict[c] = {k2: v2 for k2, v2 in verdict[c].items() if k2 not in ("verdict", "why")}
    for c in classes:
        if verdict.get(c, {}).get("verdict"):
            continue
        sup, src = sups[c], choice.get(c)
        if not final[c]:
            verdict[c] = {"verdict": "MISSING", "frames": 0, "support": 0.0, "flagged": 0, "why": "fitted at once"}
            continue
        a, b = min(final[c]), max(final[c])
        run, bad = 0, set()
        for k in range(a, b + 1):
            if k in final[c] and not sup.get(k):
                run += 1
                if run >= 3:
                    bad |= set(range(k - run + 1, k + 1))
            else:
                run = 0
        for k in sorted(bad):
            flags[k].append(f"{c}: tracker alone")
        for k, v in final[c].items():
            r = R[src][c][k] if src in R else None
            if not sup.get(k) and r and r[6] >= seed_thr and iou(v, r) < 0.1:
                flags[k].append(f"{c}: detector sees it elsewhere")
            p = final[c].get(k - 1)
            if p:
                diag = ((v[2] - v[0]) ** 2 + (v[3] - v[1]) ** 2) ** 0.5
                move = (((v[0] + v[2]) - (p[0] + p[2])) ** 2 + ((v[1] + v[3]) - (p[1] + p[3])) ** 2) ** 0.5 / 2
                rr = (area(v) + 1) / (area(p) + 1)
                if move > diag or rr > 2.5 or rr < 0.4:
                    flags[k].append(f"{c}: box jumps")
        n = len(final[c])
        verdict[c] = {**verdict.get(c, {}), "frames": n, "range": [a, b],
                      "support": round(sum(sup.get(k, False) for k in final[c]) / n, 2)}
    for k in range(N):
        cs = [c for c in classes if k in final[c]]
        for i, c1 in enumerate(cs):
            for c2 in cs[i + 1:]:
                if iou(final[c1][k], final[c2][k]) > 0.7:
                    flags[k].append(f"{c1} / {c2}: same box")
    for c, v in verdict.items():
        if v.get("verdict"):
            continue
        fl = sum(any(c in flag_classes(f) for f in flags[k]) for k in final[c])
        # 'tracker alone' = SAM2 filling frames the detector missed (its job; hand labels agree): shown, not
        # counted. Counted: detector sees it elsewhere, same box as another object, box jumps
        hard = sum(any(c in flag_classes(f) and "tracker alone" not in f and "filled from" not in f
                       for f in flags[k]) for k in final[c])
        v["flagged"], v["serious"] = fl, hard
        frac = hard / max(1, v["frames"])
        v["verdict"] = "OK" if v["support"] >= 0.6 and frac <= 0.15 else "WEAK" if v["support"] >= 0.3 else "BAD"
        v["detector"] = choice.get(c)
    return final, flags, verdict


# ── export ──────────────────────────────────────────────────────────────────────────────────────────────────
def write_anylabeling(out, frames, times, final, flags, classes, stem):
    out.mkdir(parents=True, exist_ok=True)
    H, W = frames[0].shape[:2]
    rows = []
    for k, f in enumerate(frames):
        name = f"{stem}_{k:04d}.jpg"
        cv2.imwrite(str(out / name), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        shapes = [{"label": cname(c), "text": "auto", "points": [[b[0], b[1]], [b[2], b[3]]], "group_id": None,
                   "shape_type": "rectangle", "flags": {}} for c in classes for b in [final[c].get(k)] if b]
        fl = {"needs_check": bool(flags[k])}
        if INCOMPLETE.get(k):                               # (1 Dec) an object here lost its label: not trained on
            fl["incomplete"] = sorted(cname(c) for c in INCOMPLETE[k])
        if VISIBILITY.get(k):                               # (2 Dec) PARTIAL / OCCLUDED objects of this frame
            fl["visibility"] = {cname(c): v for c, v in VISIBILITY[k].items()}
        (out / name.replace(".jpg", ".json")).write_text(json.dumps(
            {"version": "0.4.10", "flags": fl, "shapes": shapes, "imagePath": name,
             "imageData": None, "imageHeight": H, "imageWidth": W, "description": "; ".join(flags[k])},
            indent=2), encoding="utf-8")
        rows.append([name, times[k], "; ".join(flags[k])])
    (out / "classes.txt").write_text("\n".join(cname(c) for c in classes) + "\n", encoding="utf-8")
    with open(out / "frames.csv", "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([["image", "t", "check"]] + rows)


def split_of(i, n, test=False):
    """the temporal split of label file i of n (frame order): blocks of consecutive frames, val = every 5th block,
    test (optional) = every 10th block at another offset - never two near-identical neighbours in two splits"""
    bs = max(3, n // 20)
    b = i // bs
    if b % 5 == 2:
        return "val"
    if test and b % 10 == 4:
        return "test"
    return "train"


def to_yolo(src, out, drop=(), names_order=None, test=False):
    """names_order: the class order to keep (fine-tuning an existing detector: ITS order, so models trained on it
    still work); classes of these labels it does not have are added after. test: also a held-out test split"""
    names = [n for n in (src / "classes.txt").read_text(encoding="utf-8").split() if n not in drop]
    if names_order:
        names = list(names_order) + [n for n in names if n not in names_order]
    js = sorted(src.glob("*.json"))
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val") + (("test",) if test else ()):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    n = {"train": 0, "val": 0, "test": 0}
    skipped = []
    for i, j in enumerate(js):
        J = json.loads(j.read_text(encoding="utf-8"))
        W, H = J["imageWidth"], J["imageHeight"]
        # (1 Dec) a frame where a visible object lost its label would teach YOLO 'that is background': left out
        if [c for c in J.get("flags", {}).get("incomplete") or [] if c in names]:
            skipped.append(j.stem)
            continue
        s = split_of(i, len(js), test)
        n[s] += 1
        shutil.copy(src / J["imagePath"], out / "images" / s / J["imagePath"])
        lines = []
        for sh in J["shapes"]:
            if sh["label"] not in names or sh.get("shape_type") != "rectangle":
                continue
            (x1, y1), (x2, y2) = sh["points"][:2]
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            lines.append(f"{names.index(sh['label'])} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                         f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (out / "labels" / s / (j.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""),
                                                            encoding="utf-8")
    (out / "data.yaml").write_text(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                                   + ("test: images/test\n" if test else "")
                                   + "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(names)),
                                   encoding="utf-8")
    log(f"[6 yolo] {n['train']} train / {n['val']} val" + (f" / {n['test']} test" if test else "")
        + f" images, classes {names}"
        + (f"; {len(skipped)} incomplete frame(s) left out (an object there has no label)" if skipped else ""))
    return out / "data.yaml", names


# ── ⑪ dataset extras (25 Nov): an existing dataset mixed in, rare classes augmented ────────────────────────────
def mix_dataset(out, names, extra):
    """an existing YOLO dataset (its data.yaml) added to out, its classes matched BY NAME to names (others dropped):
    fine-tuning keeps what the detector knew (the box: 122 original images + the new top-camera frames)"""
    import yaml
    extra = Path(extra)
    y = yaml.safe_load((extra / "data.yaml").read_text(encoding="utf-8"))
    en = y["names"] if isinstance(y["names"], list) else [y["names"][k] for k in sorted(y["names"])]
    root = Path(y.get("path") or extra)
    if not root.is_absolute():
        root = extra / root
    remap = {i: names.index(cname(c.replace("_", " "))) for i, c in enumerate(en)
             if cname(c.replace("_", " ")) in names}
    n = 0
    for s in ("train", "val"):
        src = root / (y.get(s) or f"images/{s}")
        for img in sorted(src.glob("*.*")) if src.exists() else []:
            if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            lb = img.parent.parent.parent / "labels" / s / (img.stem + ".txt")
            lines = []
            for ln in (lb.read_text(encoding="utf-8").splitlines() if lb.exists() else []):
                p = ln.split()
                if p and int(p[0]) in remap:
                    lines.append(" ".join([str(remap[int(p[0])])] + p[1:]))
            shutil.copy(img, out / "images" / s / f"mix_{img.name}")
            (out / "labels" / s / f"mix_{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                                    encoding="utf-8")
            n += 1
    log(f"[6 yolo] + {n} images of {extra.name} (classes matched by name: "
        f"{', '.join(en[i] for i in remap)}{'; left out: ' + ', '.join(c for i, c in enumerate(en) if i not in remap) if len(remap) < len(en) else ''})")
    return n


AUG_KINDS = ("light", "blur", "noise", "occlude", "affine")


def _augment(img, boxes, kind, rng, rare):
    """one augmented copy -> (image, boxes [(cls, x1, y1, x2, y2)] in pixels). light / blur / noise keep the boxes;
    occlude covers 20-45 % of each RARE box with a hand-coloured blob (the part half under a hand, still labelled);
    affine rotates +-8 deg and scales 0.85-1.15 (boxes = the bounds of the moved corners)"""
    H, W = img.shape[:2]
    out = img.copy()
    if kind == "light":
        a, b = rng.uniform(0.6, 1.4), rng.uniform(-40, 40)
        out = np.clip(out.astype(np.float32) * a + b, 0, 255)
        out = 255.0 * (out / 255.0) ** rng.uniform(0.7, 1.5)
        return np.clip(out * np.array([rng.uniform(0.85, 1.15) for _ in range(3)]), 0, 255).astype(np.uint8), boxes
    if kind == "blur":
        if rng.random() < 0.6:
            k = int(rng.choice([7, 9, 13, 17]))
            ker = np.zeros((k, k), np.float32)
            ker[k // 2, :] = 1.0 / k
            ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1.0), (k, k))
            return cv2.filter2D(out, -1, ker / max(float(ker.sum()), 1e-6)), boxes
        return cv2.GaussianBlur(out, (0, 0), rng.uniform(1.5, 3.5)), boxes
    if kind == "noise":
        out = np.clip(out.astype(np.float32) + rng.normal(0, rng.uniform(6, 18), out.shape), 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(25, 60))])
        return cv2.imdecode(enc, cv2.IMREAD_COLOR), boxes
    if kind == "occlude":
        for c, x1, y1, x2, y2 in boxes:
            if c not in rare:
                continue
            w, h, share = x2 - x1, y2 - y1, rng.uniform(0.2, 0.45)
            cx = x1 + w * (rng.uniform(0, share) if rng.random() < 0.5 else rng.uniform(1 - share, 1))
            cy = y1 + h * rng.uniform(0.2, 0.8)
            skin = (int(rng.uniform(90, 160)), int(rng.uniform(120, 180)), int(rng.uniform(170, 230)))
            cv2.ellipse(out, (int(cx), int(cy)), (max(4, int(w * share)), max(4, int(h * share))),
                        rng.uniform(0, 180), 0, 360, skin, -1)
        return cv2.GaussianBlur(out, (3, 3), 0), boxes
    M = cv2.getRotationMatrix2D((W / 2, H / 2), rng.uniform(-8, 8), rng.uniform(0.85, 1.15))
    out = cv2.warpAffine(out, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    nb = []
    for c, x1, y1, x2, y2 in boxes:
        pts = np.array([[x1, y1, 1], [x2, y1, 1], [x1, y2, 1], [x2, y2, 1]], np.float32) @ M.T
        b = (max(0, pts[:, 0].min()), max(0, pts[:, 1].min()), min(W, pts[:, 0].max()), min(H, pts[:, 1].max()))
        if b[2] - b[0] > 4 and b[3] - b[1] > 4:
            nb.append((c,) + b)
    return out, nb


AUG_ONLINE = {          # (1 Dec) augmentation steps applied by YOLO at random in EVERY epoch (off = 0)
    "colour": dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4),
    "flip": dict(fliplr=0.5),
    "scale": dict(scale=0.5, translate=0.1),
    "rotate": dict(degrees=10.0),
    "mosaic": dict(mosaic=1.0),
    "mixup": dict(mixup=0.15),
}


def online_aug(steps):
    """the chosen online steps -> YOLO train arguments (every step not chosen is switched OFF)"""
    out = {}
    for k, d in AUG_ONLINE.items():
        out.update({p: (v if k in steps else 0.0) for p, v in d.items()})
    return out


def augment_all(out, names, kinds, copies=1, seed=0):
    """(1 Dec) AUGMENTED COPIES of EVERY training image (train split only; val stays real frames): `copies` per image,
    each a different kind from `kinds` (light / blur / noise / occlude = a hand-coloured blob over a part /
    affine = rotate + scale). -> number of copies"""
    tr = out / "labels" / "train"
    kinds = [k for k in kinds if k in AUG_KINDS]
    if not kinds or copies <= 0:
        return 0
    rng = np.random.default_rng(seed)
    allc = set(range(len(names)))
    n = 0
    for lb in sorted(tr.glob("*.txt")):
        if "_aug" in lb.stem:
            continue
        img_p = next((p for p in (out / "images" / "train").glob(lb.stem + ".*")), None)
        im = cv2.imread(str(img_p)) if img_p else None
        if im is None:
            continue
        H, W = im.shape[:2]
        bx = []
        for ln in lb.read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) == 5:
                c, x, y, w, h = int(p[0]), *map(float, p[1:])
                bx.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
        for j in range(copies):
            kind = str(kinds[int(rng.integers(len(kinds)))] if copies < len(kinds) else kinds[j % len(kinds)])
            ai, ab = _augment(im, bx, kind, rng, {int(rng.choice(list(allc)))} if kind == "occlude" else allc)
            stem = f"{lb.stem}_aug{j}_{kind}"
            cv2.imwrite(str(out / "images" / "train" / f"{stem}.jpg"), ai, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (tr / f"{stem}.txt").write_text("\n".join(
                f"{c} {(a + c2) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c2 - a) / W:.6f} {(d - b) / H:.6f}"
                for c, a, b, c2, d in ab) + "\n", encoding="utf-8")
            n += 1
    log(f"[6 aug] {n} augmented copies of the training images ({copies} per image: {', '.join(kinds)}; "
        f"train split only)")
    return n


def augment_rare(out, names, copies=4, rare_share=0.3, rare=None, seed=0):
    """RARE-CLASS AUGMENTATION (train split only): every training image with a rare class gets `copies` augmented
    copies, each a different kind. Rare = the classes given, else those in < rare_share of the training images
    (the pen marker the detector lost in the hand / in the box). -> {class: copies made}"""
    tr = out / "labels" / "train"
    lbs = sorted(tr.glob("*.txt"))
    if not lbs or copies <= 0:
        return {}
    has = {i: 0 for i in range(len(names))}
    per = {}
    for lb in lbs:
        cs = {int(ln.split()[0]) for ln in lb.read_text(encoding="utf-8").splitlines() if ln.strip()}
        per[lb] = cs
        for c in cs:
            has[c] = has.get(c, 0) + 1
    if rare:
        rare_i = {names.index(c) for c in rare if c in names}
    else:
        rare_i = {i for i, k in has.items() if 0 < k < rare_share * len(lbs)}
    if not rare_i:
        log(f"[6 aug] no rare class (all in >= {rare_share:.0%} of the training images) - no augmented copies")
        return {}
    rng = np.random.default_rng(seed)
    made = {names[i]: 0 for i in rare_i}
    for lb, cs in per.items():
        if not cs & rare_i:
            continue
        img_p = next((p for p in (out / "images" / "train").glob(lb.stem + ".*")), None)
        im = cv2.imread(str(img_p)) if img_p else None
        if im is None:
            continue
        H, W = im.shape[:2]
        bx = []
        for ln in lb.read_text(encoding="utf-8").splitlines():
            p = ln.split()
            if len(p) == 5:
                c, x, y, w, h = int(p[0]), *map(float, p[1:])
                bx.append((c, (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H))
        for j, kind in enumerate(rng.permutation(AUG_KINDS)[:copies]):
            ai, ab = _augment(im, bx, str(kind), rng, rare_i)
            stem = f"{lb.stem}_aug{j}_{kind}"
            cv2.imwrite(str(out / "images" / "train" / f"{stem}.jpg"), ai, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (tr / f"{stem}.txt").write_text("\n".join(
                f"{c} {(a + c2) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c2 - a) / W:.6f} {(d - b) / H:.6f}"
                for c, a, b, c2, d in ab) + "\n", encoding="utf-8")
            for c in {b_[0] for b_ in ab} & rare_i:
                made[names[c]] += 1
    log(f"[6 aug] rare classes {sorted(made)}: + " + ", ".join(f"{c} {k}" for c, k in made.items())
        + f" augmented copies ({', '.join(AUG_KINDS)}; train split only)")
    return made


# ── sheets to look at ───────────────────────────────────────────────────────────────────────────────────────
COLORS = [(66, 135, 245), (60, 200, 90), (245, 160, 40), (220, 60, 200), (40, 200, 220), (240, 70, 70),
          (150, 110, 240), (180, 200, 40), (120, 120, 120)]


def sheets(chk, frames, final, flags, classes, verdict):
    chk.mkdir(parents=True, exist_ok=True)
    N, (H, W) = len(frames), frames[0].shape[:2]
    rows = []
    for i, c in enumerate(classes):
        ks = sorted(final[c])
        pick = [ks[int(j)] for j in np.linspace(0, len(ks) - 1, min(10, len(ks)))] if ks else []
        tiles = []
        for k in pick:
            b = final[c][k]
            pw, ph = (b[2] - b[0]) * 0.3 + 10, (b[3] - b[1]) * 0.3 + 10
            x1, y1 = int(max(0, b[0] - pw)), int(max(0, b[1] - ph))
            x2, y2 = int(min(W, b[2] + pw)), int(min(H, b[3] + ph))
            t = frames[k][y1:y2, x1:x2].copy()
            cv2.rectangle(t, (int(b[0]) - x1, int(b[1]) - y1), (int(b[2]) - x1, int(b[3]) - y1), COLORS[i % 9], 2)
            t = cv2.resize(t, (max(1, int(t.shape[1] * 150 / max(1, t.shape[0]))), 150))
            t = cv2.resize(t, (min(t.shape[1], 260), 150))
            bad = any(c in flag_classes(f) for f in flags[k])
            t = cv2.copyMakeBorder(t, 4, 22, 4, 4, cv2.BORDER_CONSTANT, value=(0, 0, 230) if bad else (255, 255, 255))
            cv2.putText(t, f"f{k}", (6, t.shape[0] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255) if bad else (0, 0, 0), 1)
            tiles.append(t)
        v = verdict[c]
        head = np.full((176, 300, 3), 255, np.uint8)
        for j, s in enumerate([cname(c), v["verdict"], f"frames {v.get('frames', 0)}  ({v.get('detector') or '-'})",
                               f"support {v.get('support', 0):.0%}", f"flagged {v.get('flagged', 0)}"]):
            cv2.putText(head, s, (8, 30 + j * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7 if j < 2 else 0.55,
                        COLORS[i % 9] if j == 0 else (0, 0, 0), 2 if j < 2 else 1)
        rows.append(np.hstack([head] + tiles) if tiles else head)
    wmax = max(r.shape[1] for r in rows)
    img = np.vstack([cv2.copyMakeBorder(r, 0, 6, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT, value=(235, 235, 235))
                     for r in rows])
    cv2.imwrite(str(chk / "classes.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def compare(lab, gt, classes):
    """auto labels vs hand-checked labels of the same frame indices; class names matched loosely"""
    gtn = (gt / "classes.txt").read_text(encoding="utf-8").split()
    box = lambda p: [min(p[0][0], p[1][0]), min(p[0][1], p[1][1]), max(p[0][0], p[1][0]), max(p[0][1], p[1][1])]
    res = {}
    for c in map(cname, classes):
        m = difflib.get_close_matches(c, gtn, 1, 0.75)
        if not m:
            res[c] = "no hand label for this class"
            continue
        tp = fp = fn = 0
        ious = []
        for j in sorted(lab.glob("*.json")):
            k = int(j.stem.split("_")[-1])
            g = next(iter(gt.glob(f"*_{k:04d}.json")), None)
            if g is None:
                continue
            A = [s["points"] for s in json.loads(j.read_text(encoding="utf-8"))["shapes"] if s["label"] == c]
            G = [s["points"] for s in json.loads(g.read_text(encoding="utf-8"))["shapes"] if s["label"] == m[0]]
            if A and G:
                v = iou(box(A[0]), box(G[0]))
                ious.append(v)
                tp, fp, fn = (tp + 1, fp, fn) if v >= 0.5 else (tp, fp + 1, fn + 1)
            elif A:
                fp += 1
            elif G:
                fn += 1
        res[c] = {"vs": m[0], "precision": round(tp / max(1, tp + fp), 2), "recall": round(tp / max(1, tp + fn), 2),
                  "mean_iou": round(float(np.mean(ious)), 2) if ious else None}
    return res


# ── 6. train, pick the balanced checkpoint ──────────────────────────────────────────────────────────────────
def base_model(model="yolo11s"):
    """BASE_MODELS name -> a YOLO ready to train (pretrained weights kept in outputs/_dataset/, downloaded once)"""
    from ultralytics import YOLO
    yaml_, w = BASE_MODELS.get(model, BASE_MODELS["yolo11s"])
    wp = ROOT / "outputs/_dataset" / w
    if not wp.exists():
        YOLO(w)                                             # ultralytics downloads it into the working dir
        if Path(w).exists():
            shutil.move(w, wp)
    wp = wp if wp.exists() else Path(w)
    return YOLO(yaml_).load(str(wp)) if yaml_ else YOLO(str(wp))


def train(data, name, epochs, imgsz, batch, patience=30, init=None, online=None, model="yolo11s"):
    """init: an existing detector's weights to FINE-TUNE (⑫) - else `model` (BASE_MODELS) from its pretrained
    weights. Fine-tuning: a smaller learning rate and somewhat stronger light / scale / position augmentation
    (the box detector, 25 Nov). online: the chosen online augmentation steps (AUG_ONLINE keys); None = defaults"""
    from ultralytics import YOLO
    run = ROOT / "train_runs" / name
    if run.exists():
        shutil.rmtree(run)
    extra = dict(lr0=0.002, hsv_v=0.5, hsv_s=0.6, degrees=5.0, scale=0.4, translate=0.15) if init else {}
    if online is not None:
        extra.update(online_aug(online))
        log(f"[6 aug] online steps (random, every epoch): {', '.join(online) or 'none'}")
    log(f"[6 train] {'FINE-TUNING ' + Path(init).name if init else model + ' from its pretrained weights'}, "
        f"{epochs} epochs max (stop after {patience} without improvement), {imgsz} px")
    # fast: images cached in RAM; a checkpoint EVERY epoch (the analysis picks one); stop after `patience`
    # epochs without improvement
    (YOLO(str(init)) if init else base_model(model)).train(
                                       data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, save_period=1,
                                       workers=0, cache="ram", project=str(ROOT / "train_runs"), name=name,
                                       exist_ok=True, patience=patience, plots=False, verbose=False, **extra)
    return run


def pick_balanced(run, min_ep=10, map_keep=0.9):
    """the checkpoint that is GOOD and where train and val loss are ALMOST THE SAME:
    loss = box + cls + dfl. Only epochs >= min_ep that reach >= map_keep x the best mAP50-95 (an early epoch can
    have train ~ val with both still high = under-fit). Among them the lowest  val + |val - train|  (low val
    loss, small gap). -> chosen epoch + the analysis (all epochs, the 5 runners-up, the other 'bests')"""
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(run / "results.csv"))]
    # (25 Nov fix) results.csv counts epochs from 1, the per-epoch files (save_period) from 0: the weights of the
    # row 'epoch e' are epoch{e-1}.pt - the old mapping copied the NEXT epoch's weights (box v2: 'epoch 22', gap
    # 0.06, became epoch 23's weights, gap 0.44)
    wf = lambda e: run / "weights" / f"epoch{e - 1}.pt"
    for r in rows:
        e = int(float(r["epoch"]))
        tr = sum(float(r[f"train/{k}_loss"]) for k in ("box", "cls", "dfl"))
        va = sum(float(r[f"val/{k}_loss"]) for k in ("box", "cls", "dfl"))
        r.update(e=e, tr=tr, va=va, gap=va - tr, s=va + abs(va - tr), m50=float(r["metrics/mAP50(B)"]),
                 m=float(r["metrics/mAP50-95(B)"]), has=wf(e).exists())
    top_m = max(r["m"] for r in rows)
    ok = [r for r in rows if r["e"] >= min_ep and r["has"] and r["m"] >= map_keep * top_m]
    if not ok:                                               # very short run
        ok = [r for r in rows if r["has"]] or rows[-1:]
    ok.sort(key=lambda r: r["s"])
    best = ok[0]
    f = str(wf(best["e"])) if best["has"] else str(run / "weights" / "last.pt")
    brief = lambda r: {"epoch": r["e"], "train_loss": round(r["tr"], 3), "val_loss": round(r["va"], 3),
                       "gap": round(r["gap"], 3), "mAP50": round(r["m50"], 3), "mAP50-95": round(r["m"], 3)}
    return {**brief(best), "file": f,
            "rule": f"epoch >= {min_ep}, mAP50-95 >= {map_keep:.0%} of best ({top_m:.3f}), "
                    "then lowest val_loss + |val_loss - train_loss|",
            "runners_up": [brief(r) for r in ok[1:6]],
            "lowest_val_loss": brief(min(rows, key=lambda r: r["va"])),
            "smallest_gap": brief(min([r for r in rows if r["e"] >= min_ep] or rows, key=lambda r: abs(r["gap"]))),
            "best_mAP50-95": brief(max(rows, key=lambda r: r["m"])),
            "epochs": [brief(r) for r in rows]}


def training_chart(info, path):
    """3 stacked panels, one y-axis each (never a dual axis): loss train vs val, the gap val - train, mAP;
    the chosen epoch marked in all three. Reference palette: blue = train / mAP50-95, orange = val / mAP50."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    E = info["epochs"]
    ep = [r["epoch"] for r in E]
    BLUE, ORANGE, INK, MUTED, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
    fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True, facecolor=SURF,
                           gridspec_kw={"height_ratios": [3, 1.6, 2]})
    series = [(ax[0], [("train loss", [r["train_loss"] for r in E], BLUE), ("val loss", [r["val_loss"] for r in E], ORANGE)],
               "loss (box + cls + dfl)"),
              (ax[1], [("val − train", [r["gap"] for r in E], BLUE)], "gap"),
              (ax[2], [("mAP50-95", [r["mAP50-95"] for r in E], BLUE), ("mAP50", [r["mAP50"] for r in E], ORANGE)], "mAP")]
    for a, ss, ylab in series:
        a.set_facecolor(SURF)
        for name, ys, col in ss:
            a.plot(ep, ys, color=col, lw=2, label=name)
            a.annotate(name, (ep[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                       color=INK, fontsize=9)
        a.axvline(info["epoch"], color=MUTED, lw=1, ls="--")
        a.set_ylabel(ylab, color=MUTED)
        a.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
        a.tick_params(colors=MUTED, labelsize=9)
        if len(ss) > 1:
            a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(ss), fontsize=9,
                     labelcolor=INK, borderaxespad=0.2)   # above the panel, never on the lines
    ax[1].axhline(0, color=MUTED, lw=0.8)
    b = info
    ax[0].plot([b["epoch"]] * 2, [b["train_loss"], b["val_loss"]], "o", ms=8, color=INK, mec=SURF, mew=2)
    ax[0].annotate(f"chosen: epoch {b['epoch']}\ntrain {b['train_loss']:.3f} · val {b['val_loss']:.3f}",
                   (b["epoch"], max(b["train_loss"], b["val_loss"])), xytext=(10, 18), textcoords="offset points",
                   color=INK, fontsize=9)
    ax[2].plot([b["epoch"]], [b["mAP50-95"]], "o", ms=8, color=INK, mec=SURF, mew=2)
    ax[2].annotate(f"mAP50-95 {b['mAP50-95']:.3f}", (b["epoch"], b["mAP50-95"]), xytext=(10, -16),
                   textcoords="offset points", color=INK, fontsize=9)
    ax[2].set_xlabel("epoch", color=MUTED)
    fig.suptitle("Training: which checkpoint is best and balanced", color=INK, fontsize=12, x=0.07, ha="left")
    fig.tight_layout(rect=(0, 0, 0.93, 0.97))
    fig.savefig(path, dpi=110, facecolor=SURF)
    plt.close(fig)


def train_and_pick(lab, base, name, a, drop=()):
    init = getattr(a, "init", None) or None
    if getattr(a, "repair", False):                         # (1 Dec) preliminary model repairs the labels first
        lab = yolo_repair(Path(lab), base, a)
    order = None
    if init:
        from ultralytics import YOLO
        nm = YOLO(str(init)).names
        order = [cname(str(nm[k]).replace("_", " ")) for k in sorted(nm)]   # ITS class order kept
    data, names = to_yolo(lab, base / "yolo", drop, names_order=order)
    for ex in getattr(a, "mix", None) or []:                                   # ⑪ an existing dataset mixed in
        mix_dataset(base / "yolo", names, ex)
    if getattr(a, "aug_rare", 0):                                              # ⑪ rare classes augmented
        augment_rare(base / "yolo", names, copies=int(a.aug_rare), rare_share=float(getattr(a, "rare_share", 0.3)),
                     rare=[cname(c.strip()) for c in (getattr(a, "rare", "") or "").split(",") if c.strip()] or None)
    kinds = [k.strip() for k in (getattr(a, "aug_kinds", "") or "").split(",") if k.strip()]
    if kinds and int(getattr(a, "aug_copies", 0) or 0) > 0:                  # (1 Dec) copies of every image
        augment_all(base / "yolo", names, kinds, copies=int(a.aug_copies))
    online = getattr(a, "aug_online", None)
    online = None if online is None else [k.strip() for k in online.split(",") if k.strip()]
    run = train(data, name, a.epochs, a.imgsz, a.batch, getattr(a, "patience", 30), init=init, online=online,
                model=getattr(a, "base_model", None) or "yolo11s")
    best = pick_balanced(run)
    dst = ROOT / "weights" / f"{name}.pt"
    shutil.copy(best["file"], dst)
    for p in (run / "weights").glob("epoch*.pt"):           # 1 file per epoch is only needed for the choice
        p.unlink()
    best.update(weights=str(dst), classes=names, run=str(run))
    (base / "model.json").write_text(json.dumps(best, indent=1), encoding="utf-8")
    training_chart(best, base / "training.png")
    log(f"\n[6 analysis] {len(best['epochs'])} epochs.  rule: {best['rule']}")
    log(f"    {'':16s}{'epoch':>6s}{'train':>8s}{'val':>8s}{'gap':>8s}{'mAP50':>8s}{'50-95':>8s}")
    row = lambda t, r: log(f"    {t:16s}{r['epoch']:6d}{r['train_loss']:8.3f}{r['val_loss']:8.3f}{r['gap']:8.3f}"
                           f"{r['mAP50']:8.3f}{r['mAP50-95']:8.3f}")
    row("CHOSEN", best)
    for r in best["runners_up"]:
        row("  runner-up", r)
    row("lowest val loss", best["lowest_val_loss"])
    row("smallest gap", best["smallest_gap"])
    row("best mAP50-95", best["best_mAP50-95"])
    log(f"[6 pick] epoch {best['epoch']} -> {dst}\n  chart: {base / 'training.png'}")
    return best


# ── (1 Dec) preliminary-model repair of the auto labels ───────────────────────────────────────────────────────
# A first YOLO trained on the COMPLETE frames only looks at every frame; where it disagrees with the labels the
# LOOK decides (DINOv2 vs a multi-view reference bank of each object's own labelled crops), never the model alone
# (it learned from the same labels). Then the final model trains on the repaired labels.
REPAIR_EPOCHS = 30
REPAIR_CONF = 0.5       # the preliminary model's box considered
REPAIR_BANK = 8         # reference looks per object, as different from each other as possible
REPAIR_NEAR = 5         # a recovered box must be near the object's own label / box within +- 5 frames


def _bank(E, n):
    """farthest-point pick of n diverse embeddings (the object seen from different sides / in the hand) -> indices"""
    if len(E) <= n:
        return list(range(len(E)))
    pick = [0]
    d = 1 - E @ E[0]
    for _ in range(n - 1):
        i = int(np.argmax(d))
        pick.append(i)
        d = np.minimum(d, 1 - E @ E[i])
    return pick


def yolo_repair(lab, work, a, test=False, bank_dir=None):
    """labels dir -> work/labels_repaired (AnyLabeling, same files) after one preliminary-model pass -> path.
    The preliminary model trains on the TRAIN split only (split_of, the same split as the final dataset): val / test
    frames are repaired by a model that never saw them. bank_dir: the reference bank's crops saved there"""
    import bisect
    import describe_detect as DD
    from ultralytics import YOLO
    out = work / "labels_repaired"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(lab, out)
    names = (out / "classes.txt").read_text(encoding="utf-8").split()
    js = sorted(out.glob("*.json"))
    J = {j: json.loads(j.read_text(encoding="utf-8")) for j in js}
    img = lambda j: cv2.imread(str(out / J[j]["imagePath"]))
    box = lambda s: [min(s["points"][0][0], s["points"][1][0]), min(s["points"][0][1], s["points"][1][1]),
                     max(s["points"][0][0], s["points"][1][0]), max(s["points"][0][1], s["points"][1][1])]
    log(f"[6 repair] preliminary {getattr(a, 'base_model', None) or 'yolo11s'} on the complete frames, "
        f"{REPAIR_EPOCHS} epochs")
    data, _ = to_yolo(out, work / "yolo_pre", test=test)
    run = train(data, f"{a.name}_pre", REPAIR_EPOCHS, a.imgsz, a.batch, patience=10,
                model=getattr(a, "base_model", None) or "yolo11s")
    for p in (run / "weights").glob("epoch*.pt"):           # (3 Dec) only best.pt is used: the per-epoch files of
        p.unlink(missing_ok=True)                           # every Button 1 run filled the disk (2.5 GB each)
    m = YOLO(str(run / "weights" / "best.pt"))
    mn = {k: cname(str(v).replace("_", " ")) for k, v in m.names.items()}
    pred, lbl = {}, {}
    for j in js:
        r = m.predict(str(out / J[j]["imagePath"]), conf=REPAIR_CONF, verbose=False)[0]
        P_ = {}
        for b in sorted(r.boxes, key=lambda b: -float(b.conf)):
            P_.setdefault(mn[int(b.cls)], ([float(v) for v in b.xyxy[0].tolist()], float(b.conf)))
        pred[j] = P_
        lbl[j] = {s["label"]: box(s) for s in J[j]["shapes"] if s.get("shape_type", "rectangle") == "rectangle"}
    del m
    free_gpu()
    look = DD.Look()
    # each object's look: a bank of its labelled crops (diverse) + its earliest crop (to compare OTHER objects by)
    own_E = {}
    for j in js:
        if not lbl[j]:
            continue
        cs = list(lbl[j])
        for c, e in zip(cs, look.emb(img(j), [lbl[j][c] for c in cs])):
            own_E.setdefault(c, []).append((j, e))
    bank = {}
    if bank_dir:
        shutil.rmtree(bank_dir, ignore_errors=True)
        Path(bank_dir).mkdir(parents=True)
    for c, v in own_E.items():
        E = np.stack([e for _, e in v])
        idx = _bank(E, REPAIR_BANK)
        bank[c] = E[idx]
        if bank_dir:                                        # what the object's reference looks are
            for n_, i in enumerate(idx):
                j = v[i][0]
                b = [int(x) for x in lbl[j][c]]
                crop = img(j)[max(0, b[1]):b[3] + 1, max(0, b[0]):b[2] + 1]
                if crop.size:
                    cv2.imwrite(str(Path(bank_dir) / f"{c}_{n_}.jpg"), crop)
    first = {c: v[0][1][None] for c, v in own_E.items()}
    alias = {**{cname(x): cname(y) for x, y in state_pairs([n.replace("_", " ") for n in names])},
             **{cname(y): cname(x) for x, y in state_pairs([n.replace("_", " ") for n in names])}}
    # object-specific acceptance: the 5th percentile of its own labels' look vs its bank (at least KF_SIM)
    thr = {c: max(KF_SIM, float(np.percentile([float(np.max(bank[c] @ e)) for _, e in v], 5)) - 0.05)
           for c, v in own_E.items()}
    log("[6 repair] look thresholds: " + ", ".join(f"{c} {t:.2f}" for c, t in thr.items()))
    frames_of = {c: sorted(i for i, j in enumerate(js) if c in lbl[j] or c in pred[j]) for c in names}
    n_add = n_fix = n_drop = 0
    for i, j in enumerate(js):
        im = None
        inc = set(J[j].get("flags", {}).get("incomplete") or [])
        changed = False
        for c in names:
            if c not in bank:
                continue
            L, Pr = lbl[j].get(c), pred[j].get(c)
            if L is not None and Pr is not None and iou(L, Pr[0]) >= 0.5:
                continue                                    # both agree
            if Pr is None and L is None:
                continue
            im = img(j) if im is None else im
            cand = [x for x in (L, Pr[0] if Pr else None) if x is not None]
            sc = []
            for b, e in zip(cand, look.emb(im, cand)):
                mine = [x for x in (c, alias.get(c)) if x in bank]
                own = max(float(np.max(bank[x] @ e)) for x in mine)
                oth = max((float(np.max(first[x] @ e)) for x in first if x not in mine), default=-1.0)
                sc.append(own if own >= thr[c] and oth <= own + KF_MARGIN else None)
            sL = sc[0] if L is not None else None
            sP = sc[-1] if Pr is not None else None
            others = [lbl[j][x] for x in lbl[j] if x != c]
            if L is None:                                   # recover a missing object
                k = bisect.bisect_left(frames_of[c], i)
                near = [frames_of[c][x] for x in (k - 1, k + 1) if 0 <= x < len(frames_of[c])]
                if sP is not None and any(abs(x - i) <= REPAIR_NEAR for x in near) and \
                        not any(iou(Pr[0], o) > 0.6 for o in others):
                    lbl[j][c] = Pr[0]
                    inc.discard(c)
                    n_add += 1
                    changed = True
            elif Pr is not None and sP is not None and (sL is None or sP > sL + 0.05) and \
                    not any(iou(Pr[0], o) > 0.6 for o in others):
                lbl[j][c] = Pr[0]                           # the model's box looks more like the object
                n_fix += 1
                changed = True
            elif sL is None:                                # the label looks like something else: not trusted,
                del lbl[j][c]                               # and the frame not trained on (object maybe there)
                inc.add(c)
                n_drop += 1
                changed = True
        if changed:
            J[j]["shapes"] = [{"label": c, "text": "auto+repair", "points": [b[:2], b[2:4]], "group_id": None,
                               "shape_type": "rectangle", "flags": {}} for c, b in lbl[j].items()]
            J[j].setdefault("flags", {})["incomplete"] = sorted(inc)
            j.write_text(json.dumps(J[j], indent=2), encoding="utf-8")
    del look
    free_gpu()
    left = sum(1 for j in js if J[j].get("flags", {}).get("incomplete"))
    log(f"[6 repair] +{n_add} missing boxes recovered, {n_fix} boxes replaced (model's box looks right, label's "
        f"not), {n_drop} labels removed (look like another object); {left}/{len(js)} frames still incomplete")
    return out


# ── ⑭ held-out evaluation (25 Nov) ──────────────────────────────────────────────────────────────────────────
def _ap50(dets, n_gt):
    """all-point AP from [(conf, is_true_positive)] and the number of ground-truth boxes"""
    if n_gt == 0:
        return None
    dets = sorted(dets, key=lambda d: -d[0])
    tp = np.cumsum([d[1] for d in dets]) if dets else np.zeros(0)
    fp = np.cumsum([not d[1] for d in dets]) if dets else np.zeros(0)
    rec = tp / n_gt if len(tp) else np.zeros(0)
    prec = tp / np.maximum(tp + fp, 1) if len(tp) else np.zeros(0)
    r = np.r_[0.0, rec, 1.0]
    p = np.r_[1.0, prec, 0.0]
    for i in range(len(p) - 2, -1, -1):
        p[i] = max(p[i], p[i + 1])
    idx = np.flatnonzero(r[1:] != r[:-1])
    return float(np.sum((r[idx + 1] - r[idx]) * p[idx + 1]))


def evaluate(weights, video=None, labels=None, fps=5.0, conf=0.25, imgsz=None):
    """one detector on a HELD-OUT video -> {class: metrics}. labels (an AnyLabeling dir of that video): precision,
    recall (IoU >= 0.5, conf >= `conf`) and AP50 per class; without labels: COVERAGE - the share of sampled frames
    where the class is found, and its mean confidence"""
    from ultralytics import YOLO
    m = YOLO(str(weights))
    nm = {k: cname(str(v).replace("_", " ")) for k, v in m.names.items()}
    isz = imgsz or 640
    out = {}
    if labels:
        lab = Path(labels)
        st = {}
        for j in sorted(lab.glob("*.json")):
            J = json.loads(j.read_text(encoding="utf-8"))
            img = cv2.imread(str(lab / J["imagePath"]))
            if img is None:
                continue
            gt = {}
            for sh in J["shapes"]:
                (x1, y1), (x2, y2) = sh["points"][:2]
                gt.setdefault(sh["label"], []).append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
            r = m.predict(img, conf=0.01, imgsz=isz, verbose=False)[0]
            pr = {}
            for b in r.boxes:
                pr.setdefault(nm[int(b.cls)], []).append((float(b.conf), [float(v) for v in b.xyxy[0].tolist()]))
            for c in set(gt) | set(pr):
                s_ = st.setdefault(c, {"dets": [], "n_gt": 0, "tp": 0, "fp": 0})
                g = gt.get(c, [])
                s_["n_gt"] += len(g)
                used = set()
                for cf, bb in sorted(pr.get(c, []), key=lambda d: -d[0]):
                    best = max(range(len(g)), key=lambda i: iou(bb, g[i]), default=None)
                    hit = best is not None and best not in used and iou(bb, g[best]) >= 0.5
                    if hit:
                        used.add(best)
                    s_["dets"].append((cf, hit))
                    if cf >= conf:
                        s_["tp" if hit else "fp"] += 1
        for c, s_ in st.items():
            out[c] = {"precision": round(s_["tp"] / max(1, s_["tp"] + s_["fp"]), 3),
                      "recall": round(s_["tp"] / max(1, s_["n_gt"]), 3) if s_["n_gt"] else None,
                      "AP50": None if _ap50(s_["dets"], s_["n_gt"]) is None else round(_ap50(s_["dets"], s_["n_gt"]), 3),
                      "gt_boxes": s_["n_gt"]}
        return out
    frames, _, _, _ = read_frames(str(video), fps)
    cnt, cf_sum = {}, {}
    for f in frames:
        r = m.predict(f, conf=conf, imgsz=isz, verbose=False)[0]
        seen = {}
        for b in r.boxes:
            c = nm[int(b.cls)]
            seen[c] = max(seen.get(c, 0.0), float(b.conf))
        for c, v in seen.items():
            cnt[c] = cnt.get(c, 0) + 1
            cf_sum[c] = cf_sum.get(c, 0.0) + v
    for c in sorted(set(nm.values())):
        k = cnt.get(c, 0)
        out[c] = {"coverage": round(k / max(1, len(frames)), 3), "frames": k, "of": len(frames),
                  "mean_conf": round(cf_sum.get(c, 0.0) / k, 3) if k else None}
    return out


def stage_model(a, base):
    """A TRAINED detector labels a video -> labels/ (AnyLabeling) to correct in the window, then train again
    starting from that detector (--init). One box per class per frame (its best). Frames to look at are flagged
    by general rules: a low-confidence box, a class missing between frames that have it, a box that jumps."""
    from ultralytics import YOLO
    import torch
    m = YOLO(str(a.weights))
    nm = {k: str(v).replace("_", " ") for k, v in m.names.items()}
    classes = [nm[k] for k in sorted(nm)]
    frames, times, vfps, step = read_frames(a.video, a.fps)
    N = len(frames)
    log(f"[model] {Path(a.weights).name} on {Path(a.video).name}: {N} frames, classes {', '.join(classes)}")
    final = {c: {} for c in classes}
    conf = {c: {} for c in classes}
    T = time.time()
    for i in range(0, N, 16):
        rs = m.predict(frames[i:i + 16], conf=a.conf, imgsz=a.imgsz, verbose=False,
                       half=torch.cuda.is_available())
        for j, r in enumerate(rs):
            for b in sorted(r.boxes, key=lambda b: -float(b.conf)):
                c = nm[int(b.cls)]
                if i + j not in final[c]:
                    final[c][i + j] = [float(v) for v in b.xyxy[0].tolist()]
                    conf[c][i + j] = float(b.conf)
        if (i // 16) % 10 == 0:
            log(f"[model] frame {min(N, i + 16)}/{N}  ({time.time() - T:.0f} s)")
    flags = [[] for _ in range(N)]
    for c in classes:
        F, Cf = final[c], conf[c]
        for k in range(N):
            if k in F:
                if Cf[k] < 0.5:
                    flags[k].append(f"{cname(c)}: low confidence {Cf[k]:.2f}")
                p = F.get(k - 1)
                if p:
                    diag = ((p[2] - p[0]) ** 2 + (p[3] - p[1]) ** 2) ** 0.5
                    q = F[k]
                    d = (((q[0] + q[2]) - (p[0] + p[2])) ** 2 + ((q[1] + q[3]) - (p[1] + p[3])) ** 2) ** 0.5 / 2
                    if d > diag:
                        flags[k].append(f"{cname(c)}: box jumps")
            elif any(j in F for j in range(k - 3, k)) and any(j in F for j in range(k + 1, k + 4)):
                flags[k].append(f"{cname(c)}: missing (found just before and after)")
    lab = base / "labels"
    if lab.exists():                                        # corrected labels are never lost
        bak = base / f"labels_backup_{time.strftime('%d%b_%H%M')}"
        shutil.move(str(lab), str(bak))
        log(f"[model] the old labels were kept in {bak}")
    write_anylabeling(lab, frames, times, final, flags, classes, a.name)
    verdict = {}
    for c in classes:
        n = len(final[c])
        fl = sum(1 for k in final[c] if any(x.startswith(cname(c) + ":") for x in flags[k]))
        verdict[c] = {"verdict": "OK" if n and fl <= 0.15 * n else ("MISSING" if not n else "CHECK"),
                      "detector": Path(a.weights).stem, "frames": n,
                      "support": round(float(np.mean(list(conf[c].values()))), 3) if n else 0.0, "flagged": fl}
    (base / "checks").mkdir(parents=True, exist_ok=True)
    rep = {"video": str(a.video), "source": "model", "weights": str(a.weights), "classes": classes,
           "verdicts": verdict, "flagged_frames": sorted(k for k in range(N) if flags[k])}
    (base / "checks" / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"\n[model] labelled ({time.time() - T:.0f} s).  'support' = mean confidence")
    for c in classes:
        v = verdict[c]
        log(f"    {cname(c):22s} {v['verdict']:8s} frames {v['frames']:4d}/{N}  conf {v['support']:.2f}  "
            f"flagged {v['flagged']}")
    log(f"    frames to look at: {len(rep['flagged_frames'])}/{N}")
    log(f"  labels : {lab}\n  correct them, then train again starting from {Path(a.weights).name}:\n"
        f"  python prompt_to_detector.py --from-labels \"{lab}\" --name {a.name} --init \"{a.weights}\"")


def stage_eval(a, base):
    """⑭ the new detector (and a baseline) on a held-out video -> table + eval/<video>.json"""
    res = {"weights": str(a.weights), "video": a.video, "labels": a.labels}
    res["new"] = evaluate(a.weights, a.video, a.labels, a.fps, imgsz=a.imgsz)
    if a.baseline:
        res["baseline_weights"] = str(a.baseline)
        res["baseline"] = evaluate(a.baseline, a.video, a.labels, a.fps, imgsz=a.imgsz)
    d = base / "eval"
    d.mkdir(parents=True, exist_ok=True)
    stem = Path(a.labels).name if a.labels else Path(a.video).stem
    (d / f"{stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    keys = ["precision", "recall", "AP50"] if a.labels else ["coverage", "mean_conf"]
    log(f"\n[⑭ eval] {Path(a.weights).name}" + (f" vs baseline {Path(a.baseline).name}" if a.baseline else "")
        + f" on {stem} ({'labelled: precision / recall / AP50' if a.labels else 'no labels: detection coverage'})")
    log(f"    {'class':22s}" + "".join(f"{k:>11s}" for k in keys) + ("   | baseline" if a.baseline else ""))
    for c in sorted(set(res["new"]) | set(res.get("baseline", {}))):
        n_, b_ = res["new"].get(c, {}), res.get("baseline", {}).get(c, {})
        fmt = lambda v: f"{v:11.2f}" if isinstance(v, (int, float)) else f"{'-':>11s}"
        log(f"    {c:22s}" + "".join(fmt(n_.get(k)) for k in keys)
            + (("   |" + "".join(fmt(b_.get(k)) for k in keys)) if a.baseline else ""))
    log(f"  -> {d / (stem + '.json')}")
    return res


# ── stages ──────────────────────────────────────────────────────────────────────────────────────────────────
def stage_detect(a, base):
    prompt = a.prompt or (Path(a.prompt_file).read_text(encoding="utf-8") if a.prompt_file else "")
    steps, per, classes = objects_from_prompt(prompt)
    if a.classes:
        classes = [c.strip().lower().replace("_", " ") for c in a.classes.split(",") if c.strip()]
    if not classes:
        sys.exit("no objects: give a numbered SOP (1. ... 2. ...) or --classes")
    log("[1 objects] from the SOP:")
    for i, (s, o) in enumerate(zip(steps, per), 1):
        log(f"    {i}. {s}   ->  {', '.join(o) or '-'}")
    log(f"  to annotate: {', '.join(classes)}")
    T = time.time()
    frames, times, vfps, step = read_frames(a.video, a.fps)
    N = len(frames)
    log(f"[frames] {N} frames (every {step}. of {vfps:.2f} fps)")
    best, used = {}, []
    for d in [x.strip() for x in a.detectors.split(",") if x.strip()]:
        t0 = time.time()
        try:
            if d not in LLMDET:
                raise ValueError(f"unknown detector '{d}' (only {', '.join(LLMDET)})")
            raw = det_llmdet(frames, classes, d)
        except Exception as e:                               # one detector failing must not stop the others
            log(f"[2 detect] {d}: FAILED ({type(e).__name__}: {str(e)[:160]}) - skipped")
            free_gpu()
            continue
        free_gpu()
        best[d] = resolve(raw, classes, N)
        used.append(d)
        log(f"[2 detect] {d}: done in {time.time() - t0:.0f} s  - found " +
            ", ".join(f"{c} {sum(1 for x in best[d][c] if x)}" for c in classes))
    if not best:
        sys.exit("no detector worked")
    R = sam_refine(frames, best)
    free_gpu()
    first = first_seeds(base, classes, N)
    R = normalise(drop_implausible(R, classes, N, frames[0].shape[1], frames[0].shape[0], first), classes, N)
    table, choice, cons = compare_detectors(R, classes, N)
    for c in classes:                                       # a detector that does not know the part: SAM2 alone
        q = table[c][choice[c]]["Q"] if choice[c] in table[c] else 0.0
        if q < MIN_Q:
            if c in first:
                log(f"[4 check] {c}: best detector Q {q:.2f} < {MIN_Q} -> '{TRACK_ONLY}' from its first-frame box")
                choice[c] = TRACK_ONLY
            else:
                log(f"[4 check] {c}: best detector Q {q:.2f} < {MIN_Q} - draw it on the first frame to track it alone")
    win = windows(R, cons, classes, N)
    det = base / "detect"
    det.mkdir(parents=True, exist_ok=True)
    detector_sheet(det / "detectors.jpg", frames, R, table, choice, classes)
    (det / "detect.json").write_text(json.dumps(
        {"video": str(a.video), "prompt": prompt, "fps": a.fps, "N": N, "times": times, "classes": classes,
         "steps": [{"text": s, "objects": o} for s, o in zip(steps, per)], "detectors": used, "table": table,
         "auto_choice": choice, "windows": win, "R": R, "time_s": round(time.time() - T, 1)}), encoding="utf-8")
    (det / "choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    log(f"\n[4 check] detectors compared  ({time.time() - T:.0f} s).  Q = conf x (0.3 + 0.7 x agree)")
    log("    " + f"{'object':18s}" + "".join(f"{d:>22s}" for d in used) + "   -> use")
    for c in classes:
        log("    " + f"{cname(c)[:18]:18s}" + "".join(
            f"{'Q %.2f f%3d%% a%3d%%' % (table[c][d]['Q'], table[c][d]['found'] * 100, table[c][d]['agree'] * 100):>22s}"
            for d in used if d in table[c]) + f"   -> {choice[c]}")
    log(f"  look at : {det / 'detectors.jpg'}\n  change  : {det / 'choice.json'}  (detector name, 'consensus' or 'skip')")
    return frames


def read_one(video, fps, k):
    """the k-th SAMPLED frame (same sampling as read_frames) without reading the whole video"""
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / fps)) if fps else 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, k * step)
    ok, f = cap.read()
    if not ok:
        sys.exit(f"cannot read frame {k} of {video}")
    return f, round(k * step / vfps, 3)


def stage_first(a, base):
    """every SOP object on ONE frame (default the first): LLMDet-L + SAM2 tight box -> first/first.json
    (AnyLabeling, editable in the window). Boxes kept there are tracking seeds the track stage trusts.
    --every N: the same on every N-th labelled frame + the last one (KEY FRAMES, see stage_keyframes)"""
    prompt = a.prompt or (Path(a.prompt_file).read_text(encoding="utf-8") if a.prompt_file else "")
    steps, per, classes = objects_from_prompt(prompt)
    if a.classes:
        classes = [c.strip().lower().replace("_", " ") for c in a.classes.split(",") if c.strip()]
    if not classes:
        sys.exit("no objects: give a numbered SOP (1. ... 2. ...) or --classes")
    for old in (base / "first").glob("kf_*.*"):              # key frames of an earlier run (other spacing)
        old.unlink()
    if prompt.strip():                                       # (27 Nov) Track reads the SOP steps from here (state
        base.mkdir(parents=True, exist_ok=True)              # pairs, parts fitted onto others); nothing wrote it
        (base / "sop_prompt.txt").write_text(prompt.strip(), encoding="utf-8")
    if getattr(a, "every", 0) and a.every > 0:
        return stage_keyframes(a, base, classes)
    k = a.first_frame
    f, t = read_one(a.video, a.fps, k)
    H, W = f.shape[:2]
    log(f"[first] frame {k} (t = {t:.2f} s): looking for {', '.join(classes)}")
    T = time.time()
    best = {"llmdet": resolve(det_llmdet([f], classes, "llmdet"), classes, 1)}
    free_gpu()
    R = sam_refine([f], best)["llmdet"]
    free_gpu()
    out = base / "first"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "first.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
    shapes, found, missing = [], {}, []
    for c in classes:
        r = R[c][0]
        if r and r[4] >= 0.2:
            shapes.append({"label": cname(c), "text": f"auto {r[4]:.2f}", "points": [[r[0], r[1]], [r[2], r[3]]],
                           "group_id": None, "shape_type": "rectangle", "flags": {}})
            found[c] = round(r[4], 2)
        else:
            missing.append(c)
    desc = ("not on this frame (searched in all frames later): " + ", ".join(missing)) if missing else ""
    (out / "first.json").write_text(json.dumps(
        {"version": "0.4.10", "flags": {"needs_check": bool(missing)}, "shapes": shapes, "imagePath": "first.jpg",
         "imageData": None, "imageHeight": H, "imageWidth": W, "description": desc, "frame_index": k,
         "video": str(a.video), "fps": a.fps}, indent=2), encoding="utf-8")
    (out / "classes.txt").write_text("\n".join(cname(c) for c in classes) + "\n", encoding="utf-8")
    log(f"[first] done in {time.time() - T:.0f} s")
    for c in classes:
        log(f"    {cname(c):22s} " + (f"found  (score {found[c]:.2f})" if c in found else "NOT on this frame"))
    log(f"  check / fix the boxes in the window; they are used as tracking seeds: {out / 'first.json'}")


def first_seeds(base, classes, N):
    """the (hand-checked) first-frame boxes -> {class: (frame, box)}"""
    p = base / "first" / "first.json"
    if not p.exists():
        return {}
    J = json.loads(p.read_text(encoding="utf-8"))
    k = int(J.get("frame_index", 0))
    if k >= N:
        return {}
    by = {cname(c): c for c in classes}
    out = {}
    for sh in J.get("shapes", []):
        if sh["label"] in by and sh.get("shape_type", "rectangle") == "rectangle":
            (x1, y1), (x2, y2) = sh["points"][:2]
            out[by[sh["label"]]] = (k, [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
    return out


# ── KEY FRAMES (27 Nov): LLMDet-L + SAM2 every N-th frame -> checked by hand -> every checked frame is a seed ──
# One first frame is not enough: objects that only appear later (the closed box, a part taken from a bin) have no
# seed, and SAM2 drifts on long videos. Every N-th labelled frame (+ the last) is boxed automatically, the person
# fixes them in Frames (edit), and Track uses ALL of them: each box is a SAM2 seed (SAM2 keeps every seed frame in
# its memory), and an object NOT boxed on a checked key frame is not there - the track is cut between two key
# frames that both lack it. A state pair (open box / closed box) changes between the last key frame of the one and
# the first of the other.

def keyframe_files(base):
    """first/first.json (the first key frame) + first/kf_<frame>.json, in frame order"""
    d = base / "first"
    fs = ([d / "first.json"] if (d / "first.json").exists() else []) + sorted(d.glob("kf_*.json"))
    return sorted(fs, key=lambda p: int(json.loads(p.read_text(encoding="utf-8")).get("frame_index", 0)))


def stage_keyframes(a, base, classes):
    """every SOP object on every a.every-th sampled frame + the last one: LLMDet-L + SAM2 tight box ->
    first/first.json (key frame 1) + first/kf_<frame>.json, editable in the window. A key frame is flagged
    (needs_check) where a box is unsure: low score, both states of one object on one box, or an object here
    but on neither neighbouring key frame / missing here but on both"""
    frames, times, vfps, step = read_frames(a.video, a.fps)
    N = len(frames)
    if not N:
        sys.exit(f"cannot read {a.video}")
    ks = sorted(set(range(min(a.first_frame, N - 1), N, a.every)) | {N - 1})
    H, W = frames[0].shape[:2]
    log(f"[first] KEY FRAMES: every {a.every}. of {N} frames ({a.every * step / vfps:.1f} s apart) -> {len(ks)} "
        f"frames; looking for {', '.join(classes)}")
    T = time.time()
    sub = [frames[k] for k in ks]
    best = {"llmdet": resolve(det_llmdet(sub, classes, "llmdet"), classes, len(sub))}
    free_gpu()
    R = sam_refine(sub, best)["llmdet"]
    free_gpu()
    out = base / "first"
    out.mkdir(parents=True, exist_ok=True)
    pairs = state_pairs(classes)
    got = []
    for i in range(len(ks)):                                  # the boxes kept per key frame
        g = {c: R[c][i] for c in classes if R[c][i] and R[c][i][4] >= 0.2}
        notes = []
        for x, y in pairs:                                    # one physical object, ONE state per frame
            if x in g and y in g and iou(g[x], g[y]) > 0.5:
                keep_c = x if g[x][4] >= g[y][4] else y
                notes.append(f"{x} / {y} on the same box - kept '{keep_c}': check the state")
                del g[y if keep_c == x else x]
        got.append((g, notes))
    seen = {c: 0 for c in classes}
    flagged = 0
    for i, k in enumerate(ks):
        g, notes = got[i]
        prev, nxt = (got[i - 1][0] if i else None), (got[i + 1][0] if i + 1 < len(ks) else None)
        why = list(notes)
        why += [f"{c}: low score {r[4]:.2f}" for c, r in g.items() if r[4] < 0.35]
        if prev is not None and nxt is not None:
            why += [f"{c}: here but not on the key frames around it" for c in g if c not in prev and c not in nxt]
            why += [f"{c}: missing here but on the key frames around it" for c in classes
                    if c not in g and c in prev and c in nxt]
        desc = "; ".join(why)                                 # only real doubts (the window shows what is unboxed)
        stem = "first" if i == 0 else f"kf_{k:05d}"
        cv2.imwrite(str(out / f"{stem}.jpg"), frames[k], [cv2.IMWRITE_JPEG_QUALITY, 95])
        shapes = [{"label": cname(c), "text": f"auto {r[4]:.2f}", "points": [[r[0], r[1]], [r[2], r[3]]],
                   "group_id": None, "shape_type": "rectangle", "flags": {}} for c, r in g.items()]
        (out / f"{stem}.json").write_text(json.dumps(
            {"version": "0.4.10", "flags": {"needs_check": bool(why)}, "shapes": shapes, "imagePath": f"{stem}.jpg",
             "imageData": None, "imageHeight": H, "imageWidth": W, "description": desc, "frame_index": k,
             "time": times[k], "keyframe": i, "every": a.every, "video": str(a.video), "fps": a.fps}, indent=2),
            encoding="utf-8")
        for c in g:
            seen[c] += 1
        flagged += bool(why)
    (out / "classes.txt").write_text("\n".join(cname(c) for c in classes) + "\n", encoding="utf-8")
    log(f"[first] done in {time.time() - T:.0f} s ({(time.time() - T) / len(ks):.1f} s per key frame)")
    for c in classes:
        log(f"    {cname(c):22s} on {seen[c]:3d}/{len(ks)} key frames")
    log(f"  {flagged}/{len(ks)} key frames flagged. Check / fix EVERY key frame in the window: each box is a "
        f"tracking seed, and an object left unboxed counts as NOT on that frame.")


def keyframe_seeds(base, classes, N):
    """the checked key frames -> ({class: {frame: box}}, sorted key-frame indices); ({}, []) when there is only
    the one first frame (first.json without kf_*.json: the old first-frame mode)"""
    fs = keyframe_files(base)
    if len(fs) < 2:
        return {}, []
    by = {cname(c): c for c in classes}
    pres, ks = {c: {} for c in classes}, []
    for p in fs:
        J = json.loads(p.read_text(encoding="utf-8"))
        k = int(J.get("frame_index", 0))
        if k >= N:
            continue
        ks.append(k)
        for sh in J.get("shapes", []):
            if sh["label"] in by and sh.get("shape_type", "rectangle") == "rectangle":
                (x1, y1), (x2, y2) = sh["points"][:2]
                pres[by[sh["label"]]][k] = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
    return pres, sorted(set(ks))


def drop_size_drift_kf(boxes, seedmap, lo=0.35, hi=2.5):
    """drop_size_drift with the NEAREST checked key frame as the size reference (an object may change size over
    the video - the box opened - but not within a few key frames) -> {class: [dropped frames]}"""
    dropped = {}
    for c, sd in seedmap.items():
        A = MASK_AREA.get(c, {})
        refs = sorted((k, A[k]) for k, _ in sd if k in A)
        if not refs:
            continue
        bad = []
        for f in list(boxes.get(c, {})):
            if f not in A or any(f == k for k, _ in refs):
                continue
            a0 = min(refs, key=lambda r: abs(r[0] - f))[1]
            if not lo <= A[f] / max(1, a0) <= hi:
                bad.append(f)
                del boxes[c][f]
        if bad:
            dropped[c] = sorted(bad)
            log(f"[5 size] {c}: {len(bad)} frame(s) dropped, mask not {lo:g}-{hi:g}x the nearest key frame's: "
                f"{_spans(sorted(bad))}")
    return dropped


def apply_keyframes(final, pres, ks, classes, N):
    """the checked key frames are the TRUTH: on a key frame exactly its boxes (none = not there); between two key
    frames that both lack the object no label (SAM2 followed something else); between one with and one without
    it SAM2's own track says where it leaves / enters -> {class: removed frames}"""
    removed = {}
    for c in classes:
        bx = final.setdefault(c, {})
        P = pres.get(c, {})
        rm = []
        for f in list(bx):
            if f in ks:
                continue
            L = max((k for k in ks if k < f), default=None)
            Rk = min((k for k in ks if k > f), default=None)
            if (L is None or L not in P) and (Rk is None or Rk not in P):
                rm.append(f)
                del bx[f]
        for k in ks:
            if k in P:
                bx[k] = list(P[k])
            elif bx.pop(k, None) is not None:
                rm.append(k)
        if rm:
            removed[c] = sorted(rm)
            log(f"[5 key frames] {c}: {len(rm)} tracked frame(s) removed - not on the key frames around them: "
                f"{_spans(sorted(rm))}")
    return removed


def track_keyframes(frames, D, choice, classes, N, win, pres, ks, base):
    """Track from the checked key frames only: every box a SAM2 seed; state pairs one shared track split
    between their key frames; size check against the nearest key frame; the key frames enforced
    -> final, flags, verdict, seedmap, size_dropped, removed"""
    pairs = state_pairs(classes)
    alias = {**{x: y for x, y in pairs}, **{y: x for x, y in pairs}}
    log(f"[5 key frames] {len(ks)} checked key frames: {_spans(ks)}")
    for c in classes:
        win[c] = [0, N - 1]
    seedmap = {c: sorted(pres.get(c, {}).items()) for c in classes}
    for x, y in pairs:                                      # one physical object: one track from both states' boxes
        seedmap[x] = sorted(seedmap.get(x, []) + seedmap.pop(y, []))
    for c, sd in seedmap.items():
        log(f"[5 seeds] {c}" + (f" (+ {alias[c]}: same object)" if c in alias else "") + f": {len(sd)} key frame(s) "
            + (_spans([k for k, _ in sd]) if sd else "NONE - not boxed on any key frame"))
    # (30 Nov) SAM2 only fills the frames that are NOT checked key frames (apply_keyframes below overwrites every key
    # frame with its checked boxes) - so only a key frame next to an unchecked frame is a useful seed. Every frame
    # checked ('every 1'): nothing to fill, no SAM2 (944 key frames = ~2800 seeds made SAM2 run > 1 h, quadratic)
    kset = set(ks)
    gap = lambda k: (k - 1 >= 0 and k - 1 not in kset) or (k + 1 < N and k + 1 not in kset)
    useful = {c: [(k, b) for k, b in sd if gap(k)] for c, sd in seedmap.items()}
    n_all, n_use = sum(map(len, seedmap.values())), sum(map(len, useful.values()))
    if n_use == 0:
        log(f"[5 track] every frame is a checked key frame: its boxes ARE the labels - SAM2 not needed")
        boxes = {c: {k: list(b) for k, b in sd} for c, sd in seedmap.items()}
    else:
        if n_use < n_all:
            log(f"[5 track] {n_use} of {n_all} seeds used: the key frames next to unchecked frames (the others are "
                f"labelled by their own checked boxes)")
        boxes = track(frames, {c: sd for c, sd in useful.items() if sd}, win, base / "_frames")
        for c, sd in seedmap.items():                       # an object seeded only inside checked runs keeps them
            for k, b in sd:
                boxes.setdefault(c, {}).setdefault(k, list(b))
    size_dropped = drop_size_drift_kf(boxes, seedmap)
    for x, y in pairs:                                      # where the shared track changes state (any number)
        split_states(frames, boxes, x, y, sorted(pres.get(x, {})), sorted(pres.get(y, {})))
    free_gpu()
    fsup = {c: dict(pres.get(c, {})) for c in classes}
    final, flags, verdict = check(boxes, {}, {c: [None] * N for c in classes}, choice, classes, N,
                                  steps=D.get("steps"), forced=fsup, alias=alias)
    removed = apply_keyframes(final, pres, ks, classes, N)
    for k in ks:                                            # a checked key frame needs no second look
        flags[k] = []
    for c in classes:                                       # the verdict counts the enforced labels
        if final.get(c) and verdict.get(c, {}).get("verdict") == "MISSING":
            verdict[c] = {"verdict": "OK", "frames": len(final[c]), "support": 1.0, "flagged": 0}
        elif c in verdict:
            verdict[c]["frames"] = len(final.get(c, {}))
            verdict[c]["key_frames"] = len(pres.get(c, {}))
    return final, flags, verdict, seedmap, size_dropped, removed


# ── (1 Dec) AUTOMATIC key frames: nobody checks them ─────────────────────────────────────────────────────────
# The key frames come straight from the detector (WeVisOne-VL, ...). Used as the truth they did two kinds of harm
# (mouse_wevisone, 2085 s): a box on the WRONG object became a SAM2 seed (top cover drawn on the battery cover, f220)
# and the mask jumped / spread; an object the detector did not name on two key frames in a row lost every tracked
# frame between them (the battery lying in plain view f220-420). Now a key-frame box is EVIDENCE: kept only if it
# looks like its object and not more like another one; few seeds; all objects in one SAM2 pass, no pixel shared;
# a tracked frame is dropped for its own look / size, never because a detector did not mention the object.
KF_TRUST = False        # True = the old rule (checked key frames: every box a seed, unboxed = not there)
KF_SIM = 0.30           # a crop below this look similarity to its object's references is not the object
KF_MARGIN = 0.05        # a crop that looks this much more like ANOTHER object's references is that object
KF_SEED_GAP = 40        # while an object is seen, at least one seed every 40 frames
KF_SEED_MAX = 12        # seeds per object in the first pass (SAM2 attends to every seed frame: more = slower)
KF_REANCHOR = 6         # second pass: extra seeds per object where the track disagrees with a kept key-frame box
KF_MASK_RANGE = (0.5, 1.8)   # (2 Dec) a tracked mask this many times the object's typical (median key-frame) mask


def track_multi(frames, seedmap, win, tmp):
    """track() for many objects at once. Objects whose first seed is on the same frame share one SAM2 state: the
    image features of every frame are computed once, not once per object; a pixel more than one object claims goes
    to the most confident one (a mask spreading over its neighbour stops there) -> {class: {frame: box}}"""
    import torch
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(frames):
        cv2.imwrite(str(tmp / f"{k:05d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
    sys.path.insert(0, str(SAM_ROOT))
    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor(SAM_CFG, sam_file(SAM_CKPT), device="cuda")
    H, W = frames[0].shape[:2]
    boxes = {c: {} for c in seedmap}
    groups = {}
    for c, sd in seedmap.items():
        if sd:
            groups.setdefault(min(k for k, _ in sd), []).append(c)
    minpix = max(200, 1e-4 * W * H)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=True)
        for k0, cs in sorted(groups.items()):
            pred.reset_state(st)
            t = time.time()
            for oid, c in enumerate(cs):
                MASK_AREA[c] = {}
                for k, bx in seedmap[c]:
                    pred.add_new_points_or_box(st, frame_idx=k, obj_id=oid, box=np.array(bx, np.float32))
            for rev in (False, True):
                for fi, ids, logits in pred.propagate_in_video(st, start_frame_idx=k0, reverse=rev):
                    # SAM2 keeps every frame's memory of every object on the GPU (9 objects x 425 frames > 5 GB on
                    # an 8 GB card: Windows spilled to shared memory, 5873 s). It only reads the last 6 frames + the
                    # seed frames (+ object pointers <= 16 frames back): older non-seed outputs are dropped
                    for od in st["output_dict_per_obj"].values():
                        nc = od["non_cond_frame_outputs"]
                        for t in [t for t in nc if abs(t - fi) > 16]:
                            del nc[t]
                    L = logits[:, 0].float()
                    win_i = L.argmax(0) if len(ids) > 1 else None
                    for i, oid in enumerate(ids):
                        c = cs[oid]
                        a, b = win[c]
                        if not a <= fi <= b:
                            continue
                        m = L[i] > 0
                        if win_i is not None:
                            m &= win_i == i
                        n = int(m.sum())
                        if n < minpix:
                            continue
                        ys = torch.nonzero(m.any(1)).flatten()
                        xs = torch.nonzero(m.any(0)).flatten()
                        boxes[c][fi] = [float(xs[0]), float(ys[0]), float(xs[-1]), float(ys[-1])]
                        MASK_AREA[c][fi] = n
            log(f"[5 track] {', '.join(cs)}: from frame {k0}, {sum(len(seedmap[c]) for c in cs)} seeds, "
                f"{time.time() - t:.0f} s -> " + ", ".join(f"{c} {len(boxes[c])}" for c in cs))
    del pred, st
    shutil.rmtree(tmp, ignore_errors=True)
    return boxes


def _look_refs(look, frames, pres, classes):
    """each object's reference looks: its boxes on the first and the last key frame it is on (the describe
    stage's first / last frame) -> ({class: [emb, ...]} both, {class: [emb]} the FIRST only). Another object is
    compared by its first look only: parts start apart, but at the end a fitted part's box shows its host (the
    circuit board inside the mouse base looked 0.95 like the base and threw out every base box f70-120)"""
    refs, first = {}, {}
    for c in classes:
        ks = sorted(pres.get(c, {}))
        for k in sorted({ks[0], ks[-1]}) if ks else []:
            e = look.emb(frames[k], [pres[c][k]])[0]
            refs.setdefault(c, []).append(e)
            if k == ks[0]:
                first[c] = e[None]
    return {c: np.stack(v) for c, v in refs.items()}, first


def _own_other(e, c, refs, alias, first):
    """look similarity to the object's own references (a state pair: both states) and to the best OTHER object
    (its first look)"""
    mine = [x for x in (c, alias.get(c)) if x]
    own = max((float(np.max(refs[x] @ e)) for x in mine if x in refs), default=None)
    oth = max((float(np.max(first[x] @ e)) for x in first if x not in mine), default=-1.0)
    return own, oth


def kf_accept(look, frames, pres, ks, classes, alias, refs, first):
    """the key-frame boxes worth believing: looks like its object (>= KF_SIM) and not more like another object
    (by > KF_MARGIN). -> accepted {class: {frame: box}}, rejected {class: [(frame, why)]}"""
    acc, rej = {c: {} for c in classes}, {}
    for k in ks:
        cs = [c for c in classes if k in pres.get(c, {})]
        if not cs:
            continue
        E = look.emb(frames[k], [pres[c][k] for c in cs])
        for c, e in zip(cs, E):
            own, oth = _own_other(e, c, refs, alias, first)
            if own is None:
                acc[c][k] = pres[c][k]
            elif own < KF_SIM:
                rej.setdefault(c, []).append((k, f"looks unlike it ({own:.2f})"))
            elif oth > own + KF_MARGIN:
                rej.setdefault(c, []).append((k, f"looks more like another object ({oth:.2f} vs {own:.2f})"))
            else:
                acc[c][k] = pres[c][k]
    return acc, rej


def thin_seeds(acc_c):
    """first + last kept box, every box where the object moved (IoU < 0.5 with the last seed), and at least one
    every KF_SEED_GAP frames; at most KF_SEED_MAX -> [(frame, box)]"""
    ks = sorted(acc_c)
    if not ks:
        return []
    out = [ks[0]]
    for k in ks[1:-1]:
        if iou(acc_c[k], acc_c[out[-1]]) < 0.5 or k - out[-1] >= KF_SEED_GAP:
            out.append(k)
    if ks[-1] != out[-1]:
        out.append(ks[-1])
    if len(out) > KF_SEED_MAX:                              # evenly spread, keep both ends
        idx = np.linspace(0, len(out) - 1, KF_SEED_MAX).round().astype(int)
        out = [out[i] for i in sorted(set(idx))]
    return [(k, list(acc_c[k])) for k in out]


# (2 Dec) how each tracked box is judged. Box video, training labels vs the 944 hand-labelled frames:
#   label_rules (size by mask pixels + look): 122 frames, P 0.912 R 0.861 F1 0.885   <- the default
#   label_quality (one score Q):              107 frames, P 0.880 R 0.867 F1 0.873   (pen recall 0.96, fewer frames)
#   before 2 Dec (size by the nearest box):   139 frames, P 0.877 R 0.832 F1 0.854
KF_QUALITY = False
LAST_SIZE = {}         # class -> (frames dropped for SIZE by label_rules, typical mask pixels)


REPAIR_WHY = {}
KF_HELD_REPAIR = False  # (2 Dec) a HELD object's mask spread over the hand: re-segmented without it. OFF: on the box the
#                         dropped pen frames were the pen HIDDEN (behind the box, under the arm), not held - 1 of 50 repaired


def _patch_tokens(look, crops):
    """crops (BGR) -> [(16 x 16, D) unit DINOv2 patch tokens] (the check's own ViT-B/14 at 224 px)"""
    import torch
    out = []
    for i in range(0, len(crops), 16):
        ims = []
        for c in crops[i:i + 16]:
            c = cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA)
            ims.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
        x = torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float().cuda() / 255.0
        with torch.no_grad():
            tok = look.m.forward_features((x - look.mean) / look.std)[:, -256:, :]
            tok = torch.nn.functional.normalize(tok.float(), dim=-1)
        out += [t.reshape(16, 16, -1).cpu().numpy() for t in tok]
    return out


def repair_held(c, frames, bx, size_bad, acc_c, ma_med, look, refs2, alias, first, sam):
    """(2 Dec) the frames whose mask was dropped as too big - mostly the object HELD, its mask spread over the hand:
    1. WHERE the object is: the DINOv2 patches inside the tracked box most like the object's own patches (its kept
       key-frame crops) -> the positive point
    2. the HAND: MediaPipe on the frame; a hand's palm (its box centre) is a negative point only where it does NOT
       look like the object (a fingertip / palm ON the object is never used as negative)
    3. SAM2 again (the tracked box + those points), the mask whose pixels are nearest the object's typical size
    4. kept only if it passes the same size and look rules -> {frame: (box, mask pixels)} of the repaired frames"""
    import sys as _s
    _s.path.insert(0, str(ROOT))
    from sopmon import mp_hands as MH
    if not size_bad or not acc_c or not ma_med or not MH.available():
        return {}
    H, W = frames[0].shape[:2]
    pad = lambda b, f=0.1: [max(0, b[0] - f * (b[2] - b[0])), max(0, b[1] - f * (b[3] - b[1])),
                            min(W, b[2] + f * (b[2] - b[0])), min(H, b[3] + f * (b[3] - b[1]))]
    crop = lambda k, b: frames[k][int(b[1]):max(int(b[1]) + 2, int(b[3])), int(b[0]):max(int(b[0]) + 2, int(b[2]))]
    ref_t = _patch_tokens(look, [crop(k, acc_c[k]) for k in sorted(acc_c)[:8]])
    bank = np.concatenate([t.reshape(-1, t.shape[-1]) for t in ref_t], 0)
    out = {}
    why = {"no hand in the box": 0, "hand palm looks like the object": 0, "no mask of its size": 0, "look check": 0}
    REPAIR_WHY[c] = why
    for f in size_bad:
        if f not in bx:
            continue
        B = pad(bx[f], 0.0)
        tok = _patch_tokens(look, [crop(f, B)])[0]                                # (16, 16, D)
        sim = (tok.reshape(-1, tok.shape[-1]) @ bank.T).max(1).reshape(16, 16)
        gy, gx = np.unravel_index(int(np.argmax(sim)), sim.shape)
        bw, bh = B[2] - B[0], B[3] - B[1]
        to_xy = lambda gx_, gy_: [B[0] + (gx_ + 0.5) / 16 * bw, B[1] + (gy_ + 0.5) / 16 * bh]
        pos = to_xy(gx, gy)
        neg, n_in = [], 0
        for h in MH.hands(cv2.cvtColor(frames[f], cv2.COLOR_BGR2RGB), out_w=W):
            hb = h["box"]
            cx, cy = (hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2
            if not (B[0] <= cx <= B[2] and B[1] <= cy <= B[3]):
                continue                                                         # not in the box: no matter
            n_in += 1
            ix = min(15, max(0, int((cx - B[0]) / bw * 16)))
            iy = min(15, max(0, int((cy - B[1]) / bh * 16)))
            if sim[iy, ix] < np.percentile(sim, 50):                             # the palm does NOT look like it
                neg.append([cx, cy])
        if not neg:
            why["no hand in the box" if not n_in else "hand palm looks like the object"] += 1
            continue                                                             # no hand to exclude: unchanged
        sam.set_image(cv2.cvtColor(frames[f], cv2.COLOR_BGR2RGB))
        masks, scores, _ = sam.predict(point_coords=np.array([pos] + neg, np.float32),
                                       point_labels=np.array([1] + [0] * len(neg), np.int32),
                                       box=np.array(B, np.float32), multimask_output=True)
        best = None
        for m in np.asarray(masks):
            n = int((m > 0).sum())
            if n and KF_MASK_RANGE[0] <= n / ma_med <= KF_MASK_RANGE[1]:
                d = abs(np.log(n / ma_med))
                if best is None or d < best[0]:
                    best = (d, m, n)
        if best is None:
            why["no mask of its size"] += 1
            continue
        ys, xs = np.nonzero(best[1] > 0)
        nb = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        e = look.emb(frames[f], [nb])[0]
        own, oth = _own_other(e, c, refs2, alias, first)
        if own is not None and (own < KF_SIM or oth > own + 2 * KF_MARGIN):
            why["look check"] += 1
            continue
        out[f] = (nb, best[2])
    return out


KF_VISIBILITY = False   # (2 Dec) a dropped frame's object judged PARTIAL / OCCLUDED instead of dropped. OFF: on the box
#                         OCCLUDED-only gave F1 0.880 vs 0.885 (size rule alone), with PARTIAL 0.876 - no gain
KF_VIS_PARTIAL = False  # (2 Dec) PARTIAL: a box on the visible part - OFF: on the box it made pen precision 0.98 -> 0.90
VISIBILITY = {}         # frame -> {class: "PARTIAL" | "OCCLUDED"} (written into the label JSON)


def visibility_states(c, frames, bx, dropped, acc_c, other_acc, ma_med, look, refs2, alias, first, sam):
    """(2 Dec) the frames the size rule dropped for object c - usually the object HIDDEN (behind the box, under the
    arm) and its mask leaking onto what covers it. Judged by its VISIBLE patches (DINOv2, the patches of its own kept
    key-frame crops as the bank):
      OCCLUDED  no patch in the tracked box looks like the object (best patch similarity < the object's own 'looks
                like it' level = how alike OTHER objects' patches are to its bank, + a margin): no box, and the frame
                stays in training - nothing of it to see (the hand labels box nothing there either)
      PARTIAL   some patches clearly look like it: SAM2 from the best patch, the mask that stays on those patches ->
                a box on the VISIBLE part (the hand labels box the visible part: a 28 x 432 px pen strip)
      (else)    uncertain: left out of training as before
    -> {frame: ("OCCLUDED", None) | ("PARTIAL", (box, mask pixels))}"""
    if not dropped or not acc_c:
        return {}
    H, W = frames[0].shape[:2]
    crop = lambda k, b: frames[k][int(max(0, b[1])):max(int(b[1]) + 2, int(b[3])),
                                  int(max(0, b[0])):max(int(b[0]) + 2, int(b[2]))]
    ks = sorted(acc_c)[:8]
    flat = lambda t: t.reshape(-1, t.shape[-1])
    bank = np.concatenate([flat(t) for t in _patch_tokens(look, [crop(k, acc_c[k]) for k in ks])], 0)
    # (2 Dec) a patch's 'object-ness' = its similarity to THIS object's patches MINUS to the OTHER objects' patches:
    # the table / box / hand around a thin pen is in both banks (~0), only the pen itself stands out (a plain
    # similarity found 'pen' everywhere: its own crops are mostly table)
    oth_t = {oc: [flat(t) for t in _patch_tokens(look, [crop(k, b) for k, b in sorted(d.items())[:3]])]
             for oc, d in other_acc.items()}
    if not oth_t:
        return {}
    bank_o = np.concatenate([x for v in oth_t.values() for x in v], 0)
    d_of = lambda P, Bo: (P @ bank.T).max(1) - (P @ Bo.T).max(1)
    # its level: the other objects' own patches scored the same way (each against the REST of the others), 95th pct
    o_d = []
    for oc, ts in oth_t.items():
        rest = [x for c2, v in oth_t.items() if c2 != oc for x in v]
        if rest:
            Bo = np.concatenate(rest, 0)
            o_d += [d_of(P, Bo) for P in ts]
    if not o_d:
        return {}
    lvl = float(np.percentile(np.concatenate(o_d), 95)) + 0.05
    out = {}
    for f in dropped:
        if f not in bx:
            continue
        B = bx[f]
        tok = _patch_tokens(look, [crop(f, B)])[0]
        sim = d_of(flat(tok), bank_o).reshape(16, 16)
        if float(sim.max()) < lvl:
            out[f] = ("OCCLUDED", None)
            continue
        if sam is None or not KF_VIS_PARTIAL:
            continue
        gy, gx = np.unravel_index(int(np.argmax(sim)), sim.shape)
        bw, bh = max(1.0, B[2] - B[0]), max(1.0, B[3] - B[1])
        pos = [B[0] + (gx + 0.5) / 16 * bw, B[1] + (gy + 0.5) / 16 * bh]
        sam.set_image(cv2.cvtColor(frames[f], cv2.COLOR_BGR2RGB))
        masks, _, _ = sam.predict(point_coords=np.array([pos], np.float32), point_labels=np.array([1], np.int32),
                                  multimask_output=True)
        hot = cv2.resize((sim >= lvl).astype(np.uint8), (int(bw), int(bh)), interpolation=cv2.INTER_NEAREST)
        best = None
        for m in np.asarray(masks):
            n = int((m > 0).sum())
            if not n or (ma_med and n > KF_MASK_RANGE[1] * ma_med):
                continue                                    # bigger than the whole object: leaked again
            sub = m[int(B[1]):int(B[1]) + hot.shape[0], int(B[0]):int(B[0]) + hot.shape[1]]
            hh, ww = min(sub.shape[0], hot.shape[0]), min(sub.shape[1], hot.shape[1])
            on = float((sub[:hh, :ww] > 0)[hot[:hh, :ww] > 0].sum()) / max(1, n)     # share of it on looking patches
            if on >= 0.5 and (best is None or on > best[0]):
                best = (on, m, n)
        if best is None:
            continue
        ys, xs = np.nonzero(best[1] > 0)
        nb = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        e = look.emb(frames[f], [nb])[0]
        own, oth_ = _own_other(e, c, refs2, alias, first)
        if own is not None and (own < KF_SIM or oth_ > own + 2 * KF_MARGIN):
            continue
        out[f] = ("PARTIAL", (nb, best[2]))
    return out


KF_TWOWAY = False       # (3 Dec) TWO-WAY re-tracking of UNCERTAIN stretches (twoway_retrack). Optional until measured
TW_RANGE = (0.7, 1.4)   # trusted: mask pixels / box area this many times the object's verified key-frame median
TW_GAP = 2              # uncertain frames this close together = one stretch
TW_MAX_ANCHOR = 40      # an anchor (reliable frame) at most this many frames before / after the stretch
TW_AGREE = 0.6          # forward and backward boxes agree: IoU >= this
TW_LOG = {}


def _tw_ref(c, acc, alias):
    """an object's TRUSTED size: the median mask pixels / box area / box w, h over its look-verified key frames"""
    ks = acc.get(c, {})
    ma = {**MASK_AREA.get(alias.get(c, c), {}), **MASK_AREA.get(c, {})}
    px = [ma[k] for k in ks if k in ma]
    ar = [area(b) for b in ks.values()]
    return (float(np.median(px)) if len(px) >= 2 else None, float(np.median(ar)) if ar else None)


def _tw_ok(c, f, b, ref, alias, mpx=None):
    """is box b (mask pixels mpx) of object c on frame f within its trusted size?"""
    rpx, rar = ref
    if rpx and mpx is not None and not TW_RANGE[0] <= mpx / max(1.0, rpx) <= TW_RANGE[1]:
        return False
    if rar and area(b) > TW_RANGE[1] * 1.25 * rar:         # the box much bigger than any verified one
        return False
    return True


def twoway_retrack(frames, boxes, classes, alias, look, refs2, first, acc, base, describe_objs=None):
    """(3 Dec) TWO-WAY RE-TRACKING of uncertain stretches (box video: the card AND the pen masks both spread over the
    pen + mouse f133-148 - no object vanished, so a disappearance rule never fired).
      1. UNCERTAIN: a tracked box whose mask pixels / box area leave the object's TRUSTED size (TW_RANGE x the median
         over its look-verified key frames - never its recent boxes: slow creep shows); runs of them = stretches
      2. FORWARD: SAM2 from the last reliable frame before the stretch, seeded with the object AND its neighbours
         overlapping it there (one state: their pixels stay apart)
      3. BACKWARD: SAM2 in reverse from the next reliable frame after it (<= TW_MAX_ANCHOR frames); none (the card
         under the lid): targeted re-detection (WeVisOne, WeDetect fallback) on 3 frames of the stretch - a box that
         passes the look + size check becomes the backward anchor
      4. a frame's box is KEPT only if forward and backward agree (IoU >= TW_AGREE, when there is a backward pass),
         its size is trusted and it LOOKS like the object (not more like another one); else the object's box there
         is dropped -> the frame is left out of training (never a wrong box)
    In place on boxes / MASK_AREA -> {class: [frames whose box was dropped]}"""
    import torch
    import describe_detect as DD
    TW_LOG.clear()
    T0 = time.time()
    drop = {}
    refs = {c: _tw_ref(c, acc, alias) for c in classes}
    ma_of = lambda c, f: MASK_AREA.get(c, {}).get(f, MASK_AREA.get(alias.get(c, c), {}).get(f))
    # 1. uncertain stretches per object
    stretches = []
    for c in classes:
        bx = boxes.get(c, {})
        if not bx or refs[c] == (None, None):
            continue
        bad = sorted(f for f, b in bx.items() if f not in acc.get(c, {}) and not _tw_ok(c, f, b, refs[c], alias, ma_of(c, f)))
        run = []
        for f in bad + [10 ** 9]:
            if run and f - run[-1] > TW_GAP + 1:
                if len(run) >= 2:
                    stretches.append((c, run[0], run[-1]))
                run = []
            run.append(f)
    if not stretches:
        log("[5 two-way] no uncertain stretch (every tracked box within its trusted size)")
        return drop
    log(f"[5 two-way] {len(stretches)} uncertain stretch(es): " + ", ".join(f"{c} f{s}-{e}" for c, s, e in stretches))
    sys.path.insert(0, str(SAM_ROOT))
    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor(SAM_CFG, sam_file(SAM_CKPT), device="cuda")
    H, W = frames[0].shape[:2]
    minpix = max(200, 1e-4 * W * H)
    tmp = base / "_twoway"

    def reliable(c, f):
        b = boxes.get(c, {}).get(f)
        return b is not None and (f in acc.get(c, {}) or _tw_ok(c, f, b, refs[c], alias, ma_of(c, f)))

    def run_clip(k0, k1, seeds, reverse):
        """SAM2 over frames k0..k1, seeded only at the anchor -> {class: {frame: (box, pixels)}}"""
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True, exist_ok=True)
        for i, k in enumerate(range(k0, k1 + 1)):
            cv2.imwrite(str(tmp / f"{i:05d}.jpg"), frames[k], [cv2.IMWRITE_JPEG_QUALITY, 95])
        out = {c: {} for c in seeds}
        names = list(seeds)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=True)
            a_i = (k1 - k0) if reverse else 0
            for oid, c in enumerate(names):
                pred.add_new_points_or_box(st, frame_idx=a_i, obj_id=oid, box=np.array(seeds[c], np.float32))
            for fi, ids, logits in pred.propagate_in_video(st, start_frame_idx=a_i, reverse=reverse):
                L = logits[:, 0].float()
                win_i = L.argmax(0) if len(ids) > 1 else None
                for i, oid in enumerate(ids):
                    m = L[i] > 0
                    if win_i is not None:
                        m &= win_i == i
                    n = int(m.sum())
                    if n < minpix:
                        continue
                    ys = torch.nonzero(m.any(1)).flatten()
                    xs = torch.nonzero(m.any(0)).flatten()
                    out[names[oid]][k0 + fi] = ([float(xs[0]), float(ys[0]), float(xs[-1]), float(ys[-1])], n)
            pred.reset_state(st)
        return out

    def looks_right(c, f, b):
        e = look.emb(frames[f], [b])[0]
        own, oth = _own_other(e, c, refs2, alias, first)
        return own is None or (own >= KF_SIM and oth <= own + KF_MARGIN)

    def redetect(c, fs):
        """WeVisOne (WeDetect fallback) on a few frames of the stretch -> (frame, box) that passes look + size"""
        d = base / "describe" / "_twoway_det"
        d.mkdir(parents=True, exist_ok=True)
        ps = []
        for f in fs:
            p = d / f"tw_{f:05d}.jpg"
            cv2.imwrite(str(p), frames[f], [cv2.IMWRITE_JPEG_QUALITY, 95])
            ps.append(p)
        phrase = {c: ((describe_objs or {}).get(c) or {}).get("description") or c}
        for det in ("wevisone", "wedetect"):
            try:
                R = DD.det_wevisone(ps, phrase, d) if det == "wevisone" else DD.det_wedetect(ps, phrase, "large")
            except BaseException as e:                       # a detector failing must not stop the pipeline
                log(f"[5 two-way] re-detection with {det} failed ({type(e).__name__})")
                continue
            finally:
                if det == "wevisone":
                    DD.wev_stop()                            # (3 Dec) never kept next to SAM2: the 8 GB GPU filled
                free_gpu()
            for f, r in zip(fs, R):
                for b in sorted(r.get(c, []), key=lambda x: -x[4]):
                    if _tw_ok(c, f, b[:4], refs[c], alias) and looks_right(c, f, b[:4]):
                        return f, list(b[:4]), det
        return None
    n_keep = n_drop = 0
    for c, s, e in stretches:
        a = next((f for f in range(s - 1, max(-1, s - 1 - TW_MAX_ANCHOR), -1) if reliable(c, f)), None)
        b = next((f for f in range(e + 1, min(len(frames), e + 1 + TW_MAX_ANCHOR)) if reliable(c, f)), None)
        how = "reliable frame"
        if b is None:
            hit = redetect(c, sorted({s + (e - s) * i // 2 for i in range(3)}))
            if hit:
                b, bb, how = hit[0], hit[1], f"re-detected ({hit[2]})"
                boxes.setdefault(c, {})[b] = bb
        span_s, span_e = (a if a is not None else s), (b if b is not None else e)
        if a is None and b is None:
            for f in range(s, e + 1):
                if f in boxes.get(c, {}):
                    del boxes[c][f]
                    drop.setdefault(c, []).append(f)
                    n_drop += 1
            log(f"[5 two-way] {c} f{s}-{e}: no reliable anchor on either side, no re-detection -> left out")
            continue
        # the object + its neighbours overlapping it at the anchor: tracked together (pixels kept apart)
        def group_at(k):
            g = {c: boxes[c][k]}
            for c2 in classes:
                b2 = boxes.get(c2, {}).get(k)
                if c2 != c and c2 != alias.get(c) and b2 is not None and reliable(c2, k):
                    ix = max(0.0, min(b2[2], g[c][2]) - max(b2[0], g[c][0]))
                    iy = max(0.0, min(b2[3], g[c][3]) - max(b2[1], g[c][1]))
                    if ix * iy > 0:
                        g[c2] = b2
            return g
        Fw = run_clip(span_s, span_e, group_at(a), False)[c] if a is not None else {}
        Bw = run_clip(span_s, span_e, group_at(b), True)[c] if b is not None else {}
        kept, gone = [], []
        for f in range(s, e + 1):
            fb, bb_ = Fw.get(f), Bw.get(f)
            cand = fb or bb_
            ok = cand is not None
            if ok and fb and bb_:
                ok = iou(fb[0], bb_[0]) >= TW_AGREE
            if ok:
                ok = _tw_ok(c, f, cand[0], refs[c], alias, cand[1]) and looks_right(c, f, cand[0])
            if ok:
                boxes.setdefault(c, {})[f] = cand[0]
                MASK_AREA.setdefault(c, {})[f] = cand[1]
                kept.append(f)
            elif f in boxes.get(c, {}):
                del boxes[c][f]
                drop.setdefault(c, []).append(f)
                gone.append(f)
        n_keep += len(kept)
        n_drop += len(gone)
        TW_LOG.setdefault("stretches", []).append((c, s, e, a, b, how, len(kept), len(gone)))
        log(f"[5 two-way] {c} f{s}-{e}: forward from f{a}, backward from "
            + (f"f{b} ({how})" if b is not None else "- (no anchor, nothing re-detected)")
            + f" -> {len(kept)} box(es) repaired / confirmed, {len(gone)} dropped (left out of training)")
    del pred
    shutil.rmtree(tmp, ignore_errors=True)
    free_gpu()
    log(f"[5 two-way] {len(stretches)} stretch(es): {n_keep} boxes repaired / confirmed, {n_drop} dropped "
        f"({time.time() - T0:.0f} s)")
    return drop


KF_INTEGRITY = False    # (3 Dec) MASK INTEGRITY check after tracking (mask_integrity): one mask = one object.
#                         OFF: box 5 fps A/B all-frames F1 0.841 -> 0.834, train F1 0.878 = 0.878; its 17 'merges' were
#                         items over their CONTAINER (card / mouse / pen over the box) - needs the SOP host exclusion
MI_GROW = 1.3           # a box this much bigger (area, width or height) than the object's own recent boxes: re-check
MI_WIN = 10             # 'recent': the object's boxes in the 10 frames before
MI_SHARE = 0.5          # the box's NEW part: at least this share of its patches look like ANOTHER object -> merged
MI_MIN_PATCH = 4        # ... and at least this many new-part patches (a sliver says nothing)
MI_HORIZON = 40         # an object that lost its label: checked this many frames on - still visible there?
MI_LOG = {}             # what the check found (for the log / tests)


def mask_integrity(frames, boxes, classes, alias, look, refs2, first, acc, hosts=None):
    """(3 Dec) MASK INTEGRITY after SAM2 tracking: does every tracked box hold ONE object? (box video: the pen lying on
    the card - the card's mask absorbed the pen, card box 238 -> 418 px wide, the pen lost its label, and YOLO learnt
    'card + pen = card'). The size rule missed it: a thin pen adds few mask PIXELS.

    MERGED   object B's box GREW (area / width / height >= MI_GROW x its own boxes of the last MI_WIN frames) AND the
             patches of its NEW part (DINOv2, outside its recent box) look more like ANOTHER object A than like B
             (A's and B's own patch banks from their kept key-frame crops; >= MI_SHARE of >= MI_MIN_PATCH patches)
             -> B's box there is dropped (frame left out of training) - a box that grows over the table, the hand or
                over B's own other part (rotation, coming closer) is NOT touched: its new part does not look like A
    VISIBLE BUT UNLABELLED   after object A's label ends, A's last place still LOOKS like A (crop vs A's references,
             as kf_accept) -> A is there without a box: the frame is INCOMPLETE (left out of training), not 'no A'.
             Disappearing is not proof of being installed: only when its place no longer looks like A
    -> drop {class: set(frames)}, incomplete {frame: set(classes)}"""
    drop, inc = {}, {}
    MI_LOG.clear()
    dump = __import__("os").environ.get("SOP_MI_DEBUG_DUMP")
    if dump:                                                # (3 Dec) the exact input, for replays without the pipeline
        Path(dump).write_text(json.dumps({
            "boxes": {c: {str(k): list(map(float, v)) for k, v in bx.items()} for c, bx in boxes.items()},
            "acc": {c: {str(k): list(map(float, v)) for k, v in a.items()} for c, a in acc.items()},
            "classes": classes, "alias": alias, "hosts": hosts or {}, "N": len(frames)}), encoding="utf-8")
    cls = [c for c in classes if boxes.get(c)]
    if not cls:
        return drop, inc
    H, W = frames[0].shape[:2]
    obj = lambda c: min(c, alias[c]) if c in alias else c          # a state pair = ONE physical object

    def crop(f, b):
        x1, y1 = int(max(0, b[0])), int(max(0, b[1]))
        x2, y2 = int(min(W, max(b[2], x1 + 2))), int(min(H, max(b[3], y1 + 2)))
        return frames[f][y1:y2, x1:x2]

    def box_of(c, f):
        b = boxes.get(c, {}).get(f)
        if b is None and c in alias:
            b = boxes.get(alias[c], {}).get(f)
        return b
    # every physical object's patch bank: its kept key-frame crops (+ its other state's) - (3 Dec v4) only its OWN
    # patches: a patch inside a SMALLER object's box on that key frame (the pen lying across the card, the items in the
    # box) is left out - v3: the card's bank held pen + mouse patches, so the card box grown over them looked 'card'
    banks = {}
    for c in cls:
        o = obj(c)
        if o in banks:
            continue
        ks = {**acc.get(c, {}), **(acc.get(alias[c], {}) if c in alias else {})}
        if not ks:
            continue
        pick = sorted(ks)[:: max(1, len(ks) // 8)][:8]
        toks = _patch_tokens(look, [crop(k, ks[k]) for k in pick])
        keep = []
        for k, t in zip(pick, toks):
            b0 = ks[k]
            w0, h0 = max(1.0, b0[2] - b0[0]), max(1.0, b0[3] - b0[1])
            g_ = (np.arange(16) + 0.5) / 16
            px, py = (b0[0] + np.repeat(g_[None, :], 16, 0) * w0).ravel(), (b0[1] + np.repeat(g_[:, None], 16, 1) * h0).ravel()
            own_ = np.ones(256, bool)
            for c2 in cls:
                if obj(c2) == o:
                    continue
                b2 = acc.get(c2, {}).get(k)
                if b2 is not None and area(b2) < area(b0):
                    own_ &= ~((px >= b2[0]) & (px <= b2[2]) & (py >= b2[1]) & (py <= b2[3]))
            keep.append(t.reshape(-1, t.shape[-1])[own_])
        if sum(len(x) for x in keep) >= MI_MIN_PATCH:
            banks[o] = np.concatenate(keep)
    objs = sorted({obj(c) for c in cls})
    names = {o: [c for c in cls if obj(c) == o] for o in objs}
    # 1. MERGED: per object, frames whose box grew over its recent boxes
    n_check = 0
    for o in objs:
        if o not in banks:
            continue
        fs = sorted({f for c in names[o] for f in boxes.get(c, {})})
        held = None                                         # (3 Dec v3) the box size BEFORE a found merge
        for f in fs:
            b = box_of(o, f) or box_of(names[o][0], f)
            bw, bh = b[2] - b[0], b[3] - b[1]
            grown = lambda R_: (bw * bh >= MI_GROW * max(1.0, R_[2] - R_[0]) * max(1.0, R_[3] - R_[1])
                                or bw >= MI_GROW * max(1.0, R_[2] - R_[0]) or bh >= MI_GROW * max(1.0, R_[3] - R_[1]))
            if held is not None:
                if grown(held):                             # still the merged size: still merged
                    for c in names[o]:
                        if f in boxes.get(c, {}):
                            drop.setdefault(c, set()).add(f)
                    MI_LOG.setdefault("merged", []).append((o, "(held)", f, round(bw / max(1.0, held[2] - held[0]), 2), 1.0))
                    continue
                held = None                                 # back to its own size: the merge is over
            prev = [box_of(o, g) or box_of(names[o][0], g) for g in range(max(0, f - MI_WIN), f)
                    if f - MI_WIN <= g and g not in drop.get(names[o][0], set())]
            prev = [p for p in prev if p is not None]
            if len(prev) < 3:
                continue
            R = np.median(np.array(prev, float), 0)
            rw, rh = max(1.0, R[2] - R[0]), max(1.0, R[3] - R[1])
            if not grown(R):
                continue
            # (3 Dec v2) only an object that DISAPPEARED (or shrank to < half) at this moment, whose last place this
            # grown box now covers: growth + disappearance TOGETHER (an item lying on its box grows over the box
            # without anything vanishing - v1 dropped 17 such valid boxes)
            near = []
            for o2 in objs:
                if o2 == o or o2 not in banks:
                    continue
                before = [box_of(o2, g) for g in range(max(0, f - 5), f)]
                before = [x for x in before if x is not None]
                if len(before) < 2:
                    continue
                L2 = np.median(np.array(before, float), 0)
                now = box_of(o2, f)
                gone = now is None or area(now) < 0.5 * area(L2)
                ix = max(0.0, min(b[2], L2[2]) - max(b[0], L2[0]))
                iy = max(0.0, min(b[3], L2[3]) - max(b[1], L2[1]))
                if gone and ix * iy >= 0.5 * max(1.0, area(L2)):
                    # B is A's SOP host (A goes INTO / ONTO B): vanishing into it is normal - a merge only if A's
                    # last place still LOOKS like A (visible, not installed)
                    if any(o in (h, alias.get(h)) for c2 in names.get(o2, []) for h in (hosts or {}).get(c2, [])):
                        em = look.emb(frames[f], [list(L2)])[0]
                        own2, oth2 = _own_other(em, names[o2][0], refs2, alias, first)
                        if own2 is None or own2 < KF_SIM or oth2 > own2 + KF_MARGIN:
                            continue
                    near.append(o2)
            if __import__("os").environ.get("SOP_MI_DEBUG"):
                log(f"[5 integrity dbg] f{f} {o} grew {bw:.0f}x{bh:.0f} vs {rw:.0f}x{rh:.0f}; near={near}; in banks: "
                    f"{sorted(banks)}")
            if not near:
                continue
            n_check += 1
            tok = _patch_tokens(look, [crop(f, b)])[0].reshape(-1, banks[o].shape[1])
            gx, gy = (np.arange(16) + 0.5) / 16, (np.arange(16) + 0.5) / 16
            px = (b[0] + np.repeat(gx[None, :], 16, 0) * bw).ravel()
            py = (b[1] + np.repeat(gy[:, None], 16, 1) * bh).ravel()
            new = ~((px >= R[0]) & (px <= R[2]) & (py >= R[1]) & (py <= R[3]))      # outside its recent box
            if new.sum() < MI_MIN_PATCH:
                continue
            P = tok[new]
            s_own = (P @ banks[o].T).max(1)
            # (3 Dec v3) the new part looks like ANY other object more than like B itself (the card's box grew over
            # the vanished pen AND the mouse beside it: mostly mouse patches - v2 asked only 'like the pen?')
            s_oth = np.max(np.stack([(P @ banks[o2].T).max(1) for o2 in objs if o2 != o and o2 in banks]), 0)
            share = float((s_oth > s_own).mean())
            MI_LOG.setdefault("checks", []).append((o, near[0], f, round(bw / rw, 2), int(new.sum()), round(share, 2)))
            if share >= MI_SHARE:
                for c in names[o]:
                    if f in boxes.get(c, {}):
                        drop.setdefault(c, set()).add(f)
                MI_LOG.setdefault("merged", []).append((o, near[0], f, round(bw / rw, 2), round(share, 2)))
                held = R
    # 2. VISIBLE BUT UNLABELLED: after an object's label ends, is it still there?
    for o in objs:
        fs = sorted({f for c in names[o] for f in boxes.get(c, {}) if f not in drop.get(c, set())})
        if len(fs) < 3:
            continue
        ends = [f for i, f in enumerate(fs) if i == len(fs) - 1 or fs[i + 1] - f > 1]
        for e in ends:
            nxt = next((g for g in fs if g > e), len(frames))
            last = [box_of(o, g) or box_of(names[o][0], g) for g in fs if e - 4 <= g <= e]
            L = list(np.median(np.array([x for x in last if x is not None], float), 0))
            miss = 0
            for g in range(e + 1, min(nxt, e + 1 + MI_HORIZON, len(frames))):
                em = look.emb(frames[g], [L])[0]
                own, oth = _own_other(em, names[o][0], refs2, alias, first)
                if own is not None and own >= KF_SIM and oth <= own + KF_MARGIN:
                    inc.setdefault(g, set()).add(names[o][0])
                    miss = 0
                else:
                    miss += 1
                    if miss >= 3:                           # its place no longer looks like it: gone / hidden
                        break
    MI_LOG["checked"] = n_check
    MI_LOG["visible_unlabelled"] = sum(len(v) for v in inc.values())
    mg = MI_LOG.get("merged", [])
    pairs_ = sorted({f"{o} over {o2}" for o, o2, *_ in mg})
    for o, o2, f, g, n_new, sh in MI_LOG.get("checks", []):
        log(f"[5 integrity]   check f{f}: {o} grew {g}x where {o2} vanished; {n_new} new-part patches, "
            f"{sh:.0%} more like another object -> {'MERGED' if sh >= MI_SHARE else 'kept'}")
    log(f"[5 integrity] {n_check} grown box(es) checked: {len(mg)} merged with another object, dropped"
        + (f" ({', '.join(pairs_)}: {_spans(sorted({x[2] for x in mg}))})" if mg else "")
        + f"; {MI_LOG['visible_unlabelled']} object-frame(s) still visible after their label ended -> incomplete")
    return drop, inc


def label_rules(c, bx, a_c, acc_c, alias, look, frames, refs2, first):
    """the frames to drop: (1) SIZE vs the object's TYPICAL size - the median MASK pixels over its kept key frames
    (this state's own, for a state pair). Pixels, not the box: a thin pen turned 45 degrees has a much bigger box,
    not more pixels; a mask that doubled spread over the hand holding it / the box it goes into (box video: 12 of 15
    bad pen / card boxes were 2-9x too big; the old check compared with the NEAREST key frame - itself big when the
    object was in the hand - and allowed 2.5x). (2) LOOK: not like its object, or more like another one"""
    bad = []
    ma = dict(MASK_AREA.get(alias.get(c, c), {}))
    ma.update(MASK_AREA.get(c, {}))
    ref = [ma[k] for k in acc_c if k in ma]
    LAST_SIZE[c] = ([], None)
    if len(ref) >= 2:
        med = float(np.median(ref))
        for f in list(bx):
            if f in ma and not KF_MASK_RANGE[0] <= ma[f] / max(1.0, med) <= KF_MASK_RANGE[1]:
                bad.append(f)
        LAST_SIZE[c] = (list(bad), med)                 # (2 Dec) for repair_held
    elif a_c:                                               # too few references: the old box rule
        ak = sorted(a_c)
        for f in list(bx):
            k = min(ak, key=lambda j: abs(j - f))
            if abs(k - f) <= 2 * KF_SEED_GAP and not 0.35 <= area(bx[f]) / max(1.0, area(a_c[k])) <= 2.5:
                bad.append(f)
    fs = sorted(f for f in bx if f not in bad)
    for i in range(0, len(fs), 64):
        ch = fs[i:i + 64]
        for f, e in zip(ch, np.vstack([look.emb(frames[f], [bx[f]]) for f in ch])):
            own, oth = _own_other(e, c, refs2, alias, first)
            if own is not None and (own < KF_SIM or oth > own + 2 * KF_MARGIN):
                bad.append(f)
    return bad


def label_quality(c, bx, a_c, acc_c, alias, look, frames, refs2, first):
    """(2 Dec) ONE confidence per tracked box instead of separate yes / no rules:

        Q = S_look x S_size x S_time x S_motion          (each 0..1 - any one clearly bad makes Q low)
        S_look   = sigmoid((own - other + 0.10) / 0.04)    looks like ITS object more than like another one
                   (0 when own < KF_SIM: not like its object at all)
        S_size   = exp(-|ln(mask / typical mask)| / ln 1.8)  1 at its usual pixel count, 0.37 at 1.8x or 1/1.8x
                   (mask PIXELS: a thin pen turned 45 degrees has a bigger box, not more pixels; a mask that grew
                   over the hand holding it / the box it goes into has - box video: 12 of 15 bad boxes 2-9x)
        S_time   = exp(-d / 40), d = frames to the nearest kept key frame the track agrees with (IoU >= 0.5)
        S_motion = min(1, IoU with its own box in the frame before / after / 0.5)   a sudden jump = suspicious

    The pass mark is LEARNT per object and per video, never typed in: the tracked boxes within 2 frames of a key
    frame the track agrees with are almost surely right - 0.6 x the 10th percentile of their Q (at least 0.05).
    Key frames themselves are never dropped. -> the frames to drop"""
    import math
    fs = sorted(bx)
    if not fs:
        return []
    ma = dict(MASK_AREA.get(alias.get(c, c), {}))
    ma.update(MASK_AREA.get(c, {}))
    ref = [ma[k] for k in acc_c if k in ma]
    med = float(np.median(ref)) if len(ref) >= 2 else None
    agree = sorted(k for k in a_c if k in bx and iou(bx[k], a_c[k]) >= 0.5)
    look_m = {}
    for i in range(0, len(fs), 64):
        ch = fs[i:i + 64]
        for f, e in zip(ch, np.vstack([look.emb(frames[f], [bx[f]]) for f in ch])):
            look_m[f] = _own_other(e, c, refs2, alias, first)
    Q, near = {}, []
    for f in fs:
        own, oth = look_m[f]
        s_look = 1.0 if own is None else (0.0 if own < KF_SIM else 1 / (1 + math.exp(-(own - oth + 0.10) / 0.04)))
        s_size = math.exp(-abs(math.log(ma[f] / med)) / math.log(1.8)) if med and f in ma and ma[f] > 0 else 1.0
        d = min((abs(f - k) for k in agree), default=None)
        s_time = math.exp(-d / 40) if d is not None else 0.3
        nb = [iou(bx[f], bx[g]) for g in (f - 1, f + 1) if g in bx]
        s_mot = min(1.0, max(nb) / 0.5) if nb else 0.5
        Q[f] = s_look * s_size * s_time * max(0.05, s_mot)
        if d is not None and 0 < d <= 2:
            near.append(Q[f])
    tau = max(0.05, 0.6 * float(np.percentile(near, 10))) if len(near) >= 5 else 0.15
    bad = [f for f in fs if Q[f] < tau and f not in a_c]
    qs = np.array(list(Q.values()))
    log(f"[5 quality] {c}: Q median {np.median(qs):.2f}, pass mark {tau:.2f} (learnt from {len(near)} boxes next to "
        f"confirmed key frames) -> {len(bad)} of {len(fs)} dropped")
    return bad


def split_states(frames, boxes, x, y, kx, ky):
    """one shared track of a state pair (x / y) -> the frames of each state. kx / ky = the key frames showing x / y;
    in frame order the state may change ANY number of times (box: closed f0-20 -> open f30-140 -> closed f150): the
    change between two neighbouring key frames of different states is where the crop's look changes most
    (appearance_switch), else halfway. Before the first / after the last key frame: their state. (1 Dec: the old rule
    allowed one change at the first key frame of y - a box closed at the start became 'closed' everywhere)"""
    bx = boxes.get(x, {})
    seq = sorted([(k, x) for k in kx] + [(k, y) for k in ky])
    if not seq:
        return
    cuts = []                                               # (frame where the new state starts, new state)
    for (k1, s1), (k2, s2) in zip(seq, seq[1:]):
        if s1 == s2:
            continue
        sub = {k: v for k, v in bx.items() if k1 <= k <= k2}
        t = (k1 + k2 + 1) // 2
        if k2 - k1 >= 2 and len(sub) >= 6:
            t0, _ = appearance_switch(frames, sub, 0, 1)
            t = min(max(t0, k1 + 1), k2)
        cuts.append((t, s2))
        log(f"[5 state] '{s1}' -> '{s2}' at frame {t}  (between key frames {k1} and {k2})")
    out = {x: {}, y: {}}
    for f, v in bx.items():
        s = seq[0][1]
        for t, s2 in cuts:
            if f >= t:
                s = s2
        out[s][f] = v
    boxes[x], boxes[y] = out[x], out[y]


def track_keyframes_auto(frames, D, choice, classes, N, win, pres, ks, base):
    """Track from UNCHECKED key frames (see KF_TRUST) -> final, flags, verdict, seedmap, dropped, removed"""
    import describe_detect as DD
    pairs = state_pairs(classes)
    alias = {**{x: y for x, y in pairs}, **{y: x for x, y in pairs}}
    log(f"[5 key frames] {len(ks)} key frames from the detector (not checked by hand): {_spans(ks)}")
    for c in classes:
        win[c] = [0, N - 1]
    look = DD.Look()
    refs, first = _look_refs(look, frames, pres, classes)
    acc, rej = kf_accept(look, frames, pres, ks, classes, alias, refs, first)
    for c in classes:
        n = len(pres.get(c, {}))
        log(f"[5 key frames] {c}: {len(acc[c])}/{n} boxes kept" + (
            "; not used: " + ", ".join(f"f{k} {w}" for k, w in rej[c][:6]) + (" ..." if len(rej[c]) > 6 else "")
            if rej.get(c) else ""))
    # one physical object (a state pair): one track from both states' boxes
    track_acc = {c: dict(acc[c]) for c in classes}
    for x, y in pairs:
        track_acc[x].update(track_acc.pop(y, {}))
    seedmap = {c: thin_seeds(a) for c, a in track_acc.items()}
    for c, sd in seedmap.items():
        log(f"[5 seeds] {c}" + (f" (+ {alias[c]}: same object)" if c in alias else "") + ": "
            + (", ".join(f"f{k}" for k, _ in sd) or "NONE - no believable box on any key frame"))
    boxes = track_multi(frames, seedmap, win, base / "_frames")
    # second pass: where the track disagrees with a kept key-frame box (lost it, or followed something else)
    again = {}
    for c, a in track_acc.items():
        sk = {k for k, _ in seedmap.get(c, [])}
        bad = [k for k in sorted(a) if k not in sk and (k not in boxes.get(c, {}) or iou(boxes[c][k], a[k]) < 0.3)]
        if bad:
            pick = [bad[0]] + [k for p, k in zip(bad, bad[1:]) if k - p > 10]   # the start of each wrong run
            again[c] = sorted(seedmap[c] + [(k, list(a[k])) for k in pick[:KF_REANCHOR]])
            log(f"[5 seeds] {c}: track disagrees with key frames {_spans(bad)} -> re-seeded at {pick[:KF_REANCHOR]}")
    if again:
        free_gpu()
        boxes.update(track_multi(frames, again, win, base / "_frames"))
        seedmap.update(again)
    free_gpu()
    for x, y in pairs:                                      # state pairs: the shared track split by state
        split_states(frames, boxes, x, y, sorted(acc.get(x, {})), sorted(acc.get(y, {})))
    # every tracked frame judged on its own: size vs the nearest kept key-frame box, look vs the references
    # (+ the kept key-frame boxes: an object's look changes as it is assembled)
    refs2 = {}
    for c in classes:
        ks_c = sorted(acc[c])
        E = [look.emb(frames[k], [acc[c][k]])[0] for k in ks_c]
        refs2[c] = np.vstack([refs[c]] + ([np.stack(E)] if E else [])) if c in refs else (np.stack(E) if E else None)
    refs2 = {c: v for c, v in refs2.items() if v is not None}
    # (3 Dec) TWO-WAY re-tracking of uncertain stretches (optional): repaired boxes replace the tracked ones, the rest
    # of the stretch is dropped (left out of training)
    tw_drop = {}
    if KF_TWOWAY:
        try:
            dj = base / "describe" / "objects.json"
            dobj = json.loads(dj.read_text(encoding="utf-8")).get("objects", {}) if dj.exists() else {}
            tw_drop = twoway_retrack(frames, boxes, classes, alias, look, refs2, first, acc, base, dobj)
        except Exception as e:                              # optional: never stops the pipeline
            log(f"[5 two-way] skipped ({type(e).__name__}: {e})")
    # (3 Dec) MASK INTEGRITY: a mask that absorbed another object -> dropped; an object still visible after its label
    # ended -> incomplete (left out of training)
    # (3 Dec) the size / look rules FIRST, for every object - the integrity check runs on the boxes that SURVIVE them:
    # a box the size rule rejects (the pen's own bloated mask at f140) means that object is NOT there for the trigger
    # (v1-v4 ran before them: the pen still 'had' a box at f140, so the card's growth never had a vanished partner)
    pre_bad = {}
    for c in classes:
        bx, a_c = boxes.get(c, {}), {**acc[c], **(acc.get(alias[c], {}) if c in alias else {})}
        if bx:
            pre_bad[c] = (label_quality(c, bx, a_c, acc[c], alias, look, frames, refs2, first) if KF_QUALITY else
                          label_rules(c, bx, a_c, acc[c], alias, look, frames, refs2, first))
            pre_bad[c] = (pre_bad[c], LAST_SIZE.get(c, ([], None)))
    try:
        hosts_ = part_hosts(D.get("steps") or [], classes) if KF_INTEGRITY else {}
    except Exception:
        hosts_ = {}
    kept_ = {c: {f: b for f, b in boxes.get(c, {}).items() if f not in set(pre_bad.get(c, ([], None))[0])}
             for c in classes}
    mi_drop, mi_inc = mask_integrity(frames, kept_, classes, alias, look, refs2, first, acc, hosts_) if KF_INTEGRITY \
        else ({}, {})
    dropped = {}
    VISIBILITY.clear()
    held_sam = [None]                                       # (2 Dec) SAM2 image predictor for repair_held, loaded once
    for c in classes:
        bx, a_c = boxes.get(c, {}), {**acc[c], **(acc.get(alias[c], {}) if c in alias else {})}
        if not bx:
            continue
        bad, LAST_SIZE[c] = pre_bad[c]
        bad = sorted(set(bad) | {f for f in mi_drop.get(c, ()) if f in bx and f not in acc.get(c, {})})
        size_bad, med = LAST_SIZE.get(c, ([], None))
        if KF_VISIBILITY and size_bad and not KF_QUALITY:
            try:
                if held_sam[0] is None:
                    import sys as _s3
                    _s3.path.insert(0, str(SAM_ROOT))
                    from sam2.build_sam import build_sam2
                    from sam2.sam2_image_predictor import SAM2ImagePredictor
                    held_sam[0] = SAM2ImagePredictor(build_sam2(SAM_CFG, sam_file(SAM_CKPT), device="cuda"))
                import torch as _t3
                others = {oc: acc[oc] for oc in classes if oc != c and oc != alias.get(c) and acc.get(oc)}
                with _t3.inference_mode(), _t3.autocast("cuda", dtype=_t3.bfloat16):
                    vs_ = visibility_states(c, frames, bx, size_bad, acc[c], others, med, look, refs2, alias, first,
                                            held_sam[0])
                n_occ = n_par = 0
                for f, (state, val) in vs_.items():
                    VISIBILITY.setdefault(f, {})[c] = state
                    if state == "PARTIAL":
                        bx[f] = val[0]
                        MASK_AREA.setdefault(alias.get(c, c), {})[f] = val[1]
                        n_par += 1
                        if f in bad:
                            bad.remove(f)
                    else:
                        n_occ += 1
                log(f"[5 visibility] {c}: of {len(size_bad)} dropped frame(s): {n_occ} OCCLUDED (nothing of it to "
                    f"see: no box, frame kept), {n_par} PARTIAL (box on the visible part), "
                    f"{len(size_bad) - n_occ - n_par} uncertain (left out)")
            except Exception as e:
                log(f"[5 visibility] {c}: skipped ({type(e).__name__}: {e})")
        if KF_HELD_REPAIR and size_bad and not KF_QUALITY:
            try:
                if held_sam[0] is None:
                    import sys as _s2
                    _s2.path.insert(0, str(SAM_ROOT))
                    from sam2.build_sam import build_sam2
                    from sam2.sam2_image_predictor import SAM2ImagePredictor
                    held_sam[0] = SAM2ImagePredictor(build_sam2(SAM_CFG, sam_file(SAM_CKPT), device="cuda"))
                import torch as _t
                with _t.inference_mode(), _t.autocast("cuda", dtype=_t.bfloat16):
                    fixed = repair_held(c, frames, bx, size_bad, acc[c], med, look, refs2, alias, first, held_sam[0])
                for f, (nb, n) in fixed.items():
                    bx[f] = nb
                    MASK_AREA.setdefault(alias.get(c, c), {})[f] = n
                    if f in bad:
                        bad.remove(f)
                if size_bad:
                    log(f"[5 held] {c}: {len(fixed)} of {len(size_bad)} too-big masks re-segmented without the hand "
                        f"and kept; not: " + ", ".join(f"{k} {v}" for k, v in REPAIR_WHY.get(c, {}).items() if v))
            except Exception as e:
                log(f"[5 held] {c}: repair skipped ({type(e).__name__}: {e})")
        for f in bad:
            bx.pop(f, None)
        if bad:
            dropped[c] = sorted(bad)
            log(f"[5 look] {c}: {len(bad)} tracked frame(s) dropped (wrong size / looks like something else): "
                f"{_spans(sorted(bad))[:200]}")
    del look
    free_gpu()
    fsup = {c: dict(acc.get(c, {})) for c in classes}
    final, flags, verdict = check(boxes, {}, {c: [None] * N for c in classes}, choice, classes, N,
                                  steps=D.get("steps"), forced=fsup, alias=alias)
    # a part 'fitted onto' its host by check(): believed only if no kept key-frame box shows it apart later
    for c in classes:
        fit = verdict.get(c, {}).get("fitted")
        if not fit:
            continue
        host, k0 = fit["onto"], fit["frame"]
        apart = [k for k in acc[c] if k > k0 and not (k in acc.get(host, {}) and iou(acc[c][k], acc[host][k]) > 0.7)]
        if len(apart) >= 2:
            back = {f: b for f, b in boxes.get(c, {}).items() if f >= k0}
            final[c].update(back)
            del verdict[c]["fitted"]
            log(f"[5 check] '{c}' NOT fitted onto '{host}' at {k0}: key frames {apart[:5]} show it apart "
                f"({len(back)} frames back)")
    for k in ks:
        flags[k] = []
    # (1 Dec) frames where an object IS there but has no label: its label was dropped (look / size), or a short gap
    # (<= 5 frames each side) inside its labelled span. Left out of training (else YOLO learns 'background' there);
    # the preliminary-model repair may fill them
    import bisect
    INCOMPLETE.clear()
    for c in classes:
        fk = sorted(final.get(c, {}))
        if not fk:
            continue
        end = verdict.get(c, {}).get("fitted", {}).get("frame", N)
        dset = set(dropped.get(c, ()))
        for f in range(fk[0], min(fk[-1], end)):
            if f in final[c] or (c in alias and f in final.get(alias[c], {})):   # labelled as its other state
                continue
            if VISIBILITY.get(f, {}).get(c) == "OCCLUDED":   # (2 Dec) hidden: no box is RIGHT there
                continue
            i = bisect.bisect(fk, f)
            if f in dset or (f - fk[i - 1] <= 5 and i < len(fk) and fk[i] - f <= 5):
                INCOMPLETE.setdefault(f, set()).add(c)
    for c, fs in tw_drop.items():                           # (3 Dec) two-way: dropped = the object IS there, no
        for f in fs:                                        # trustworthy box -> never trained as 'no object here'
            if f not in final.get(c, {}) and not (c in alias and f in final.get(alias[c], {})):
                INCOMPLETE.setdefault(f, set()).add(c)
    for f, cs in mi_inc.items():                            # (3 Dec) still visible after its label ended
        for c in cs:
            if f not in final.get(c, {}) and not (c in alias and f in final.get(alias[c], {})):
                INCOMPLETE.setdefault(f, set()).add(c)
    if INCOMPLETE:
        log(f"[5 incomplete] {len(INCOMPLETE)}/{N} frames have an object without a label: left out of training "
            f"unless the repair step fills them")
    for c in classes:
        if final.get(c) and verdict.get(c, {}).get("verdict") == "MISSING":
            verdict[c] = {"verdict": "OK", "frames": len(final[c]), "support": 1.0, "flagged": 0}
        elif c in verdict:
            verdict[c]["frames"] = len(final.get(c, {}))
            verdict[c]["key_frames"] = len(acc.get(c, {}))
    removed = {c: [k for k, _ in r] for c, r in rej.items()}
    return final, flags, verdict, seedmap, dropped, removed


def last_frame_seeds(base, frames, classes, min_score=0.5):
    """The video ENDS with the finished product, mostly alone: LLMDet-L + SAM2 on the last frame, a sure box
    (score >= min_score) becomes a second seed. SAM2 keeps every seed frame in its memory, so the end of the
    video is pulled back to the right object (on the pen: the 'pen' track had shrunk to the blue tip).
    -> {class: (frame, box)}; also first/last.jpg + last.json to look at"""
    k = len(frames) - 1
    f = frames[k]
    best = {"llmdet": resolve(det_llmdet([f], classes, "llmdet"), classes, 1)}
    free_gpu()
    R = sam_refine([f], best)["llmdet"]
    free_gpu()
    out, shapes = {}, []
    for c in classes:
        r = R[c][0]
        if r and r[4] >= min_score and not any(iou(r[:4], b) > 0.7 for _, b in out.values()):
            out[c] = (k, [float(v) for v in r[:4]])
            shapes.append({"label": cname(c), "text": f"auto last {r[4]:.2f}", "points": [r[:2], r[2:4]],
                           "group_id": None, "shape_type": "rectangle", "flags": {}})
    d = base / "first"
    cv2.imwrite(str(d / "last.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
    (d / "last.json").write_text(json.dumps({"version": "0.4.10", "flags": {}, "shapes": shapes, "imagePath": "last.jpg",
                                             "imageData": None, "imageHeight": f.shape[0], "imageWidth": f.shape[1],
                                             "frame_index": k}, indent=2), encoding="utf-8")
    log(f"[5 seeds] last frame f{k}: " + (", ".join(f"{c} {R[c][0][4]:.2f}" for c in out) or "nothing sure")
        + "  (sure boxes only, score >= %.1f)" % min_score)
    return out


def drop_size_drift(boxes, ref, lo=0.35, hi=2.5):
    """A rigid part keeps its size (top camera): a mask 2.5x bigger than at its checked seed has spread over
    another object (the refill over the whole pen), one 0.35x as big has shrunk to a fragment (the pen to its
    blue tip). Mask pixels, not box area: a thin part turned 45 degrees has a 3x bigger box, the same mask.
    Those frames lose the label (no label is better than a wrong one). -> {class: [dropped frames]}"""
    dropped = {}
    for c, a0 in ref.items():
        A = MASK_AREA.get(c, {})
        bad = [k for k in boxes.get(c, {}) if k in A and not lo <= A[k] / max(1, a0) <= hi]
        for k in bad:
            del boxes[c][k]
        if bad:
            dropped[c] = sorted(bad)
            log(f"[5 size] {c}: {len(bad)} frame(s) dropped, mask not {lo:g}-{hi:g}x its seed size "
                f"({a0} px): {_spans(sorted(bad))}")
    return dropped


def _spans(ks):
    """[3,4,5,9] -> 'f3-5, f9'"""
    out, s = [], None
    for i, k in enumerate(ks):
        if s is None:
            s = k
        if i == len(ks) - 1 or ks[i + 1] != k + 1:
            out.append(f"f{s}" + (f"-{k}" if k != s else ""))
            s = None
    return ", ".join(out)


def lifespans(final, verdict, classes):
    """each object's frames: first labelled .. the frame before it is fitted (else its last label)"""
    out = {}
    for c in classes:
        ks = sorted(final.get(c, {}))
        if ks:
            fit = verdict.get(c, {}).get("fitted", {}).get("frame")
            out[c] = (ks[0], fit - 1 if fit is not None else ks[-1])
    return out


def refine_self_training(frames, boxes, final, flags, verdict, classes, seedmap, win, base, ref, max_seeds=5):
    """SELF-TRAINING round (automatic, for 'track only' objects). SAM2 loses a small part in the hand (the pen
    cap from f73) and LLMDet cannot find it there - but a YOLO trained on THIS video's reliable frames knows
    exactly that part. 1) train a quick YOLO on the frames where every living object has a label and nothing
    serious is flagged, 2) run it on every frame, 3) its sure, steady boxes where an object has no label (or a
    label far from it) become extra SAM2 seeds, 4) re-track those objects + size check.
    -> boxes, seedmap, preds (preds[k][class] = (conf, box), used to remove labels that sit on another object)"""
    from ultralytics import YOLO
    N, H, W = len(frames), frames[0].shape[0], frames[0].shape[1]
    life = lifespans(final, verdict, classes)
    serious = lambda k: any("tracker alone" not in f and "filled from" not in f for f in flags[k])
    reliable = [k for k in range(N) if not serious(k)
                and all(k in final[c] for c, (s, e) in life.items() if s <= k <= e)]
    log(f"\n[7 refine] self-training: {len(reliable)}/{N} reliable frames (every living object labelled, "
        f"nothing serious flagged)")
    if len(reliable) < 20:
        log("[7 refine] too few reliable frames - skipped")
        return boxes, seedmap, None
    tmp = base / "_refine"
    shutil.rmtree(tmp, ignore_errors=True)
    lab = tmp / "labels"
    lab.mkdir(parents=True)
    for k in reliable:
        name = f"r_{k:04d}.jpg"
        cv2.imwrite(str(lab / name), frames[k], [cv2.IMWRITE_JPEG_QUALITY, 95])
        shapes = [{"label": cname(c), "points": [b[:2], b[2:4]], "shape_type": "rectangle"}
                  for c in classes for b in [final[c].get(k)] if b]
        (lab / name.replace(".jpg", ".json")).write_text(json.dumps(
            {"shapes": shapes, "imagePath": name, "imageHeight": H, "imageWidth": W}), encoding="utf-8")
    (lab / "classes.txt").write_text("\n".join(cname(c) for c in classes) + "\n", encoding="utf-8")
    data, names = to_yolo(lab, tmp / "yolo")
    free_gpu()
    T = time.time()
    YOLO(str(YOLO_BASE)).train(data=str(data), epochs=40, imgsz=640, batch=16, workers=0, cache="ram",
                               project=str(tmp), name="round1", exist_ok=True, patience=15, plots=False,
                               verbose=False)
    m = YOLO(str(tmp / "round1" / "weights" / "best.pt"))
    by = {cname(c): c for c in classes}
    preds = []
    for f in frames:
        r = m.predict(f, conf=0.25, imgsz=640, verbose=False)[0]
        p = {}
        for b, s, ci in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            c = by.get(m.names[int(ci)])
            if c and s > p.get(c, (0,))[0]:
                p[c] = (float(s), [float(v) for v in b])
        preds.append(p)
    del m
    free_gpu()
    log(f"[7 refine] round-1 YOLO trained + run on all frames in {time.time() - T:.0f} s")
    retrack = {}
    for c, (s, e) in life.items():
        cand = []
        for k in range(s, e + 1):
            if c not in preds[k] or preds[k][c][0] < 0.6:
                continue
            cf, pb = preds[k][c]
            lb = final[c].get(k)
            if lb is not None and iou(lb, pb) >= 0.3:       # the label agrees with the model: nothing to fix
                continue
            steady = any(0 <= j < N and c in preds[j] and iou(preds[j][c][1], pb) > 0.5 for j in (k - 1, k + 1))
            other = any(d != c and d in preds[k] and preds[k][d][0] > cf and iou(preds[k][d][1], pb) > 0.7
                        for d in classes)
            if steady and not other:
                cand.append((cf, k, pb))
        picks = []
        for cf, k, pb in sorted(cand, reverse=True):
            if len(picks) < max_seeds and all(abs(k - j) >= 4 for j, _ in picks + seedmap.get(c, [])):
                picks.append((k, pb))
        if picks:
            retrack[c] = seedmap.get(c, []) + sorted(picks)
            log(f"[7 refine] {c}: model finds it where the track lost it -> extra seeds {sorted(k for k, _ in picks)}")
    if retrack:
        boxes.update(track(frames, retrack, win, base / "_frames"))
        seedmap.update(retrack)
        drop_size_drift(boxes, {c: v for c, v in ref.items() if c in retrack})
    else:
        log("[7 refine] the model agrees with the tracks - nothing to re-track")
    shutil.rmtree(tmp / "yolo", ignore_errors=True)
    return boxes, seedmap, preds


def drop_conflicts(final, flags, preds, classes, conf=0.6):
    """a label that sits on ANOTHER object: the round-1 model sees that other object there (sure) and does not
    see this one there (the refill's track spread over the whole pen) -> the label is removed"""
    gone = {}
    for k, p in enumerate(preds):
        for c in classes:
            b = final.get(c, {}).get(k)
            if b is None:
                continue
            own = p.get(c)
            if own and own[0] >= 0.3 and iou(own[1], b) > 0.3:
                continue
            hit = [d for d in classes if d != c and d in p and p[d][0] >= conf and iou(p[d][1], b) > 0.6]
            if hit:
                del final[c][k]
                flags[k].append(f"{c}: label removed (the model sees {hit[0]} there)")
                gone.setdefault(c, []).append(k)
    for c, ks in gone.items():
        log(f"[7 refine] {c}: {len(ks)} label(s) removed - another object is there: {_spans(ks)}")
    return gone


def first_frame_only(a, base):
    """Track straight from the first frame, no Detect: the boxes checked in first/first.json are the only
    seeds and SAM2 follows them ('track only' for every object). Used when Detect was not run, or was run for
    other objects. Writes a detect/ folder without detector boxes so the rest of the pipeline works as usual."""
    J = json.loads((base / "first" / "first.json").read_text(encoding="utf-8"))
    names = [s["label"] for p in keyframe_files(base) for s in json.loads(p.read_text(encoding="utf-8")).get(
        "shapes", []) if s.get("shape_type", "rectangle") == "rectangle"]      # (27 Nov) every key frame's objects
    order = (base / "first" / "classes.txt").read_text(encoding="utf-8").split() \
        if (base / "first" / "classes.txt").exists() else []
    names = sorted(set(names), key=lambda n: (order.index(n) if n in order else len(order), names.index(n)))
    classes = [n.replace("_", " ") for n in names]
    if not classes:
        sys.exit("[track] no boxes on the first frame: draw them in Frames (edit) first")
    pf = base / "sop_prompt.txt"
    prompt = pf.read_text(encoding="utf-8") if pf.exists() else ""
    steps, per, _ = objects_from_prompt(prompt)
    frames, times, vfps, step = read_frames(J["video"], a.fps)
    N = len(frames)
    det = base / "detect"
    det.mkdir(parents=True, exist_ok=True)
    (det / "detect.json").write_text(json.dumps(
        {"video": J["video"], "prompt": prompt, "fps": a.fps, "N": N, "times": times, "classes": classes,
         "steps": [{"text": s, "objects": o} for s, o in zip(steps, per)], "detectors": [], "table": {},
         "auto_choice": {}, "windows": {c: [0, N - 1] for c in classes}, "R": {}, "first_frame_only": True}),
        encoding="utf-8")
    (det / "choice.json").write_text(json.dumps({c: TRACK_ONLY for c in classes}, indent=1), encoding="utf-8")
    log(f"[track] from the FIRST FRAME only (no Detect): {', '.join(classes)}  ->  SAM2 follows the checked boxes, "
        f"{N} frames (every {step}. of {vfps:.2f} fps)")
    return frames


def stage_track(a, base, frames=None):
    det = base / "detect"
    first = base / "first" / "first.json"
    fresh = None
    if first.exists():
        labels = {s["label"] for p in keyframe_files(base) for s in json.loads(p.read_text(encoding="utf-8")).get(
            "shapes", [])}
        D0 = json.loads((det / "detect.json").read_text(encoding="utf-8")) if (det / "detect.json").exists() else {}
        # no Detect, or Detect made for other objects / before the first frame was checked: first frame only;
        # (27 Nov) key frames: always from the checked key frames alone
        if not D0 or labels - {cname(c) for c in D0.get("classes", [])} or D0.get("first_frame_only") \
                or len(keyframe_files(base)) > 1:
            fresh = first_frame_only(a, base)
    if fresh is not None:
        frames = fresh
    D = json.loads((det / "detect.json").read_text(encoding="utf-8"))
    choice = json.loads((det / "choice.json").read_text(encoding="utf-8"))
    classes = [c for c in D["classes"] if choice.get(c, "skip") != "skip"]
    R, N, win = D["R"], D["N"], {c: v for c, v in D["windows"].items()}
    if frames is None:
        frames, _, _, _ = read_frames(D["video"], D["fps"])
    if len(frames) != N:
        sys.exit(f"video has {len(frames)} frames now, detect stage had {N}: run --stage detect again")
    T = time.time()
    kpres, kfs = keyframe_seeds(base, classes, N)
    if kfs:                                                 # (27 Nov) checked key frames: the only seeds
        final, flags, verdict, seedmap, size_dropped, kf_removed = (track_keyframes if KF_TRUST else
                                                                    track_keyframes_auto)(
            frames, D, choice, classes, N, win, kpres, kfs, base)
        return _track_outputs(a, base, frames, D, classes, choice, win, seedmap, final, flags, verdict,
                              size_dropped, {}, T, key_frames=kfs, kf_removed=kf_removed)
    _, _, cons = compare_detectors(R, classes, N)
    forced = first_seeds(base, classes, N)                  # checked first-frame boxes: trusted seeds
    if forced:
        log(f"[5 seeds] first frame (checked): " + ", ".join(f"{c} f{k}" for c, (k, _) in forced.items()))
    pairs = [(x, y) for x, y in state_pairs(classes)]
    alias = {**{x: y for x, y in pairs}, **{y: x for x, y in pairs}}
    hosts = {} if getattr(a, "no_host_rule", False) else \
        part_hosts(D.get("steps"), classes)                 # (27 Nov) 'X into / onto Y': X starts outside Y
    if hosts:
        log("[5 seeds] parts and what they are fitted to (SOP): "
            + "; ".join(f"{c} -> {' / '.join(h)}" for c, h in hosts.items()))
    for x, y in pairs:                                      # one physical object: tracked over the whole video
        win[x], win[y] = [0, N - 1], [0, N - 1]
    seedmap = {}
    for c in classes:
        if choice[c] == TRACK_ONLY:                         # only the hand-checked first-frame box starts it
            seedmap[c] = []
            if c not in forced:
                log(f"[5 seeds] {c}: 'track only' needs a box on the first frame - draw it in Frames (edit)")
        else:
            src = choice[c] if choice[c] in R or choice[c] == "consensus" else "consensus"
            seedmap[c] = seeds(R, cons, c, src, win, hosts=hosts.get(c, ()))
        if c in forced:                                    # a box checked by hand = the ONLY start seed; the
            k0, b0 = forced[c]                              # detector's seeds may land on another object (the
            win[c][0] = min(win[c][0], k0)                  # battery cover went 0.79 -> 0.04 that way); they
            seedmap[c] = [(k0, b0)]                         # only fill gaps later (gap_seeds)
    for x, y in pairs:                                      # the later state's seeds go to the shared track
        extra_s = [s for s in seedmap.pop(y, []) if all(abs(s[0] - k) >= 3 for k, _ in seedmap[x])]
        seedmap[x] = (seedmap[x] + extra_s)[:6]
        if y in forced and all(abs(forced[y][0] - k) >= 1 for k, _ in seedmap[x]):
            seedmap[x].append(forced[y])
    if forced:                                              # the end of the video: a second, automatic seed
        for c, (k, b) in last_frame_seeds(base, frames, [c for c in classes if c in forced and c not in alias]).items():
            if all(abs(k - j) >= 3 for j, _ in seedmap[c]):
                seedmap[c].append((k, b))
    for c, sd in seedmap.items():
        log(f"[5 seeds] {c}" + (f" (+ {alias[c]}: same object)" if c in alias else "") + ": "
            + (", ".join(f"f{k}" for k, _ in sd) or "NONE (not found)"))
    fsup = {c: {k: b} for c, (k, b) in forced.items()}
    boxes = track(frames, seedmap, win, base / "_frames")
    # gap seeds: for objects started from a checked box, a detector seed is added only where that track LOST
    # the object, and only near where it was last seen (a seed on another object is rejected)
    gap = {}
    for c in [c for c in forced if c in seedmap and choice[c] != TRACK_ONLY]:
        src = choice[c] if choice[c] in R or choice[c] == "consensus" else "consensus"
        tb, add = boxes.get(c, {}), []
        # (no host rule here: a gap seed must lie next to the CHECKED track already - inside the mouse is right
        #  then; with the rule the battery's recall fell 0.72 -> 0.20 on packing_box_auto)
        for k, b in seeds(R, cons, c, src, win, nmax=6):
            if k in tb:
                continue
            last = [j for j in tb if j < k] or [j for j in tb if j > k]
            if not last:
                continue
            p = tb[max(last) if max(last) < k else min(last)]
            diag = ((p[2] - p[0]) ** 2 + (p[3] - p[1]) ** 2) ** 0.5
            dist = (((b[0] + b[2]) - (p[0] + p[2])) ** 2 + ((b[1] + b[3]) - (p[1] + p[3])) ** 2) ** 0.5 / 2
            if dist <= 1.5 * diag and 0.25 <= area(b) / max(1.0, area(p)) <= 4:
                add.append((k, b))
        if add:
            gap[c] = seedmap[c] + add
            log(f"[5 seeds] {c}: gap seeds where the checked track lost it: {[k for k, _ in add]}")
    if gap:
        boxes.update(track(frames, gap, win, base / "_frames"))
        seedmap.update(gap)
    # size drift: a part's mask much bigger / smaller than at its checked first-frame seed is no longer that part
    ref = {c: MASK_AREA[c][forced[c][0]] for c in forced if c in MASK_AREA and forced[c][0] in MASK_AREA[c]}
    size_dropped = drop_size_drift(boxes, ref)
    # recovery by look: where the checked track lost a part (or its frames were just dropped for size drift)
    rec = recover_seeds(frames, boxes, forced, win, [c for c in classes if c not in alias]) if RECOVER else {}
    free_gpu()
    if rec:
        again = {c: seedmap[c] + rec[c] for c in rec}
        boxes.update(track(frames, again, win, base / "_frames"))
        seedmap.update(again)
        for c in again:                                     # the new track is checked for size the same way
            if c in ref:
                ref[c] = MASK_AREA[c].get(forced[c][0], ref[c])
        more = drop_size_drift(boxes, {c: ref[c] for c in again if c in ref})
        for c, ks in more.items():
            size_dropped[c] = sorted(set(size_dropped.get(c, [])) | set(ks))
    for x, y in pairs:                                      # split the shared track where its LOOK changes
        if len(boxes.get(x, {})) < 6:
            continue
        na, nb = state_steps(D.get("steps"), x, y, classes)
        t, cuts = appearance_switch(frames, boxes[x], na, nb)
        boxes[y] = {k: v for k, v in boxes[x].items() if k >= t}
        boxes[x] = {k: v for k, v in boxes[x].items() if k < t}
        log(f"[5 state] '{x}' -> '{y}' at frame {t}  (appearance changes at {cuts}; SOP: {na} step(s) as "
            f"'{x}', {nb} as '{y}')")
    free_gpu()
    final, flags, verdict = check(boxes, R, cons, choice, classes, N, steps=D.get("steps"), forced=fsup,
                                  alias=alias)
    # one correction round: where >= 2 DETECTORS AGREE the object is somewhere else than the tracker, steadily
    # (same place in the neighbouring frame too), those frames become extra seeds and the object is tracked
    # again. One detector against the tracker is a tie (on Packing_box re-seeding from LLMDet alone made the
    # battery worse: precision 0.88 -> 0.78), so then the frame is only flagged.
    extra = {}
    for c in classes:
        if c in alias or c in forced or choice[c] == TRACK_ONLY:   # state pairs: one shared, split track;
            continue                                        # a box checked by hand beats the detectors' 'elsewhere'
        if c in hosts:                                      # (27 Nov) a part fitted into / onto another: only its
            continue                                        # start seed - later detections of it are look-alikes
        tb = boxes.get(c, {})
        ks = [k for k in range(N) if cons[c][k] and cons[c][k][0] >= 2 and cons[c][k][2] >= 0.35
              and k in final.get(c, {}) and iou(tb.get(k, [0, 0, 0, 0]), cons[c][k][1]) < 0.1
              and not inside_host(cons[c][k][1], k, cons, hosts.get(c, ()))       # (27 Nov) not inside its host
              and any(0 <= j < N and cons[c][j] and cons[c][j][0] >= 2 and iou(cons[c][j][1], cons[c][k][1]) > 0.5
                      for j in (k - 1, k + 1))]
        ks.sort(key=lambda k: -cons[c][k][2])
        add = []
        for k in ks:
            if len(add) < 3 and all(abs(k - j) >= 3 for j in add + [s for s, _ in seedmap[c]]):
                add.append(k)
        if add:
            extra[c] = seedmap.get(c, []) + [(k, cons[c][k][1]) for k in sorted(add)]
            log(f"[5 re-seed] {c}: detectors agree it is elsewhere -> extra seeds {sorted(add)}")
    if extra:
        boxes.update(track(frames, extra, win, base / "_frames"))
        seedmap.update(extra)
        final, flags, verdict = check(boxes, R, cons, choice, classes, N, steps=D.get("steps"), forced=fsup,
                                      alias=alias)
    free_gpu()
    # self-training round for 'track only' objects (no detector to repair their tracks): a YOLO trained on the
    # reliable frames finds them where SAM2 lost them -> extra seeds, re-track; labels on another object go
    refined = {}
    if not getattr(a, "no_refine", False) and any(choice.get(c) == TRACK_ONLY for c in classes):
        boxes, seedmap, preds = refine_self_training(frames, boxes, final, flags, verdict, classes, seedmap, win,
                                                     base, ref)
        if preds:
            final, flags, verdict = check(boxes, R, cons, choice, classes, N, steps=D.get("steps"), forced=fsup,
                                          alias=alias)
            refined = drop_conflicts(final, flags, preds, classes)
        free_gpu()
    return _track_outputs(a, base, frames, D, classes, choice, win, seedmap, final, flags, verdict, size_dropped,
                          refined, T)


def _track_outputs(a, base, frames, D, classes, choice, win, seedmap, final, flags, verdict, size_dropped, refined, T,
                   key_frames=None, kf_removed=None):
    """the track stage's results: labels/ (AnyLabeling), checks/ sheets, checks/report.json, the summary"""
    N = len(frames)
    lab = base / "labels"
    if lab.exists():
        shutil.rmtree(lab)
    write_anylabeling(lab, frames, D["times"], final, flags, classes, a.name)
    sheets(base / "checks", frames, final, flags, classes, verdict)
    rep = {"video": D["video"], "prompt": D["prompt"], "classes": classes, "choice": choice, "windows": win,
           "seeds": {c: [k for k, _ in s] for c, s in seedmap.items()}, "verdicts": verdict,
           "size_dropped": size_dropped, "refine_removed": refined,
           "flagged_frames": sorted(k for k in range(N) if flags[k]), "track_time_s": round(time.time() - T, 1)}
    if key_frames:
        rep["key_frames"], rep["key_frame_removed"] = key_frames, kf_removed or {}
    if a.compare:
        rep["vs_hand_labels"] = compare(lab, Path(a.compare), classes)
    (base / "checks" / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    log(f"\n[5 checks]  ({rep['track_time_s']} s to track)")
    for c in classes:
        v = verdict[c]
        log(f"    {cname(c):22s} {v['verdict']:8s} frames {v.get('frames', 0):4d}  support {v.get('support', 0):.0%}"
            f"  flagged {v.get('flagged', 0)} (serious {v.get('serious', 0)})  ({choice[c]})"
            + (f"   ({v['why']})" if v.get("why") else "")
            + (f"   fitted onto {v['fitted']['onto']} at f{v['fitted']['frame']}" if v.get("fitted") else ""))
    log(f"    frames to look at: {len(rep['flagged_frames'])}/{N}")
    if a.compare:
        log("  vs hand labels:")
        for c, r in rep["vs_hand_labels"].items():
            log(f"    {c:22s} {r}")
    log(f"  labels  : {lab}\n  look at : {base / 'checks' / 'classes.jpg'}")
    return classes, verdict, lab


def _pid_alive(pid):
    """is process `pid` still running (Windows: OpenProcess + exit code; elsewhere: signal 0)"""
    try:
        if sys.platform == "win32":
            import ctypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, int(pid))         # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k.GetExitCodeProcess(h, ctypes.byref(code))
            k.CloseHandle(h)
            return bool(ok) and code.value == 259              # STILL_ACTIVE
        import os
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def take_lock(base):
    """(27 Nov) ONE run per dataset at a time: two runs share base/_frames (each track() deletes and rewrites it),
    so a second run made the first crash ('_frames/00068.jpg not found'). A lock file with the PID; a lock left by
    a run that died is taken over."""
    import atexit
    import os
    base.mkdir(parents=True, exist_ok=True)
    lk = base / "_running.lock"
    if lk.exists():
        try:
            other = int(lk.read_text().split()[0])
        except Exception:
            other = None
        if other and other != os.getpid() and _pid_alive(other):
            sys.exit(f"[busy] {base.name} is already being processed (process {other}) - wait for it to finish, "
                     f"or stop it first")
    lk.write_text(f"{os.getpid()} {time.strftime('%Y-%m-%d %H:%M:%S')}")
    atexit.register(lambda: lk.unlink(missing_ok=True) if lk.exists() and lk.read_text().split()[0] == str(os.getpid())
                    else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["first", "detect", "track", "all", "eval", "model"], default="all")
    ap.add_argument("--conf", type=float, default=0.25, help="--stage model: lowest box confidence kept")
    # (25 Nov) ⑪ ⑫ ⑭
    ap.add_argument("--init", help="FINE-TUNE this existing detector (.pt) instead of training YOLO11s from scratch")
    ap.add_argument("--mix", action="append", help="an existing YOLO dataset dir (with data.yaml) mixed into training")
    ap.add_argument("--aug-rare", type=int, default=0, help="augmented copies per training image with a rare class")
    ap.add_argument("--rare-share", type=float, default=0.3, help="rare = in fewer than this share of the images")
    ap.add_argument("--rare", default="", help="the rare classes, comma separated (default: by --rare-share)")
    ap.add_argument("--aug-online", default=None,
                    help="online augmentation steps, comma separated: " + ", ".join(AUG_ONLINE) + " ('' = none)")
    ap.add_argument("--aug-kinds", default="", help="augmented copies of every training image, kinds: "
                                                    + ", ".join(AUG_KINDS))
    ap.add_argument("--aug-copies", type=int, default=0, help="augmented copies per training image")
    ap.add_argument("--weights", help="--stage eval: the detector to evaluate")
    ap.add_argument("--baseline", help="--stage eval: a detector to compare with")
    ap.add_argument("--labels", help="--stage eval: AnyLabeling labels of the held-out video (precision / recall / AP)")
    ap.add_argument("--first-frame", type=int, default=0, help="--stage first: which sampled frame (default 0)")
    ap.add_argument("--every", type=int, default=0,
                    help="--stage first: KEY FRAMES - LLMDet-L + SAM2 on every N-th sampled frame + the last one, "
                         "checked by hand, then Track seeds SAM2 from all of them (0 = the first frame only)")
    ap.add_argument("--video")
    ap.add_argument("--prompt", help="the SOP text (numbered steps)")
    ap.add_argument("--prompt-file")
    ap.add_argument("--classes", help="override the object list: 'a, b, c'")
    ap.add_argument("--name", required=True, help="dataset / model name -> weights/<name>.pt")
    ap.add_argument("--detectors", default="llmdet,llmdet_b", help="which detectors try: " + ", ".join(DETECTORS))
    ap.add_argument("--fps", type=float, default=5.0, help="frames per second to label (default 5)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=30, help="stop after this many epochs without improvement")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-train", action="store_true", help="stop after the checks")
    ap.add_argument("--no-refine", action="store_true",
                    help="track: no self-training round for 'track only' objects")
    ap.add_argument("--no-host-rule", action="store_true",
                    help="track: switch off 'a part starts outside what it is fitted to' (start seeds)")
    ap.add_argument("--from-labels", help="AnyLabeling dir (corrected) -> export + train only")
    ap.add_argument("--compare", help="hand-checked AnyLabeling dir of the same video (score the auto labels)")
    ap.add_argument("--force", action="store_true", help="overwrite weights/<name>.pt")
    ap.add_argument("--kf-trust", action="store_true",
                    help="track: key frames checked by hand = the truth (old rule); default: detector key frames "
                         "are evidence, judged automatically")
    ap.add_argument("--base-model", default="yolo11s", choices=list(BASE_MODELS),
                    help="train: the detector trained (from its pretrained weights)")
    ap.add_argument("--repair", action="store_true",
                    help="train: a preliminary model on the complete frames repairs the labels first (look-checked)")
    a = ap.parse_args()
    if a.kf_trust:
        global KF_TRUST
        KF_TRUST = True
    base = ROOT / "outputs/_dataset" / a.name
    if a.stage != "eval":
        take_lock(base)
    if a.from_labels:
        if (ROOT / "weights" / f"{a.name}.pt").exists() and not a.force:
            sys.exit(f"weights/{a.name}.pt exists - choose another --name or pass --force")
        train_and_pick(Path(a.from_labels), base, a.name, a)
        return
    if a.stage == "first":
        stage_first(a, base)
        return
    if a.stage == "model":
        if not a.weights or not a.video:
            sys.exit("--stage model needs --weights (a trained detector) and --video")
        stage_model(a, base)
        return
    if a.stage == "eval":
        if not a.weights or not (a.video or a.labels):
            sys.exit("--stage eval needs --weights and --video (or --labels)")
        stage_eval(a, base)
        return
    frames = stage_detect(a, base) if a.stage in ("detect", "all") else None
    if a.stage == "detect":
        return
    classes, verdict, lab = stage_track(a, base, frames)
    if a.stage == "track" or a.no_train:
        log(f"\n[stop] fix the labels in AnyLabeling if needed, then train:\n  "
            f"python prompt_to_detector.py --from-labels \"{lab}\" --name {a.name}")
        return
    drop = [cname(c) for c in classes if verdict[c]["verdict"] in ("BAD", "MISSING")]
    if drop:
        log(f"[6 train] left out (BAD / MISSING): {', '.join(drop)}")
    if (ROOT / "weights" / f"{a.name}.pt").exists() and not a.force:
        sys.exit(f"weights/{a.name}.pt exists - choose another --name or pass --force")
    train_and_pick(lab, base, a.name, a, drop)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
