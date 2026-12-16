"""ref_identity.py - (7 Dec) Button 1 reference identity: WHICH box on the video is each SOP object, decided from the
SOP text, how it looks and whether it takes part in the work, before anything is tracked.
  spread frames -> candidates from the detectors (full frame + overlapping tiles for small / missing objects)
  -> SAM2 masks -> per region: detector score, SigLIP2 text margin on the MASKED object (optional), 'static'
  (same spot + same look on the first AND last frame) -> an object the SOP moves cannot be a static region
  -> per-frame assignment -> DINOv3-cleaned reference bank.
Defaults = the best measured on the hand labels (research/ref_ab.py, 7 Dec; reference precision box / packing):
  10 frames + detector score 0.882 / 0.920; + SigLIP2 text 0.2 on the box crop 0.939 / 0.960 (DEFAULT);
  mask crop, tiles 'always', assignment with NULL, YOLOE: no gain or worse; tiles 'auto' on WeDetect only = same
  as on WeVisOne too, 4 min faster; 'moved cannot be static' flag clean (0 moved-object regions flagged).
Every setting is in SETTINGS (the detection window's 'Identity settings' tab changes them through configure()).
Entry: build_references(video, sop, fps, work, cfg) -> {item: {"classes", "phrases", "refs": [{frame, box, score}]}}"""
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import prompt_to_detector as P  # noqa: E402

# ===== Configuration =====
# key: (default, window label, kind, choices / help) - kind: int, float, bool, choice, multi, text
SETTINGS = {
    "frames": (10, "reference frames", "int", "first, last, spread middle, 2 calmest + 2 busiest"),
    "sources": (["wevisone_2b", "wedetect_l"], "candidate detectors", "multi",
                ["wevisone_2b", "wedetect_l", "wedetect_b", "yoloe", "sam31", "gdino_b"]),
    "use_phrases": (False, "SOP phrases too ('black computer mouse')", "bool", "else the object names only"),
    "det_min": (0.05, "detector min score", "float", "lower = more candidates (recall first)"),
    "det_scale": ("raw", "detector score scale", "choice", ["raw", "own best = 1"]),
    "tiles": ("auto", "small objects: tiles", "choice", ["off", "auto", "always"]),
    "tile_sources": (["wedetect_l"], "tile detectors", "multi",
                     ["wevisone_2b", "wedetect_l", "wedetect_b", "yoloe", "sam31", "gdino_b"]),
    "tile_grid": (2, "tile grid (n x n)", "int", "2 = 4 tiles, 3 = 9 tiles"),
    "tile_overlap": (0.25, "tile overlap", "float", "share of a tile shared with its neighbour"),
    "small_obj_px": (40, "small object (px, short side)", "int", "auto tiles: objects smaller or not found"),
    "max_share": (0.30, "max box share of the frame", "float", "bigger boxes = table / whole sheet"),
    "merge_iou": (0.7, "same region IoU", "float", "two tight boxes this alike = one region"),
    "w_det": (0.8, "weight: detector score", "float", "measured best: 0.8 (with text 0.2)"),
    "w_text": (0.2, "weight: text (SigLIP2)", "float", "measured best: 0.2 on the box crop (0 = off)"),
    "text_crop": ("box", "text check on", "choice", ["box", "mask"]),
    "text_vs": ("objects + scene", "text competes with", "choice", ["objects + scene", "objects only"]),
    "scene": ("a hand, a person, an arm, the table, the background", "scene words", "text",
              "comma list: things that are NOT SOP objects"),
    "text_t": (2.0, "text margin softness", "float", "logit margin / this -> sigmoid"),
    "must_move": (True, "an object the SOP moves cannot be static", "bool",
                  "static = same spot + same look on the first AND last frame (a ticket, a fixture)"),
    "static_penalty": (0.6, "static penalty", "float", "score x (1 - this) for such a region"),
    "static_iou": (0.8, "static: box IoU", "float", "same spot on the first / last frame"),
    "static_look": (0.85, "static: look similarity", "float", "same look (DINOv3) on the first / last frame"),
    "size_check": (False, "size consistency (2nd pass)", "bool", "measured: box 0.939 -> 0.909, so off"),
    "size_range": (4.0, "size range (x / ÷ the median)", "float", "4 = 0.25x - 4x the object's median box area"),
    "size_penalty": (0.7, "size penalty", "float", "score x (1 - this) outside the range"),
    "tiny_px": (30, "tiny part (px, short side)", "int", "the next three rules apply below this size"),
    "tiny_agree": (0.5, "tiny: one detector only penalty", "float", "score x (1 - this) unless 2 detectors agree"),
    "tiny_hand": (0.7, "tiny: on a hand penalty", "float", "score x (1 - this) on a MediaPipe hand (0.3 if 2 agree)"),
    "relations": (True, "SOP relations ('X into Y': the region X's mask lies in = Y)", "bool",
                  "Y's look is learned there; the region looking most like it gets a bonus for Y"),
    "rel_contain": (0.8, "relation: mask share inside", "float", "share of X's SAM2 mask inside the region"),
    "rel_conf": (0.5, "relation: X's own min score", "float", "X must be identified surely first"),
    "rel_bonus": (0.3, "relation: bonus", "float", "added to Y's score on the region that looks most like Y"),
    "rel_margin": (0.03, "relation: look margin", "float", "that region vs the next most Y-like region"),
    "phys_tracks": (True, "physical-object tracks (SAM2 from frame 1)", "bool",
                    "SOP relations decided on tracked objects over the whole video; can swap two names"),
    "track_fps": (6.0, "track fps", "float", "2.5 let SAM2 swap the two mouse shells; 6 kept them apart"),
    "track_width": (960, "track frame width (px)", "int", "frames are scaled to this for SAM2"),
    "track_run": (3, "relation: frames in a row", "int", "X inside Y's track for this many tracked frames"),
    "track_bonus": (0.5, "track correction bonus", "float", "+ for the proven track, - for the old one"),
    "reid": (True, "track check + re-identification (DINOv3 memory)", "bool",
             "uncertain track frames are not used; lost objects are found again by WeDetect + look"),
    "reid_drop": (0.15, "track check: look drop", "float", "below the track's own baseline look by this: uncertain"),
    "reid_jump": (0.8, "track check: jump (x box diagonal)", "float", "a jump this big needs the look to agree"),
    "reid_match": (0.55, "re-ID: min look similarity", "float", "a candidate must look this much like the lost object"),
    "reid_every": (6, "re-ID: search every n tracked frames", "int", "while an object is uncertain / lost"),
    "min_score": (0.15, "min score (else no box)", "float", "below: the object takes nothing on the frame"),
    "assignment": ("greedy", "assignment", "choice", ["greedy", "with NULL"]),
    "ambiguous": (0.05, "ambiguity gap (with NULL)", "float", "best vs 2nd-best region closer: no reference"),
    "small_px": (48, "context crop below (px)", "int", "tiny crops: the context crop's text counts too"),
    "ctx": (0.25, "context crop padding", "float", "share added on every side"),
    "look": ("dinov3", "look model (bank)", "choice", ["dinov3", "dinov2"]),
    "bank": (True, "clean the reference bank", "bool", "drop crops that do not look like the others"),
    "bank_max": (8, "reference crops per object", "int", "most typical first, then most different"),
    "bank_drop": (0.15, "bank outlier drop", "float", "below the median look-similarity by this: dropped"),
}
CFG = {k: v[0] for k, v in SETTINGS.items()}
PRE_IOU = 0.85                  # raw boxes this alike on one frame: one SAM2 prompt
EDGE_PX = 3                     # a tile box touching an inner tile edge is cut off: the neighbour tile has it whole
MOVE = set("""put place insert install attach fit slide push pull remove take pick mount move lift carry bring drop
pack load unload add lay set position connect plug return lower raise hang wrap flip""".split())
PREP = re.compile(r"\b(into|onto|in|on|to|inside|under|over|onto|beside|next)\b")
YOLOE_W = ROOT / "weights" / "yoloe-11l-seg.pt"
SIGLIP = "google/siglip2-base-patch16-224"
DINO = {"dinov3": ("vit_base_patch16_dinov3.lvd1689m", 256), "dinov2": ("vit_base_patch14_dinov2.lvd142m", 224)}
SOURCES, W_TEXT, W_DET, MIN_SCORE = tuple(CFG["sources"]), CFG["w_text"], CFG["w_det"], CFG["min_score"]


def configure(cfg=None):
    """the window's settings over the defaults -> the settings in use"""
    global SOURCES, W_TEXT, W_DET, MIN_SCORE
    CFG.update({k: v[0] for k, v in SETTINGS.items()})
    for k, v in (cfg or {}).items():
        if k in SETTINGS:
            CFG[k] = v
    SOURCES, W_TEXT, W_DET, MIN_SCORE = tuple(CFG["sources"]), CFG["w_text"], CFG["w_det"], CFG["min_score"]
    return dict(CFG)


def scene_words():
    return [w.strip() for w in str(CFG["scene"]).split(",") if w.strip()]


def with_tiles(sources):
    """the sources + their tile runs (counted only when tiles are on)"""
    return tuple(sources) + (tuple(s + "@tile" for s in tile_sources(sources)) if CFG["tiles"] != "off" else ())


def tile_sources(sources):
    """the detectors that also run on tiles (of the chosen ones)"""
    return [s for s in sources if s in CFG["tile_sources"]] or list(sources)[-1:]


# ===== SOP objects, phrases, which ones move =====
def sop_items(sop):
    """SOP -> {item: {"classes": [...], "phrases": [...], "moved": bool}}; a state pair is ONE item ('box')"""
    steps, per, classes = P.objects_from_prompt(sop)
    items = {}
    for x, y in P.state_pairs(classes):
        items.setdefault(x.split()[-1], {"classes": [x, y]})
    for c in classes:
        if not any(c in v["classes"] for v in items.values()):
            items[c] = {"classes": [c]}
    mv = moved_objects(steps, per)
    hosts = sop_hosts(steps, per)
    item_of = {c: it for it, v in items.items() for c in v["classes"]}
    for it, v in items.items():
        extra = sop_phrases(sop, [it] + v["classes"], it.split()[-1]) if CFG["use_phrases"] else []
        v["phrases"] = [it] + [p for p in extra if p != it]
        v["moved"] = any(c in mv for c in v["classes"])
        v["hosts"] = sorted({item_of[h] for c in v["classes"] for h in hosts.get(c, []) if item_of.get(h) != it})
    return items


def moved_objects(steps, per):
    """objects a step MOVES ('put the card into the box': card) and never a destination ('into the box': box)"""
    moved, dest = set(), set()
    for text, objs in zip(steps, per):
        t = text.lower().replace("_", " ")
        verb = next((w for w in re.findall(r"[a-z]+", t) if w in P.VERBS), "")
        m = PREP.search(t)
        cut = m.start() if m else len(t)
        for o in objs:
            pos = t.find(o.split()[-1])
            if pos < 0:
                continue
            if pos > cut:
                dest.add(o)
            elif verb in MOVE:
                moved.add(o)
    return moved - dest


HOST_PREP = re.compile(r"\b(into|onto|in|on|inside|in to|on to)\b")


def sop_hosts(steps, per):
    """'place the board IN the base', 'fit the wheel INTO the base', 'put the shell ON the base' -> {part: [host]}:
    the object before the preposition goes into / onto the objects after it"""
    out = {}
    for text, objs in zip(steps, per):
        t = text.lower().replace("_", " ")
        m = HOST_PREP.search(t)
        if not m or len(objs) < 2:
            continue
        before = [o for o in objs if 0 <= t.find(o.split()[-1]) < m.start()]
        after = [o for o in objs if t.find(o.split()[-1]) > m.start()]
        for x in before[:1]:
            out.setdefault(x, [])
            out[x] += [h for h in after if h != x and h not in out[x]]
    return out


def sop_phrases(sop, names, head):
    """an object's descriptions in the SOP: a line '- top shell: black upper mouse housing with red wires', or
    'a black computer mouse (mouse)' -> 'black computer mouse' (the words before its (name), ending in it)"""
    out = []
    for m in re.finditer(r"(?m)^\s*[-*•]?\s*([A-Za-z][A-Za-z_ ]{0,40}?)\s*[:=]\s*(.+?)\s*$", sop):
        if m.group(1).strip().lower().replace("_", " ") in names:
            ph = m.group(2).strip().rstrip(".,;").lower()
            if ph and ph not in out:
                out.append(ph)
    for m in re.finditer(r"([A-Za-z][A-Za-z\- ]{0,80}?)\s*\(\s*([A-Za-z_ ]+)\s*\)", sop):
        if m.group(2).strip().lower().replace("_", " ") not in names:
            continue
        w = m.group(1).lower().split()[-5:]
        cut = max([i + 1 for i, x in enumerate(w) if x in ("the", "a", "an", "of", "into", "onto", "and")] + [0])
        ph = " ".join(w[cut:])
        if ph.endswith(head) and ph not in out:
            out.append(ph)
    return out


# ===== Reference frames =====
def pick_frames(video, fps, n=None):
    """sample indices: first, last, spread middle, the 2 calmest (clean views) and 2 busiest (handled) frames"""
    n = n or int(CFG["frames"])
    cap = cv2.VideoCapture(str(video))
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 30.0) / fps)) if fps else 1
    small, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            small.append(cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32))
        i += 1
    cap.release()
    N = len(small)
    mot = [0.0] + [float(np.mean(np.abs(small[k] - small[k - 1]))) for k in range(1, N)]
    mot = [(mot[k] + mot[min(N - 1, k + 1)]) / 2 for k in range(N)]
    pick = {0, N - 1} | {int(round(x)) for x in np.linspace(0, N - 1, max(2, n - 4))}
    gap = max(2, N // (3 * n))

    def add(order, m):
        for k in order:
            if m and all(abs(k - j) > gap for j in pick):
                pick.add(k)
                m -= 1
    add(sorted(range(1, N - 1), key=lambda k: mot[k]), 2)
    add(sorted(range(1, N - 1), key=lambda k: -mot[k]), 2)
    return sorted(pick), step, N


def read_samples(video, step, ks):
    """sample index -> BGR frame, for the asked samples only"""
    cap, want, out, i = cv2.VideoCapture(str(video)), set(ks), {}, 0
    while want - set(out):
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0 and i // step in want:
            out[i // step] = f
        i += 1
    cap.release()
    return out


# ===== Candidates =====
def det_yoloe(paths, queries):
    """YOLOE-11L text prompts -> per path {query key: [[x1, y1, x2, y2, score], ...]} (top 5 each)"""
    from ultralytics import YOLOE
    m = YOLOE(str(YOLOE_W))
    keys = list(queries)
    names = [queries[k] for k in keys]
    m.set_classes(names, m.get_text_pe(names))
    res = []
    for p in paths:
        r = m.predict(str(p), conf=float(CFG["det_min"]), verbose=False)[0]
        d = {k: [] for k in keys}
        for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            if len(d[keys[int(c)]]) < 5:
                d[keys[int(c)]].append(b + [float(s)])
        res.append(d)
    del m
    P.free_gpu()
    return res


def run_source(src, paths, queries, tmp):
    """one detector on images -> per path {query key: boxes}"""
    import describe_detect as DD
    if src == "wevisone_2b":                                 # its worker stays (parked on the CPU): the key
        R = DD.det_wevisone(paths, queries, tmp)             # frames use it next without loading it again
    elif src.startswith("wedetect"):
        R = DD.det_wedetect(paths, queries, "large" if src == "wedetect_l" else "base")
    elif src == "yoloe":
        R = det_yoloe(paths, queries)
    elif src in DD.S31.NAMES:
        R = DD.S31.detect(paths, queries, src)
    else:
        raise ValueError(f"unknown detector {src}")
    P.free_gpu()
    return R


def tile_rects(W, H, n, ov):
    """n x n overlapping tiles -> [(x1, y1, x2, y2)]"""
    tw, th = W / (n - (n - 1) * ov), H / (n - (n - 1) * ov)
    out = []
    for r in range(n):
        for c in range(n):
            x1, y1 = int(c * tw * (1 - ov)), int(r * th * (1 - ov))
            out.append((x1, y1, min(W, int(x1 + tw)), min(H, int(y1 + th))))
    return out


def small_items(raw, items):
    """items to search on tiles: 'always' = all; 'auto' = best box small, or no good box anywhere"""
    if CFG["tiles"] == "always":
        return list(items)
    if CFG["tiles"] != "auto":
        return []
    out = []
    for it in items:
        best = [b for per in raw.values() for d in per for q, L in d.items() if q.split("#")[0] == it for b in L]
        good = [b for b in best if b[4] >= 0.2]
        if not good:
            out.append(it)
            continue
        top = max(good, key=lambda b: b[4])
        if min(top[2] - top[0], top[3] - top[1]) < int(CFG["small_obj_px"]):
            out.append(it)
    return out


def harvest(paths, items, tmp, sources=None, frames=None):
    """every source on every frame, every phrase -> raw[src][i][qkey] = boxes (qkey = 'item#phrase index');
    with frames + tiles on: also raw[src + '@tile'] for the small / missing objects"""
    sources = sources or SOURCES
    queries = {f"{it}#{j}": ph for it, v in items.items() for j, ph in enumerate(v["phrases"])}
    raw = {}
    for src in sources:
        T = time.time()
        raw[src] = run_source(src, paths, queries, tmp)
        P.log(f"[identity] {src}: {sum(len(L) for d in raw[src] for L in d.values())} boxes in {time.time() - T:.0f} s")
    if frames is None or CFG["tiles"] == "off":
        return raw
    small = small_items(raw, items)
    if not small:
        P.log("[identity] tiles: no small objects")
        return raw
    tq = {q: ph for q, ph in queries.items() if q.split("#")[0] in small}
    td = Path(tmp) / "tiles"
    td.mkdir(parents=True, exist_ok=True)
    jobs = []
    for i, f in enumerate(frames):
        H, W = f.shape[:2]
        for t, (x1, y1, x2, y2) in enumerate(tile_rects(W, H, int(CFG["tile_grid"]), float(CFG["tile_overlap"]))):
            p = td / f"f{i:02d}_t{t:02d}.jpg"
            cv2.imwrite(str(p), f[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, 95])
            jobs.append((i, (x1, y1, x2, y2), p, (W, H)))
    P.log(f"[identity] tiles ({CFG['tile_grid']}x{CFG['tile_grid']}) for small objects: {', '.join(small)}; "
          f"{len(jobs)} tile images")
    plan = {}                                                # (7 Dec) a tile detector only for parts it knows: one
    for it in small:                                         # that found it on the full frames, else WeVisOne
        knows = [s for s in tile_sources(sources)
                 if any(q.split("#")[0] == it and L for d in raw.get(s, []) for q, L in d.items())]
        for s in knows or [s for s in sources if s == "wevisone_2b"] or tile_sources(sources)[:1]:
            plan.setdefault(s, []).append(it)
    P.log("[identity] tile detectors: " + "; ".join(f"{s} for {', '.join(v)}" for s, v in plan.items()))
    for src, its in plan.items():
        T = time.time()
        R = run_source(src, [j[2] for j in jobs], {q: ph for q, ph in tq.items() if q.split("#")[0] in its}, tmp)
        out = [{} for _ in frames]
        n = 0
        for (i, (x1, y1, x2, y2), _, (W, H)), d in zip(jobs, R):
            for q, L in d.items():
                for b in L:
                    if ((b[0] <= EDGE_PX and x1 > 0) or (b[1] <= EDGE_PX and y1 > 0) or
                            (b[2] >= x2 - x1 - EDGE_PX and x2 < W) or (b[3] >= y2 - y1 - EDGE_PX and y2 < H)):
                        continue                             # cut by the tile edge: the neighbour has it whole
                    out[i].setdefault(q, []).append([b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1, b[4]])
                    n += 1
        raw[src + "@tile"] = out
        P.log(f"[identity] {src} on tiles: {n} boxes in {time.time() - T:.0f} s")
    return raw


def sam_masks(frames, boxes):
    """boxes[i] = [raw box, ...] per frame -> [(tight box, sam q, mask cropped to the tight box) or None]"""
    import torch
    sys.path.insert(0, str(P.SAM_ROOT))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = SAM2ImagePredictor(build_sam2(P.SAM_CFG, P.sam_file(P.SAM_CKPT), device="cuda"))
    out = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for f, B in zip(frames, boxes):
            res = []
            if B:
                pred.set_image(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                for s in range(0, len(B), 32):
                    bb = B[s:s + 32]
                    ms, qs, _ = pred.predict(box=np.array(bb, np.float32), multimask_output=False)
                    ms = np.asarray(ms).reshape(len(bb), -1, *f.shape[:2])[:, 0]
                    qs = np.asarray(qs, np.float32).reshape(len(bb), -1)[:, 0]
                    for b, m, q in zip(bb, ms, qs):
                        ys, xs = np.nonzero(m > 0)
                        if len(xs) <= 30:
                            res.append(None)
                            continue
                        tb = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
                        if P.iou(tb, b) < 0.3:              # SAM grabbed something else
                            res.append(None)
                            continue
                        x1, y1, x2, y2 = (int(v) for v in tb)
                        res.append((tb, float(q), (m[y1:y2 + 1, x1:x2 + 1] > 0)))
            out.append(res)
    del pred
    P.free_gpu()
    return out


def make_regions(frames, raw):
    """per frame: all candidate boxes -> SAM2 masks -> merged regions {box, sam_q, mask, det: {src: {qkey: score}}}"""
    n = len(frames)
    cands = [[] for _ in range(n)]
    for src, per in raw.items():
        for i in range(n):
            for q, L in per[i].items():
                for b in L:
                    if b[4] < float(CFG["det_min"]):
                        continue
                    hit = next((c for c in cands[i] if P.iou(c["raw"], b) > PRE_IOU), None)
                    if hit is None:
                        hit = {"raw": b[:4], "det": {}}
                        cands[i].append(hit)
                    d = hit["det"].setdefault(src, {})
                    d[q] = max(d.get(q, 0.0), float(b[4]))
    MS = sam_masks(frames, [[c["raw"] for c in C] for C in cands])
    out = []
    for i, f in enumerate(frames):
        H, W = f.shape[:2]
        regs = []
        for c, m in zip(cands[i], MS[i]):
            box, q, mask = (m if m is not None else ([float(v) for v in c["raw"]], None, None))
            if P.area(box) > float(CFG["max_share"]) * W * H or min(box[2] - box[0], box[3] - box[1]) < 4:
                continue
            hit = next((g for g in regs if P.iou(g["box"], box) > float(CFG["merge_iou"])), None)
            if hit is None:
                regs.append({"box": box, "sam_q": q, "mask": mask, "det": c["det"]})
            else:
                for src, d in c["det"].items():
                    for qq, s in d.items():
                        hd = hit["det"].setdefault(src, {})
                        hd[qq] = max(hd.get(qq, 0.0), s)
        out.append(regs)
    return out


# ===== Text, look, static =====
def crops(f, boxes, pad=0.0):
    """box crops with pad on every side, as RGB"""
    H, W = f.shape[:2]
    out = []
    for b in boxes:
        pw, ph = (b[2] - b[0]) * pad, (b[3] - b[1]) * pad
        x1, y1 = int(max(0, b[0] - pw)), int(max(0, b[1] - ph))
        x2, y2 = int(min(W, b[2] + pw)), int(min(H, b[3] + ph))
        out.append(cv2.cvtColor(f[y1:max(y1 + 2, y2), x1:max(x1 + 2, x2)], cv2.COLOR_BGR2RGB))
    return out


def masked_crop(f, r):
    """the object only: pixels outside its SAM2 mask grey (the box crop when there is no mask)"""
    c = crops(f, [r["box"]])[0]
    m = r.get("mask")
    if m is None:
        return c
    h, w = min(c.shape[0], m.shape[0]), min(c.shape[1], m.shape[1])
    out = np.full_like(c, 127)
    out[:h, :w][m[:h, :w]] = c[:h, :w][m[:h, :w]]
    return out


class Text:
    """SigLIP2 crop <-> text logits"""

    def __init__(self, texts):
        import torch
        from transformers import AutoModel, AutoProcessor
        self.torch = torch
        self.proc = AutoProcessor.from_pretrained(SIGLIP)
        self.m = AutoModel.from_pretrained(SIGLIP, dtype=torch.float16).cuda().eval()
        t = self.proc(text=[f"a photo of {x}." for x in texts], padding="max_length", max_length=64,
                      return_tensors="pt").to("cuda")
        with torch.no_grad():
            self.T = torch.nn.functional.normalize(self._feat(self.m.get_text_features(**t)).float(), dim=-1)
        self.scale = float(self.m.logit_scale.exp())
        self.bias = float(self.m.logit_bias)

    @staticmethod
    def _feat(o):
        return o if not hasattr(o, "pooler_output") else o.pooler_output

    def logits(self, ims):
        if not ims:
            return np.zeros((0, len(self.T)), np.float32)
        x = self.proc(images=ims, return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            e = self._feat(self.m.get_image_features(pixel_values=x["pixel_values"].half())).float()
        e = self.torch.nn.functional.normalize(e, dim=-1)
        return (e @ self.T.T * self.scale + self.bias).cpu().numpy()


class Look:
    """DINOv3 (or DINOv2) crop embeddings, shape kept: padded to a square"""

    def __init__(self, kind="dinov3"):
        import timm
        import torch
        self.torch = torch
        name, self.size = DINO[kind]
        self.m = timm.create_model(name, pretrained=True, num_classes=0, img_size=self.size).cuda().eval()
        cfg = timm.data.resolve_data_config({}, model=self.m)
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1).cuda()
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1).cuda()

    def emb(self, ims):
        if not ims:
            return np.zeros((0, self.m.num_features), np.float32)
        S = self.size
        sq = []
        for c in ims:
            s = S / max(c.shape[:2])
            c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
            q = np.full((S, S, 3), 127, np.uint8)
            q[:c.shape[0], :c.shape[1]] = c
            sq.append(q)
        x = self.torch.from_numpy(np.stack(sq)).permute(0, 3, 1, 2).float().cuda() / 255.0
        with self.torch.no_grad():
            e = self.m((x - self.mean) / self.std)
        return self.torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def describe_regions(frames, regs, items, looks=None, text=True):
    """adds to every region: text logits (box / mask / context crop), look embeddings per kind, 'static'"""
    looks = looks or (CFG["look"],)
    scene = scene_words()
    texts = [(it, j) for it, v in items.items() for j in range(len(v["phrases"]))] + \
            [("scene", j) for j in range(len(scene))]
    if text:
        TX = Text([items[it]["phrases"][j] if it != "scene" else scene[j] for it, j in texts])
        for f, R in zip(frames, regs):
            bx = [r["box"] for r in R]
            lb, lm = TX.logits(crops(f, bx)), TX.logits([masked_crop(f, r) for r in R])
            lc = TX.logits(crops(f, bx, float(CFG["ctx"])))
            for r, a, b, c in zip(R, lb, lm, lc):
                r["text_box"], r["text_mask"], r["text_ctx"] = a.tolist(), b.tolist(), c.tolist()
        del TX
        P.free_gpu()
    for kind in looks:
        LK = Look(kind)
        for f, R in zip(frames, regs):
            for r, e in zip(R, LK.emb(crops(f, [r["box"] for r in R]))):
                r.setdefault("look", {})[kind] = e
        del LK
        P.free_gpu()
    mark_static(regs, looks[0])
    mark_hands(frames, regs)
    return [f"{it}#{j}" for it, j in texts]


def mark_hands(frames, regs):
    """region['on_hand'] = share of its box inside a MediaPipe hand box (0 when MediaPipe is not there)"""
    try:
        from sopmon import mp_hands as MH
        if not MH.available():
            raise RuntimeError("no hand model")
    except Exception as e:
        P.log(f"[identity] hands: off ({e})")
        return
    for f, R in zip(frames, regs):
        hb = [h["box"] for h in MH.hands(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))]
        for r in R:
            b = r["box"]
            inside = max([max(0, min(b[2], h[2]) - max(b[0], h[0])) * max(0, min(b[3], h[3]) - max(b[1], h[1]))
                          for h in hb] + [0.0])
            r["on_hand"] = inside / max(1.0, P.area(b))


def agree(r, it, sources):
    """how many different detectors (full frame or tiles) boxed this region as the item"""
    return len({src.split("@")[0] for src, d in r["det"].items() if src in sources
                and any(q.split("#")[0] == it for q in d)})


def mark_static(regs, kind):
    """a region is 'static' when the same spot holds the same-looking thing on the first AND the last frame"""
    first, last = regs[0], regs[-1]
    for R in regs:
        for r in R:
            def there(F):
                return any(P.iou(r["box"], g["box"]) > float(CFG["static_iou"]) and
                           float(r["look"][kind] @ g["look"][kind]) > float(CFG["static_look"]) for g in F)
            r["static"] = there(first) and there(last)


# ===== Scoring and assignment =====
def text_margin(r, labels, it, small):
    """own best phrase logit minus the best logit of every other object (and scene word)"""
    scene = CFG["text_vs"] == "objects + scene"

    def m(L):
        own = max(L[k] for k, q in enumerate(labels) if q.split("#")[0] == it)
        oth = max([L[k] for k, q in enumerate(labels) if q.split("#")[0] not in (it,) and
                   (scene or not q.startswith("scene#"))] + [-1e9])
        return own - oth
    key = "text_mask" if CFG["text_crop"] == "mask" else "text_box"
    t = m(r.get(key) or r.get("text_tight"))
    return max(t, m(r["text_ctx"])) if small else t


def det_score(r, it, norm, sources):
    """best detector score of the region for the item ('raw', or each source on its own scale)"""
    raw = CFG["det_scale"] == "raw"
    return max([(s if raw else s / max(norm.get((src, it), 1e-6), 1e-6)) for src, d in r["det"].items()
                if src in sources for q, s in d.items() if q.split("#")[0] == it] + [0.0])


def score_matrix(regs_f, items, labels, norm, sources=None, w_text=None, w_det=None, med_area=None):
    """[item][region] score; less for: a static region of an object the SOP moves, a box far from the object's
    usual size (med_area: 2nd pass), a tiny part seen by one detector only or lying on a hand"""
    sources = sources or with_tiles(SOURCES)
    w_text = W_TEXT if w_text is None else w_text
    w_det = W_DET if w_det is None else w_det
    its = list(items)
    S = np.zeros((len(its), len(regs_f)))
    rng = float(CFG["size_range"])
    for j, r in enumerate(regs_f):
        side = min(r["box"][2] - r["box"][0], r["box"][3] - r["box"][1])
        small, tiny = side < int(CFG["small_px"]), side < int(CFG["tiny_px"])
        for i, it in enumerate(its):
            t = 1 / (1 + np.exp(-text_margin(r, labels, it, small) / float(CFG["text_t"]))) if w_text else 0.0
            S[i, j] = w_text * t + w_det * det_score(r, it, norm, sources)
            if CFG["must_move"] and items[it].get("moved") and r.get("static"):
                S[i, j] *= 1 - float(CFG["static_penalty"])
            if med_area and it in med_area and CFG["size_check"]:
                ratio = P.area(r["box"]) / max(1.0, med_area[it])
                if not 1 / rng <= ratio <= rng:
                    S[i, j] *= 1 - float(CFG["size_penalty"])
            if tiny and S[i, j] > 0:
                two = agree(r, it, sources) >= 2
                if not two:
                    S[i, j] *= 1 - float(CFG["tiny_agree"])
                if r.get("on_hand", 0) >= 0.5:
                    S[i, j] *= 1 - (float(CFG["tiny_hand"]) if not two else 0.3)
    return S


def contained(rx, r):
    """share of region rx's SAM2 mask (its box when it has none) inside region r's box"""
    b, m = rx["box"], rx.get("mask")
    x1, y1, x2, y2 = r["box"]
    if m is None:
        ix = max(0, min(b[2], x2) - max(b[0], x1)) * max(0, min(b[3], y2) - max(b[1], y1))
        return ix / max(1.0, P.area(b))
    ys, xs = np.nonzero(m)
    if not len(xs):
        return 0.0
    xs, ys = xs + int(b[0]), ys + int(b[1])
    return float(np.mean((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)))


def relation_bonus(regs, items, refs, kind=None):
    """SOP 'X into / onto Y': where a surely identified X's mask lies inside a larger region, that region shows Y.
    Its look becomes Y's anchor; on every frame the region looking most like Y's anchors (by a margin) gets a bonus
    for Y -> {(frame idx, region idx): {item: bonus}}, and the evidence found (for the log)"""
    kind = kind or CFG["look"]
    anchors, found = {}, []
    for x, L in refs.items():
        for h in items[x].get("hosts", []):
            for i, rx, s in L:
                if s < float(CFG["rel_conf"]):
                    continue
                box = [r for r in regs[i] if r is not rx and P.area(r["box"]) >= 1.5 * P.area(rx["box"])
                       and contained(rx, r) >= float(CFG["rel_contain"])
                       and any(q.split("#")[0] == h for d in r["det"].values() for q in d)]   # a detector saw Y
                if box:
                    r = min(box, key=lambda r: P.area(r["box"]))  # the nearest container
                    anchors.setdefault(h, []).append(r["look"][kind])
                    found.append((i, x, h))
    bonus = {}
    for h, A in anchors.items():
        A = np.stack(A)
        for i, R in enumerate(regs):
            if len(R) < 1:
                continue
            sims = sorted(((float(np.max(A @ r["look"][kind])), j) for j, r in enumerate(R)), reverse=True)
            if len(sims) == 1 or sims[0][0] - sims[1][0] >= float(CFG["rel_margin"]):
                bonus.setdefault((i, sims[0][1]), {})[h] = float(CFG["rel_bonus"])
    return bonus, found


def track_physical(video, seeds, work):
    """SAM2 follows the given first-frame boxes (physical objects, no names) through the video at track_fps ->
    {"step": raw frames per tracked frame, "boxes": [{oid: box}], "masks": [{oid: small bool mask}], "scale": s}"""
    import torch
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / float(CFG["track_fps"])))
    d = Path(work) / "track_frames"
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    i, n, s = 0, 0, None
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            s = s or int(CFG["track_width"]) / f.shape[1]
            cv2.imwrite(str(d / f"{n:05d}.jpg"), cv2.resize(f, None, fx=s, fy=s), [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
        i += 1
    cap.release()
    sys.path.insert(0, str(P.SAM_ROOT))
    from sam2.build_sam import build_sam2_video_predictor
    pred = build_sam2_video_predictor(P.SAM_CFG, P.sam_file(P.SAM_CKPT), device="cuda")
    boxes, masks = [dict() for _ in range(n)], [dict() for _ in range(n)]
    T = time.time()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = pred.init_state(video_path=str(d), offload_video_to_cpu=True)
        for oid, b in enumerate(seeds):
            pred.add_new_points_or_box(st, frame_idx=0, obj_id=oid, box=np.array([v * s for v in b], np.float32))
        for fi, ids, logits in pred.propagate_in_video(st, start_frame_idx=0):
            for od in st["output_dict_per_obj"].values():   # keep only recent memory (8 GB card)
                nc = od["non_cond_frame_outputs"]
                for t in [t for t in nc if abs(t - fi) > 16]:
                    del nc[t]
            L = logits[:, 0].float()
            win = L.argmax(0) if len(ids) > 1 else None
            for k, oid in enumerate(ids):
                m = L[k] > 0
                if win is not None:
                    m &= win == k                            # a pixel belongs to one object only
                if int(m.sum()) < 20:
                    continue
                ys, xs = torch.nonzero(m.any(1)).flatten(), torch.nonzero(m.any(0)).flatten()
                boxes[fi][oid] = [float(xs[0]) / s, float(ys[0]) / s, float(xs[-1]) / s, float(ys[-1]) / s]
                masks[fi][oid] = m[::4, ::4].cpu().numpy()
    del pred
    P.free_gpu()
    shutil.rmtree(d, ignore_errors=True)
    P.log(f"[identity] physical tracks: {len(seeds)} objects over {n} frames in {time.time() - T:.0f} s")
    return {"step": step, "boxes": boxes, "masks": masks, "scale": s}


def track_frames(video, step, scale):
    """the tracked frames again (same sampling and size as track_physical), one at a time"""
    cap, i = cv2.VideoCapture(str(video)), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            yield cv2.resize(f, None, fx=scale, fy=scale)
        i += 1
    cap.release()


def verify_tracks(video, TR, longmem, items, work):
    """(7 Dec) DINOv3-guided track check + re-identification. longmem = {object: [embeddings]} (its verified views).
    Per tracked frame: the box's look vs the object's long-term memory (baseline = its own first frames) and its
    short-term memory (recent reliable looks, updated only while the long-term look still agrees); a big jump the look
    does not support, or a box on top of another track that matches itself worse -> uncertain. Objects uncertain for
    a while are searched again (WeDetect every reid_every frames, Hungarian on look) -> recovered, same object id.
    -> TR with only reliable / recovered boxes (+ masks of reliable ones) and TR['state'][frame][object]"""
    from collections import deque
    from scipy.optimize import linear_sum_assignment
    s, B, M = TR["scale"], [dict(x) for x in TR["boxes"]], TR["masks"]
    n, objs = len(B), sorted(longmem)
    LK = Look("dinov3")
    L = {o: np.stack(longmem[o]) for o in objs}
    short = {o: deque(maxlen=8) for o in objs}
    base, early = {}, {o: [] for o in objs}
    last = {}                                                # object -> (frame, center, diag) of its last reliable box
    state = [dict() for _ in range(n)]
    sims = [dict() for _ in range(n)]
    drop, jump = float(CFG["reid_drop"]), float(CFG["reid_jump"])
    for fi, f in enumerate(track_frames(video, TR["step"], s)):
        if fi >= n:
            break
        bx = {o: B[fi][o] for o in objs if o in B[fi]}
        if not bx:
            continue
        E = dict(zip(bx, LK.emb(crops(f, [[v * s for v in b] for b in bx.values()]))))
        for o, e in E.items():
            sl = float(np.max(L[o] @ e))
            ss = float(np.max(np.stack(short[o]) @ e)) if short[o] else -1.0
            sims[fi][o] = (sl, ss)
            if o not in base:                                # baseline: the object's own first frames
                early[o].append(sl)
                if len(early[o]) >= 12:
                    base[o] = float(np.median(early[o]))
            ref = base.get(o, max(early[o]))
            ok = sl >= ref - drop or (ss >= 0.8 and sl >= ref - 2 * drop)
            b = bx[o]
            c, d = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), ((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** 0.5
            if ok and o in last:                             # a jump the look does not clearly support
                pc, pd = last[o][1], last[o][2]
                if ((c[0] - pc[0]) ** 2 + (c[1] - pc[1]) ** 2) ** 0.5 > jump * pd * max(1, fi - last[o][0]) ** 0.5 \
                        and sl < ref - drop / 2:
                    ok = False
            state[fi][o] = "tracked" if ok else "uncertain"
        for o in list(bx):                                   # two tracks on one box: the worse self-match loses
            for o2 in list(bx):
                if o < o2 and state[fi].get(o) == state[fi].get(o2) == "tracked" and P.iou(bx[o], bx[o2]) > 0.6:
                    r1 = sims[fi][o][0] - base.get(o, 1)
                    r2 = sims[fi][o2][0] - base.get(o2, 1)
                    if abs(r1 - r2) > 0.05:                  # both fine = an assembled object: both kept
                        state[fi][o2 if r1 > r2 else o] = "uncertain"
        for o in bx:
            if state[fi][o] == "tracked":
                b = bx[o]
                last[o] = (fi, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2),
                           ((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** 0.5)
                if sims[fi][o][0] >= base.get(o, 1) - drop / 2:   # short-term memory: only clearly-own looks
                    short[o].append(E[o])
        for o in objs:
            if o not in state[fi]:
                state[fi][o] = "lost"
    # re-identification: frames where objects are not reliable, every reid_every frames
    every = max(1, int(CFG["reid_every"]))
    want = {}
    for fi in range(0, n, every):
        bad = [o for o in objs if state[fi].get(o) in ("uncertain", "lost")]
        if bad:
            want[fi] = bad
    rec = 0
    if want:
        d = Path(work) / "reid_frames"
        d.mkdir(parents=True, exist_ok=True)
        fr = {}
        for fi, f in enumerate(track_frames(video, TR["step"], s)):
            if fi in want:
                p = d / f"{fi:05d}.jpg"
                cv2.imwrite(str(p), f, [cv2.IMWRITE_JPEG_QUALITY, 92])
                fr[fi] = (p, f)
        q = {f"{it}#0": it for it in items}
        R = run_source("wedetect_l", [fr[fi][0] for fi in sorted(fr)], q, d)
        LK = LK if LK else Look("dinov3")
        for (fi, (p, f)), det in zip(sorted(fr.items()), R):
            cands = [b for L2 in det.values() for b in L2 if b[4] >= 0.05]
            good = [o for o in objs if state[fi].get(o) == "tracked"]
            cands = [b for b in cands if all(P.iou(b, [v * s for v in B[fi][o]]) < 0.5 for o in good)]
            lost = want[fi]
            if not cands:
                continue
            E = LK.emb(crops(f, [b[:4] for b in cands]))
            S = np.array([[float(np.max(L[o] @ e)) for e in E] for o in lost])
            for i, j in zip(*linear_sum_assignment(-S)):
                if S[i, j] >= float(CFG["reid_match"]) and S[i, j] >= base.get(lost[i], 1) - drop:
                    b = cands[j]
                    B[fi][lost[i]] = [v / s for v in b[:4]]
                    state[fi][lost[i]] = "recovered"
                    rec += 1
        import shutil
        shutil.rmtree(d, ignore_errors=True)
    del LK
    P.free_gpu()
    boxes = [{o: B[fi][o] for o in objs if state[fi].get(o) in ("tracked", "recovered") and o in B[fi]}
             for fi in range(n)]
    masks = [{o: M[fi][o] for o in objs if state[fi].get(o) == "tracked" and o in M[fi]} for fi in range(n)]
    cnt = {k: sum(1 for st in state for v in st.values() if v == k) for k in ("tracked", "uncertain", "lost")}
    P.log(f"[identity] track check: {cnt['tracked']} tracked, {cnt['uncertain']} uncertain, {cnt['lost']} lost "
          f"object-frames; re-identified {rec}")
    return {**TR, "boxes": boxes, "masks": masks, "state": state, "raw_boxes": TR["boxes"]}


def track_memory(seeds, refs, kind="dinov3"):
    """long-term memory per tracked object: its first-frame look + the same name's other references that look like
    it (the identity stage's multi-view bank) -> {object: [embeddings]}"""
    first = {id(r): it for it, L in refs.items() for i, r, _ in L if i == 0}
    mem = {}
    for o, r in enumerate(seeds):
        e0 = r["look"][kind]
        mem[o] = [e0]
        nm = first.get(id(r))
        if nm:
            for i, r2, _ in refs.get(nm, []):
                if i and r2 is not r and float(r2["look"][kind] @ e0) >= 0.5:
                    mem[o].append(r2["look"][kind])
    return mem


def track_relations(TR, names, items):
    """SOP 'X into Y' on the tracks: X's track moved and its mask lies inside another track's box for track_run
    tracked frames in a row -> {Y: (track id, frames)} (the track receiving X most), {X: {track: frames}}"""
    B, M, s = TR["boxes"], TR["masks"], TR["scale"]
    run_min = int(CFG["track_run"])
    votes, parts, firsts = {}, {}, {}                        # firsts: part -> (frame, track) of its first run
    for x, v in items.items():
        xo = [o for o, n in names.items() if n == x]
        if not v.get("hosts") or not xo:
            continue
        xo = xo[0]
        b0 = B[0].get(xo)
        if b0 is None:
            continue
        diag = ((b0[2] - b0[0]) ** 2 + (b0[3] - b0[1]) ** 2) ** 0.5
        run = {}
        for fi in range(1, len(B)):
            bx, mx = B[fi].get(xo), M[fi].get(xo)
            moved = bx is not None and ((bx[0] + bx[2] - b0[0] - b0[2]) ** 2 +
                                        (bx[1] + bx[3] - b0[1] - b0[3]) ** 2) ** 0.5 / 2 > 0.5 * diag
            hit = set()
            if moved and mx is not None:
                ys, xs = np.nonzero(mx)
                xs, ys = (xs * 4) / s, (ys * 4) / s
                for o, bt in B[fi].items():
                    if o == xo or P.area(bt) < 1.5 * P.area(bx) or not len(xs):
                        continue
                    if np.mean((xs >= bt[0]) & (xs <= bt[2]) & (ys >= bt[1]) & (ys <= bt[3])) >= float(CFG["rel_contain"]):
                        hit.add(o)
            for o in list(run):
                if o not in hit:                             # a run ended: count it if long enough
                    if run[o] >= run_min:
                        parts.setdefault(x, {}).setdefault(o, 0)
                        parts[x][o] += run[o]
                        if x not in firsts or fi - run[o] < firsts[x][0]:
                            firsts[x] = (fi - run[o], o, run[o])
                    del run[o]
            for o in hit:
                run[o] = run.get(o, 0) + 1
        for o, r in run.items():
            if r >= run_min:
                parts.setdefault(x, {}).setdefault(o, 0)
                parts[x][o] += r
                if x not in firsts or len(B) - r < firsts[x][0]:
                    firsts[x] = (len(B) - r, o, r)
    found = {}                                               # Y = where the EARLIEST SOP part into Y went first
    for x, v in items.items():                               # (later parts go into the growing assembly)
        for h in v.get("hosts", []):
            if h not in found and x in firsts:
                found[h] = (firsts[x][1], firsts[x][2])
    return found, parts


def physical_bonus(video, ks, step, regs, items, refs, work):
    """physical-object tracks from the first identity frame; the SOP relations seen on them name the receiving
    objects; where that disagrees with the first-frame names, bonus / penalty on the identity frames"""
    R0 = sorted(regs[0], key=lambda r: -max([s for d in r["det"].values() for s in d.values()] + [0]))
    seeds = []
    for r in R0:                                             # every first-frame object, once (no names yet)
        if all(P.iou(r["box"], q["box"]) < 0.5 for q in seeds) and len(seeds) < 16:
            seeds.append(r)
    if not seeds:
        return {}
    first = {id(r): it for it, L in refs.items() for i, r, _ in L if i == 0}
    names = {o: first.get(id(r)) for o, r in enumerate(seeds)}
    import pickle
    cache = Path(work) / "tracks.pkl"                        # same seeds, same settings: tracked already
    key = ([[round(v) for v in r["box"]] for r in seeds], CFG["track_fps"], CFG["track_width"], str(video))
    TR = None
    if cache.exists():
        old = pickle.load(open(cache, "rb"))
        TR = old["TR"] if old.get("key") == key else None
    if TR is None:
        TR = track_physical(video, [r["box"] for r in seeds], work)
        pickle.dump({"key": key, "TR": TR}, open(cache, "wb"))
    if CFG["reid"]:                                          # (7 Dec) check every tracked frame, re-identify
        vkey = (key, CFG["reid_drop"], CFG["reid_jump"], CFG["reid_match"], CFG["reid_every"],
                tuple(sorted((o, n) for o, n in names.items() if n)))
        vcache = Path(work) / "tracks_checked.pkl"
        TRv = None
        if vcache.exists():
            old = pickle.load(open(vcache, "rb"))
            TRv = old["TR"] if old.get("key") == vkey else None
        if TRv is None:
            TRv = verify_tracks(video, TR, track_memory(seeds, refs), items, work)
            pickle.dump({"key": vkey, "TR": TRv}, open(vcache, "wb"))
        TR = TRv
    found, parts = track_relations(TR, names, items)
    verified = {}                                            # track -> its name, proven on the tracks
    for h, (o, n) in found.items():
        old = [q for q, nm in names.items() if nm == h]
        P.log(f"[identity] track relation: {h} = physical object {o} ({names.get(o) or 'unnamed'} on frame 1), "
              f"{n} tracked frames with a part inside" + (f"; was object {old[0]} -> names swapped"
                                                          if old and old[0] != o else ""))
        if old and old[0] != o and names.get(o):             # the proven track's old name goes to the old track
            names[old[0]], names[o] = names[o], h
        verified[o] = h
    for x, T in parts.items():                               # a part seen inside its proven host: its own track
        xo = [q for q, nm in names.items() if nm == x]
        hosts = {found[h][0] for h in items[x].get("hosts", []) if h in found}
        if xo and hosts & set(T) and xo[0] not in verified:
            verified[xo[0]] = x
    if verified:
        P.log("[identity] names verified on the tracks: " + ", ".join(f"object {o} = {nm}"
                                                                      for o, nm in sorted(verified.items())))
    (Path(work) / "track_names.json").write_text(json.dumps(   # (7 Dec) the dataset stage keeps these names
        {"names": {str(o): n for o, n in names.items() if n}, "verified": {str(o): n for o, n in verified.items()},
         "checked": bool(CFG["reid"])}, indent=1), encoding="utf-8")
    bonus, b = {}, float(CFG["track_bonus"])
    for i, k in enumerate(ks):                               # the verified names follow their tracks
        fi = min(len(TR["boxes"]) - 1, round(k * step / TR["step"]))
        tb = TR["boxes"][fi]
        for j, r in enumerate(regs[i]):
            for o, nm in verified.items():
                if o not in tb:
                    continue
                if P.iou(r["box"], tb[o]) >= 0.5:
                    bonus.setdefault((i, j), {})[nm] = bonus.get((i, j), {}).get(nm, 0) + b
                    for o2, nm2 in verified.items():         # and not the other verified names
                        if o2 != o and nm2 != nm:
                            bonus[(i, j)][nm2] = bonus[(i, j)].get(nm2, 0) - b
    return bonus


def assign_all(regs, items, labels, norm, sources=None, extra=None):
    """every frame -> {item: [(frame idx, region, score)]}; then (optional) passes that know more: SOP relations
    (the region an 'into' part lies in shows its host) and each object's usual box area; extra = more bonus
    {(frame idx, region idx): {item: +/-}} (the physical-object tracks)"""
    its = list(items)

    def run(med, bonus):
        out = {it: [] for it in its}
        for i, R in enumerate(regs):
            if not R:
                continue
            S = score_matrix(R, items, labels, norm, sources, med_area=med)
            for (fi, j), add in bonus.items():
                if fi == i:
                    for it, v in add.items():
                        S[its.index(it), j] += v
            for ii, (j, s, amb) in assign(S, R).items():
                if not amb:
                    out[its[ii]].append((i, R[j], s))
        return out
    refs, bonus, med = run(None, extra or {}), dict(extra or {}), None
    if CFG["relations"] and any(v.get("hosts") for v in items.values()):
        rb, found = relation_bonus(regs, items, refs)
        for key, add in rb.items():
            for it, v in add.items():
                bonus.setdefault(key, {})[it] = bonus.get(key, {}).get(it, 0) + v
        if found:
            P.log("[identity] SOP relations seen: " + ", ".join(f"{x} in {h} (frame {i})" for i, x, h in found))
            refs = run(None, bonus)
    if CFG["size_check"]:
        med = {it: float(np.median([P.area(r["box"]) for _, r, _ in L])) for it, L in refs.items() if len(L) >= 3}
        refs = run(med, bonus)
    return refs


def det_norm(regs, sources=None):
    """(source, item) -> its best score over all frames"""
    norm = {}
    for R in regs:
        for r in R:
            for src, d in r["det"].items():
                for q, s in d.items():
                    k = (src, q.split("#")[0])
                    norm[k] = max(norm.get(k, 0.0), s)
    return norm


def assign(S, regs_f, mode=None, min_score=None):
    """one region per object, one object per region -> {item index: (region index, score, ambiguous)}"""
    mode = mode or ("greedy" if CFG["assignment"] == "greedy" else "null")
    min_score = MIN_SCORE if min_score is None else min_score
    nI, nR = S.shape
    out = {}
    if mode == "greedy":
        used = set()
        for s, i, j in sorted(((S[i, j], i, j) for i in range(nI) for j in range(nR)), reverse=True):
            if s < min_score or i in out or j in used or any(P.iou(regs_f[j]["box"], regs_f[k]["box"]) > 0.6
                                                             for k in used):
                continue
            out[i] = (j, float(s), False)
            used.add(j)
        return out
    from scipy.optimize import linear_sum_assignment
    C = np.full((nI, nR + nI), 1e6)
    C[:, :nR] = -S
    for i in range(nI):
        C[i, nR + i] = -min_score                           # NULL: the object takes nothing on this frame
    for i, j in zip(*linear_sum_assignment(C)):
        if j >= nR:
            continue
        rest = [S[i, k] for k in range(nR) if k != j and P.iou(regs_f[j]["box"], regs_f[k]["box"]) < 0.3]
        out[i] = (j, float(S[i, j]), bool(rest) and S[i, j] - max(rest) < float(CFG["ambiguous"]))
    return out


def resolve(regs, items, labels, norm, video=None, ks=None, step=None, work=None, sources=None, tracks=None):
    """the references: assignment, then (with the video) physical-object tracks may correct names -> assign_all's
    output; tracks = a precomputed physical_bonus (the A/B reuses it)"""
    A = assign_all(regs, items, labels, norm, sources)
    if not CFG["phys_tracks"] or not any(v.get("hosts") for v in items.values()):
        return A
    extra = tracks if tracks is not None else (physical_bonus(video, ks, step, regs, items, A, work)
                                               if video else {})
    return assign_all(regs, items, labels, norm, sources, extra) if extra else A


def clean_bank(refs, kind=None):
    """per item [(frame idx, region)] -> keep crops that look like the item's other crops, most different views first"""
    kind = kind or CFG["look"]
    out = {}
    for it, L in refs.items():
        if len(L) < 3:
            out[it] = L
            continue
        E = np.stack([r["look"][kind] for _, r in L])
        M = E @ E.T
        np.fill_diagonal(M, np.nan)
        med = np.nanmedian(M, axis=1)
        keep = [k for k in range(len(L)) if med[k] >= np.median(med) - float(CFG["bank_drop"])]
        pick = [max(keep, key=lambda k: med[k])]            # the medoid: the most typical view
        while len(pick) < min(int(CFG["bank_max"]), len(keep)):   # then the most different views (diversity)
            pick.append(min((k for k in keep if k not in pick), key=lambda k: max(E[k] @ E[p] for p in pick)))
        out[it] = [L[k] for k in sorted(pick)]
    return out


# ===== Entry =====
def build_references(video, sop, fps, work, cfg=None):
    """the whole stage -> {item: {classes, phrases, refs: [{frame, box, score}]}} and work/identity.json"""
    T = time.time()
    used = configure(cfg)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    items = sop_items(sop)
    ks, step, N = pick_frames(video, fps)
    fr = read_samples(video, step, ks)
    ks = [k for k in ks if k in fr]
    paths = []
    for k in ks:
        p = work / f"ref_{k:05d}.jpg"
        cv2.imwrite(str(p), fr[k], [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(p)
    names = "; ".join(f"{i}{' (moved)' if v['moved'] else ''}: {', '.join(v['phrases'])}" for i, v in items.items())
    P.log(f"[identity] {len(items)} objects ({names}); {len(ks)} frames {ks}")
    P.log(f"[identity] settings {json.dumps(used)}")
    frames = [fr[k] for k in ks]
    raw = harvest(paths, items, work, SOURCES, frames)
    regs = make_regions(frames, raw)
    labels = describe_regions(frames, regs, items, text=bool(W_TEXT))
    import pickle                                            # the scored regions: settings can be tried again
    pickle.dump({"items": items, "ks": ks, "step": step, "regs": regs, "labels": labels},   # without detectors
                open(work / "regions.pkl", "wb"))
    norm = det_norm(regs)
    its = list(items)
    A = resolve(regs, items, labels, norm, video, ks, step, work)
    refs = {it: [(i, dict(r, score=s)) for i, r, s in L] for it, L in A.items()}
    bank = clean_bank(refs) if CFG["bank"] else refs
    res = {it: {"classes": items[it]["classes"], "phrases": items[it]["phrases"],
                "refs": [{"frame": ks[i], "box": [round(v, 1) for v in r["box"]], "score": round(r["score"], 3),
                          "static": bool(r.get("static"))} for i, r in bank[it]]} for it in its}
    (work / "identity.json").write_text(json.dumps({"frames": ks, "step": step, "settings": used, "items": res},
                                                   indent=1), encoding="utf-8")
    P.log("[identity] references: " + ", ".join(f"{it} {len(v['refs'])}" for it, v in res.items())
          + f"  ({time.time() - T:.0f} s)")
    return res
