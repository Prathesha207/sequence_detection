"""sam3_follow.py - (8 Dec) name every part together on the starting frame, then follow those outlines through the video.
1. SAM 3 outlines every shape on the first frame (the area and its four quarters, for tiny parts)
2. Qwen3-VL sees all whole shapes numbered, with the full SOP, and gives each object one number; an object the SOP says
   lies inside another is asked for afterwards among that part's pieces
3. SAM 2 follows all the outlines together
4. on every frame a followed mask counts only if it still looks like the first view; otherwise the part is "hidden"
   (objects that change by design, read from the SOP, are not compared by look)
5. a tiny part (screw) is looked for close up (sam3_tiny.py): on its spot, then where Qwen3-VL and SAM 3 agree it went
A name moves off a shape SAM 3 does not know by it onto one it clearly does (cross_check).
Used by sam3_test_gui.py ("Name parts and track") and Button 1's SAM 3 dataset (sam3_dataset.py)."""
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

import det_sam31 as S31
from box_propagate import MODELS
import prompt_to_detector as P
import sam3_identity as SI
import sam3_tiny
import sam3_words as W

# ===== Configuration =====
GENERIC = ["object", "small object", "tool", "plastic part"]
MIN_SCORE = 0.2           # a SAM 3 shape is offered from this score
SAME = 0.7                # boxes overlapping this much are one shape
BIG = 0.25                # a shape covering more of the area than this is the table / sheet
INSIDE = 0.85             # this much of a shape within a bigger one makes it a piece of it
TRACKER = "small"         # SAM 2 size: large with 9 parts needed ~5 s a frame on 8 GB
FILLS = 0.5               # a starting outline must span this much of its box, else the box is used
ZOOM = 3.0                # most a shape is enlarged in the picture Qwen compares them in
NOT_KNOWN, KNOWN = 0.15, 0.5     # SAM 3's score for a name: under = does not know the shape so, from = it does
TRACK_FPS = 4.0
TRACK_WIDTH = 1280        # frames given to SAM 2
AREA = (0.1, 4.0)         # followed mask vs its first size: smaller = hidden, bigger = drifted onto something else
LOOK = 0.45               # similarity to the first view needed (DINOv3)
COLOUR = 0.2              # colour overlap with the first view needed
ONE = 0.8                 # two followed masks overlapping this much are one thing: the better look keeps it


# ===== 1. Shapes on the starting frame =====
def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def within(a, b):
    inter = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    return inter >= INSIDE * area(a) and area(a) < 0.9 * area(b)


def shapes(sam, frame, words, roi=None):
    """every distinct mask SAM 3 gives for any wording, on the area and on its four quarters"""
    roi = roi or [0, 0, frame.shape[1], frame.shape[0]]
    x1, y1, x2, y2 = roi
    mx, my, pad = (x1 + x2) // 2, (y1 + y2) // 2, 40
    areas = [roi, [x1, y1, mx + pad, my + pad], [mx - pad, y1, x2, my + pad], [x1, my - pad, mx + pad, y2],
             [mx - pad, my - pad, x2, y2]]
    every, scored = [], []
    for a in areas:
        for word, L in sam.detect(frame, {w: w for w in words}, a).items():
            for d in L:
                scored.append((word, d))
                b = d["box"]
                cut = a != roi and any(abs(b[i] - a[i]) < 4 and abs(a[i] - roi[i]) > 4 for i in range(4))
                if d["score"] >= MIN_SCORE and d["polys"] and not cut:   # cut by a tile edge = half a part
                    every.append(d)
    out = []
    for d in sorted(every, key=lambda d: -d["score"]):
        b = d["box"]
        if area(b) > BIG * area(roi) or min(b[2] - b[0], b[3] - b[1]) < 8:
            continue
        if all(S31.iou(b, o["box"]) < SAME for o in out):
            out.append({**d, "names": {}})
    for word, d in scored:                                   # how well SAM 3 knows each shape by each wording
        for o in out:
            if S31.iou(d["box"], o["box"]) >= SAME:
                o["names"][word] = max(d["score"], o["names"].get(word, 0.0))
    return sorted(out, key=lambda d: (d["box"][1] // 120, d["box"][0]))


# ===== 2. Naming them together =====
def contents(sop, labels):
    """{object: the object the SOP says it lies inside at the start}"""
    text = re.sub(r"\([^)]*\)", " ", sop.lower())
    out = {}
    for inner in labels:
        for host in labels:
            if inner != host and re.search(rf"{host}\s+with\s+[^,.:;]{{0,40}}?{inner}\s+inside", text):
                out[inner] = host
    return out


def pictures(frame, found, roi):
    """(the area with numbered boxes, a sheet of every shape enlarged with its number)"""
    x1, y1, x2, y2 = roi or [0, 0, frame.shape[1], frame.shape[0]]
    view = frame.copy()
    for i, d in enumerate(found, 1):
        a, b, c, e = map(int, d["box"])
        cv2.rectangle(view, (a, b), (c, e), (0, 0, 255), 2)
        cv2.rectangle(view, (a, b), (a + 26 if i < 10 else a + 40, b + 24), (0, 0, 255), -1)
        cv2.putText(view, str(i), (a + 4, b + 19), 0, 0.7, (255, 255, 255), 2)
    tiles = []
    for i, d in enumerate(found, 1):
        a, b, c, e = map(int, d["box"])
        crop = frame[b:e + 1, a:c + 1]
        s = min(ZOOM, 180 / max(crop.shape[:2]))        # a tiny scrap must not look like a whole sheet
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
        tile = np.full((216, 200, 3), 60, np.uint8)
        tile[32:32 + crop.shape[0], 10:10 + crop.shape[1]] = crop
        cv2.putText(tile, f"{i}  ({c - a}x{e - b} px)", (8, 22), 0, 0.55, (255, 255, 255), 1)
        tiles.append(tile)
    tiles += [np.zeros((216, 200, 3), np.uint8)] * (-len(tiles) % 6)
    return view[y1:y2, x1:x2], np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)])


def prompt(sop, labels, n):
    return (f"A worker follows this procedure:\n{sop.strip()}\n\n"
            f"Image 1 is the work area BEFORE the work starts, with {n} outlined shapes numbered 1 to {n}. Image 2 shows "
            "each numbered shape enlarged, with its size in pixels. Some shapes are only a piece of a part, or not a "
            "part at all.\n\nFor each object below give the number of the ONE shape that is that whole object, or 0 if "
            "no shape is it:\n" + "\n".join(f"- {x}" for x in labels) +
            "\n\nUse everything the procedure says about each object (colour, shape, size, what lies inside it). "
            "If an object has several visible parts (lid, base, cover), the shape that includes all of them is the "
            "answer; a piece of it is never the answer. "
            "Compare similar shapes with each other before deciding. Never give two objects the same number.\n"
            'Answer with JSON only: [{"label": "<object name exactly as listed>", "why": "<few words>", "number": 0}]')


def ask(images, text):
    import torch
    from PIL import Image
    import describe_detect as D
    m, p = D.qwen()
    content = [{"type": "image", "image": Image.fromarray(cv2.cvtColor(i, cv2.COLOR_BGR2RGB))} for i in images]
    inp = p.apply_chat_template([{"role": "user", "content": content + [{"type": "text", "text": text}]}],
                                tokenize=True, add_generation_prompt=True, return_dict=True,
                                return_tensors="pt").to(m.device)
    with torch.no_grad():
        out = m.generate(**inp, max_new_tokens=900, do_sample=False)
    return p.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def pick(frame, found, sop, labels, roi):
    """{label: shape} for the labels Qwen gives a number (one shape each)"""
    import describe_detect as D
    out, used = {}, set()
    for d in D._json_list(ask(pictures(frame, found, roi), prompt(sop, labels, len(found)))):
        x, i = D._match(d.get("label", ""), labels), int(d.get("number") or 0)
        if x and x not in out and 0 < i <= len(found) and i not in used:
            out[x] = found[i - 1]
            used.add(i)
    return cross_check(out, found)


def cross_check(picked, found, log=print):
    """moves a name off a shape SAM 3 does not know by it onto a free shape SAM 3 clearly does"""
    for x, shape in list(picked.items()):
        if shape.get("names", {}).get(x, 0.0) >= NOT_KNOWN:
            continue
        taken = [s for y, s in picked.items() if y != x]
        free = [s for s in found if all(s is not t for t in taken)]
        best = max(free, key=lambda s: s.get("names", {}).get(x, 0.0), default=None)
        if best is not None and best.get("names", {}).get(x, 0.0) >= KNOWN:
            log(f"[follow] {x}: Qwen's shape is not known as it by SAM 3 - moved to the shape that is "
                f"({best['names'][x]:.2f})")
            picked[x] = best
    return picked


def name_parts(frame, every, sop, labels, roi=None):
    """whole shapes first, then the objects lying inside one of them; Qwen3-VL is freed afterwards"""
    import describe_detect as D
    inner = {x: h for x, h in contents(sop, labels).items()}
    whole = [d for d in every if not any(within(d["box"], o["box"]) for o in every if o is not d)]
    try:
        got = pick(frame, whole, sop, [x for x in labels if x not in inner], roi)
        for x, host in inner.items():
            pieces = [d for d in every if host in got and within(d["box"], got[host]["box"])]
            if pieces:
                got.update(pick(frame, pieces, sop, [x], roi))
    finally:
        D.qwen_free()
    return got


# ===== 3. Following them =====
def read_frames(video, fps=TRACK_FPS):
    """-> [(seconds, full frame as jpg bytes)] and the frames SAM 2 gets, written to a temp folder"""
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / fps))
    tmp = Path(tempfile.mkdtemp(prefix="follow_"))
    kept, i, scale = [], 0, 1.0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            f = cap.retrieve()[1]
            scale = min(1.0, TRACK_WIDTH / f.shape[1])
            small = cv2.resize(f, None, fx=scale, fy=scale) if scale < 1 else f
            cv2.imwrite(str(tmp / f"{len(kept):05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept.append((i / vfps, cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]))
        i += 1
    return kept, tmp, scale


def follow(tmp, scale, named, tick=None, stop=None):
    """SAM 2 follows every named mask -> {frame index: {label: (box, polys, area) in full-frame pixels}}"""
    import torch
    sys.path.insert(0, str(P.SAM_ROOT))
    from sam2.build_sam import build_sam2_video_predictor
    cfg, ckpt = MODELS[TRACKER]
    pred = build_sam2_video_predictor(cfg, P.sam_file(ckpt), device="cuda")
    h, w = cv2.imread(str(tmp / "00000.jpg")).shape[:2]
    labels, out = list(named), {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        st = pred.init_state(video_path=str(tmp), offload_video_to_cpu=True, offload_state_to_cpu=True)
        for k, x in enumerate(labels):
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [(np.array(p) * scale).astype(np.int32) for p in named[x]["polys"]], 1)
            box = np.array(named[x]["box"], np.float32) * scale
            ys, xs = np.nonzero(m)
            # SAM 3's outline can be nearly empty inside a correct box: then start from the box, not the specks
            if len(xs) and area([xs.min(), ys.min(), xs.max(), ys.max()]) >= FILLS * area(box):
                pred.add_new_mask(st, frame_idx=0, obj_id=k, mask=m.astype(bool))
            else:
                print(f"[follow] {x}: its outline does not fill its box - tracked from the box", flush=True)
                pred.add_new_points_or_box(st, frame_idx=0, obj_id=k, box=box)
        n = st["num_frames"]
        for fi, ids, logits in pred.propagate_in_video(st):
            if stop is not None and stop.is_set():
                break
            row = {}
            for k, logit in zip(ids, logits):
                m = (logit[0] > 0).cpu().numpy().astype(np.uint8)
                if not m.any():
                    continue
                polys = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                polys = [(p.reshape(-1, 2) / scale).astype(int).tolist() for p in polys if len(p) >= 3]
                ys, xs = np.nonzero(m)
                box = [float(v) / scale for v in (xs.min(), ys.min(), xs.max(), ys.max())]
                row[labels[k]] = (box, polys, float(m.sum()) / scale ** 2)
            out[fi] = row
            if tick:
                tick(fi + 1, n)
    del pred
    P.free_gpu()
    return out


# ===== 4. Is it still the same part? =====
def check(kept, tracks, changing, look=None):
    """-> [(seconds, jpg, {label: [{"box", "score", "polys"}]})]; a mask that is not the part any more is left out"""
    look = look or SI.Look("dinov3")
    first, results = {}, []
    for fi, (seconds, jpg) in enumerate(kept):
        row = tracks.get(fi)
        if row is None:
            break
        frame = cv2.imdecode(jpg, 1)
        items = [(x, {"box": b, "polys": polys}, a) for x, (b, polys, a) in row.items() if polys]
        emb = look.emb([SI.cutout(frame, d) for _, d, _ in items]) if items else []
        good = []
        for (x, d, a), e in zip(items, emb):
            hist = SI.colours(frame, d)[0]
            if x not in first:
                first[x] = (e, hist, a)
            e0, h0, a0 = first[x]
            sim = float(e0 @ e)
            if not AREA[0] <= a / a0 <= AREA[1]:
                continue
            if x not in changing and (sim < LOOK or float(np.minimum(hist, h0).sum()) < COLOUR):
                continue
            good.append((sim, x, d))
        found, taken = {x: [] for x in first}, []
        for sim, x, d in sorted(good, key=lambda g: -g[0]):
            if all(S31.iou(d["box"], b) < ONE for b in taken):
                found[x] = [{**d, "score": sim}]
                taken.append(d["box"])
        results.append((seconds, jpg, found))
    return results


# ===== Two states of one thing =====
def state_pairs_in_order(sop, labels):
    """[(state it starts in, the other)] for names like 'open box' / 'close box', the order read from the SOP"""
    from describe_detect import state_sequence
    steps = P.objects_from_prompt(sop)[0]
    out = []
    for x, y in P.state_pairs(labels):
        first = state_sequence(steps, x, y)[0]
        out.append((first, y if first == x else x))
    return out


def set_states(results, pairs):
    """the thing is followed once: it is in its starting state while it looks as at the start, else the other"""
    for first, other in pairs:
        for _, _, found in results:
            L = found.get(first) or []
            changed = bool(L) and L[0]["score"] < SI.MATCH
            found[other], found[first] = (L, []) if changed else ([], L)
    return results


# ===== The whole step =====
def run(video, sop, labels, load_sam, drop_sam, roi=None, log=print, status=lambda s: None, stop=None,
        wording=None, fps=TRACK_FPS, info=None):
    """-> (results for the window, {label: starting shape}, picture of the starting names)
    wording: {label: better words for SAM 3}; info: a dict that gets SAM 2's raw tracks and the state pairs"""
    t0 = time.time()
    frame = cv2.VideoCapture(str(video)).read()[1]
    wording = {x: w for x, w in (wording or {}).items() if x in labels and w != x}
    words = list(dict.fromkeys([w for x in labels for w in [x] + W.sop_phrases(sop, labels)[x]]
                               + list(wording.values()) + GENERIC))
    status("1/4  SAM 3 is outlining every shape on the first frame ...")
    every = shapes(load_sam(), frame, words, roi)
    drop_sam()
    for d in every:                                         # a better wording speaks for its label
        for x, w in wording.items():
            d["names"][x] = max(d["names"].get(x, 0.0), d["names"].get(w, 0.0))
    status(f"2/4  Qwen3-VL is naming {len(every)} shapes together ...")
    pairs = state_pairs_in_order(sop, labels)
    later = {other for _, other in pairs}                   # one thing, named once, in the state it starts in
    named = name_parts(frame, every, sop, [x for x in labels if x not in later], roi)
    log(f"[follow] named on the first frame: {', '.join(named) or 'nothing'}; "
        f"not seen there: {', '.join(x for x in labels if x not in named and x not in later) or 'none'}")
    view = frame.copy()
    for x, d in named.items():
        a, b, c, e = map(int, d["box"])
        cv2.rectangle(view, (a, b), (c, e), (0, 160, 0), 3)
        cv2.putText(view, x, (a, max(20, b - 6)), 0, 0.8, (0, 160, 0), 2)
    if not named:
        return [], named, view
    status("3/4  reading the video ...")
    kept, tmp, scale = read_frames(video, fps)
    try:
        tracks = follow(tmp, scale, named, stop=stop,
                        tick=lambda i, n: status(f"3/4  SAM 2 is following {len(named)} parts: frame {i}/{n}"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if info is not None:
        info.update(tracks=tracks, pairs=pairs)
    status("4/4  checking each part against its first view ...")
    results = set_states(check(kept, tracks, SI.changing_objects(sop)), pairs)
    P.free_gpu()
    status("4/4  looking for tiny parts close up ...")
    sam3_tiny.find_tiny(load_sam, drop_sam, results, sop, ask, log,
                        tick=lambda i, n: status(f"4/4  tiny parts close up: frame {i}/{n}"))
    log(f"[follow] {len(results)} frames in {time.time() - t0:.0f} s")
    return results, named, view
