"""det_sam31.py - (4 Dec 2026) EXPERIMENTAL detection backend 'sam31' for Button 1 (Phase 1 of the detection plan).

Detectors (all local, transformers 5.12 in the sop_one env, nothing else to install):
  sam3      SAM 3 (facebook/sam3), text prompts           primary: detects + segments (mask -> tight box)
  gdino_b   Grounding DINO Base (IDEA-Research/...-base)  independent second opinion
  sam31     SAM 3 + Grounding DINO cross-check:
              - SAM 3 box confirmed by a Grounding DINO box of the same object (IoU >= AGREE_IOU)  -> verified
              - SAM 3 box with no confirmation                                                    -> kept, half weight
              - object SAM 3 did not find at all, Grounding DINO did                              -> recovered, low weight
            the candidates then go through the pipeline's own check (SAM2 tight box + DINOv2 look + size), unchanged.

Why 'sam31' runs SAM 3 and not SAM 3.1: facebook/sam3.1 ships only sam3.1_multiplex.pt for Meta's own repo (Python
3.12+, not loadable by transformers in sop_one). SAM 3.1's change is the shared-memory multi-object TRACKING (Phase 4);
detection on a still frame is SAM 3's.

Every detector function: images (paths or BGR arrays), phrases {class: text} -> [ {class: [[x1, y1, x2, y2, score]]} ]
per image, at most TOP_K boxes per class, best first, in the image's pixels.
"""
import time

import cv2
import numpy as np

NAMES = {"sam31": "SAM 3 + Grounding DINO check (experimental)", "sam3": "SAM 3 (text prompts, experimental)",
         "gdino_b": "Grounding DINO Base (experimental)"}
SAM3_ID = "facebook/sam3"
GDINO_ID = "IDEA-Research/grounding-dino-base"
SAM3_MIN = 0.05            # SAM 3 candidates kept from this score (the pipeline's look check decides)
GDINO_MIN = 0.15           # Grounding DINO box / text threshold
TOP_K = 5                  # boxes kept per object and frame
AGREE_IOU = 0.5            # SAM 3 and Grounding DINO boxes of one object agree from this IoU
W_VERIFIED, W_ALONE, W_RECOVERED = 1.0, 0.5, 0.25   # weight of each kind of candidate (scores stay in 0..1)


def log(s):
    print(s, flush=True)


def _rgb(x):
    """a path or a BGR array -> (PIL RGB image, (h, w))"""
    from PIL import Image
    f = cv2.imread(str(x)) if not isinstance(x, np.ndarray) else x
    return Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), f.shape[:2]


def _clip(b, hw):
    h, w = hw
    return [float(min(max(b[0], 0), w)), float(min(max(b[1], 0), h)), float(min(max(b[2], 0), w)),
            float(min(max(b[3], 0), h))]


def _top(L):
    L = [b for b in L if b[2] - b[0] >= 2 and b[3] - b[1] >= 2]
    return sorted(L, key=lambda b: -b[4])[:TOP_K]


def _free():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


# ======================================================================================================================
# SAM 3: text prompt -> instance masks -> boxes (the image is encoded once, then one pass per object)
# ======================================================================================================================
def sam3_detect(images, phrases):
    import torch
    from transformers import Sam3Model, Sam3Processor
    t0 = time.time()
    proc = Sam3Processor.from_pretrained(SAM3_ID)
    model = Sam3Model.from_pretrained(SAM3_ID, torch_dtype=torch.float16).cuda().eval()
    log(f"[sam3] loaded in {time.time() - t0:.0f} s")
    names = list(phrases)
    out, t0 = [], time.time()
    try:
        with torch.no_grad():
            for i, x in enumerate(images):
                img, hw = _rgb(x)
                ii = proc(images=img, return_tensors="pt").to("cuda")
                ve = model.get_vision_features(pixel_values=ii.pixel_values.half())
                size = ii.get("original_sizes").tolist()
                d = {}
                for c in names:
                    ti = proc(text=str(phrases[c]).strip().lower(), return_tensors="pt").to("cuda")
                    r = proc.post_process_instance_segmentation(model(vision_embeds=ve, **ti), threshold=SAM3_MIN,
                                                                mask_threshold=0.5, target_sizes=size)[0]
                    d[c] = _top([_clip(b, hw) + [float(s)] for b, s in zip(r["boxes"].float().cpu().tolist(),
                                                                           r["scores"].float().cpu().tolist())])
                out.append(d)
                if i % 10 == 0 or i == len(images) - 1:
                    log(f"[sam3] frame {i + 1}/{len(images)}  ({time.time() - t0:.0f} s)")
    finally:
        del model
        _free()
    return out


# ======================================================================================================================
# Grounding DINO Base: one object per pass (several in one text overflowed the 8 GB GPU before), fp16 autocast
# ======================================================================================================================
def gdino_detect(images, phrases):
    import torch
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(GDINO_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).cuda().eval()   # fp32 weights: plain
    log(f"[gdino] loaded in {time.time() - t0:.0f} s")                                   # fp16 breaks grid_sample
    names = list(phrases)
    out, t0 = [], time.time()
    try:
        with torch.no_grad():
            for i, x in enumerate(images):
                img, hw = _rgb(x)
                d = {}
                for c in names:
                    q = str(phrases[c]).strip().lower().rstrip(".") + "."
                    xi = proc(images=img, text=q, return_tensors="pt").to("cuda")
                    with torch.autocast("cuda", dtype=torch.float16):
                        o = model(**xi)
                    r = proc.post_process_grounded_object_detection(o, xi.input_ids, threshold=GDINO_MIN,
                                                                    text_threshold=GDINO_MIN,
                                                                    target_sizes=[img.size[::-1]])[0]
                    d[c] = _top([_clip(b, hw) + [float(s)] for b, s in zip(r["boxes"].float().cpu().tolist(),
                                                                           r["scores"].float().cpu().tolist())])
                out.append(d)
                if i % 10 == 0 or i == len(images) - 1:
                    log(f"[gdino] frame {i + 1}/{len(images)}  ({time.time() - t0:.0f} s)")
    finally:
        del model
        _free()
    return out


# ======================================================================================================================
# sam31: SAM 3 candidates, cross-checked and completed by Grounding DINO
# ======================================================================================================================
def fuse(S, G):
    """per frame and object: verified / SAM 3 alone / recovered from Grounding DINO -> (candidates, counts)"""
    out, n = [], {"verified": 0, "sam3_alone": 0, "recovered": 0, "none": 0}
    for s_f, g_f in zip(S, G):
        d = {}
        for c in set(s_f) | set(g_f):
            Ls, Lg = s_f.get(c) or [], g_f.get(c) or []
            L = []
            for b in Ls:
                ok = any(iou(b, g) >= AGREE_IOU for g in Lg)
                L.append(b[:4] + [b[4] * (W_VERIFIED if ok else W_ALONE)])
            if Ls:
                best_ok = any(iou(Ls[0], g) >= AGREE_IOU for g in Lg)
                n["verified" if best_ok else "sam3_alone"] += 1
            elif Lg:
                L = [g[:4] + [g[4] * W_RECOVERED] for g in Lg]
                n["recovered"] += 1
            else:
                n["none"] += 1
            d[c] = _top(L)
        out.append(d)
    return out, n


def detect(images, phrases, det="sam31"):
    """the entry the pipeline calls (describe_detect.run_detector / stage_describe / det_tiled)"""
    images = list(images)
    if det == "sam3":
        return sam3_detect(images, phrases)
    if det == "gdino_b":
        return gdino_detect(images, phrases)
    if det != "sam31":
        raise ValueError(f"unknown detector {det}")
    S = sam3_detect(images, phrases)
    G = gdino_detect(images, phrases)
    D, n = fuse(S, G)
    tot = max(1, sum(n.values()))
    log(f"[sam31] object/frame cases: {n['verified']} verified by Grounding DINO, {n['sam3_alone']} SAM 3 alone "
        f"(half weight), {n['recovered']} recovered from Grounding DINO, {n['none']} not found "
        f"({100 * n['verified'] / tot:.0f}% verified)")
    return D
