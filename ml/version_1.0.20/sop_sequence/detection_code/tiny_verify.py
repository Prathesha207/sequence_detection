"""tiny_verify.py - (8 Dec) check the boxes of TINY parts (a screw is 15 px: tracking slides onto holes and lenses).
One physical part per class. Seeds = its 'held still' boxes in open view (inside no other object's box).
  1. resting   the part is searched in every frame and accepted only near where it was last verified
  2. negatives while it rests at one place, any other box of that class is wrong -> the negative examples
  3. moved     after it left its place a tracked box must look more like the seeds than like the negatives, and as
               much like the seeds as they look like each other (a rigid part; deformable parts are not tiny)
Frames where it may be visible but was not located are marked incomplete (left out of training), never background.
No open-view seed or no wrong box -> nothing is changed."""
import json
import re
from pathlib import Path

import cv2
import numpy as np

import ref_identity as RI

# ===== Configuration =====
TINY = 40          # px, short side of the seed boxes
NCC = 0.80         # template match of the resting part
TEMPLATES = 8
GAP = 25           # samples: how far apart two sightings of the resting part may be (5 s at 5 fps)
REACH = 2.0        # ... and how far it may have shifted, in box sizes


# ===== Small helpers =====
def box_of(s):
    (x1, y1), (x2, y2) = s["points"][:2]
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def mid(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def inside(point, b):
    return b[0] <= point[0] <= b[2] and b[1] <= point[1] <= b[3]


def crop(im, b):
    """square RGB crop, twice the box: the part with a little surround"""
    (cx, cy), r = mid(b), max(b[2] - b[0], b[3] - b[1])
    c = im[int(max(0, cy - r)):int(cy + r) + 1, int(max(0, cx - r)):int(cx + r) + 1]
    return cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), (256, 256), interpolation=cv2.INTER_CUBIC)


def iou(a, b):
    w, h = max(0, min(a[2], b[2]) - max(a[0], b[0])), max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


# ===== Search and place rule =====
def search(templates, gray, ks):
    """best normalised cross-correlation of any template (3 sizes, 4 turns) in each full frame, on the GPU"""
    import torch
    import torch.nn.functional as F
    V = []
    for t in templates:
        for sc in (0.9, 1.0, 1.1):
            q = cv2.resize(t, None, fx=sc, fy=sc)
            V += [np.rot90(q, r).copy() for r in range(4)]
    H, W = max(v.shape[0] for v in V), max(v.shape[1] for v in V)
    K, M = torch.zeros(len(V), 1, H, W), torch.zeros(len(V), 1, H, W)
    for i, v in enumerate(V):
        x = torch.from_numpy(v).float() / 255
        x = x - x.mean()
        K[i, 0, :v.shape[0], :v.shape[1]] = x / x.norm()
        M[i, 0, :v.shape[0], :v.shape[1]] = 1
    K, M = K.cuda(), M.cuda()
    n = M.sum((1, 2, 3)).view(-1, 1, 1)
    peaks = {}
    for k in ks:
        I = torch.from_numpy(gray(k)).float().cuda()[None, None] / 255
        best = (0.0, None)
        for i in range(0, len(V), 16):
            num = F.conv2d(I, K[i:i + 16])[0]
            s1, s2 = F.conv2d(I, M[i:i + 16])[0], F.conv2d(I * I, M[i:i + 16])[0]
            var = s2 - s1 * s1 / n[i:i + 16]
            r = torch.where(var > n[i:i + 16] * 0.002, num / var.clamp_min(1e-6).sqrt(), torch.zeros_like(num))
            v, j = r.flatten().max(0)
            if float(v) > best[0]:
                c, y, x = np.unravel_index(int(j), tuple(r.shape))
                h, w = V[i + c].shape
                best = (float(v), [float(x), float(y), float(x + w), float(y + h)])
        peaks[k] = best
    return peaks


def chain(found, verified):
    """keep only sightings that continue from a verified box, close in time and in place"""
    ok = {k: found[k] for k in verified if k in found}
    grew = True
    while grew:
        grew = False
        for k, b in found.items():
            if k not in ok and any(abs(k - j) <= GAP and
                                   np.linalg.norm(mid(b) - mid(a)) <= REACH * max(a[2] - a[0], a[3] - a[1])
                                   for j, a in ok.items()):
                ok[k] = b
                grew = True
    return ok


def hands_of(im):
    try:
        from sopmon import mp_hands as MH
        return [h["box"] for h in MH.hands(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))] if MH.available() else []
    except Exception:
        return []


# ===== One tiny part =====
def check_part(c, L, image, look, log, saved):
    """-> {sample: box or None (no box of this class)}, {samples to mark incomplete}"""
    seeds = {}
    for k, J in L.items():
        others = [box_of(s) for s in J["shapes"] if s["label"] != c]
        for s in J["shapes"]:
            if s["label"] == c and (s.get("flags") or {}).get("held") and not any(inside(mid(box_of(s)), o) for o in others):
                seeds[k] = box_of(s)
    if len(seeds) < 3 or np.median([min(b[2] - b[0], b[3] - b[1]) for b in seeds.values()]) >= TINY:
        return {}, set()
    ks = sorted(seeds)
    gray = lambda k: cv2.cvtColor(image(k), cv2.COLOR_BGR2GRAY)
    templates = []
    for k in [ks[int(i)] for i in np.linspace(0, len(ks) - 1, min(TEMPLATES, len(ks)))]:
        b = seeds[k]
        templates.append(gray(k)[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1])
    found = chain({**{k: b for k, (v, b) in search(templates, gray, sorted(L)).items() if v >= NCC}, **seeds}, ks)
    boxes = {k: [box_of(s) for s in J["shapes"] if s["label"] == c] for k, J in L.items()}
    wrong = [(k, b) for k in found for b in boxes[k] if iou(b, found[k]) == 0]
    emb = lambda items: look.emb([crop(image(k), b) for k, b in items])
    if wrong:                                                # kept with the project for the later runs
        saved[c] = np.concatenate([saved[c], emb(wrong)]) if c in saved else emb(wrong)
    if c not in saved:
        return {}, set()
    pos, neg = emb(list(seeds.items())), saved[c]
    margin = lambda items: (emb(items) @ pos.T).max(1) - (emb(items) @ neg.T).max(1)
    hits = [(k, b) for k, b in found.items() if k not in seeds]
    if hits:
        found = chain({**seeds, **{k: b for (k, b), m in zip(hits, margin(hits)) if m > 0}}, ks)
    twins = pos @ pos.T
    np.fill_diagonal(twins, -1)
    floor = np.percentile(twins.max(1), 5)                   # how alike two verified views of this part are

    def same_part(items):
        E = emb(items)
        return ((E @ pos.T).max(1) >= floor) & ((E @ pos.T).max(1) > (E @ neg.T).max(1))
    last = max(found)
    new, unsure = {}, set()
    for k, J in L.items():
        if k in found:
            new[k] = found[k]
        elif k <= last:                                      # resting, not located: hidden or just missed
            spot = mid(found[min(found, key=lambda j: abs(j - k))])
            new[k] = None
            over = [box_of(s) for s in J["shapes"] if s["label"] != c]
            if not any(inside(spot, o) for o in over + hands_of(image(k))):
                unsure.add(k)
        else:                                                # it left its place: a box must look like the part
            good = [b for b, ok in zip(boxes[k], same_part([(k, b) for b in boxes[k]]) if boxes[k] else []) if ok]
            new[k] = good[0] if good else None
            if not good and k <= last + GAP:                 # picked up / carried: it may still show
                unsure.add(k)
    log(f"[tiny] {c}: {len(seeds)} verified still views; resting in {len(found)} frames up to sample {last}; "
        f"{len(wrong)} wrong boxes as negatives; {len(unsure)} frames left out")
    return new, unsure


# ===== Whole label folder =====
def verify_tiny(labels_dir, bank, images_dir=None, log=print):
    """rewrites the AnyLabeling JSONs of labels_dir; bank = .npz file holding the negative examples of the project ->
    {class: {"removed": n, "added": n}}"""
    labels_dir = Path(labels_dir)
    images_dir = Path(images_dir or labels_dir)
    files = {int(re.findall(r"_(\d+)\.json$", p.name)[0]): p for p in labels_dir.glob("*.json")}
    L = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in files.items()}
    image = lambda k: cv2.imread(str(images_dir / Path(L[k]["imagePath"]).name))
    classes = sorted({s["label"] for J in L.values() for s in J["shapes"] if (s.get("flags") or {}).get("held")})
    out, look = {}, None
    saved = dict(np.load(bank)) if Path(bank).exists() else {}
    for c in classes:
        look = look or RI.Look("dinov3")
        new, unsure = check_part(c, L, image, look, log, saved)
        n = {"removed": 0, "added": 0}
        for k, box in new.items():
            J = L[k]
            old = [s for s in J["shapes"] if s["label"] == c]
            keep = [s for s in old if box is not None and iou(box_of(s), box) > 0.3][:1]
            n["removed"] += len(old) - len(keep)
            J["shapes"] = [s for s in J["shapes"] if s["label"] != c] + keep
            if box is not None and not keep:
                J["shapes"].append({"label": c, "text": "located still", "points": [[box[0], box[1]], [box[2], box[3]]],
                                    "group_id": None, "shape_type": "rectangle", "flags": {"found": True}})
                n["added"] += 1
            inc = [x for x in J.get("flags", {}).get("incomplete") or [] if x != c] + ([c] if k in unsure else [])
            J.setdefault("flags", {}).pop("incomplete", None)
            if inc:
                J["flags"]["incomplete"] = inc
            files[k].write_text(json.dumps(J, indent=2), encoding="utf-8")
        if n["removed"] or n["added"]:
            out[c] = n
    if saved:
        np.savez(bank, **saved)
    return out
