"""finish_classifier.py - LEARNING MODULE (30 Nov, demo): is a step FINISHED properly, or left half-done?
(the box closed, but its flaps not tucked in). Learnt from EXAMPLES - a few videos with both looks.

  samples (JSON): [{"video": ..., "label": "finished" | "not_finished", "t0": s, "t1": s}, ...]   (t < 0: from the end)
  per sample frame: the step's object found by the package's detector (largest box of --classes) -> its crop (+15 %)
  -> DINOv2 ViT-S/14 (the engine's own, weights/dinov2_vits14.safetensors) -> a 384-d look
  -> logistic regression finished vs not_finished (numpy, class-balanced, L2)

  1. LEAVE-ONE-VIDEO-OUT: trained on the other videos, tested on the one it never saw - the honest accuracy
  2. trained on ALL -> trained/<model>/finish_classifier.json (weights + where it was learnt)
  3. --test video(s): the last --last_s of each, scored by a classifier that did NOT see that video (its fold)

  python training/finish_classifier.py --model Assembling_box_top_angle_noraml_26Nov_1141 --samples samples.json
         --classes "close box,open box" [--test v1.mp4 v2.mp4]

  AUTO (any task, no hand-typed times) - from NORMAL recordings of the task:
  python training/finish_classifier.py --model M --auto normal1.mp4 normal2.mp4 ... [--test ...]
    every STATE step of the model (its learnt change 'open box -> close box', 'cap appears from ...'): the model is run
    on each video -> the step's done time; the step's object (both states) is followed to the end; its FINAL LOOK = its
    last FINISH_S; SETTLED = the first moment after which it keeps that look. Frames between 'done' and 'settled' =
    not_finished (the lid down, flaps still out; the box turned to tuck them), frames after 'settled' = finished.
    One classifier per step -> trained/<model>/finish_classifiers.json (the engine checks every step in it)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
import infer as CLI  # noqa: E402

MD = PKG                     # the MODEL PACKAGE (models.json, trained/): --model_dir, default this folder

PAD = 0.15


def detector(models_json, classes, model_name=None):
    """the detector for classes[0] (the step's FINISHED state - it must be one of its classes): the MODEL'S OWN
    detectors first (its model.json 'detectors' - the ones it was trained with), then any enabled one. (30 Nov: the
    first match by name took the box-assembly detector for the mouse-packing 'box' - it has no 'box' class)"""
    from ultralytics import YOLO
    reg = json.loads(models_json.read_text(encoding="utf-8"))
    own = []
    if model_name:
        mj = MD / "trained" / model_name / "model.json"
        if mj.is_file():
            own = list(json.loads(mj.read_text(encoding="utf-8")).get("detectors") or [])
    has = lambda e: classes[0] in [str(c).replace("_", " ") for c in e.get("classes", [])]
    for e in sorted(reg, key=lambda e: (e["name"] not in own, not e.get("enabled", True))):
        if has(e) and (e["name"] in own or e.get("enabled", True)):
            p = Path(e["path"])
            return YOLO(str(p if p.is_absolute() else MD / p)), e
    raise SystemExit(f"no detector in models.json has '{classes[0]}'")


def crops(video, t0, t1, det, classes, stride=1, imgsz=None):
    """the object's crop in every stride-th frame of [t0, t1] (t < 0: from the end) -> [(t, RGB crop)]"""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = n / fps
    t0, t1 = (dur + t0 if t0 < 0 else t0), (dur + t1 if t1 <= 0 else t1)
    out = []
    k = int(t0 * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    while k <= min(n - 1, int(t1 * fps)):
        ok, f = cap.read()
        if not ok:
            break
        if (k - int(t0 * fps)) % stride == 0:
            r = det(f, verbose=False, conf=0.25, **({"imgsz": imgsz} if imgsz else {}))[0]
            ds_ = [(str(r.names[int(b.cls)]).replace("_", " "), b.xyxy[0].tolist()) for b in r.boxes]
            # (3 Dec) the box of the step's FINISHED state (classes[0]) first; the other state only when it is not
            # seen (the largest of both took a weak false box on a wall strip - inference uses the same rule)
            bs = [b for n, b in ds_ if n == classes[0]] or [b for n, b in ds_ if n in classes]
            if bs:
                x1, y1, x2, y2 = max(bs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
                w, h = x2 - x1, y2 - y1
                x1, y1 = int(max(0, x1 - PAD * w)), int(max(0, y1 - PAD * h))
                x2, y2 = int(min(f.shape[1], x2 + PAD * w)), int(min(f.shape[0], y2 + PAD * h))
                out.append((k / fps, cv2.cvtColor(f[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)))
        k += 1
    return out


def fit(X, y, l2=1e-2, iters=600, lr=0.5):
    """class-balanced logistic regression -> (w, b); y = 1 for not_finished"""
    w, b = np.zeros(X.shape[1]), 0.0
    cw = {c: len(y) / (2.0 * max(1, (y == c).sum())) for c in (0, 1)}
    sw = np.array([cw[int(v)] for v in y])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        g = (p - y) * sw
        w -= lr * (X.T @ g / len(y) + l2 * w)
        b -= lr * g.mean()
    return w, b


def prob(X, w, b):
    return 1 / (1 + np.exp(-(X @ w + b)))


SETTLE_MARGIN = 0.03       # 'keeps its final look': cosine to it >= (its lowest within the last FINISH_S) - this
GAP_S = 0.5                # the last GAP_S before 'settled' is neither (the moment it settles is unsharp)
MIN_SPAN_S = 1.0           # a step that settles within this after 'done' gives no not_finished frames in that video


def all_steps(M, model_name):
    """(2 Dec) EVERY step of the model -> {sid: (classes, label, state pair or None)}: a STATE step (open / close the
    box) its two states; any other step (put the mouse INTO the open box, fit the cover ONTO the base) the object its
    result is seen on - its destination (the step's 2nd role), else its own object (1st role)"""
    import torch
    d = MD / "trained" / model_name
    ck = torch.load(d / "action_matcher.pt", map_location="cpu", weights_only=False)
    mj = json.loads((d / "model.json").read_text(encoding="utf-8"))
    lab = {s["id"]: s.get("action_query") or s.get("text") for s in mj["spec"]["steps"]}
    out = {}
    for k, inf in ck["info"].items():
        sid = int(k) if str(k).isdigit() else k
        pr = M._state_pair((inf or {}).get("key"))
        if pr:
            out[sid] = ([pr[0], pr[1]], lab.get(sid, ""), (pr[0], pr[1]))
            continue
        roles = [r for r in (inf or {}).get("roles") or [] if r]
        if roles:
            out[sid] = ([roles[1] if len(roles) > 1 else roles[0]], lab.get(sid, ""), None)
    order = lambda s_: (int(s_) if str(s_).isdigit() else 10 ** 6, str(s_))
    return dict(sorted(out.items(), key=lambda kv: order(kv[0])))


def state_steps(M, model_name):
    """the model's STATE steps -> {sid: (done class, earlier class, label)} (open the box, close the box, ...)"""
    import torch
    d = MD /"trained" / model_name
    ck = torch.load(d / "action_matcher.pt", map_location="cpu", weights_only=False)
    mj = json.loads((d / "model.json").read_text(encoding="utf-8"))
    lab = {s["id"]: s.get("action_query") or s.get("text") for s in mj["spec"]["steps"]}
    out = {}
    for k, inf in ck["info"].items():
        pr = M._state_pair((inf or {}).get("key"))
        if pr:
            sid = int(k) if str(k).isdigit() else k
            out[sid] = (pr[0], pr[1], lab.get(sid, ""))
    return out


def done_times(model_name, videos, tmp):
    """the model run on each video (the finish check OFF) -> {video: {sid: done time}}"""
    M = CLI.engine(MD)
    M.FINISH_CHECK = False
    out = {}
    for v in videos:
        o = tmp / Path(v).stem
        M.host_cli(["--model", model_name, "--no_excel", "--output_dir", str(o), "--input", str(v)])
        r = json.loads((o / "result.json").read_text(encoding="utf-8"))["results"][0]
        out[str(v)] = {s["step"]: s.get("done_s") for s in r["steps"] if s.get("done_s") is not None}
        # (2 Dec) + every step's START: a reversed state step is learnt until the NEXT step starts
        out[str(v) + "|start"] = {s["step"]: s.get("start_s") for s in r["steps"] if s.get("start_s") is not None}
    M.FINISH_CHECK = True
    return out


def auto_samples(M, video, t_done, classes, det, imgsz, last_s, stride=2, t_end=0):
    """one video, one state step: its object from t_done to t_end (0 = the end of the video; (2 Dec) a step reversed
    later: the start of the next step) -> (not_finished rows, finished rows, settled t)"""
    cs = crops(video, t_done, t_end, det, classes, stride=stride, imgsz=imgsz)
    if len(cs) < 6:
        return [], [], None
    ts = np.array([t for t, _ in cs])
    E = M._embed([c for _, c in cs])
    end = ts >= ts[-1] - last_s
    F = E[end].mean(0)
    F /= max(np.linalg.norm(F), 1e-6)
    cos = E @ F
    thr = float(cos[end].min()) - SETTLE_MARGIN
    k = len(ts) - 1                                       # walk back from the end while it keeps the final look
    while k > 0 and cos[k - 1] >= thr:
        k -= 1
    settled = float(ts[k])
    cr = [c for _, c in cs]                                # (2 Dec) the crops too: the patch reference bank
    nf = ([(t, e, c) for t, e, c in zip(ts, E, cr) if t_done <= t < settled - GAP_S]
          if settled - t_done >= MIN_SPAN_S else [])
    fi = [(t, e, c) for t, e, c in zip(ts, E, cr) if t >= settled]
    return nf, fi, settled


# -- (2 Dec) VISUAL COMPLETION: the step's finished look as DINOv2 PATCH features (AnomalyDINO, WACV 2025) ------------
# A flap sticking out changes a few patches a lot - the whole-crop look only a little (box, 13 videos: patch score
# done 0.05-0.37 vs flaps out 0.63-0.87; the whole-crop classifier 0.16-0.43 vs 0.54-0.67)
PATCH_SIZE, PATCH_TOP, PATCH_BANK = 448, 0.02, 6000


def patch_feats(M, crops):
    """RGB crops -> [(n_patches, D) unit DINOv2 patch features] (the engine's own ViT-S/14, PATCH_SIZE px)"""
    m, torch, dev = M._dino()
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    out, n_p = [], (PATCH_SIZE // 14) ** 2
    for i in range(0, len(crops), 16):
        x = np.stack([(cv2.resize(c, (PATCH_SIZE, PATCH_SIZE), interpolation=cv2.INTER_AREA) / 255.0 - mean) / std
                      for c in crops[i:i + 16]]).transpose(0, 3, 1, 2)
        with torch.no_grad():
            xt = torch.tensor(x, dtype=torch.float16 if dev == "cuda" else torch.float32, device=dev)
            q = m.forward_features(xt)[:, -n_p:, :].float()
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            out += [r.cpu().numpy() for r in q]
    return out


def patch_scores(M, crops, bank):
    """per crop: the mean (1 - cosine to its nearest bank patch) over its worst PATCH_TOP share of patches"""
    if not len(crops) or not len(bank):
        return np.zeros(0)
    _, torch, dev = M._dino()
    B = torch.tensor(bank, device=dev, dtype=torch.float32)
    out = []
    for P in patch_feats(M, crops):
        d = 1.0 - (torch.tensor(P, device=dev) @ B.T).max(dim=1).values
        out.append(float(d.topk(max(1, int(round(PATCH_TOP * len(d))))).values.mean()))
    return np.array(out)


SHAPE_N = 24               # finished frames measured for the shape (SAM2-L ~0.5 s each)


# (3 Dec) the engine's shape functions: the engine regenerated from the app's sopmon/ (tools/sync_inference_engine.py)
# names them sam / of / score / _covered / WEIGHTS; the older hand-made engine shape_sam / shape_of / ... - either works
def _sam(M):
    return M.sam() if hasattr(M, "sam") else M.shape_sam(MD)


def _shape_of(M, f, ob):
    return M.of(f, ob) if hasattr(M, "of") else M.shape_of(f, ob, MD)


def _shape_score(M, d, ref):
    return M.score(d, ref) if hasattr(M, "of") else M.shape_score(d, ref)


def _covered(M, ob, hb):
    return M._covered(ob, hb) if hasattr(M, "_covered") else M._finish_covered(ob, hb)


def shape_reference(M, fi_src, nf_src, det, classes, imgsz):
    """(3 Dec) the step's FINISHED SHAPE (its object's SAM2 outline) from the good video's finished frames, frames with
    a hand over the object left out (a hand breaks the outline too). The kind is learnt, not typed in: an object whose
    finished outline is a clean rectangle (rectangle deviation median <= RECT_MAX: a box, a lid, a tray) is scored
    by its rectangle deviation; any other (a wheel, a mouse cover, a wrench) by its closest Hu-moment match to the
    finished outlines. Pass mark = max(p90 + 0.01, 1.5 x median) of the finished frames' scores (each scored against
    the OTHER finished outlines for the contour kind). -> {"kind", "tau", "finished_median", "finished_p90",
    "not_finished_median", "refs", "n"} or None (no SAM2 weights / too few clear frames)"""
    if _sam(M) is None:
        print(f"    -> shape not learnt: no SAM2 weights ({getattr(M, 'WEIGHTS', None) or M.SHAPE_WEIGHTS} in "
              f"{MD / 'weights'})")
        return None
    use_hands = M.available()

    def descs(src, k):
        pick = src[:: max(1, len(src) // k)][:k]
        out, caps = [], {}
        for v, t in pick:
            cap = caps.setdefault(v, cv2.VideoCapture(str(v)))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
            ok, f = cap.read()
            if not ok:
                continue
            r = det(f, verbose=False, conf=0.25, **({"imgsz": imgsz} if imgsz else {}))[0]
            ds_ = [(str(r.names[int(b.cls)]).replace("_", " "), b.xyxy[0].tolist()) for b in r.boxes]
            bs = [b for n, b in ds_ if n == classes[0]] or [b for n, b in ds_ if n in classes]
            if not bs:
                continue
            ob = max(bs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            if use_hands:
                hb = [h["box"] for h in M.hands(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))]
                if _covered(M, ob, hb):
                    continue
            d = _shape_of(M, f, ob)
            if d is not None:
                out.append(d)
        for c in caps.values():
            c.release()
        return out
    F = descs(fi_src, SHAPE_N)
    if len(F) < 4:
        print(f"    -> shape not learnt: only {len(F)} clear finished frame(s)")
        return None
    rect = np.array([d[0] for d in F])
    kind = "rect" if float(np.median(rect)) <= RECT_MAX else "contour"
    refs = []
    if kind == "rect":
        sf = rect
    else:
        rf = F[0::2]
        refs = [cv2.approxPolyDP(d[1], 0.005 * cv2.arcLength(d[1], True), True).reshape(-1, 2).tolist() for d in rf]
        sf = np.array([_shape_score(M, d, {"kind": "contour", "refs": refs}) for d in F[1::2]])
    f50, f90 = float(np.median(sf)), float(np.percentile(sf, 90))
    tau = max(f90 + 0.01, 1.5 * f50)
    N = descs(nf_src, 12) if nf_src else []
    sn = [_shape_score(M, d, {"kind": kind, "refs": refs}) for d in N]
    print(f"    -> shape ({kind}): finished median {f50:.3f}, p90 {f90:.3f} ({len(sf)} frames) -> pass mark {tau:.3f}"
          + (f"; not finished median {np.median(sn):.3f} ({len(sn)} frames)" if sn else ""))
    return {"kind": kind, "tau": round(tau, 4), "finished_median": round(f50, 4), "finished_p90": round(f90, 4),
            "not_finished_median": round(float(np.median(sn)), 4) if sn else None, "refs": refs, "n": len(sf)}


RECT_MAX = 0.15            # finished outline this close to its minimum-area rectangle: a 'rect' object

# -- (16 Dec) PRODUCT STATES: the product's shape at the START (before any step) and the END (fully assembled) -------
STATE_FPS = 8.0            # frames per second sampled in each window (6-10 fps, GPU)
STATE_S = 3.0              # each window: at most the first / last 3 s
STATE_MIN_S = 1.0          # the start window is at least the first second (a first step that starts at once)
STATE_FILE = "product_states.json"


def product_classes(steps):
    """the PRODUCT: the object the last step's result is seen on (its destination; a state step: both its states)"""
    if not steps:
        return []
    classes, _, pair = steps[list(steps)[-1]]
    return [pair[0], pair[1]] if pair else list(classes)


def _seen_order(video, times, det, classes, imgsz):
    """the product's classes ordered by how often the detector sees them at these times (the state it is in)"""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = {c: 0 for c in classes}
    for t in times[:: max(1, len(times) // 8)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps)))
        ok, f = cap.read()
        if not ok:
            continue
        r = det(f, verbose=False, conf=0.25, **({"imgsz": imgsz} if imgsz else {}))[0]
        for b in r.boxes:
            c = str(r.names[int(b.cls)]).replace("_", " ")
            if c in n:
                n[c] += 1
    cap.release()
    return sorted(classes, key=lambda c: -n[c]), sum(n.values())


def product_states(M, model, video, dt, steps):
    """(16 Dec) the product's START shape (the first seconds, before the first step starts) and END shape (the last
    seconds, after the last step is done) from the good video, sampled at STATE_FPS; each scored against the other
    window too -> trained/<model>/completion/product_states.json, or nothing (never fatal)"""
    cls = product_classes(steps)
    if not cls:
        print("[states] no product object - not learnt")
        return {}
    cap = cv2.VideoCapture(str(video))
    dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / (cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()
    starts = [s for s in (dt.get(str(video) + "|start") or {}).values() if s is not None]
    dones = [s for s in (dt.get(str(video)) or {}).values() if s is not None]
    s1 = max(STATE_MIN_S, min(STATE_S, (min(starts) - 0.3) if starts else STATE_S))
    e0 = max(dur - STATE_S, (max(dones) + 0.5) if dones else 0.0)
    win = {"start": (0.0, s1), "end": (min(e0, dur - STATE_MIN_S), dur - 0.05)}
    src = {k: [(str(video), float(t)) for t in np.arange(a_, b_, 1.0 / STATE_FPS)] for k, (a_, b_) in win.items()}
    det, entry = detector(MD / "models.json", cls, model)
    imgsz = entry.get("imgsz") or None
    out = {"product": cls, "fps": STATE_FPS}
    for k, other in (("start", "end"), ("end", "start")):
        order, n = _seen_order(video, [t for _, t in src[k]], det, cls, imgsz)
        print(f"\n[states] {k} state: {win[k][0]:.1f}-{win[k][1]:.1f}s, product {' / '.join(order)} "
              f"({len(src[k])} frames at {STATE_FPS:g} fps)")
        if not n:
            print("    -> not learnt: the product is not seen there")
            continue
        try:
            shp = shape_reference(M, src[k], src[other], det, order, imgsz)
        except Exception as e:
            print(f"    -> not learnt ({type(e).__name__}: {e})")
            continue
        if shp:
            out[k] = dict(shp, classes=order, t0=round(win[k][0], 2), t1=round(win[k][1], 2))
    if "start" in out or "end" in out:
        cd = MD / "trained" / model / "completion"
        cd.mkdir(parents=True, exist_ok=True)
        (cd / STATE_FILE).write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"[states] -> {cd / STATE_FILE}")
    return out


def completion_bank(M, model, sid, fin, nfin):
    """D3: the bank from half the FINISHED crops (every other frame); D4 self-check: the other finished crops must
    pass, the 'done but not settled' crops must fail. Pass mark tau = halfway between the finished crops' 95th
    percentile and the not-finished crops' 5th (none: 2.5 x the finished 95th, at least 0.3).
    -> {tau, ...} (+ trained/<model>/completion/step_XX_reference.npz), or None (too few finished crops)"""
    if len(fin) < 6:
        print(f"    -> patch reference: only {len(fin)} finished crops - not learnt")
        return None
    bank_c, held = fin[0::2], fin[1::2]
    F = np.concatenate(patch_feats(M, bank_c), 0)
    if len(F) > PATCH_BANK:
        F = F[np.random.default_rng(0).choice(len(F), PATCH_BANK, replace=False)]
    s_f = patch_scores(M, held, F)
    s_n = patch_scores(M, nfin, F) if nfin else np.zeros(0)
    f95 = float(np.percentile(s_f, 95))
    cap = max(0.3, 2.5 * f95)                           # the pass mark never looser than this
    if len(s_n) >= 3:
        n5 = float(np.percentile(s_n, 5))
        # (3 Dec) halfway, but at most the cap: when the good video's 'not finished' frames are only the box WIDE
        # open (0.80), halfway (0.45) let one flap left out (0.35, b87d77af) pass as finished
        tau = min((f95 + n5) / 2, cap) if n5 > f95 else cap
    else:
        n5, tau = None, cap
    sc = {"finished_pass": round(float((s_f <= tau).mean()), 3),
          "not_finished_rejected": round(float((s_n > tau).mean()), 3) if len(s_n) else None,
          "n_finished_test": int(len(s_f)), "n_not_finished": int(len(s_n))}
    d = MD / "trained" / model / "completion"
    d.mkdir(parents=True, exist_ok=True)
    name = f"step_{int(sid):02d}_reference.npz" if str(sid).isdigit() else f"step_{sid}_reference.npz"
    np.savez_compressed(d / name, bank=F.astype(np.float16))
    print(f"    -> patch reference: {len(F)} patches from {len(bank_c)} finished frames; pass mark {tau:.3f} "
          f"(finished <= {f95:.3f}" + (f", not finished >= {n5:.3f}" if n5 is not None else "") + "); self-check: "
          f"{sc['finished_pass']:.0%} of held-out finished frames pass"
          + (f", {sc['not_finished_rejected']:.0%} of not-finished rejected" if len(s_n) else ""))
    return {"tau": round(tau, 4), "finished_max": round(float(s_f.max()), 4),
            "not_finished_min": round(float(s_n.min()), 4) if len(s_n) else None, "size": PATCH_SIZE,
            "top": PATCH_TOP, "self_check": sc}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--samples", help="hand-timed sample ranges (JSON) - or --auto")
    ap.add_argument("--auto", nargs="*", help="NORMAL recordings of the task: the samples are found automatically")
    ap.add_argument("--classes", help="--samples: the step's object, as the detector names it (comma list)")
    ap.add_argument("--test", nargs="*", default=[])
    ap.add_argument("--last_s", type=float, default=1.0)
    ap.add_argument("--stride_finished", type=int, default=2)
    ap.add_argument("--model_dir", help="the model package (default: this folder)")
    a = ap.parse_args()
    global MD
    MD = Path(a.model_dir).resolve() if a.model_dir else PKG
    M = CLI.engine(MD)                                   # the engine: its DINOv2 (_embed)
    if a.auto:
        return main_auto(a, M)
    if not a.samples or not a.classes:
        raise SystemExit("give --samples + --classes, or --auto <normal videos>")
    classes = [c.strip().replace("_", " ") for c in a.classes.split(",") if c.strip()]
    det, entry = detector(MD /"models.json", classes)
    imgsz = entry.get("imgsz") or None
    S = json.loads(Path(a.samples).read_text(encoding="utf-8"))
    print(f"[learn] detector {entry['name']} for {classes}; {len(S)} sample ranges")
    rows = []                                             # (video, label, t, embedding)
    for s in S:
        cs = crops(s["video"], s["t0"], s["t1"], det, classes,
                   stride=1 if s["label"] == "not_finished" else a.stride_finished, imgsz=imgsz)
        E = M._embed([c for _, c in cs])
        for (t, _), e in zip(cs, E):
            rows.append((Path(s["video"]).name, s["label"], t, e))
        print(f"  {Path(s['video']).name:52s} {s['label']:13s} {s['t0']:6.1f}..{s['t1']:5.1f}s -> {len(cs)} frames")
    vids = sorted({r[0] for r in rows})
    X = np.array([r[3] for r in rows])
    y = np.array([1.0 if r[1] == "not_finished" else 0.0 for r in rows])
    V = np.array([r[0] for r in rows])
    print(f"[learn] {len(rows)} samples: {int(y.sum())} not_finished, {int((1 - y).sum())} finished, "
          f"{len(vids)} videos")
    # 1. leave one video out
    folds = {}
    print("\n[test] LEAVE ONE VIDEO OUT (trained without it, tested on it):")
    tot_ok = tot = 0
    for v in vids:
        tr, te = V != v, V == v
        w, b = fit(X[tr], y[tr])
        folds[v] = (w, b)
        p = prob(X[te], w, b)
        pred = p >= 0.5
        ok_nf = int((pred & (y[te] == 1)).sum()), int((y[te] == 1).sum())
        ok_f = int((~pred & (y[te] == 0)).sum()), int((y[te] == 0).sum())
        tot_ok += ok_nf[0] + ok_f[0]
        tot += ok_nf[1] + ok_f[1]
        print(f"  {v:52s} not_finished right {ok_nf[0]:3d}/{ok_nf[1]:<3d}  finished right {ok_f[0]:3d}/{ok_f[1]:<3d}"
              f"  (P(not finished): flaps-out frames {np.median(p[y[te] == 1]) if ok_nf[1] else float('nan'):.2f}, "
              f"closed frames {np.median(p[y[te] == 0]) if ok_f[1] else float('nan'):.2f})")
    print(f"  ALL: {tot_ok}/{tot} frames right ({tot_ok / max(1, tot):.0%}) on videos the classifier never saw")
    # 2. on all
    w, b = fit(X, y)
    out = MD /"trained" / a.model / "finish_classifier.json"
    out.write_text(json.dumps({"classes": classes, "detector": entry["name"], "w": w.round(6).tolist(),
                               "b": round(float(b), 6), "samples": S, "n": len(rows),
                               "loo_accuracy": round(tot_ok / max(1, tot), 3)}), encoding="utf-8")
    print(f"\n[learn] trained on all {len(rows)} samples -> {out}")
    # 3. test videos: their last seconds, by the fold that never saw their source video
    if a.test:
        print(f"\n[check] the last {a.last_s:g} s of each test video (classifier without its source video):")
    for tv in a.test:
        stem = Path(tv).stem                              # 'flaps_out__<source>' = made from that source video
        base = stem.split("flaps_out__", 1)[1] if stem.startswith("flaps_out__") else stem
        src = next((v for v in vids if Path(v).stem == base), None)
        w_, b_ = folds.get(src, (w, b))
        cs = crops(tv, -a.last_s, 0, det, classes, imgsz=imgsz)
        if not cs:
            print(f"  {Path(tv).name:60s} no {classes} found at the end")
            continue
        p = float(np.median(prob(M._embed([c for _, c in cs]), w_, b_)))
        print(f"  {Path(tv).name:60s} P(not finished) {p:.2f} -> {'NOT FINISHED (anomaly)' if p >= 0.5 else 'finished'}"
              f"   (classifier trained without {src or '-'})")


def source_of(tv, vids):
    """the video a test video was made from ('flaps_out__<source>') - or itself"""
    stem = Path(tv).stem
    base = stem.split("flaps_out__", 1)[1] if stem.startswith("flaps_out__") else stem
    return next((v for v in vids if Path(v).stem == base), None)


def loo(rows):
    """leave one video out -> ({video: (w, b)}, right, total), printed per video"""
    vids = sorted({r[0] for r in rows})
    X = np.array([r[3] for r in rows])
    y = np.array([1.0 if r[1] == "not_finished" else 0.0 for r in rows])
    V = np.array([r[0] for r in rows])
    folds, ok_all, tot = {}, 0, 0
    for v in vids:
        tr, te = V != v, V == v
        if y[tr].sum() < 3 or (1 - y[tr]).sum() < 3:
            continue
        w, b = fit(X[tr], y[tr])
        folds[v] = (w, b)
        pred = prob(X[te], w, b) >= 0.5
        a_ = int((pred & (y[te] == 1)).sum()), int((y[te] == 1).sum())
        c_ = int((~pred & (y[te] == 0)).sum()), int((y[te] == 0).sum())
        ok_all += a_[0] + c_[0]
        tot += a_[1] + c_[1]
        print(f"    {v:52s} not_finished right {a_[0]:3d}/{a_[1]:<3d}  finished right {c_[0]:3d}/{c_[1]:<3d}")
    return folds, ok_all, tot


def main_auto(a, M):
    steps = all_steps(M, a.model)                          # (2 Dec) every step, not only the state steps
    print(f"[auto] steps of {a.model}: " + "; ".join(
        f"{k}. {v[1]} ({v[2][1]} -> {v[2][0]})" if v[2] else f"{k}. {v[1]} (on {v[0][0]})" for k, v in steps.items()))
    print(f"[auto] running the model on {len(a.auto)} normal video(s) for the done times ...")
    dt = done_times(a.model, a.auto, MD /"outputs" / "_finish_auto")
    learnt, tests, completion = {}, {}, {}
    last_sid = list(steps)[-1] if steps else None
    for sid, (classes, lab, pair) in steps.items():
        dc, pc = pair if pair else (classes[0], None)
        # a state step that a LATER step reverses (open the box ... close the box) has no final look of its own: its
        # object ends in the other state - its 'finished' is decided by that later step
        order = lambda s: (int(s) if str(s).isdigit() else 10 ** 6, str(s))
        rev = [s2 for s2, (_, _, pr2) in steps.items() if pair and pr2 == (pc, dc) and order(s2) > order(sid)]
        # (2 Dec) ... so it is learnt in ITS OWN window: from 'done' until the NEXT step starts (the box fully opened
        # before the mouse goes in) - and checked there at inference, not at the end of the video
        # (2 Dec) a non-state step (put the mouse into the box) is checked in ITS OWN window too: done -> the next
        # step's start (later steps change what its object looks like); the LAST step at the end of the video
        window = "next_step" if (rev or (not pair and sid != last_sid)) else "end"
        if rev:
            print(f"\n[step {sid}] {lab}: reversed later by step {rev[0]} - learnt until the next step starts")
        try:
            det, entry = detector(MD / "models.json", classes, a.model)
        except SystemExit as e:
            print(f"\n[step {sid}] {lab}: {e}")
            continue
        imgsz = entry.get("imgsz") or None
        print(f"\n[step {sid}] {lab}  (object: {' / '.join(classes)}; checked "
              f"{'until the next step starts' if window == 'next_step' else 'at the end of the video'})")
        rows, crops_fi, crops_nf, fi_src, nf_src = [], [], [], [], []
        for v in a.auto:
            td = dt[str(v)].get(sid)
            if td is None:
                print(f"    {Path(v).name:52s} step not done - skipped")
                continue
            te = 0
            if window == "next_step":                     # the next step's start after this one is done
                nxt = [s0 for s0 in (dt.get(str(v) + "|start") or {}).values() if s0 is not None and s0 > td + 0.2]
                te = min(nxt) if nxt else 0
            nf, fi, st = auto_samples(M, v, td, classes, det, imgsz, a.last_s, t_end=te)
            if st is None:
                print(f"    {Path(v).name:52s} its object not seen after {td:.1f}s - skipped")
                continue
            print(f"    {Path(v).name:52s} done {td:5.1f}s  settled {st:5.1f}s  -> not_finished {len(nf):3d} "
                  f"({td:.1f}-{st - GAP_S:.1f}s), finished {len(fi):3d}")
            rows += [(Path(v).name, "not_finished", t, e) for t, e, _ in nf]
            rows += [(Path(v).name, "finished", t, e) for t, e, _ in fi]
            crops_fi += [c for _, _, c in fi]
            crops_nf += [c for _, _, c in nf]
            fi_src += [(v, t) for t, _, _ in fi]
            nf_src += [(v, t) for t, _, _ in nf]
        n1 = sum(r[1] == "not_finished" for r in rows)
        if not rows:
            print(f"    -> not learnt: its object was not found after the step in these videos")
            continue
        if n1 < 5 or len(rows) - n1 < 5:
            # (2 Dec) no 'not finished yet' frames (the box looks done the moment the mouse is in): no whole-look
            # classifier - but the PATCH look needs only finished frames: a patch-only check (looser pass mark)
            print(f"    -> whole-look classifier not learnt: finished as soon as it is done ({n1} not_finished frames)")
            try:
                comp = completion_bank(M, a.model, sid, crops_fi, [])
                if comp:
                    completion[str(sid)] = dict(comp, label=lab, classes=classes, window=window)
                    learnt[str(sid)] = {"label": lab, "classes": classes, "detector": entry["name"], "window": window,
                                        "w": None, "b": None, "patch_only": True, "n": len(rows), "not_finished": n1}
            except Exception as e:
                print(f"    -> patch reference not learnt ({type(e).__name__}: {e})")
            # (3 Dec fix) the finished SHAPE needs only finished frames: learnt here too (03Dec_1550: step 5 had no
            # 'not finished yet' frames, so it went this way and the shape was never learnt - a flap out passed)
            if pair and window == "end" and str(sid) in completion:
                try:
                    shp = shape_reference(M, fi_src, nf_src, det, classes, imgsz)
                    if shp:
                        completion[str(sid)]["shape"] = shp
                except Exception as e:
                    print(f"    -> shape not learnt ({type(e).__name__}: {e})")
            continue
        print(f"    leave one video out:")
        folds, ok_, tot = loo(rows)
        X = np.array([r[3] for r in rows])
        y = np.array([1.0 if r[1] == "not_finished" else 0.0 for r in rows])
        w, b = fit(X, y)
        acc = ok_ / max(1, tot)
        if tot:
            print(f"    -> {ok_}/{tot} frames right ({acc:.0%}) on videos it never saw; trained on all {len(rows)}")
        else:
            print(f"    -> one video only (the good video): trained on its {len(rows)} frames - no held-out test here, "
                  f"see --test")
        learnt[str(sid)] = {"label": lab, "classes": classes, "detector": entry["name"], "window": window,
                            "w": w.round(6).tolist(),
                            "b": round(float(b), 6), "n": len(rows), "not_finished": n1, "loo_accuracy": round(acc, 3)}
        tests[sid] = (folds, (w, b), classes, det, imgsz, sorted({r[0] for r in rows}))
        # (2 Dec) D3 + D4: the PATCH-level finished look (AnomalyDINO-style) and its self-check
        try:
            comp = completion_bank(M, a.model, sid, crops_fi, crops_nf)
            if comp:
                completion[str(sid)] = dict(comp, label=lab, classes=classes, window=window)
        except Exception as e:                            # the classifier still works without it
            print(f"    -> patch reference not learnt ({type(e).__name__}: {e})")
        # (3 Dec) a STATE step checked at the END (its final state): its finished SHAPE - the outline decides there
        if pair and window == "end" and str(sid) in completion:
            try:
                shp = shape_reference(M, fi_src, nf_src, det, classes, imgsz)
                if shp:
                    completion[str(sid)]["shape"] = shp
            except Exception as e:
                print(f"    -> shape not learnt ({type(e).__name__}: {e})")
    if completion:
        cd = MD / "trained" / a.model / "completion"
        keep = ("label", "classes", "window", "tau", "finished_max", "not_finished_min", "size", "top", "shape")
        (cd / "completion_thresholds.json").write_text(json.dumps(
            {k: {x: v[x] for x in keep if x in v} for k, v in completion.items()}, indent=1), encoding="utf-8")
        (cd / "self_check.json").write_text(json.dumps({k: v["self_check"] for k, v in completion.items()}, indent=1),
                                            encoding="utf-8")
        print(f"\n[auto] {len(completion)} patch reference(s) -> {cd}")
    out = MD /"trained" / a.model / "finish_classifiers.json"
    out.write_text(json.dumps({"auto_from": [str(v) for v in a.auto], "steps": learnt}), encoding="utf-8")
    print(f"\n[auto] {len(learnt)} step classifier(s) -> {out}")
    identity_bank(M, a.model, a.auto[0] if a.auto else None)
    if getattr(a, "states", False) and a.auto:           # (16 Dec) the product's start + end shapes (package only)
        try:
            product_states(M, a.model, a.auto[0], dt, steps)
        except Exception as e:
            print(f"[states] not learnt ({type(e).__name__}: {e})")
    if a.test and tests:
        print(f"\n[check] the last {a.last_s:g} s of each test video (each step's classifier without its source video):")
    for tv in a.test:
        for sid, (folds, wb, classes, det, imgsz, vids) in tests.items():
            src = source_of(tv, vids)
            w_, b_ = folds.get(src, wb)
            cs = crops(tv, -a.last_s, 0, det, classes, imgsz=imgsz)
            if len(cs) < 3:
                print(f"  {Path(tv).name:62s} step {sid}: object not found at the end - not checked")
                continue
            p = float(np.median(prob(M._embed([c for _, c in cs]), w_, b_)))
            print(f"  {Path(tv).name:62s} step {sid}: P(not finished) {p:.2f} -> "
                  f"{'NOT FINISHED (anomaly)' if p >= 0.5 else 'finished'}")


def identity_bank(M, model, video):
    """(3 Dec) the OBJECT IDENTITY references (the engine's appearance.bank: the good video's clean, SAM2-masked
    DINOv2 looks of every detector class + the background) -> trained/<model>/identity_bank.npz. Inference uses them
    to tell a real object's track from a look-alike (a frozen 'mouse' at the image edge); never fatal"""
    if not hasattr(M, "bank"):
        print("[identity] this engine has no appearance bank - skipped")
        return
    try:
        d = MD / "trained" / model
        mj = json.loads((d / "model.json").read_text(encoding="utf-8"))
        if video and Path(video).is_file():
            mj["trained_on_path"] = str(video)               # built from THIS good video
        mj["places_file"] = str(d / "places.json")
        f = d / "identity_bank.npz"
        if f.is_file():
            f.unlink()                                       # always rebuilt from the current good video
        B = M.bank(mj, print)
        print(f"[identity] bank -> {f}: " + (", ".join(f"{k} {len(v)}" for k, v in B.items()) if B else "not built"))
    except Exception as e:
        print(f"[identity] bank not built ({type(e).__name__}: {e})")


def run_auto(model_dir, model, videos, last_s=1.0, test=(), states=False):
    """for train.py (step D3): learn every state step's finished look from these (good) video(s), in-process ->
    {step id: classifier summary} (also trained/<model>/finish_classifiers.json); states: (16 Dec) + the product's
    start / end shapes (completion/product_states.json)"""
    global MD
    MD = Path(model_dir).resolve()
    a = argparse.Namespace(model=model, auto=[str(v) for v in videos], test=list(test), last_s=last_s, states=states)
    main_auto(a, CLI.engine(MD))
    f = MD / "trained" / model / "finish_classifiers.json"
    return json.loads(f.read_text(encoding="utf-8")).get("steps", {}) if f.is_file() else {}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
