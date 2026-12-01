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
            bs = [(b.xyxy[0].tolist()) for b in r.boxes if str(r.names[int(b.cls)]).replace("_", " ") in classes]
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
        CLI.main(["--model_dir", str(MD), "--model", model_name, "--no_preview", "--no_excel", "--output_dir", str(o),
                  "--input", str(v)])
        r = json.loads((o / "result.json").read_text(encoding="utf-8"))["results"][0]
        out[str(v)] = {s["step"]: s.get("done_s") for s in r["steps"] if s.get("done_s") is not None}
    M.FINISH_CHECK = True
    return out


def auto_samples(M, video, t_done, classes, det, imgsz, last_s, stride=2):
    """one video, one state step: its object from t_done to the end -> (not_finished rows, finished rows, settled t)"""
    cs = crops(video, t_done, 0, det, classes, stride=stride, imgsz=imgsz)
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
    nf = [(t, e) for t, e in zip(ts, E) if t_done <= t < settled - GAP_S] if settled - t_done >= MIN_SPAN_S else []
    fi = [(t, e) for t, e in zip(ts, E) if t >= settled]
    return nf, fi, settled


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
    steps = state_steps(M, a.model)
    print(f"[auto] state steps of {a.model}: " + "; ".join(f"{k}. {v[2]} ({v[1]} -> {v[0]})" for k, v in steps.items()))
    print(f"[auto] running the model on {len(a.auto)} normal video(s) for the done times ...")
    dt = done_times(a.model, a.auto, MD /"outputs" / "_finish_auto")
    learnt, tests = {}, {}
    for sid, (dc, pc, lab) in steps.items():
        classes = [dc, pc]
        # a state step that a LATER step reverses (open the box ... close the box) has no final look of its own: its
        # object ends in the other state - its 'finished' is decided by that later step
        order = lambda s: (int(s) if str(s).isdigit() else 10 ** 6, str(s))
        rev = [s2 for s2, (d2, p2, _) in steps.items() if (d2, p2) == (pc, dc) and order(s2) > order(sid)]
        if rev:
            print(f"\n[step {sid}] {lab}: reversed later by step {rev[0]} - no finish check of its own")
            continue
        try:
            det, entry = detector(MD / "models.json", classes, a.model)
        except SystemExit as e:
            print(f"\n[step {sid}] {lab}: {e}")
            continue
        imgsz = entry.get("imgsz") or None
        print(f"\n[step {sid}] {lab}  (object: {dc} / {pc})")
        rows = []
        for v in a.auto:
            td = dt[str(v)].get(sid)
            if td is None:
                print(f"    {Path(v).name:52s} step not done - skipped")
                continue
            nf, fi, st = auto_samples(M, v, td, classes, det, imgsz, a.last_s)
            if st is None:
                print(f"    {Path(v).name:52s} its object not seen after {td:.1f}s - skipped")
                continue
            print(f"    {Path(v).name:52s} done {td:5.1f}s  settled {st:5.1f}s  -> not_finished {len(nf):3d} "
                  f"({td:.1f}-{st - GAP_S:.1f}s), finished {len(fi):3d}")
            rows += [(Path(v).name, "not_finished", t, e) for t, e in nf]
            rows += [(Path(v).name, "finished", t, e) for t, e in fi]
        n1 = sum(r[1] == "not_finished" for r in rows)
        if not rows:
            print(f"    -> not learnt: its object was not found after the step in these videos")
            continue
        if n1 < 5 or len(rows) - n1 < 5:
            print(f"    -> not learnt: it is finished as soon as it is done in these videos ({n1} not_finished frames)")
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
        learnt[str(sid)] = {"label": lab, "classes": classes, "detector": entry["name"], "w": w.round(6).tolist(),
                            "b": round(float(b), 6), "n": len(rows), "not_finished": n1, "loo_accuracy": round(acc, 3)}
        tests[sid] = (folds, (w, b), classes, det, imgsz, sorted({r[0] for r in rows}))
    out = MD /"trained" / a.model / "finish_classifiers.json"
    out.write_text(json.dumps({"auto_from": [str(v) for v in a.auto], "steps": learnt}), encoding="utf-8")
    print(f"\n[auto] {len(learnt)} step classifier(s) -> {out}")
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


def run_auto(model_dir, model, videos, last_s=1.0, test=()):
    """for train.py (step D3): learn every state step's finished look from these (good) video(s), in-process ->
    {step id: classifier summary} (also trained/<model>/finish_classifiers.json)"""
    global MD
    MD = Path(model_dir).resolve()
    a = argparse.Namespace(model=model, auto=[str(v) for v in videos], test=list(test), last_s=last_s)
    main_auto(a, CLI.engine(MD))
    f = MD / "trained" / model / "finish_classifiers.json"
    return json.loads(f.read_text(encoding="utf-8")).get("steps", {}) if f.is_file() else {}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
