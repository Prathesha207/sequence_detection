"""detection_train.py - the detection window's two buttons as two functions (1 Dec 2026).

  build_dataset(video, sop, name, ...)   BUTTON 1  Detect objects & create dataset
      SOP -> objects (+ state pairs) -> first / last frame: primary detector (+ fallback for what it missed)
      -> key frames: primary (+ fallback) -> SAM2 tight boxes + DINOv2 look check -> SAM2 multi-object tracking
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
  python detection_train.py train --name N --model-name M [--base-model yolov8s --epochs 100 --imgsz 960]
Runs in the groundedsam env.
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


# ── time estimates (1 Dec): a rough model per step x a correction learned from this PC's own past runs ──────────
TIMINGS = DS / "_timings.json"
SEC_FRAME = {"wevisone_2b": 4.0, "wedetect_l": 0.6, "wedetect_b": 0.5, "llmdet": 1.0, "rexomni": 20.0,
             "qwen3vl": 60.0}                               # detector seconds per frame (8 GB GPU)
SEC_LOAD = {"wevisone_2b": 35.0, "rexomni": 60.0, "qwen3vl": 90.0}   # model loading (others ~15 s)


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
    TIMINGS.write_text(json.dumps(R, indent=1), encoding="utf-8")


def estimate(video, classes, primary, fallback, fps, every, imgsz=640):
    """-> ({stage: seconds}, {stage: (ratio key, raw seconds)}) for Button 1's stages"""
    _, _, N = DD.video_info(video, fps)
    K = len(range(0, N, max(1, every))) + 1
    C = max(1, len(classes))
    det = lambda d, n: SEC_LOAD.get(d, 15.0) + n * SEC_FRAME.get(d, 2.0)
    fb = fallback if fallback and fallback != primary else None
    raw = {"objects": 1.0,
           "descriptions": det(primary, 2) + (det(fb, 2) * 0.5 if fb else 0) + 15,
           "detection": det(primary, K) + (det(fb, K) * 0.5 if fb else 0) + 25 + 1.5 * K,
           "tracking": 30 + 0.17 * N * C,                  # box 1 Dec: 158 frames x 5 objects in 132-176 s
           "verification": 1.0,
           "repair": 25 + 30 * 0.75 * N * 0.05 * (imgsz / 640) ** 2 + 0.2 * N,
           "dataset": 3 + 0.02 * N}
    keys = {s: (f"{s}|{primary}" if s in ("descriptions", "detection") else s, v) for s, v in raw.items()}
    R = _ratios()
    est = {s: round(v * R.get(k, 1.0)) for s, (k, v) in keys.items()}
    return est, keys


def train_estimate(n_train, copies, epochs, imgsz):
    """seconds for `epochs` epochs (early stop usually ends sooner)"""
    raw = 20 + epochs * (n_train * (1 + copies) * 0.035 * (imgsz / 640) ** 2 + 3)
    return round(raw * _ratios().get("train_epoch", 1.0)), raw


def _key(video, sop, primary, fallback, fps, every):
    v = Path(video)
    st = v.stat()
    return {"video": str(v.resolve()), "size": st.st_size, "mtime": int(st.st_mtime),
            "sop": hashlib.sha1(sop.strip().encode("utf-8")).hexdigest(), "primary": primary,
            "fallback": fallback or "", "fps": float(fps), "every": int(every)}


def _manifest(base):
    p = base / "pipeline.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _save_manifest(base, M):
    (base / "pipeline.json").write_text(json.dumps(M, indent=1), encoding="utf-8")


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
                  repair_model="yolov8s", imgsz=640, force=False, base=None):
    """everything of Button 1 -> {"ok": bool, "warnings": [...], "dataset": path, "classes": [...], ...}
    base: the folder for everything (a training session's detection/ folder); default outputs/_dataset/<name>"""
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
    key = _key(video, sop, primary, fallback, fps, every)
    M = _manifest(base)
    if force or M.get("key") != key:                        # another video / SOP / detector: nothing reused
        if M.get("key"):
            print("[dataset] video, SOP or detection settings changed: everything is made again", flush=True)
        M = {"key": key, "done": [], "result": None}
        shutil.rmtree(base / "dataset", ignore_errors=True)
    done = set(M["done"])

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
                           every=int(every), fast=True, first_det=primary if primary in ("wevisone_2b", "wedetect_l")
                           else "wevisone_2b", fallback=fallback or None, text="auto", compare=None,
                           detector=primary + (f">{fallback}" if fallback and fallback != primary else ""))
    try:
        # 1 objects from the SOP (the rule parser, no VLM)
        st = "objects"
        steps, _, classes = P.objects_from_prompt(sop)
        if not classes:
            report(st, "failed", "no objects found: write numbered steps (1. ... 2. ...)")
            return {"ok": False, "warnings": ["no objects in the SOP"]}
        pairs = P.state_pairs(classes)
        est, keys = estimate(video, classes, primary, fallback, fps, every, imgsz)
        print("[ESTIMATE] " + json.dumps({k: v for k, v in est.items() if k not in done}), flush=True)
        report(st, "done", f"{len(classes)} objects: {', '.join(classes)}"
               + (f"; states: {', '.join(x + ' / ' + y for x, y in pairs)}" if pairs else ""))
        # 2 descriptions + the first / last frame (references)
        st = "descriptions"
        if not cached(st):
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
        if not cached(st):
            DD.stage_keyframes(a, base)
            P.free_gpu()
            n = len(P.keyframe_files(base))
            report(st, "done", f"{n} key frames (every {every}. frame at {fps:g} fps)", el(st))
            finish(st)
        # 4 SAM2 tracking (automatic: unchecked key frames are evidence)
        st = "tracking"
        if not cached(st):
            P.KF_TRUST = False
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
        ok = not [w for w in warn if "training boxes" in w] and ftr > 0
        res = {"ok": ok, "warnings": warn, "dataset": str(ds / "dataset.yaml"), "classes": names,
               "images": {"train": ftr, "val": fva, "test": fte},
               "boxes": {"train": ntr, "val": nva, "test": nte}, "seconds": round(time.time() - T0)}
        M["result"] = res
        finish(st)
        report(st, "done" if ok and not warn else "warning",
               f"{ftr} train / {fva} val / {fte} test images" + (f"; {'; '.join(warn)}" if warn else ""), el(st))
        print("[RESULT] " + json.dumps(res), flush=True)
        return res
    except SystemExit as e:
        report(st, "failed", str(e))
        raise
    except Exception as e:
        report(st, "failed", f"{type(e).__name__}: {e}")
        raise


# ── BUTTON 2 ─────────────────────────────────────────────────────────────────────────────────────────────────
def train_model(name, model_name, base_model="yolov8s", epochs=100, imgsz=960, overfit_protect=True,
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
    run = P.train(work / "dataset.yaml", model_name, int(epochs), int(imgsz), 16 if int(imgsz) <= 640 else 8,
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
    d.add_argument("--video", required=True)
    d.add_argument("--sop")
    d.add_argument("--sop-file")
    d.add_argument("--name", required=True)
    d.add_argument("--primary", default="wevisone_2b", choices=list(DD.DETECTORS))
    d.add_argument("--fallback", default="wedetect_l", help="'' = none")
    d.add_argument("--fps", type=float, default=5.0)
    d.add_argument("--every", type=int, default=10)
    d.add_argument("--repair-model", default="yolov8s", choices=list(P.BASE_MODELS))
    d.add_argument("--force", action="store_true", help="make everything again (no cache)")
    d.add_argument("--base", help="the folder for everything (default outputs/_dataset/<name>)")
    t = sub.add_parser("train", help="BUTTON 2: train the detection model on the dataset")
    t.add_argument("--name", required=True)
    t.add_argument("--model-name", required=True)
    t.add_argument("--base-model", default="yolov8s", choices=list(P.BASE_MODELS))
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--imgsz", type=int, default=960)
    t.add_argument("--no-overfit-protection", action="store_true")
    t.add_argument("--aug-online", default=",".join(AUG_ONLINE))
    t.add_argument("--aug-kinds", default=",".join(AUG_KINDS))
    t.add_argument("--aug-copies", type=int, default=1)
    t.add_argument("--base", help="the folder build_dataset used (default outputs/_dataset/<name>)")
    t.add_argument("--weights-dir", help="where the .pt goes (default weights/)")
    a = ap.parse_args()
    if a.cmd == "dataset":
        sop = a.sop or Path(a.sop_file).read_text(encoding="utf-8")
        fb = a.fallback if a.fallback and a.fallback in DD.DETECTORS else None
        r = build_dataset(a.video, sop, a.name, a.primary, fb, a.fps, a.every, a.repair_model, force=a.force,
                          base=a.base)
        sys.exit(0 if r.get("ok") else 2)
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]
    train_model(a.name, a.model_name, a.base_model, a.epochs, a.imgsz, not a.no_overfit_protection,
                split(a.aug_online), split(a.aug_kinds), a.aug_copies, base=a.base, weights_dir=a.weights_dir)


if __name__ == "__main__":
    main()
