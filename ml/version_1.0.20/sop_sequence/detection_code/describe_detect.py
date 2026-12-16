"""describe_detect.py - description-based grounding for the detection window (1 Dec).

  SOP + video
    1. describe   Qwen3-VL-8B (4-bit) looks at the FIRST and the LAST frame (the start and the end of the sequence):
                  for every SOP object - is it there, its box, a short visual description that tells it apart from
                  the other objects ('black oval computer mouse'); a hidden Chinese translation for WeDetect
                  -> outputs/_dataset/<name>/describe/objects.json (+ ref_first.jpg / ref_last.jpg)
    2. keyframes  every N-th labelled frame + the last: the primary detector and (when configured) an independent
                  fallback search every object/frame; missing or non-overlapping fallback boxes are retained as
                  alternatives. Then the VISUAL CHECK: SAM2 tight box, size vs the reference box, look (DINOv2)
                  vs the reference crops, one box per object, one object per box, one state of a state pair per frame
                  -> first/first.json + first/kf_*.json (checked / fixed in 'Frames (edit)')
    3. track      prompt_to_detector.py --stage track  (SAM2 from the checked key frames -> labels/)
    4. train      prompt_to_detector.py --from-labels ... (YOLO11s, augmentation steps)

  python describe_detect.py --stage describe  --video V.mp4 --prompt-file sop.txt --name N
  python describe_detect.py --stage keyframes --video V.mp4 --name N --detector rexomni --every 10
  python describe_detect.py --stage all       --video V.mp4 --prompt-file sop.txt --name N --detector rexomni
"""
import argparse
import atexit
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import prompt_to_detector as P  # noqa: E402

QWEN = "Qwen/Qwen3-VL-8B-Instruct"
QWEN_PIXELS = 1024 * 768              # image size Qwen3-VL reads (fewer tokens = faster; boxes are 0-1000 relative)
REX_PY = Path.home() / "Desktop/rem_env/Scripts/python.exe"
REX_WORKER = ROOT / "det_workers/rexomni_worker.py"
# (2 Dec) the detector installs: the application's config.json "detection" keys (prompt_to_detector.app_detection_config)
# wedetect_root / wevisone_python, else the defaults
WEDETECT = Path(P._APP_DET.get("wedetect_root") or Path.home() / "Desktop/WeDetect")
def _wevisone_python() -> Path:
    """The python that runs WeVisOne-VL: config "wevisone_python", else THIS python if it has wevisone_vl (one env)."""
    import importlib.util
    if P._APP_DET.get("wevisone_python"):
        return Path(P._APP_DET["wevisone_python"])
    if importlib.util.find_spec("wevisone_vl") is not None:
        return Path(sys.executable)
    return Path.home() / "Desktop/WeVisOne-VL/.venv/Scripts/python.exe"        # the old separate env


WEV_PY = _wevisone_python()
WEV_WORKER = ROOT / "det_workers/wevisone_worker.py"
DETECTORS = {"wevisone_2b": "WeVisOne-VL-2B (small parts)", "rexomni": "Rex-Omni 3B (descriptions)", "wedetect_l": "WeDetect-Large", "wedetect_b": "WeDetect-Base",
             "llmdet": "LLMDet-L", "qwen3vl": "Qwen3-VL-8B (slow)"}
import det_sam31 as S31  # noqa: E402  (4 Dec) experimental backend: SAM 3 + Grounding DINO check (Phase 1)
DETECTORS.update(S31.NAMES)
# the visual check (general, every video)
SIM_MIN = 0.30                        # DINOv2 look vs the reference crops below this: not the object
SIM_MIN_PAIR = 0.15                   # a state-pair item changes look between its states (box opened)
BG_SIM = 0.85                         # same spot, same look as on the first frame, no object there: background
FAST_MIN = 0.15                       # fast describe: WeDetect score kept on the first / last frame
END_SIM = 0.8                         # a state pair is in its LATER state on the last key frames that look like it
AREA_RANGE = (0.25, 4.0)              # box area vs the reference box of the object
SAME_BOX_IOU = 0.6                    # two objects on one box: only the better one keeps it
W_LOOK, W_DET = 0.7, 0.3              # candidate score = 0.7 look + 0.3 detector score (own scale)


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(s):
    print(s, flush=True)


# ── frames ──────────────────────────────────────────────────────────────────────────────────────────────────
def video_info(video, fps):
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(vfps / fps)) if fps else 1
    return vfps, step, (n + step - 1) // step


def read_some(video, fps, ks):
    """only the sampled frames ks (same sampling as prompt_to_detector.read_frames) -> {k: frame}, times"""
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / fps)) if fps else 1
    want, out, i, last = set(ks), {}, 0, None
    while want - set(out):
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            k = i // step
            last = (k, f)
            if k in want:
                out[k] = f
        i += 1
    for k in want - set(out):                               # frame count was off by one: the last frame read
        if last is not None:
            out[k] = last[1]
    return out, {k: round(k * step / vfps, 3) for k in ks}


# ── Qwen3-VL ────────────────────────────────────────────────────────────────────────────────────────────────
_Q = {}


def qwen():
    if _Q.get("parked"):                                   # (9 Dec) back from the CPU: 2 s instead of a 25 s reload
        import torch
        t = time.time()
        torch.nn.Module.to(_Q["m"], "cuda:0")
        _Q["parked"] = False
        log(f"[qwen3-vl] back on the GPU in {time.time() - t:.1f} s")
    if "m" not in _Q:
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        t = time.time()
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        _Q["m"] = Qwen3VLForConditionalGeneration.from_pretrained(QWEN, quantization_config=q, device_map="cuda:0",
                                                                  dtype=torch.bfloat16).eval()
        p = AutoProcessor.from_pretrained(QWEN)
        try:
            p.image_processor.size = {"shortest_edge": 64 * 32 * 32, "longest_edge": QWEN_PIXELS}
        except Exception:
            pass
        _Q["p"] = p
        log(f"[qwen3-vl] loaded in {time.time() - t:.0f} s")
    return _Q["m"], _Q["p"]


def qwen_free():
    """(9 Dec) free the GPU for SAM 3 / SAM 2 but KEEP Qwen: its 4-bit weights wait in CPU RAM (2 s out, 2 s back; a
    reload from disk takes 25 s). Not enough free RAM -> it is dropped as before."""
    if not _Q or _Q.get("parked"):
        return
    try:
        import psutil
        import torch
        if psutil.virtual_memory().available < 9 * 2 ** 30:
            raise MemoryError("less than 9 GB of free RAM")
        torch.nn.Module.to(_Q["m"], "cpu")
        _Q["parked"] = True
    except Exception as e:
        log(f"[qwen3-vl] not parked ({type(e).__name__}: {e}) - freed")
        _Q.clear()
    P.free_gpu()


def qwen_unload():
    """really free Qwen (the end of the detection)"""
    _Q.clear()
    P.free_gpu()


def ask_qwen(f, text, max_new=1500):
    import torch
    from PIL import Image
    m, p = qwen()
    pil = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    msgs = [{"role": "user", "content": [{"type": "image", "image": pil}, {"type": "text", "text": text}]}]
    inp = p.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                return_tensors="pt").to(m.device)
    with torch.no_grad():
        out = m.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return p.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def _json_list(txt):
    import re
    s = txt[txt.find("["): txt.rfind("]") + 1]
    try:
        L = json.loads(s)
        return L if isinstance(L, list) else []
    except Exception:
        out = []
        for x in re.findall(r"\{[^{}]*\}", txt):
            try:
                out.append(json.loads(x))
            except Exception:
                pass
        return out


def _match(lab, classes):
    lab = str(lab).lower().replace("_", " ").strip()
    if lab in classes:
        return lab
    return next((c for c in classes if lab.startswith(c) or c.startswith(lab)), None)


def describe_prompt(sop, classes, when):
    head = {"first": "This image is the FIRST frame of a video, BEFORE the operator starts.",
            "last": "This image is the LAST frame of a video, AFTER the operator has finished."}[when]
    return (f"{head} In the video the operator follows this procedure:\n{sop.strip()}\n\n"
            "For EACH object in this list, look at the image:\n" + "\n".join(f"- {c}" for c in classes) +
            "\n\nEach listed object is a different physical item: never give two objects the same box.\n"
            "For every object give: visible (true / false); bbox_2d of the whole object if visible; description = "
            "3 to 8 words that tell this object apart from the others by its look (colour, shape, material), ending "
            "with the object name, e.g. \"black oval computer mouse\"; name_zh = its name in Simplified Chinese with "
            "its colour, e.g. \"黑色鼠标\".\n"
            'Answer with JSON only: [{"label": "<object name exactly as listed>", "visible": true, '
            '"bbox_2d": [x1, y1, x2, y2], "description": "...", "name_zh": "..."}, ...]')


def qwen_frame(f, sop, classes, when):
    """-> {class: {visible, box (pixels) or None, description, zh}}"""
    H, W = f.shape[:2]
    t = time.time()
    txt = ask_qwen(f, describe_prompt(sop, classes, when))
    out = {}
    for d in _json_list(txt):
        c = _match(d.get("label", ""), classes)
        if not c or c in out:
            continue
        b = d.get("bbox_2d")
        vis = bool(d.get("visible", True)) and isinstance(b, list) and len(b) == 4
        out[c] = {"visible": vis,
                  "box": [b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H] if vis else None,
                  "description": str(d.get("description") or c).strip(), "zh": str(d.get("name_zh") or "").strip()}
    log(f"[describe] {when} frame read in {time.time() - t:.0f} s: "
        + ", ".join(f"{c} {'seen' if out.get(c, {}).get('visible') else '-'}" for c in classes))
    return out


def state_sequence(steps, x, y):
    """(1 Dec, general) the states a state-pair item goes through, in SOP order. 'Open the box' (a state VERB on the
    item) means it was in the OTHER state before; a step naming a state ('the open box', 'the Close box') or a
    state verb sets the state from that step on. boxtop: close box -> open box (1-4) -> close box (5);
    packing: open box (3) -> closed box (4)"""
    import re
    head = x.split()[-1]
    root = {P._state_root(c.split()[0]): c for c in (x, y)}
    other = {x: y, y: x}
    seq = []
    for t in steps:
        # (2 Dec) the state word right BEFORE the item's noun is its NAME ('the closed box', '(open_box)': the state
        # it is in); one anywhere else is the ACTION ('open it', 'close the box': the state it ends in) - the LAST
        # action of the step counts ('take the closed box and open it' -> open; it was closed before). Names match
        # by their root: 'closed box' = 'close box', 'open_box' = 'open box'
        words = re.findall(r"[a-z]+", t.lower().replace("_", " "))
        if head not in words:
            continue
        named, acts = [], []
        for i, w in enumerate(words):
            st_ = root.get(P._state_root(w))
            if st_ is None:
                continue
            (named if i + 1 < len(words) and words[i + 1] == head else acts).append((i, st_))
        if acts and any(w in P.STATE_VERB for w in words):
            i_act, st = acts[-1]
            before = [s_ for i, s_ in named if i < i_act]
            if not seq:                                     # the item's state before this first action
                seq.append(before[-1] if before else other[st])
        elif named:
            st = named[-1][1]
        else:
            continue
        if not seq or seq[-1] != st:
            seq.append(st)
    return seq or [x, y]


def last_frame_check(Q, f0, f1, steps, classes, item, seqs=None):
    # steps: [{"text", "objects"}] (part_hosts' form); seqs: {(state x, state y): the states in SOP order}
    """(3 Dec) the LAST frame's boxes become references - general rules keep a wrong one out (box video: the
    white ticket lying on the table was boxed 'instruction card' - the card itself was inside the closed box):
      BACKGROUND  its spot looked the same on the FIRST frame (DINOv2 > BG_SIM) and no object was boxed there then
      CLOSED IN   (3 Dec) the SOP puts it - directly or through its host ('battery into the mouse', 'mouse into the
                  box') - into a container whose LAST state is closed ('close the box'): it cannot be seen at the end
                  (mouse-packing video: the lid's printed picture was boxed 'battery')
      INTO / ONTO the SOP puts it into / onto a host (part_hosts): on the last frame it must lie inside that host's box
                  (the nearest host of the chain that is seen on the last frame)
    -> the kept last-frame boxes"""
    last, first = dict(Q.get("last") or {}), Q.get("first") or {}
    if not last:
        return last
    names = list(last)
    look = Look()
    E1 = look.emb(f1, [last[q]["box"] for q in names])
    E0 = look.emb(f0, [last[q]["box"] for q in names])
    hosts = P.part_hosts(steps, classes)
    closed_end = {item.get(x, x) for (x, y), sq in (seqs or {}).items()
                  if sq and re.search(r"\b(clos|shut|seal)", str(sq[-1]).lower())}

    def chain(q):
        """the hosts of item q, then their hosts, ... (item names, nearest first)"""
        out, todo = [], [c for c in classes if item.get(c, c) == q]
        while todo:
            c = todo.pop(0)
            for h in hosts.get(c, []):
                hq = item.get(h, h)
                if hq != q and hq not in out:
                    out.append(hq)
                    todo += [c2 for c2 in classes if item.get(c2, c2) == hq]
        return out

    def inside(b, h, frac=0.5):
        ix = max(0.0, min(b[2], h[2]) - max(b[0], h[0]))
        iy = max(0.0, min(b[3], h[3]) - max(b[1], h[1]))
        return ix * iy >= frac * max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    for i, q in enumerate(names):
        b = last[q]["box"]
        if float(E0[i] @ E1[i]) > BG_SIM and all(P.iou(b, g["box"]) < 0.3 for g in first.values()):
            log(f"[describe] last frame: '{q}' dropped - its spot looked the same on the first frame with no object "
                f"there (background, look {float(E0[i] @ E1[i]):.2f})")
            del last[q]
            continue
        ch = chain(q)
        shut = [h for h in ch if h in closed_end]
        if shut:
            log(f"[describe] last frame: '{q}' dropped - the SOP puts it into {' -> '.join(ch[:ch.index(shut[0]) + 1])}"
                f", which is closed at the end: it cannot be seen")
            del last[q]
            continue
        near = next((h for h in ch if h in last), None)
        if near is not None and not inside(b, last[near]["box"]):
            log(f"[describe] last frame: '{q}' dropped - the SOP puts it into / onto "
                f"{' -> '.join(ch[:ch.index(near) + 1])}, but this box is outside the {near}")
            del last[q]
    del look
    P.free_gpu()
    return last


# ── 1. describe ─────────────────────────────────────────────────────────────────────────────────────────────
def stage_describe(a, base):
    sop = a.prompt or (Path(a.prompt_file).read_text(encoding="utf-8") if a.prompt_file else "")
    steps, per, classes = P.objects_from_prompt(sop)
    if a.classes:
        classes = [c.strip().lower().replace("_", " ") for c in a.classes.split(",") if c.strip()]
    if not classes:
        sys.exit("no objects: give a numbered SOP (1. ... 2. ...) or --classes")
    _, _, N = video_info(a.video, a.fps)
    fr, times = read_some(a.video, a.fps, [0, N - 1])
    d = base / "describe"
    d.mkdir(parents=True, exist_ok=True)
    base.joinpath("sop_prompt.txt").write_text(sop.strip(), encoding="utf-8")
    # (general) a state pair ('open box' / 'close box') is ONE item: Qwen looks for the item ('box'); on the first
    # frame it is the EARLIER state of the SOP, on the last frame the LATER one (the user's labels name the box by
    # its SOP state, not by how it looks: the box is shut at the start but labelled 'open box' until step 5)
    pairs = P.state_pairs(classes)
    item, seqs = {}, {}
    for x, y in pairs:
        item[x] = item[y] = x.split()[-1]
        seqs[(x, y)] = state_sequence(steps, x, y)
    ask = []
    for c in classes:
        q = item.get(c, c)
        if q not in ask:
            ask.append(q)
    log(f"[describe] {DETECTORS.get(getattr(a, 'first_det', ''), 'WeDetect-L') if getattr(a, 'fast', False) else 'Qwen3-VL-8B'} on the first and the last "
        f"frame ({N} labelled frames); objects: {', '.join(ask)}")
    if pairs:
        log("    state pairs (one item, states in SOP order): " + "; ".join(
            f"'{x.split()[-1]}': {' -> '.join(sq)}" for (x, y), sq in seqs.items()))
    idn = identity_refs(getattr(a, "identity", None), N)
    if idn:                                                  # (7 Dec) the identity stage already found them there:
        Q = {when: {q: {"visible": True, "box": idn[q][k], "description": q, "zh": "", "score": 1.0}
                    for q in ask if k in idn.get(q, {})} for when, k in (("first", 0), ("last", N - 1))}
        log("[describe] first / last frame from the object identity stage (no detector run): " + ", ".join(
            f"{q} {'first ' if 0 in idn.get(q, {}) else ''}{'last' if N - 1 in idn.get(q, {}) else ''}".strip()
            for q in ask))
    elif getattr(a, "fast", False):
        # (1 Dec) FAST first / last frame (seconds, the user's rule): WeDetect-L with the object names (boxtop:
        # names = the same F1 as the descriptions), no Qwen3-VL; descriptions = the names (edit them if needed)
        T = time.time()
        d = base / "describe"
        d.mkdir(parents=True, exist_ok=True)
        ps = []
        for when, k in (("first", 0), ("last", N - 1)):
            p = d / f"ref_{when}.jpg"
            cv2.imwrite(str(p), fr[k], [cv2.IMWRITE_JPEG_QUALITY, 95])
            ps.append(p)
        first_det = getattr(a, "first_det", "wedetect_l")
        if first_det == "wevisone_2b":
            Dd = det_wevisone(ps, {q: q for q in ask}, d)
        elif first_det in S31.NAMES:
            Dd = S31.detect(ps, {q: q for q in ask}, first_det)
        else:
            Dd = det_wedetect(ps, {q: q for q in ask}, "large")
        fb = getattr(a, "fallback", None)
        if fb and fb != first_det:
            log(f"[describe] independent fallback {DETECTORS.get(fb, fb)} validating first/last-frame boxes")
            F = det_wevisone(ps, {q: q for q in ask}, d) if fb == "wevisone_2b" else \
                S31.detect(ps, {q: q for q in ask}, fb) if fb in S31.NAMES else \
                det_wedetect(ps, {q: q for q in ask}, "large" if fb == "wedetect_l" else "base")
            counts = merge_fallback_candidates(Dd, F, ask, include_agreements=True)
            log(f"[describe] fallback: {counts['recovered']} missing object/frame cases recovered, "
                f"{counts['agree']} agreements, {counts['disagree']} disagreements, "
                f"{counts['added']} candidates added")
            P.free_gpu()
        Q = {}
        for (when, k), dd in zip((("first", 0), ("last", N - 1)), Dd):
            rows = sorted(((b[4], q, b) for q in ask for b in dd.get(q, []) if b[4] >= FAST_MIN), key=lambda r: -r[0])
            got = {}
            for s, q, b in rows:                             # one box per object, one object per box
                if q in got or any(P.iou(b, g["box"]) > SAME_BOX_IOU for g in got.values()):
                    continue
                got[q] = {"visible": True, "box": b[:4], "description": q, "zh": "", "score": round(s, 2)}
            Q[when] = got
            log(f"[describe] {when} frame: " + ", ".join(f"{q} {got[q]['score']:.2f}" if q in got else f"{q} -"
                                                     for q in ask))
        log(f"[describe] fast ({DETECTORS.get(first_det, first_det)}, object names): {time.time() - T:.1f} s")
    else:
        Q = {"first": qwen_frame(fr[0], sop, ask, "first"), "last": qwen_frame(fr[N - 1], sop, ask, "last")}
        qwen_free()
    Q["last"] = last_frame_check(Q, fr[0], fr[N - 1], [{"text": t, "objects": o} for t, o in zip(steps, per)],
                                 classes, item, seqs)
    R = {"first": {}, "last": {}}
    for when in R:
        for c in classes:
            if c not in item and c in Q[when]:
                R[when][c] = Q[when][c]
        for (x, y), sq in seqs.items():                     # the item on the first frame = its FIRST state,
            q = item[x]                                     # on the last frame = its LAST state
            c = sq[0] if when == "first" else sq[-1]
            if q in Q[when]:
                R[when][c] = dict(Q[when][q])
                R[when][c]["description"] = R[when][c]["description"] or c
    cv2.imwrite(str(d / "ref_first.jpg"), fr[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(str(d / "ref_last.jpg"), fr[N - 1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    # SAM2 makes Qwen's boxes tight (the reference crops for the look check)
    jobs = {"first": (fr[0], 0), "last": (fr[N - 1], N - 1)}
    objs = {}
    for c in classes:
        o = {"description": c, "zh": "", "refs": []}
        for when in ("first", "last"):
            r = R[when].get(c)
            if not r:
                continue
            if r["description"] and (o["description"] == c or when == "first" and r["visible"]):
                o["description"] = r["description"]
            o["zh"] = o["zh"] or r["zh"]
            if r["visible"]:
                o["refs"].append({"frame": jobs[when][1], "when": when, "box": r["box"]})
        if idn and c not in item:                            # middle-frame views (a state pair's state is unknown
            o["refs"] += [{"frame": k, "when": "mid", "box": b}  # there: only its first / last frame refs)
                          for k, b in sorted(idn.get(c, {}).items()) if k not in (0, N - 1)]
        objs[c] = o
    for when, (f, k) in (jobs.items() if not idn else ()):   # identity boxes are SAM2-tight already
        best = {"q": {c: [next((x["box"] + [1.0] for x in objs[c]["refs"] if x["when"] == when), None)]
                      for c in classes}}
        RR = P.sam_refine([f], best)["q"]
        for c in classes:
            for x in objs[c]["refs"]:
                if x["when"] == when and RR[c][0]:
                    x["box"] = [round(v, 1) for v in RR[c][0][:4]]
    P.free_gpu()
    J = {"video": str(a.video), "fps": a.fps, "frames": N, "classes": classes, "objects": objs,
         "state_sequences": {f"{x}|{y}": sq for (x, y), sq in seqs.items()},
         "steps": steps, "sop": sop.strip()}
    (d / "objects.json").write_text(json.dumps(J, indent=1, ensure_ascii=False), encoding="utf-8")
    log("[describe] objects and descriptions:")
    for c in classes:
        o = objs[c]
        where = ", ".join(x["when"] for x in o["refs"]) or "on neither frame"
        log(f"    {c:22s} '{o['description']}'  (seen: {where})")
    log(f"  -> {d / 'objects.json'}  (edit the descriptions there or in the window, then detect)")
    return J


def identity_refs(path, N):
    """(7 Dec) ref_identity.py's identity.json -> {item: {sample index: tight box}}; the last frame = N - 1"""
    if not path or not Path(path).exists():
        return None
    J = json.loads(Path(path).read_text(encoding="utf-8"))
    last = max(J["frames"])
    return {it: {(N - 1 if r["frame"] == last else r["frame"]): r["box"] for r in v["refs"]}
            for it, v in J["items"].items()}


def load_described(base):
    p = base / "describe" / "objects.json"
    if not p.exists():
        sys.exit("run --stage describe first")
    return json.loads(p.read_text(encoding="utf-8"))


# ── 2. detectors: phrases -> {k: {class: [[x1, y1, x2, y2, score], ...]}} ─────────────────────────────────────
def det_rexomni(paths, phrases, tmp):
    job, out = tmp / "rex_job.json", tmp / "rex_out.json"
    out.unlink(missing_ok=True)
    job.write_text(json.dumps({"images": [str(p) for p in paths], "categories": list(phrases.values()),
                               "max_pixels": 1280 * 28 * 28}), encoding="utf-8")
    if not REX_PY.exists():
        sys.exit(f"Rex-Omni needs {REX_PY} (rem_env)")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    pr = subprocess.Popen([str(REX_PY), "-u", str(REX_WORKER), "--job", str(job), "--out", str(out)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", env=env)
    for line in pr.stdout:
        if line.startswith("[rex") or "Error" in line or "error" in line[:40]:
            log(line.rstrip())
    if pr.wait() != 0 or not out.exists():
        sys.exit("Rex-Omni failed (see the lines above)")
    R = json.loads(out.read_text(encoding="utf-8"))
    inv = {v.lower(): c for c, v in phrases.items()}
    res = []
    for p in paths:
        r = R.get(str(p), {})
        d = {c: [] for c in phrases}
        for ph, L in r.items():
            c = inv.get(ph.lower())
            if c:
                d[c] = [b + [1.0] for b in L][:5]          # Rex-Omni has no score: every box 1.0, the look decides
        res.append(d)
    return res


def det_worker(py, script, paths, phrases, tmp, tag, extra=()):
    """a detector in its own Python env (job.json -> out.json, boxes [x1, y1, x2, y2, score] per phrase)"""
    job, out = tmp / f"{tag}_job.json", tmp / f"{tag}_out.json"
    out.unlink(missing_ok=True)
    job.write_text(json.dumps({"images": [str(p) for p in paths], "categories": list(phrases.values())}),
                   encoding="utf-8")
    if not Path(py).exists():
        sys.exit(f"{tag} needs {py}")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    pr = subprocess.Popen([str(py), "-u", str(script), "--job", str(job), "--out", str(out), *extra],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    tail = []
    for line in pr.stdout:
        tail = (tail + [line.rstrip()])[-15:]
        if line.startswith(f"[{tag}"):
            log(line.rstrip())
    if pr.wait() != 0 or not out.exists():
        log("\n".join(tail))
        sys.exit(f"{tag} failed (see the lines above)")
    R = json.loads(out.read_text(encoding="utf-8"))
    inv = {v.lower(): c for c, v in phrases.items()}
    res = []
    for p in paths:
        d = {c: [] for c in phrases}
        for ph, L in R.get(str(p), {}).items():
            c = inv.get(ph.lower())
            if c:
                d[c] = [list(b[:5]) for b in L][:5]
        res.append(d)
    return res


_WEV = {}          # (3 Dec) model -> the ONE WeVisOne worker of this run (loaded once; first/last + key frames)


def wev_stop():
    """end the kept WeVisOne worker (build_dataset calls it after the key frames: frees its CPU RAM)"""
    for pr in list(_WEV.values()):
        try:
            pr.stdin.write("quit\n")
            pr.stdin.flush()
            pr.wait(timeout=20)
        except Exception:
            pr.kill()
    _WEV.clear()


atexit.register(wev_stop)


def _wev_served(paths, phrases, tmp, model):
    """a job for the kept worker -> out.json path, or None if the worker cannot be used (then: one-shot worker)"""
    pr = _WEV.get(model)
    if pr is None or pr.poll() is not None:
        if not Path(WEV_PY).exists():
            return None
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        pr = subprocess.Popen([str(WEV_PY), "-u", str(WEV_WORKER), "--serve", "--model", model],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace", env=env,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # no console pop-up
        _WEV[model] = pr
    job, out = tmp / "wevisone_job.json", tmp / "wevisone_out.json"
    out.unlink(missing_ok=True)
    job.write_text(json.dumps({"images": [str(p) for p in paths], "categories": list(phrases.values())}),
                   encoding="utf-8")
    try:
        pr.stdin.write(json.dumps({"job": str(job), "out": str(out)}) + "\n")
        pr.stdin.flush()
    except Exception:
        _WEV.pop(model, None)
        return None
    tail = []
    for line in pr.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-15:]
        if line == "[wevisone] DONE":
            return out if out.exists() else None
        if line.startswith("[wevisone] FAILED"):
            log(line)
            return None
        if line.startswith("[wevisone"):
            log(line)
    log("\n".join(tail))                                     # the worker ended without answering
    _WEV.pop(model, None)
    return None


def det_wevisone(paths, phrases, tmp, size="2B"):
    model = f"tencent/WeVisOne-VL-{size}"
    out = _wev_served(paths, phrases, tmp, model)
    if out is None:                                          # fall back: a worker just for this job
        wev_stop()
        return det_worker(WEV_PY, WEV_WORKER, paths, phrases, tmp, "wevisone", ("--model", model))
    R = json.loads(out.read_text(encoding="utf-8"))
    inv = {v.lower(): c for c, v in phrases.items()}
    res = []
    for p in paths:
        d = {c: [] for c in phrases}
        for ph, L in R.get(str(p), {}).items():
            c = inv.get(ph.lower())
            if c:
                d[c] = [list(b[:5]) for b in L][:5]
        res.append(d)
    return res


def _wedetect_weights_only(ck):
    """The official WeDetect .pth files are mmdet training checkpoints: besides the weights they pickle mmengine
    objects (message hub, config), so they need mmengine to open. Once: open them with those classes stubbed and
    keep ONLY the state_dict (tensors) -> <name>_weights.pth, which plain torch.load(weights_only=True) reads."""
    import pickle
    import types
    import torch
    out = ck.with_name(ck.stem + "_weights.pth")
    if out.exists():
        return out

    class _Any(type):                                       # any attribute of a stubbed class is a stub too
        def __getattr__(cls, k):
            return cls

    class _Stub(metaclass=_Any):
        def __init__(self, *a, **k):
            pass

        def __new__(cls, *a, **k):
            return object.__new__(cls)

        def __setstate__(self, s):
            pass

    class _U(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod.split(".")[0] in ("mmengine", "mmdet", "mmcv", "mmyolo"):
                return _Stub
            return super().find_class(mod, name)

    pm = types.ModuleType("stub_pickle")
    pm.Unpickler, pm.load, pm.__dict__["Pickler"] = _U, pickle.load, pickle.Pickler
    log(f"[wedetect] {ck.name}: keeping only the weights -> {out.name} (once)")
    sd = torch.load(str(ck), map_location="cpu", pickle_module=pm, weights_only=False)["state_dict"]
    torch.save({"state_dict": sd}, str(out))
    return out


def det_wedetect(paths, phrases, variant):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, str(WEDETECT / "deploy"))
    import test_coco_pytorch as WD
    ck = WEDETECT / "checkpoints" / f"wedetect_{variant}.pth"
    lm = WEDETECT / ("xlm-roberta-large" if variant == "large" else "xlm-roberta-base")
    if not ck.exists():
        sys.exit(f"WeDetect weights missing: {ck}")
    names = list(phrases)
    ck = _wedetect_weights_only(ck)
    _load = torch.load
    _memo = {}                                               # the text and the vision tower read the SAME 3.2 GB
                                                             # file: read it once (25 s -> ~12 s for 2 frames)
    def _once(f, *x, **kw):
        if str(f) not in _memo:
            _memo[str(f)] = _load(f, *x, **{**kw, "weights_only": True})
        return _memo[str(f)]
    torch.load = _once
    try:
        lang = WD.XLMRobertaLanguageBackbone(str(lm), str(ck)).cuda().eval()
        with torch.no_grad():
            emb = F.normalize(lang([phrases[c] for c in names]), dim=-1)
        del lang
        P.free_gpu()
        model = WD.SimpleYOLOWorldDetector(variant, score_thr=0.02, nms_iou=0.6)
        WD.load_vision_checkpoint(model, str(ck))
    finally:
        torch.load = _load
    model = model.cuda().eval()
    res = []
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i, p in enumerate(paths):
            o = model([str(p)], emb)[0]
            d = {c: [] for c in names}
            for b, s, l in zip(o["bboxes"].float().cpu().tolist(), o["scores"].float().cpu().tolist(),
                               o["labels"].cpu().tolist()):
                if len(d[names[l]]) < 5:
                    d[names[l]].append(b + [float(s)])
            res.append(d)
            if i % 10 == 0 or i == len(paths) - 1:
                log(f"[wedetect-{variant}] frame {i + 1}/{len(paths)}  ({time.time() - t0:.0f} s)")
    del model
    P.free_gpu()
    return res


def det_llmdet(frames, phrases):
    names = list(phrases)
    texts = [phrases[c].lower() for c in names]
    D = P.det_llmdet(frames, texts, "llmdet")
    P.free_gpu()
    return [{c: D[t][k] for c, t in zip(names, texts)} for k in range(len(frames))]


def det_qwen(frames, sop, classes, objs):
    res = []
    for i, f in enumerate(frames):
        r = _qwen_mid(f, sop, classes, objs)
        res.append({c: ([r[c] + [1.0]] if r.get(c) else []) for c in classes})
        log(f"[qwen3-vl] frame {i + 1}/{len(frames)}")
    qwen_free()
    return res


def _qwen_mid(f, sop, classes, objs):
    H, W = f.shape[:2]
    txt = ask_qwen(f, "This image is a frame from the middle of a video where an operator follows this procedure:\n"
                   f"{sop.strip()}\n\nFind each object that is visible now (it may be in a hand):\n"
                   + "\n".join(f"- {c}: {objs[c]['description']}" for c in classes) +
                   "\nNever give two objects the same box; leave out objects you cannot see.\n"
                   'Answer with JSON only: [{"label": "<object name exactly as listed>", "bbox_2d": [x1, y1, x2, y2]}]',
                   max_new=800)
    out = {}
    for d in _json_list(txt):
        c, b = _match(d.get("label", ""), classes), d.get("bbox_2d")
        if c and c not in out and isinstance(b, list) and len(b) == 4:
            out[c] = [b[0] / 1000 * W, b[1] / 1000 * H, b[2] / 1000 * W, b[3] / 1000 * H]
    return out


# ── visual check ────────────────────────────────────────────────────────────────────────────────────────────
class Look:
    """DINOv2-B crop embeddings; reference = the object's tight boxes on the first / last frame"""

    def __init__(self):
        import timm
        import torch
        self.torch = torch
        self.m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0,
                                   img_size=224).cuda().eval()
        cfg = timm.data.resolve_data_config({}, model=self.m)
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1).cuda()
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1).cuda()

    def emb(self, f, boxes):
        if not boxes:
            return np.zeros((0, 768), np.float32)
        H, W = f.shape[:2]
        ims = []
        for b in boxes:
            pw, ph = (b[2] - b[0]) * 0.08, (b[3] - b[1]) * 0.08
            x1, y1 = int(max(0, b[0] - pw)), int(max(0, b[1] - ph))
            x2, y2 = int(min(W, b[2] + pw)), int(min(H, b[3] + ph))
            c = f[y1:max(y1 + 2, y2), x1:max(x1 + 2, x2)]
            s = 224 / max(c.shape[:2])                       # keep the shape: pad to a square
            c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
            sq = np.full((224, 224, 3), 127, np.uint8)
            sq[:c.shape[0], :c.shape[1]] = c
            ims.append(cv2.cvtColor(sq, cv2.COLOR_BGR2RGB))
        x = self.torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2).float().cuda() / 255.0
        with self.torch.no_grad():
            e = self.m((x - self.mean) / self.std)
        e = self.torch.nn.functional.normalize(e, dim=-1)
        return e.cpu().numpy()


def verify(cands, refs, ref_emb, look, f, classes, pairs, k, bg=(None, ())):
    """one frame: candidates {c: [[x1,y1,x2,y2,score,(sam_q)], ...]} -> chosen {c: box + [score, look]}, doubts"""
    H, W = f.shape[:2]
    rows = []
    partner = {}
    for x, y in pairs:
        partner[x], partner[y] = y, x
    f0, b0 = bg                                             # the first frame + every object's box on it
    for c in classes:
        if c in partner and c != min(c, partner[c], key=classes.index):
            continue                                        # a state pair is ONE item: handled with its first state
        L = list(cands.get(c) or [])
        if c in partner:                                    # both states' boxes are candidates for the one item
            L += [b for b in cands.get(partner[c]) or [] if all(P.iou(b, x) < 0.9 for x in L)]
        if not L:
            continue
        top = max(b[4] for b in L) or 1.0
        E = look.emb(f, [b[:4] for b in L])
        E0 = look.emb(f0, [b[:4] for b in L]) if f0 is not None else None
        for n, (b, e) in enumerate(zip(L, E)):
            # (general) BACKGROUND: the same spot looked the same on the first frame and no SOP object was there
            # (the white ticket on the table, boxed as 'instruction card' once the card was in the box)
            if E0 is not None and float(E0[n] @ e) > BG_SIM and all(P.iou(b, x) < 0.3 for x in b0):
                continue
            a = P.area(b)
            if a > P.MAX_FRAME_SHARE * W * H and not any(P.area(r["box"]) > P.MAX_FRAME_SHARE * W * H
                                                          for r in refs.get(c, [])):
                continue
            rs = refs.get(c, []) + (refs.get(partner[c], []) if c in partner else [])
            if rs:
                near = min(rs, key=lambda r: abs(r["frame"] - k))
                ratio = a / max(1.0, P.area(near["box"]))
                if not AREA_RANGE[0] <= ratio <= AREA_RANGE[1]:
                    continue
            em = [ref_emb[x] for x in ((c, partner[c]) if c in partner else (c,)) if x in ref_emb]
            sim = float(np.max(np.vstack(em) @ e)) if em else None
            # an item between its two states (the box with its flaps open) looks like neither reference
            if sim is not None and sim < (SIM_MIN_PAIR if c in partner else SIM_MIN):
                continue
            det = b[4] / top
            s = (W_LOOK * sim + W_DET * det) if sim is not None else 0.5 * det
            # a state-pair item: its look against EACH state's references (which state it is in comes later,
            # from the SOP's state sequence over all key frames)
            se = ({x: (float(np.max(ref_emb[x] @ e)) if x in ref_emb else None) for x in (c, partner[c])}
                  if c in partner else None)
            rows.append((s, c, list(b[:4]), sim, se, e))
    rows.sort(key=lambda r: -r[0])
    chosen, doubts = {}, []
    for s, c, b, sim, se, e in rows:
        if c in chosen or partner.get(c) in chosen:
            continue
        clash = [c2 for c2, b2 in chosen.items() if P.iou(b, b2[:4]) > SAME_BOX_IOU]
        if clash:
            continue
        chosen[c] = b + [round(s, 3), None if sim is None else round(sim, 3), se, e]
    for c, b in chosen.items():
        if b[5] is None:
            doubts.append(f"{c}: no reference look (not seen on the first / last frame) - check it")
        elif b[5] < SIM_MIN + 0.1:
            doubts.append(f"{c}: looks only a little like its reference ({b[5]:.2f})")
    return chosen, doubts


def phrases_for(det, objs, classes, text="auto"):
    """the text each detector searches for. auto: description (WeDetect: Qwen's hidden Chinese translation of it,
    boxtop recall 0.84 vs 0.80 in English, unless the description was edited); name: the bare object name;
    description: the English description for every detector"""
    if text == "name":
        return {c: c for c in classes}
    if text == "description" or not det.startswith("wedetect"):
        return {c: objs[c]["description"] for c in classes}
    return {c: (objs[c].get("zh") or objs[c]["description"]) for c in classes}


TILE_OVERLAP = 0.25


def det_tiled(det, objs, classes, a, base, ks, mid, fr, sop, text):
    """SAHI-style zoom: the detector on the full frame AND on 4 overlapping tiles (each tile 1/4 of the frame,
    25 % overlap, so a small part is seen ~2x larger); tile boxes mapped back; per class NMS (IoU 0.5)"""
    import torch
    import torchvision
    H, W = fr[ks[0]].shape[:2]
    tw, th = int(W * (0.5 + TILE_OVERLAP / 2)), int(H * (0.5 + TILE_OVERLAP / 2))
    offs = [(0, 0), (W - tw, 0), (0, H - th), (W - tw, H - th)]
    tdir = base / "describe" / "_tiles"
    tdir.mkdir(parents=True, exist_ok=True)
    full = [base / "first" / ("first.jpg" if i == 0 else f"kf_{ks[i]:05d}.jpg") for i in range(len(ks))]
    Dfull = run_detector(det, objs, classes, a, base, ks, mid, full, fr, sop, text)
    tpaths, tframes = [], []
    for i in mid:
        for n, (ox, oy) in enumerate(offs):
            t = fr[ks[i]][oy:oy + th, ox:ox + tw]
            p = tdir / f"{ks[i]:05d}_{n}.jpg"
            cv2.imwrite(str(p), t, [cv2.IMWRITE_JPEG_QUALITY, 95])
            tpaths.append(p)
            tframes.append(t)
    tmid = list(range(len(tpaths)))
    # run the plain detector on the tiles: its frames / paths are the tiles (no cache: a different frame set)
    phrases = phrases_for(det, objs, classes, text)
    if det == "rexomni":
        Dt = det_rexomni(tpaths, phrases, base / "describe")
    elif det == "wedetect_l":
        Dt = det_wedetect(tpaths, phrases, "large")
    elif det == "wedetect_b":
        Dt = det_wedetect(tpaths, phrases, "base")
    elif det == "llmdet":
        Dt = det_llmdet(tframes, phrases)
    elif det in S31.NAMES:
        Dt = S31.detect(tframes, phrases, det)
    else:
        sys.exit(f"tiling is not available for {det}")
    out = []
    for j, i in enumerate(mid):
        d = {c: list(Dfull[j].get(c, [])) for c in classes}
        for n, (ox, oy) in enumerate(offs):
            for c, L in Dt[j * 4 + n].items():
                for b in L:
                    # a box cut by the tile border is a piece of a bigger object: the full frame has it
                    if (b[0] <= 2 and ox > 0) or (b[1] <= 2 and oy > 0) or (b[2] >= tw - 3 and ox + tw < W) or \
                            (b[3] >= th - 3 and oy + th < H):
                        continue
                    d[c].append([b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy, b[4]])
        for c in classes:
            L = d[c]
            if len(L) > 1:
                bt = torch.tensor([b[:4] for b in L], dtype=torch.float32)
                st = torch.tensor([b[4] for b in L], dtype=torch.float32)
                keep = torchvision.ops.nms(bt, st, 0.5).tolist()[:5]
                d[c] = [L[k] for k in keep]
        out.append(d)
    log(f"[tile] {det}: full frame + 4 tiles on {len(mid)} key frames")
    return out


def run_detector(det, objs, classes, a, base, ks, mid, paths, fr, sop, text="auto"):
    """one detector on the middle key frames -> [ {class: [[x1, y1, x2, y2, score], ...]} per middle frame ];
    scores on the detector's own scale (score / its best score on that frame and class happens in verify).
    Cached per detector: same frames + same phrases = not rerun"""
    phrases = phrases_for(det.split("@")[0], objs, classes, text)
    cache = base / "describe" / f"det_{det}{'' if text == 'auto' else '_' + text}.json"
    key = {"ks": [ks[i] for i in mid], "phrases": phrases, "fps": a.fps, "video": str(a.video)}
    C = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if C.get("key") == key:
        log(f"[key frames] {DETECTORS.get(det, det)} boxes from the last run (same frames and descriptions)")
        return C["D"]
    if det.endswith("@tile"):                                # SAHI-style: the full frame + 2x2 overlapping tiles
        D = det_tiled(det.split("@")[0], objs, classes, a, base, ks, mid, fr, sop, text)
        cache.write_text(json.dumps({"key": key, "D": D}), encoding="utf-8")
        return D
    if det == "rexomni":
        D = det_rexomni([paths[i] for i in mid], phrases, base / "describe")
    elif det == "wevisone_2b":
        D = det_wevisone([paths[i] for i in mid], phrases, base / "describe")
    elif det == "wedetect_l":
        D = det_wedetect([paths[i] for i in mid], phrases, "large")
    elif det == "wedetect_b":
        D = det_wedetect([paths[i] for i in mid], phrases, "base")
    elif det == "llmdet":
        D = det_llmdet([fr[ks[i]] for i in mid], phrases)
    elif det == "qwen3vl":
        D = det_qwen([fr[ks[i]] for i in mid], sop, classes, objs)
    elif det in S31.NAMES:
        D = S31.detect([fr[ks[i]] for i in mid], phrases, det)
    else:
        sys.exit(f"unknown detector {det}")
    cache.write_text(json.dumps({"key": key, "D": D}), encoding="utf-8")
    return D


FALLBACK_AGREE_IOU = 0.5


def merge_fallback_candidates(primary, fallback, classes, include_agreements=False):
    """Keep fallback boxes missing from the primary detector as lower-weight alternatives."""
    counts = {"checked": 0, "agree": 0, "disagree": 0, "recovered": 0, "unrecovered": 0, "added": 0}
    for d, f in zip(primary, fallback):
        for c in classes:
            pboxes = d.get(c) or []
            fboxes = f.get(c) or []
            if not pboxes:
                counts["recovered" if fboxes else "unrecovered"] += 1
            elif fboxes:
                counts["checked"] += 1
            top = max((b[4] for b in fboxes), default=0.0) or 1.0
            overlaps = [any(P.iou(b, p) >= FALLBACK_AGREE_IOU for p in pboxes) for b in fboxes]
            if pboxes and fboxes:
                counts["disagree" if not all(overlaps) else "agree"] += 1
            alternatives = [b for b, overlaps_primary in zip(fboxes, overlaps)
                            if include_agreements or not overlaps_primary]
            if alternatives:
                d.setdefault(c, []).extend([b[:4] + [b[4] / top * 0.5] for b in alternatives])
                counts["added"] += len(alternatives)
    return counts


# ── 2. key frames ───────────────────────────────────────────────────────────────────────────────────────────
def stage_keyframes(a, base):
    J = load_described(base)
    classes, objs, sop = J["classes"], J["objects"], J["sop"]
    if a.classes:                                            # the window's (edited) object list wins
        keep = [c.strip().lower().replace("_", " ") for c in a.classes.split(",") if c.strip()]
        for c in keep:
            objs.setdefault(c, {"description": c, "zh": "", "refs": []})
        classes = keep
    desc = base / "describe" / "descriptions.txt"             # descriptions edited in the window
    if desc.exists():
        for ln in desc.read_text(encoding="utf-8").splitlines():
            if "|" in ln:
                c, *rest = [x.strip() for x in ln.split("|")]
                c = c.lower().replace("_", " ")
                if c in objs and rest and rest[0] and rest[0] != objs[c]["description"]:
                    objs[c]["description"] = rest[0]
                    objs[c]["zh"] = ""                       # edited by hand: WeDetect reads the English text
    det = a.detector
    vfps, step, N = video_info(a.video, a.fps)
    every = max(1, a.every)
    ks = sorted(set(range(0, N, every)) | {N - 1})
    fr, times = read_some(a.video, a.fps, ks)
    ks = [k for k in ks if k in fr]
    H, W = fr[ks[0]].shape[:2]
    out = base / "first"
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("kf_*.*")) + list(out.glob("first.*")):
        old.unlink()
    paths = []
    for i, k in enumerate(ks):
        p = out / (f"first.jpg" if i == 0 else f"kf_{k:05d}.jpg")
        cv2.imwrite(str(p), fr[k], [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(p)
    log(f"[key frames] {len(ks)} frames (every {every}. of {N}, {every * step / vfps:.1f} s apart); detector "
        f"{DETECTORS.get(det, det)}")
    for c in classes:
        log(f"    {c:22s} -> '{objs[c]['description']}'")
    T = time.time()
    mid = list(range(1, len(ks) - 1))                        # the first / last key frames: Qwen's checked boxes
    D = None
    fb = None
    if ">" in det:                                           # 'a>b' = primary plus independent fallback alternatives
        det, fb = det.split(">", 1)
    for d1 in det.split("+"):                                # 'a+b' = ENSEMBLE: candidates of both, the check picks
        D1 = run_detector(d1, objs, classes, a, base, ks, mid, paths, fr, sop, getattr(a, "text", "auto"))
        if "+" in det:                                       # each detector on its own scale: best box = 1.0
            D1 = [{c: [b[:4] + [b[4] / max(max(x[4] for x in L), 1e-6)] for b in L] for c, L in d.items()}
                  for d in D1]
        if D is None:
            D = D1
        else:
            for j in range(len(D)):
                for c in classes:
                    D[j][c] = D[j].get(c, []) + D1[j].get(c, [])
    if fb:
        P.free_gpu()
        F = run_detector(fb, objs, classes, a, base, ks, mid, paths, fr, sop, getattr(a, "text", "auto"))
        counts = merge_fallback_candidates(D, F, classes)
        log(f"[key frames] independent fallback {DETECTORS.get(fb, fb)}: {counts['recovered']} missing object/frame "
            f"cases recovered, {counts['disagree']} disagreements, {counts['added']} alternative boxes added, "
            f"{counts['unrecovered']} still missing (the visual check decides)")
    cands = [None] * len(ks)
    for j, i in enumerate(mid):
        cands[i] = D[j]
    for i, when in ((0, "first"), (len(ks) - 1, "last")):
        cands[i] = {c: [x["box"] + [1.0] for x in objs[c]["refs"] if x["when"] == when] for c in classes}
    # SAM2: tight boxes for every candidate
    T = time.time()
    best = {}
    flat = []
    for i in mid:
        for c in classes:
            for j, b in enumerate(cands[i].get(c, [])):
                flat.append((i, c, j))
    if flat:
        nmax = max(len(cands[i].get(c, [])) for i in mid for c in classes) if mid else 0
        for j in range(nmax):
            best[j] = {c: [cands[i][c][j] if j < len(cands[i].get(c, [])) else None for i in mid] for c in classes}
        sub = [fr[ks[i]] for i in mid]
        RR = P.sam_refine(sub, best)
        for j in best:
            for c in classes:
                for n, i in enumerate(mid):
                    r = RR[j][c][n]
                    if r is not None and j < len(cands[i][c]):
                        cands[i][c][j] = r[:4] + [cands[i][c][j][4]]
        P.free_gpu()
    log(f"[check] SAM2 tight boxes in {time.time() - T:.0f} s")
    # the visual check
    look = Look()
    refs = {c: objs[c]["refs"] for c in classes}
    extra = sorted({x["frame"] for c in classes for x in refs[c] if x["when"] == "mid"} - set(fr))
    if extra:                                                # (7 Dec) identity references on other frames
        fr.update(read_some(a.video, a.fps, extra)[0])
    ref_emb = {}
    for c in classes:
        E = []
        for x in refs[c]:
            f = fr[ks[0]] if x["when"] == "first" else fr[ks[-1]] if x["when"] == "last" else fr.get(x["frame"])
            if f is not None:
                E.append(look.emb(f, [x["box"]])[0])
        if E:
            ref_emb[c] = np.stack(E)
    pairs = P.state_pairs(classes)
    got = []
    for i, k in enumerate(ks):
        if i in (0, len(ks) - 1):
            g = {c: L[0][:4] + [1.0, 1.0] for c, L in cands[i].items() if L}
            got.append((g, []))
        else:
            got.append(verify(cands[i], refs, ref_emb, look, fr[k], classes, pairs, k,
                              bg=(fr[ks[0]], [x["box"] for c in classes for x in refs[c] if x["when"] == "first"])))
    # (1 Dec, general) a state-pair item goes through the SOP's state sequence IN ORDER (boxtop: close box ->
    # open box -> close box). The middle key frames are split into that sequence (non-decreasing segments) so
    # that the frames agree best with how the item looks: a state with references (seen on the first / last
    # frame) = looks like them (DINOv2 >= END_SIM); a state without (the open box) = looks like none of them
    seqs = J.get("state_sequences") or {}
    for x, y in pairs:
        x0 = x if classes.index(x) < classes.index(y) else y          # verify keeps the item under this name
        sq = seqs.get(f"{x}|{y}") or seqs.get(f"{y}|{x}") or state_sequence(J.get("steps", []), x, y)
        idx = [i for i in range(1, len(ks) - 1) if x0 in got[i][0] and isinstance(got[i][0][x0][6], dict)]

        def sc(st, sims):
            if sims.get(st) is not None:
                return 1 if sims[st] >= END_SIM else -1
            known = [v for v in sims.values() if v is not None]
            return 1 if known and all(v < END_SIM for v in known) else -1
        n, m = len(idx), len(sq)

        def segment(score):
            """non-decreasing split of the frames idx into the states sq -> state index per frame"""
            NEG = -10 ** 9
            dp = [[NEG] * m for _ in range(n)]
            back = [[0] * m for _ in range(n)]
            for j in range(m):
                dp[0][j] = score(j, 0)
            for t in range(1, n):
                for j in range(m):
                    pj = max(range(j + 1), key=lambda q: dp[t - 1][q])
                    dp[t][j] = dp[t - 1][pj] + score(j, t)
                    back[t][j] = pj
            j = max(range(m), key=lambda q: dp[n - 1][q])
            lab = [0] * n
            for t in range(n - 1, -1, -1):
                lab[t] = j
                j = back[t][j]
            return lab
        if n and m > 1:
            lab = segment(lambda j, t: sc(sq[j], got[idx[t]][0][x0][6]))
            # second pass: a state WITHOUT references (the open box) gets exemplars of its own = its clearest
            # frames of the first pass (the half that looks LEAST like the references); then every frame goes
            # to the state it looks MORE like (a hand on the shut box no longer reads as 'open')
            E = {t: got[idx[t]][0][x0][7] for t in range(n)}
            Rf = {st: ref_emb[st] for st in set(sq) if st in ref_emb}
            ex = {}
            for st in set(sq) - set(Rf):
                ts = [t for t in range(n) if sq[lab[t]] == st]
                if Rf and ts:
                    near = {t: max(float(np.max(R @ E[t])) for R in Rf.values()) for t in ts}
                    keep = sorted(ts, key=lambda t: near[t])[:max(1, len(ts) // 2)]
                    ex[st] = np.stack([E[t] for t in keep])
            if ex:
                allR = {**Rf, **ex}

                def sc2(j, t):
                    own = float(np.max(allR[sq[j]] @ E[t])) if sq[j] in allR else -1.0
                    oth = max((float(np.max(R @ E[t])) for st, R in allR.items() if st != sq[j]), default=-1.0)
                    return 1 if own >= oth else -1
                lab = segment(sc2)
            for t, i in enumerate(idx):
                b = got[i][0].pop(x0)
                got[i][0][sq[lab[t]]] = b
            cuts = [f"{sq[lab[t]]} from key frame {ks[idx[t]]}" for t in range(n) if t == 0 or lab[t] != lab[t - 1]]
            log(f"[check] '{x0.split()[-1]}' states ({' -> '.join(sq)}): " + "; ".join(cuts))
        elif n:
            for i in idx:
                got[i][0][sq[0]] = got[i][0].pop(x0)
    del look
    P.free_gpu()
    seen = {c: 0 for c in classes}
    flagged = 0
    for i, k in enumerate(ks):
        g, why = got[i]
        why = list(why)
        prev, nxt = (got[i - 1][0] if i else None), (got[i + 1][0] if i + 1 < len(ks) else None)
        if prev is not None and nxt is not None:
            why += [f"{c}: here but not on the key frames around it" for c in g if c not in prev and c not in nxt]
            why += [f"{c}: missing here but on the key frames around it" for c in classes
                    if c not in g and c in prev and c in nxt]
        stem = "first" if i == 0 else f"kf_{k:05d}"
        shapes = [{"label": P.cname(c), "text": f"{det} {r[4]:.2f}" + (f" look {r[5]:.2f}" if r[5] is not None else ""),
                   "points": [[r[0], r[1]], [r[2], r[3]]], "group_id": None, "shape_type": "rectangle",
                   "flags": {}} for c, r in g.items()]
        (out / f"{stem}.json").write_text(json.dumps(
            {"version": "0.4.10", "flags": {"needs_check": bool(why)}, "shapes": shapes, "imagePath": f"{stem}.jpg",
             "imageData": None, "imageHeight": H, "imageWidth": W, "description": "; ".join(why), "frame_index": k,
             "time": times[k], "keyframe": i, "every": every, "video": str(a.video), "fps": a.fps,
             "detector": det}, indent=2), encoding="utf-8")
        for c in g:
            seen[c] += 1
        flagged += bool(why)
    (out / "classes.txt").write_text("\n".join(P.cname(c) for c in classes) + "\n", encoding="utf-8")
    (base / "sop_prompt.txt").write_text(sop, encoding="utf-8")
    log(f"[key frames] done: first + last frame = Qwen3-VL, {len(mid)} middle frames = {DETECTORS.get(det, det)}")
    for c in classes:
        log(f"    {P.cname(c):22s} on {seen[c]:3d}/{len(ks)} key frames")
    log(f"  {flagged}/{len(ks)} key frames flagged. Check them in 'Frames (edit)' (flagged ▶), then Track.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["describe", "keyframes", "all"], default="all")
    ap.add_argument("--video", required=True)
    ap.add_argument("--prompt")
    ap.add_argument("--prompt-file")
    ap.add_argument("--classes", help="the object list 'a, b, c' (default: from the SOP)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--fast", action="store_true", help="describe without Qwen3-VL: --first-det + object names")
    ap.add_argument("--first-det", default="wedetect_l", choices=["wedetect_l", "wevisone_2b"] + list(S31.NAMES),
                    help="--fast: the detector of the first / last frame")
    ap.add_argument("--detector", default="wedetect_l",
                    help="one of " + ", ".join(DETECTORS) + "; 'a+b' = ensemble (candidates of both, the check picks)")
    ap.add_argument("--text", choices=["auto", "name", "description"], default="auto",
                    help="what the detector searches for (experiments)")
    ap.add_argument("--params", default="", help="JSON overriding check constants, e.g. '{\"SIM_MIN\": 0.25}'")
    a = ap.parse_args()
    for d1 in a.detector.replace(">", "+").split("+"):
        if d1.split("@")[0] not in DETECTORS:
            sys.exit(f"unknown detector {d1}: one of {', '.join(DETECTORS)}")
    if a.params:
        for k, v in json.loads(a.params).items():
            if k not in globals():
                sys.exit(f"unknown parameter {k}")
            globals()[k] = v
            log(f"[params] {k} = {v}")
    base = ROOT / "outputs/_dataset" / a.name
    base.mkdir(parents=True, exist_ok=True)
    if a.stage in ("describe", "all"):
        stage_describe(a, base)
    if a.stage in ("keyframes", "all"):
        stage_keyframes(a, base)


if __name__ == "__main__":
    main()
