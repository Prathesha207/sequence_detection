"""timeline.py - (7 Dec) where does each object get lost? Button 1's stages per object over the whole video, as one
picture (<project>/timeline.png) and as log lines ([TIMELINE] ...):
  1 detector     key frames: found with this name / not found / renamed or dropped by the identity tracks
  2 id track     the identity stage's physical track: tracked / recovered / uncertain / lost (DINOv3-checked)
  3 key frame    after the identity tracks named them: kept / renamed here / added from the track
  4 SAM2 labels  the dataset tracking stage: labelled / held still (tiny still part) / missing
  5 dataset      the frame went into the dataset (all objects complete) or was left out
Entry: timeline(base, video, fps, log) -> {object: summary}"""
import json
import pickle
import re
from pathlib import Path

import cv2
import numpy as np

# ===== Configuration =====
PX = 2                           # pixels per sampled frame
ROW = 11                         # row height
NAME_W = 250                     # the label column
GAP_S = 2.0                      # gaps (missing) at least this long are listed in the log
COL = {"ok": (80, 200, 80), "held": (150, 230, 150), "added": (230, 160, 40), "renamed": (230, 120, 220),
       "wrong": (60, 60, 230), "uncertain": (40, 180, 240), "recovered": (200, 200, 60), "lost": (50, 50, 160),
       "none": (55, 55, 55), "out": (40, 40, 120), "in": (80, 200, 80)}


def _shapes(p):
    J = json.loads(Path(p).read_text(encoding="utf-8"))
    return J, {s["label"]: s for s in J["shapes"]}


def _gaps(flags, fps):
    """runs of False at least GAP_S long -> ['a-b s', ...]"""
    out, a = [], None
    for i, f in enumerate(list(flags) + [True]):
        if not f and a is None:
            a = i
        elif f and a is not None:
            if (i - a) / fps >= GAP_S:
                out.append(f"{a / fps:.0f}-{i / fps:.0f}s")
            a = None
    return out


def timeline(base, video, fps, log=print):
    base = Path(base)
    lab = base / "labels"
    js = {int(re.findall(r"_(\d+)\.json$", p.name)[0]): p for p in lab.glob("*.json")}
    if not js:
        return {}
    N = max(js) + 1
    names = (lab / "classes.txt").read_text(encoding="utf-8").split()
    kf = {}                                                  # key frame -> (orig shapes, final shapes)
    first = base / "first"
    before = base / "first_before_identity"
    for p in sorted(first.glob("*.json")):
        J, now = _shapes(p)
        _, was = _shapes(before / p.name) if (before / p.name).exists() else (J, now)
        kf[int(J["frame_index"])] = (was, now)
    track, tnames = None, {}
    d = base / "identity"
    if (d / "tracks_checked.pkl").exists() and (d / "track_names.json").exists():
        track = pickle.load(open(d / "tracks_checked.pkl", "rb"))["TR"]
        tnames = {int(o): n.replace(" ", "_") for o, n in
                  json.loads((d / "track_names.json").read_text(encoding="utf-8"))["names"].items()}
    vfps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 30.0
    step5 = max(1, round(vfps / fps))
    used = {int(re.findall(r"_(\d+)\.(?:jpg|png)$", p.name)[0])
            for p in (base / "dataset" / "images").rglob("*.*") if re.search(r"_(\d+)\.(?:jpg|png)$", p.name)}
    lbl = {k: _shapes(p)[1] for k, p in js.items()}
    rows, summary = [], {}
    for c in names:
        r1 = ["none"] * N                                    # detector at key frames
        r3 = ["none"] * N                                    # key frame after the identity naming
        for k, (was, now) in kf.items():
            if k >= N:
                continue
            w, n = was.get(c), now.get(c)
            r1[k] = "ok" if w and n and w["points"] == n["points"] else ("wrong" if w else "none")
            if n:
                t = n.get("text", "")
                r3[k] = "added" if t == "identity track" else ("renamed" if "identity track: was" in t else "ok")
        r2 = ["none"] * N
        o = next((o for o, n in tnames.items() if n == c), None)
        if track is not None and o is not None:
            for k in range(N):
                fi = min(len(track["boxes"]) - 1, round(k * step5 / track["step"]))
                st = (track.get("state") or [{}] * len(track["boxes"]))[fi].get(o, "lost")
                r2[k] = {"tracked": "ok", "recovered": "recovered", "uncertain": "uncertain"}.get(st, "lost")
        r4 = ["none"] * N
        for k, S in lbl.items():
            s = S.get(c)
            if s:
                r4[k] = "held" if (s.get("flags") or {}).get("held") else "ok"
        has = [x != "none" for x in r4]
        n_kf = sum(1 for k in kf if k < N)
        found = sum(1 for k in kf if k < N and r1[k] == "ok")
        summary[c] = {
            "detector": f"{found}/{n_kf} key frames",
            "identity_fix": {x: sum(1 for k in kf if k < N and r3[k] == x) for x in ("renamed", "added")},
            "wrong_name_removed": sum(1 for k in kf if k < N and r1[k] == "wrong"),
            "id_track": (f"tracked {sum(1 for x in r2 if x == 'ok') / N:.0%}, lost "
                         + (", ".join(_gaps([x in ('ok', 'recovered') for x in r2], fps)) or "-"))
            if o is not None else "no track",
            "labels": f"{sum(has)}/{N} frames ({sum(1 for x in r4 if x == 'held')} held still)",
            "label_gaps": _gaps(has, fps)}
        log(f"[TIMELINE] {c}: detector {summary[c]['detector']}, identity renamed {summary[c]['identity_fix']['renamed']} "
            f"added {summary[c]['identity_fix']['added']} (wrong names fixed {summary[c]['wrong_name_removed']}); "
            f"id track {summary[c]['id_track']}; SAM2 labels {summary[c]['labels']}, missing "
            + (", ".join(summary[c]["label_gaps"]) or "-"))
        rows += [(f"{c}  1 detector", r1), ("     2 id track", r2), ("     3 key frame", r3), ("     4 SAM2 labels", r4)]
    inds = ["in" if k in used else "out" for k in range(N)]
    rows.append(("dataset (frame used)", inds))
    log(f"[TIMELINE] dataset: {sum(1 for x in inds if x == 'in')}/{N} frames used; left out "
        + (", ".join(_gaps([x == "in" for x in inds], fps)) or "-"))
    # the picture
    H = 40 + ROW * len(rows) + 76
    W = NAME_W + N * PX + 20
    im = np.full((H, W, 3), 28, np.uint8)
    for t in range(0, int(N / fps) + 1, 10):                 # time axis every 10 s
        x = NAME_W + int(t * fps * PX)
        cv2.line(im, (x, 30), (x, 40 + ROW * len(rows)), (70, 70, 70), 1)
        cv2.putText(im, f"{t}s", (x - 8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    for i, (name, r) in enumerate(rows):
        y = 40 + i * ROW
        cv2.putText(im, name, (6, y + ROW - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 230, 230), 1)
        for k, v in enumerate(r):
            if v != "none" or "1 detector" in name or "3 key" in name:
                if v == "none" and k not in kf:
                    continue
                cv2.rectangle(im, (NAME_W + k * PX, y + 1), (NAME_W + k * PX + PX - 1, y + ROW - 2), COL[v], -1)
        if "SAM2" in name:
            cv2.line(im, (0, y + ROW), (W, y + ROW), (90, 90, 90), 1)
    leg = [("ok", "found / tracked / labelled"), ("held", "held still"), ("renamed", "renamed by identity"),
           ("added", "added from identity track"), ("wrong", "detector name wrong (fixed)"),
           ("uncertain", "track uncertain"), ("recovered", "re-identified"), ("lost", "track lost"),
           ("out", "frame left out")]
    x, y = 6, H - 52
    for k, t in leg:
        w = 14 + 7 * len(t) + 14
        if x + w > W:
            x, y = 6, y + 16
        cv2.rectangle(im, (x, y), (x + 10, y + 10), COL[k], -1)
        cv2.putText(im, t, (x + 14, y + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1)
        x += w
    cv2.putText(im, f"{base.name}: Button 1 stage by stage per object (key frames every 2 s at {fps:g} fps sampling)",
                (6, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    cv2.imwrite(str(base / "timeline.png"), im)
    (base / "timeline.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"[TIMELINE] picture: {base / 'timeline.png'}")
    return summary
